#!/usr/bin/env python3
"""Closed-set identification: linear probes, dedicated per-subset models and the RWF-ID gate.

  python identification/train.py --manifest id.csv --emb emb --out id_models --seed 0 [--steps probes,gate] [--mods face,gesture,voice]

The manifest needs a 'split' column (train/val/test or 1/2/3). Steps
  probes      one linear softmax probe per modality (experts of RWF-ID)
  dedicated   one model per modality subset (linear and MLP on the concatenated embeddings): the alternative to a single model
  gate        RWF-ID gate (--variant softmax|mixture|logistic; --ablation full|mask|nomask|nocorr|noagree)
Probes and dedicated models are trained on the train split (AdamW 1e-3, batch 256, early stopping on validation part B); the gate is fitted on
validation part A with random modality masking and random feature corruption and stopped on part B. The test split is never read here."""
import argparse, copy, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
import common as C

ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
for k in ("manifest", "emb", "out"):
    ap.add_argument("--" + k, required=True)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--steps", default="probes,gate"); ap.add_argument("--mods", default="face,gesture,voice")
ap.add_argument("--variant", default="softmax", choices=["softmax", "mixture", "logistic"])
ap.add_argument("--ablation", default="full", choices=["full", "mask", "nomask", "nocorr", "noagree"])
ap.add_argument("--max-epochs", type=int, default=150); ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = ap.parse_args(); mods = [m for m in C.MODS if m in a.mods.split(",")]; steps = a.steps.split(","); dev = a.device
os.makedirs(a.out, exist_ok=True)
f_probe = os.path.join(a.out, "probes_seed%d.pt" % a.seed)
D = C.Data(a.manifest, a.emb, ("train", "val"), mods); K = len(D.classes)
tr, va = np.where(D.split == "train")[0], np.where(D.split == "val")[0]
isA = C.val_ab([D.utt[i] for i in va], [D.spk[i] for i in va]); vB = va[~isA]
if not len(tr) or not len(vB):
    raise SystemExit("the manifest needs train and val rows (at least two val utterances for some speakers)")
ZS = {m: (torch.tensor(D.X[m][tr].mean(0)), torch.tensor(D.X[m][tr].std(0) + 1e-6)) for m in mods}
Z = {m: (torch.tensor(D.X[m]) - ZS[m][0]) / ZS[m][1] for m in mods}
print("%d speakers, %d train, %d val A, %d val B" % (K, len(tr), int(isA.sum()), len(vB)), flush=True)


def fit(model, ms, seed):
    """AdamW, early stopping on val B Top-1 (patience 5, best weights)."""
    gen = torch.Generator().manual_seed(seed); model.to(dev); X = torch.cat([Z[m] for m in ms], 1).to(dev); Y = D.y.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4); best, state, bad, ep = -1.0, None, 0, 0
    for ep in range(a.max_epochs):
        model.train(); perm = tr[torch.randperm(len(tr), generator=gen).numpy()]
        for k in range(0, len(perm), 256):
            b = torch.as_tensor(perm[k:k + 256], device=dev); loss = Fn.cross_entropy(model(X[b]), Y[b])
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            acc = (model(X[vB]).argmax(1) == Y[vB]).float().mean().item()
        if acc > best + 1e-12:
            best, state, bad = acc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= 5:
                break
    return {k: v.cpu() for k, v in state.items()}, 100 * best, ep + 1


base = {"mods": mods, "classes": D.classes, "zstats": ZS, "seed": a.seed}
if "probes" in steps:
    P = {}
    for i, m in enumerate(mods):
        s = 1000 * a.seed + i; torch.manual_seed(s); P[m], acc, ep = fit(nn.Linear(Z[m].shape[1], K), [m], s)
        print("probe %s: val B Top-1 %.2f %% (%d epochs)" % (C.SHORT[m], acc, ep), flush=True)
    torch.save(dict(base, probes=P), f_probe)
if "dedicated" in steps:
    out = {}
    for i, (name, pat) in enumerate(C.subsets_of(mods)):
        ms = [m for m, p in zip(mods, pat) if p]; d = sum(Z[m].shape[1] for m in ms); s = 1000 * a.seed + 10 + 2 * i
        torch.manual_seed(s); lin = fit(nn.Linear(d, K), ms, s); torch.manual_seed(s + 1); mlp = fit(C.MLP(d, K), ms, s + 1)
        out[name] = {"mods": ms, "linear": lin[0], "mlp": mlp[0], "valB": {"linear": lin[1], "mlp": mlp[1]}}
        print("dedicated %s: val B Top-1 linear %.2f %%, MLP %.2f %%" % (name, lin[1], mlp[1]), flush=True)
    torch.save(dict(base, dedicated=out), os.path.join(a.out, "dedicated_seed%d.pt" % a.seed))
if "gate" in steps:
    ck = torch.load(f_probe, map_location="cpu", weights_only=True)
    assert ck["mods"] == mods and ck["classes"] == D.classes, "the probes were trained on other modalities or speakers"
    experts = C.R.Experts([(ck["probes"][m]["weight"], ck["probes"][m]["bias"]) for m in mods], [ck["zstats"][m] for m in mods])
    pats = torch.tensor([p for _, p in C.subsets_of(mods)], dtype=torch.float32)
    gate, fst, mode, rec = C.R.train_gate([(torch.tensor(D.X[m][va]) - ck["zstats"][m][0]) / ck["zstats"][m][1] for m in mods], D.y[va], isA, experts, pats,
                                          C.logdur(D.dur[va]), a.variant, a.ablation, a.seed)
    torch.save(dict(base, gate=gate.state_dict(), fstats=fst, mode=mode, variant=a.variant, ablation=a.ablation, record=rec),
               os.path.join(a.out, "rwf_id_%s_%s_seed%d.pt" % (a.variant, a.ablation, a.seed)))
    print("RWF-ID gate: %d parameters, val B mean Top-1 over the subsets %.3f %%" % (rec["n_params"], rec["valB_mean"]), flush=True)
