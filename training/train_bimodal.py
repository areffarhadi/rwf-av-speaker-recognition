#!/usr/bin/env python3
"""Bimodal baselines (one model per modality pair) on frozen encoder embeddings.

  python training/train_bimodal.py --pair fv --manifest split/backbone_train.csv --emb emb --select split/dev_select.txt --out weights
--pair fv (face+voice, 5 epochs), gf (upper body+face, 10 epochs) or gv (upper body+voice, 10 epochs)
The epoch with the lowest mean unimodal EER on the held-out select speakers is kept -> OUT/bimodal_<pair>.safetensors"""
import argparse, importlib, json, os
import torch
from common import DevSelect, load_train, mixup, save, seed_all, warmup_cosine
from rwf.fusion import BIMODAL_KW
from rwf.losses import BimodalLoss

PAIRS = {"fv": (("face", "voice"), 5), "gf": (("gesture", "face"), 10), "gv": (("gesture", "voice"), 10)}


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--pair", required=True, choices=list(PAIRS)); ap.add_argument("--manifest", required=True); ap.add_argument("--emb", required=True)
    ap.add_argument("--select", required=True); ap.add_argument("--out", default="weights"); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=None); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(); seed_all(a.seed); (m1, m2), ep_def = PAIRS[a.pair]; epochs = a.epochs or ep_def
    X, y, n_spk = load_train(a.manifest, a.emb, (m1, m2), a.device); n = len(y)
    select = DevSelect(a.select, a.emb, (m1, m2), a.device)
    model = importlib.import_module("rwf.bimodal_" + a.pair).BimodalSpeakerClassifier(n_spk, **BIMODAL_KW[a.pair]).to(a.device)
    crit = BimodalLoss(m1, m2); opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    steps = (n + a.batch - 1) // a.batch; sched = warmup_cosine(opt, 2 * steps, epochs * steps)
    path = os.path.join(a.out, "bimodal_%s.safetensors" % a.pair); best, hist = float("inf"), []
    for ep in range(1, epochs + 1):
        model.train(); tot = 0.0; perm = torch.randperm(n, device=a.device)
        for s in range(0, n, a.batch):
            j = perm[s:s + a.batch]
            if len(j) < 2:
                continue
            x = {m: X[m][j] + 0.05 * torch.randn_like(X[m][j]) for m in (m1, m2)}
            if ep > 1 and torch.rand(1).item() < 0.2:  # modality dropout
                m = m2 if torch.rand(1).item() < 0.5 else m1
                x[m] = torch.zeros_like(x[m])
            x[m1] = mixup(x[m1])
            out, emb = model(x[m1], x[m2]), model.extract_embeddings(x[m1], x[m2])
            loss = crit(model, out, emb, x, y[j])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); tot += float(loss)
        sel, eer = select(model); hist.append({"epoch": ep, "loss": tot / steps, "select_mean_unimodal_eer": sel, "select_eer": eer})
        print("epoch %d loss %.3f  select mean unimodal EER %.3f %%  %s" % (ep, tot / steps, sel, {k: round(v, 2) for k, v in eer.items()}), flush=True)
        if sel < best:
            best = sel; save(model, path, epoch=ep, seed=a.seed)
    json.dump(hist, open(path.replace(".safetensors", "_history.json"), "w"), indent=1)
    print("saved %s" % path)


if __name__ == "__main__":
    main()
