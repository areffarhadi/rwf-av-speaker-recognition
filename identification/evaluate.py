#!/usr/bin/env python3
"""Identification on the test split for every modality subset: late fusion (equal weights), dedicated models and RWF-ID.

  python identification/evaluate.py --manifest id.csv --emb emb --models id_models --out id_results [--seeds 0,1,2]

Top-1 and Top-5 (mean and SD over seeds), and the mean gate weights of RWF-ID -> OUT/results.json, OUT/results.md"""
import argparse, glob, json, os
import numpy as np
import torch
import common as C

ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
for k in ("manifest", "emb", "models", "out"):
    ap.add_argument("--" + k, required=True)
ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--split", default="test")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
load = lambda f: torch.load(f, map_location="cpu", weights_only=True)
acc, weights, D = {}, {}, None
for seed in [int(s) for s in a.seeds.split(",")]:
    f = os.path.join(a.models, "probes_seed%d.pt" % seed)
    if not os.path.exists(f):
        print("NOTE: %s not found, seed %d skipped" % (f, seed)); continue
    ck = load(f); mods = ck["mods"]
    if D is None:
        D = C.Data(a.manifest, a.emb, (a.split,), mods, ck["classes"])
    subs = C.subsets_of(mods); Z = [(torch.tensor(D.X[m]) - ck["zstats"][m][0]) / ck["zstats"][m][1] for m in mods]; ld = C.logdur(D.dur)

    def add(system, sub, score):
        t = score.topk(min(5, score.shape[1]), 1).indices == D.y[:, None]
        acc.setdefault(system, {}).setdefault(sub, []).append((100 * t[:, 0].float().mean().item(), 100 * t.any(1).float().mean().item()))
    with torch.no_grad():
        ex = C.R.Experts([(ck["probes"][m]["weight"], ck["probes"][m]["bias"]) for m in mods], [ck["zstats"][m] for m in mods]); lps, bfs = ex(Z)
        for name, pat in subs:
            add("Late fusion (equal weights)", name, torch.stack([l for l, p in zip(lps, pat) if p]).mean(0))
        fd = os.path.join(a.models, "dedicated_seed%d.pt" % seed)
        if os.path.exists(fd):
            for name, d in load(fd)["dedicated"].items():
                x = torch.cat([Z[mods.index(m)] for m in d["mods"]], 1)
                add("Dedicated linear", name, x @ d["linear"]["weight"].t() + d["linear"]["bias"])
                mlp = C.MLP(x.shape[1], len(ck["classes"])); mlp.load_state_dict(d["mlp"]); add("Dedicated MLP", name, mlp.eval()(x))
        for fg in sorted(glob.glob(os.path.join(a.models, "rwf_id_*_seed%d.pt" % seed))):
            g = load(fg); gate = C.R.VARIANTS[g["variant"]](len(mods)); gate.load_state_dict(g["gate"]); gate.eval()
            label = "RWF-ID" + ("" if (g["variant"], g["ablation"]) == ("softmax", "full") else " (%s, %s)" % (g["variant"], g["ablation"]))
            for name, pat in subs:
                mask = torch.tensor(pat, dtype=torch.float32).expand(len(D.y), len(mods)).contiguous()
                sc, w = C.R.score(gate, g["fstats"], g["mode"], lps, bfs, mask, ld if g["fstats"].get("dur") is not None else None)
                add(label, name, sc); weights.setdefault(label, {}).setdefault(name, []).append(w.mean(0).tolist())
if D is None:
    raise SystemExit("no models found in %s" % a.models)
names = [n for n, _ in subs]
res = {s: {n: {"top1": float(np.mean([x[0] for x in v])), "top1_sd": float(np.std([x[0] for x in v], ddof=1)) if len(v) > 1 else None,
               "top5": float(np.mean([x[1] for x in v])), "n_seeds": len(v)} for n, v in d.items()} for s, d in acc.items()}
wm = {s: {n: dict(zip([C.SHORT[m] for m in mods], np.mean(v, 0).tolist())) for n, v in d.items()} for s, d in weights.items()}
json.dump({"n_test": len(D.y), "n_speakers": len(D.classes), "results": res, "mean_gate_weights": wm}, open(os.path.join(a.out, "results.json"), "w"), indent=1)
L = ["Top-1 accuracy in %% on %d test utterances, %d speakers" % (len(D.y), len(D.classes)), "", "| system | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
L += ["| %s | %s |" % (s, " | ".join("%.2f" % d[n]["top1"] if n in d else "–" for n in names)) for s, d in res.items()]
open(os.path.join(a.out, "results.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
