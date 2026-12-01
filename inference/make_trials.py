#!/usr/bin/env python3
"""Optional: build a trial list if the dataset has none.
  python inference/make_trials.py --manifest manifest.csv --out trials.txt [--n-target 100000] [--n-nontarget 100000] [--seed 0]
Targets: pairs of the same speaker; if the manifest has a 'session' column only pairs from different sessions are used.
Non-targets: random pairs of different speakers. No self pairs, no duplicate pairs, random enroll/test order."""
import argparse, csv
import numpy as np
ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
ap.add_argument("--manifest", required=True); ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--n-target", type=int, default=100000); ap.add_argument("--n-nontarget", type=int, default=100000)
a = ap.parse_args(); rng = np.random.default_rng(a.seed)
rows = list(csv.DictReader(open(a.manifest, newline="")))
u = [r["utt"] for r in rows]; spk = np.array([r["speaker"] for r in rows]); ses = np.array([(r.get("session") or "").strip() for r in rows])
if len(set(spk)) < 2:
    raise SystemExit("need at least two speakers")
tp = []
for s in sorted(set(spk)):
    j = np.where(spk == s)[0]; x, y = np.triu_indices(len(j), 1); x, y = j[x], j[y]
    ok = (ses[x] != ses[y]) if (ses[j] != "").any() else np.ones(len(x), bool)
    tp.append(np.stack([x[ok], y[ok]], 1))
tp = np.concatenate(tp)
if len(tp) > a.n_target:
    tp = tp[np.sort(rng.choice(len(tp), a.n_target, replace=False))]
n = len(u); avail = (n * n - sum(int((spk == s).sum()) ** 2 for s in set(spk))) // 2
want = min(a.n_nontarget, avail); nt = set()
if want > avail // 2:
    x, y = np.triu_indices(n, 1); k = spk[x] != spk[y]; x, y = x[k], y[k]
    s = rng.choice(len(x), want, replace=False); nt = set(zip(x[s].tolist(), y[s].tolist()))
while len(nt) < want:
    p = rng.integers(0, n, (2 * (want - len(nt)) + 100, 2))
    for i, j in p:
        if spk[i] != spk[j] and len(nt) < want:
            nt.add((int(min(i, j)), int(max(i, j))))
L = [(1, int(i), int(j)) for i, j in tp] + [(0, i, j) for i, j in sorted(nt)]
rng.shuffle(L)
with open(a.out, "w") as f:
    for l, i, j in L:
        if rng.random() < 0.5:
            i, j = j, i
        f.write("%d %s %s\n" % (l, u[i], u[j]))
print("%d target and %d non-target trials -> %s" % (len(tp), len(nt), a.out))
