#!/usr/bin/env python3
"""Speaker-disjoint split for verification training: backbone speakers / fusion-fit speakers / fusion-select speakers.

  python training/make_split.py --manifest train.csv --emb emb --out split [--n-fit 120] [--n-select 30]

The fusion is fitted and selected on speakers the backbone never saw. Dev speakers need utterances from at least two sessions (column
'session'), are stratified by their number of utterances, and no session is shared between the fit and the select speakers. Target trials
are cross-session and balanced over speakers; non-target trials never pair speakers who share a session (conversation partners).
Only utterances with all three embeddings enter the trial lists.
Output: backbone_train.csv (manifest of the backbone speakers), dev_fit.txt, dev_select.txt, speakers.json"""
import argparse, collections, csv, itertools, json, os, random, sys

ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
ap.add_argument("--manifest", required=True); ap.add_argument("--emb", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n-fit", type=int, default=120); ap.add_argument("--n-select", type=int, default=30)
ap.add_argument("--fit-targets", type=int, default=50000); ap.add_argument("--select-targets", type=int, default=15000)
ap.add_argument("--strata", type=int, default=5); ap.add_argument("--seed", type=int, default=20261022)
a = ap.parse_args()
rows = list(csv.DictReader(open(a.manifest, newline="")))
if not any((r.get("session") or "").strip() for r in rows):
    sys.exit("the manifest needs a 'session' column")
spk = {r["utt"]: r["speaker"] for r in rows}; ses = {r["utt"]: r["session"].strip() for r in rows}
full = {u for u in spk if all(os.path.exists(os.path.join(a.emb, m, u + ".npy")) for m in ("face", "voice", "gesture"))}
U = collections.defaultdict(list)
for u in sorted(full):
    U[spk[u]].append(u)
by_session = collections.defaultdict(set)
for u in spk:
    by_session[ses[u]].add(spk[u])
partners = collections.defaultdict(set)
for ss in by_session.values():
    for s in ss:
        partners[s] |= ss - {s}

# ---- dev speakers: proportional allocation over utterance-count strata
n_dev = a.n_fit + a.n_select; rng = random.Random(a.seed)
elig = sorted(s for s in U if len({ses[u] for u in U[s]}) >= 2)
if len(elig) < n_dev:
    sys.exit("only %d speakers have two or more sessions, %d are needed" % (len(elig), n_dev))
tie = random.Random(a.seed - 1); key = {s: tie.random() for s in elig}
rank = sorted(elig, key=lambda s: (len(U[s]), key[s])); stratum = {s: i * a.strata // len(rank) for i, s in enumerate(rank)}
groups = {b: sorted(s for s in elig if stratum[s] == b) for b in range(a.strata)}


def allocate(total, weight):
    raw = {b: total * weight[b] / sum(weight.values()) for b in weight}; out = {b: int(raw[b]) for b in raw}
    for b in sorted(raw, key=lambda b: out[b] - raw[b])[:total - sum(out.values())]:
        out[b] += 1
    return out


alloc = allocate(n_dev, {b: len(g) for b, g in groups.items()})
dev = sorted(s for b in groups for s in rng.sample(groups[b], alloc[b]))
# ---- fit / select: speakers who share a session (directly or through others) stay together
cap = allocate(a.n_select, alloc); seen, comps = set(), []
for s in dev:
    if s in seen:
        continue
    stack, comp = [s], set()
    while stack:
        x = stack.pop()
        if x not in comp:
            comp.add(x); stack += [y for y in partners[x] if y in set(dev) and y not in comp]
    seen |= comp; comps.append(sorted(comp))
rng.shuffle(comps); select, filled = [], collections.Counter()
for comp in comps:
    need = collections.Counter(stratum[s] for s in comp)
    if all(filled[b] + n <= cap[b] for b, n in need.items()):
        select += comp; filled.update(need)
select = sorted(select); fit = sorted(set(dev) - set(select)); backbone = sorted(set(spk.values()) - set(dev))
if len(select) < a.n_select:
    print("NOTE: %d select speakers instead of %d (speakers who share a session are kept together)" % (len(select), a.n_select))


# ---- trials
def make_trials(spks, n_targets, rng):
    pairs = {s: [(x, y) for x, y in itertools.combinations(U[s], 2) if ses[x] != ses[y]] for s in spks}
    quota = 0
    while sum(min(len(p), quota) for p in pairs.values()) < n_targets and quota < max(map(len, pairs.values())):
        quota += 1  # smallest per-speaker cap that reaches the target number
    T, used = [], set()
    for s in spks:
        for x, y in rng.sample(pairs[s], min(len(pairs[s]), quota)):
            used.add(frozenset((x, y))); T.append((1, x, y) if rng.random() < 0.5 else (1, y, x))
    allowed = {s: [t for t in spks if t != s and t not in partners[s]] for s in spks}; N = []
    for _, e, _ in T:
        for _ in range(1000):
            x, y = rng.choice(U[spk[e]]), rng.choice(U[rng.choice(allowed[spk[e]])])
            if frozenset((x, y)) not in used:
                used.add(frozenset((x, y))); N.append((0, x, y)); break
    L = T + N; rng.shuffle(L)
    return L


os.makedirs(a.out, exist_ok=True)
for name, sp, n, k in (("dev_fit", fit, a.fit_targets, 1), ("dev_select", select, a.select_targets, 2)):
    L = make_trials(sp, n, random.Random(a.seed + k))
    open(os.path.join(a.out, name + ".txt"), "w").writelines("%d %s %s\n" % t for t in L)
    print("%s: %d speakers, %d target and %d non-target trials" % (name, len(sp), sum(t[0] for t in L), sum(1 - t[0] for t in L)))
with open(os.path.join(a.out, "backbone_train.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(r for r in rows if r["speaker"] in set(backbone))
json.dump({"backbone": backbone, "fit": fit, "select": select}, open(os.path.join(a.out, "speakers.json"), "w"), indent=1)
print("backbone: %d speakers" % len(backbone))
