#!/usr/bin/env python3
"""Full report: every row and column of the paper's verification tables for a new dataset (all models, all 7 modality subsets, clean,
degraded test side, random missing modalities, modality weights, fixed thresholds). Inference only.

  python inference/score_all.py --manifest manifest.csv --emb out/emb --emb-deg out/emb_deg --trials trials.txt --out out/results_all --name MyDataset

--emb-deg   output of extract_degraded.py (leave it out to skip the degraded conditions)
--groups    main (default) or also t1,ablation,fair,published,diagnostics,asnorm,nlr; these need the files of weights/extra.
--conds     only these conditions, e.g. clean,face_blur4,miss (default: all). Finished conditions are kept in OUT/cells and skipped on a
            re-run, so the job can be stopped and restarted; use a new --out (or --redo) when the data, lists or options change.
Outputs: tables_all.md, results_all.csv (one line per condition x column x system), results_all.json, tex/*.tex"""
import argparse, csv, hashlib, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
import numpy as np

ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
for k in ("manifest", "emb", "trials", "out"):
    ap.add_argument("--" + k, required=True)
ap.add_argument("--emb-deg", default=None); ap.add_argument("--name", default="New dataset"); ap.add_argument("--device", default="cpu")
ap.add_argument("--groups", default="main"); ap.add_argument("--conds", default="all")
ap.add_argument("--boot", type=int, default=1000, help="bootstrap draws of the confidence intervals")
ap.add_argument("--boot-p", type=int, default=10000, help="bootstrap draws of the paired p-values (paper: 10,000)"); ap.add_argument("--tag", default="eval"); ap.add_argument("--list-name", default=None)
ap.add_argument("--redo", action="store_true"); ap.add_argument("--save-scores", action="store_true", help="also save the scores of every row (large)")
a = ap.parse_args()

import numba
from rwf import fusion as FU, metrics as M, extra as X, degrade as D
from rwf.data import read_trials, load_vec, load_meta
NICE = FU.NICE; SUBS = FU.SUBSETS; LN99 = float(np.log(99.0)); PT = 0.01
SHORT = {"face": "F", "voice": "V", "gesture": "G"}
groups = ["main"] + [g for g in a.groups.split(",") if g and g != "main"]
bad = [g for g in groups if g not in X.GROUPS]
if bad:
    sys.exit("unknown group %s" % bad)
ROWS = [(g, s) for g in groups for s in X.GROUPS[g]]
TH_KEY = {"RWF-MoE": "F5", "RWF-Att": "F4", "RWF-Soft": "F3", "QLR": "F2", "LR": "F1", "Raw-LR": "raw_lr", "Raw-QLR": "raw_qlr", "Bimodal x3 + LR": "bim_lr"}
_th = os.path.join(X.X, "dev_thresholds.json")
TH = json.load(open(_th)) if os.path.exists(_th) else {}  # dev EER thresholds (optional)


def random_drop(av, rate, seed):
    """av: (3,n) bool, modalities F, V, U of every utterance (sorted ids). At least one modality is kept."""
    rng = np.random.default_rng(seed); drop = (rng.random(av.shape) < rate) & av
    for j in np.where(av.any(0) & ~(av & ~drop).any(0))[0]:
        drop[rng.choice(np.where(av[:, j])[0]), j] = False
    return av & ~drop


# ------------------------------------------------------------------ fixed-threshold metrics (T17)
@numba.njit(cache=False)
def _pav(y):
    n = len(y); v = np.empty(n); w = np.empty(n, np.int64); k = 0
    for i in range(n):
        v[k] = y[i]; w[k] = 1; k += 1
        while k >= 2 and v[k - 2] >= v[k - 1]:
            t = w[k - 2] + w[k - 1]; v[k - 2] = (v[k - 2] * w[k - 2] + v[k - 1] * w[k - 1]) / t; w[k - 2] = t; k -= 1
    out = np.empty(n); p = 0
    for i in range(k):
        out[p:p + w[i]] = v[i]; p += w[i]
    return out


def calib(s, y, th):
    tar, non = s[y == 1], s[y == 0]; o = {"eer_pct": 100 * M.eer_sweep(s, y), "mindcf": M.min_dcf(s, y)}
    for nm, t in (("0", 0.0), ("ln99", LN99)) + ((("dev", th),) if th is not None else ()):
        fa, fr = float(np.mean(non >= t)), float(np.mean(tar < t))
        o.update({"far_%s_pct" % nm: 100 * fa, "frr_%s_pct" % nm: 100 * fr, "hter_%s_pct" % nm: 50 * (fa + fr), "actdcf_" + nm: (PT * fr + (1 - PT) * fa) / PT})
    cl = lambda t, n: float(0.5 * (np.mean(np.logaddexp(0, -t)) + np.mean(np.logaddexp(0, n))) / np.log(2))
    o["cllr"] = cl(tar, non); k = np.argsort(s, kind="mergesort"); yy = y[k].astype(np.float64); p = np.clip(_pav(yy), 0.0, 1.0)
    with np.errstate(divide="ignore"):
        ll = np.log(p) - np.log1p(-p) - np.log(yy.sum() / (len(yy) - yy.sum()))
    o["mincllr"] = cl(ll[yy == 1], ll[yy == 0])
    return o


# ------------------------------------------------------------------ one cell
def metrics_cell(R, y, rows, name, ctx):
    ec, tc, C2, sdraw, espk = ctx; yy = y[rows]
    counts, inv, nspk = M.bootstrap_counts(espk[rows], a.boot, M.trialset_seed("%s|%s" % (a.tag, name), rows.astype(np.int64)))
    res, ref = {}, None
    for _, k in ROWS:
        if k not in R or not all(np.isfinite(v).all() for v in R[k]):
            continue  # row not defined for this column
        S = R[k]; n = len(S)
        m1 = [M.boot(v, yy, inv, inv, False, counts) for v in S]; m2 = [M.boot(v, yy, ec[rows], tc[rows], True, C2) for v in S]
        e = [100 * M.eer_sweep(v, yy) for v in S]; d = [M.min_dcf(v, yy) for v in S]
        two = [np.stack([m2[t][q] for t in range(n)], 1)[np.arange(a.boot_p)[:, None], sdraw if n == 3 else np.zeros((a.boot_p, 1), int)].mean(1) for q in (0, 1)]
        r = {"eer_pct": float(np.mean(e)), "eer_sd_pct": float(np.std(e, ddof=1)) if n > 1 else None, "eer_seeds_pct": e,
             "eer_ci95_pct": [100 * v for v in M.ci95(np.mean([v[0] for v in m1], 0))], "min_dcf": float(np.mean(d)),
             "min_dcf_sd": float(np.std(d, ddof=1)) if n > 1 else None, "min_dcf_seeds": d, "min_dcf_ci95": M.ci95(np.mean([v[1] for v in m1], 0))}
        if k == "RWF-MoE":
            ref = two
        else:
            r["p_eer"], r["p_min_dcf"] = M.paired_p(ref[0], two[0]), M.paired_p(ref[1], two[1])
        res[k] = r
    return res, int(nspk)


def master(W, used):
    out = {}
    for k, ws in W.items():
        acc = []
        for w in ws:
            ms = np.argmax(np.where(used, w, -1.0), 1)
            acc.append([[float(w[used[:, i], i].mean()) if used[:, i].any() else np.nan, float((ms == i).mean())] for i in range(3)])
        acc = np.mean(acc, 0)
        out[k] = {n: {"mean_w": None if np.isnan(acc[i, 0]) else acc[i, 0], "share": acc[i, 1]} for i, n in enumerate("FVU")}
    return out


def run_cond(cond, sysm, raw, q, n0, have_e, have_t, ei, ti, spec, ctx, y):
    """spec: list of (policy, column) with column None for pooled. ti already points to the test-side rows."""
    sysm.set_data(raw, q, n0); both = have_e & have_t; out, keep, extra = {}, {}, {}
    for pol, c in spec:
        if pol == "pooled":
            rows = np.where(both.any(1))[0]; used = both[rows]
        else:
            mk = np.array(FU.MASK[c], bool); rows = np.where(both[:, mk].all(1) if pol == "available" else both.all(1))[0]; used = np.tile(mk, (len(rows), 1))
        cell = pol if c is None else "%s:%s" % (pol, c); yy = y[rows]
        if len(rows) == 0 or yy.min() == yy.max():
            out[cell] = {"n_trials": int(len(rows)), "skipped": "no trials, or only one class"}; continue
        R, W = sysm.score(ei[rows], ti[rows], used, pol == "pooled")
        if c != "FVG" or pol == "pooled":
            for k in ("Package e_fus", "Backbone e_fus"):
                R.pop(k, None)
        nm = cell if cond == "clean" else "%s|%s" % (cond, cell)
        res, nspk = metrics_cell(R, y, rows, nm, ctx)
        out[cell] = {"n_trials": int(len(rows)), "n_target": int(yy.sum()), "n_enroll_speakers": nspk, "systems": res, "master": master(W, used)}
        if pol != "pooled":
            keep[cell] = (rows, {k: R[k] for k in TH_KEY if k in R})
        if a.save_scores:
            extra.update({"%s/%s@%d" % (cell, k, i): v.astype(np.float32) for k, vs in R.items() for i, v in enumerate(vs)})
            extra[cell + "/trial_row"] = rows.astype(np.int32); extra[cell + "/label"] = yy.astype(np.int8)
        print("%-20s %-14s n=%-7d RWF-MoE %.3f  rows %d" % (cond, cell, len(rows), res["RWF-MoE"]["eer_pct"], len(res)), flush=True)
    if a.save_scores:
        os.makedirs(a.out + "/scores", exist_ok=True); np.savez_compressed("%s/scores/%s.npz" % (a.out, cond), **extra)
    return out, lists(keep, y, ctx)


def lists(keep, y, ctx):
    """One threshold over all subset columns of a condition (T17)."""
    ec, tc, C2, _, espk = ctx; C2 = C2[:a.boot]; out = {}
    for pol in ("available", "common"):
        cells = ["%s:%s" % (pol, c) for c in SUBS if "%s:%s" % (pol, c) in keep]
        if len(cells) < 3:
            continue
        rows = np.concatenate([keep[c][0] for c in cells]); yy = y[rows]
        seed = int(hashlib.md5(("phase4_twoway|oneway|" + (a.list_name or a.tag)).encode()).hexdigest()[:8], 16)
        cnt1, inv, _ = M.bootstrap_counts(espk[rows], a.boot, seed); d = {}
        for k, fam in TH_KEY.items():
            if not all(k in keep[c][1] for c in cells):
                continue
            per, b2, b1 = [], [], []
            for t in range(len(keep[cells[0]][1][k])):
                parts = [keep[c][1][k][t] for c in cells]; s = np.concatenate(parts)
                r = calib(s, yy, TH.get("%s@fixed%d" % (fam, t + 1) if fam in ("F5", "F4", "F3", "F2", "F1") else fam))
                r["mean_subset_eer_pct"] = float(np.mean([100 * M.eer_sweep(p, y[keep[c][0]]) for p, c in zip(parts, cells)])); r["cost_pp"] = r["eer_pct"] - r["mean_subset_eer_pct"]
                per.append(r)
                for dst, (x1, x2, tw, C) in ((b2, (ec[rows], tc[rows], True, C2)), (b1, (inv, inv, False, cnt1))):
                    al = M.boot(s, yy, x1, x2, tw, C)[0]; o = 0; sub = []
                    for p in parts:
                        z = slice(o, o + len(p)); o += len(p); sub.append(M.boot(p, yy[z], x1[z], x2[z], tw, C)[0])
                    dst.append(al - np.mean(sub, 0))
            m = {f: float(np.mean([r[f] for r in per])) for f in per[0]}
            m["cost_ci_twoway"] = [100 * v for v in M.ci95(np.mean(b2, 0))]; m["cost_ci_oneway"] = [100 * v for v in M.ci95(np.mean(b1, 0))]; d[k] = m
        out[pol] = {"n_trials": int(len(rows)), "cells": cells, "systems": d}
    return out


# ------------------------------------------------------------------ main
def main():
    t0 = time.time(); os.makedirs(a.out + "/cells", exist_ok=True)
    spk = {r["utt"]: r["speaker"] for r in csv.DictReader(open(a.manifest, newline=""))}
    y, E, T = read_trials(a.trials, spk); keys = sorted(set(E) | set(T)); pos = {k: i for i, k in enumerate(keys)}
    ei = np.array([pos[k] for k in E]); ti = np.array([pos[k] for k in T]); n = len(keys)
    espk = np.array([spk[k] for k in E]); tspk = np.array([spk[k] for k in T])
    uniq = np.unique(np.concatenate([espk, tspk])); C2, sdraw = M.list_counts(a.list_name or a.tag, len(uniq), a.boot_p)
    ctx = (np.searchsorted(uniq, espk), np.searchsorted(uniq, tspk), C2, sdraw, espk)
    raw = {m: np.stack([load_vec(os.path.join(a.emb, m, k + ".npy"), FU.DIM[m]) for k in keys]) for m in FU.MODS}
    meta = load_meta([os.path.join(a.emb, "quality", k + ".json") for k in keys]); q = FU.quality_matrix(raw, meta)
    have = np.stack([np.isfinite(raw[m][:, 0]) for m in FU.MODS], 1); both = have[ei] & have[ti]
    if int(((espk == tspk) != (y == 1)).sum()):
        print("WARNING: %d trials have a label that disagrees with the speaker ids of the manifest" % int(((espk == tspk) != (y == 1)).sum()))
    want = None if a.conds == "all" else a.conds.split(",")
    ok = lambda c: want is None or c in want or (c.startswith("miss") and "miss" in want)
    sysm = None; res, lst = {}, {}
    opts = {"groups": groups, "boot": a.boot, "boot_p": a.boot_p, "tag": a.tag, "list": a.list_name or a.tag, "n_trials": len(y),
            "trials_md5": hashlib.md5(open(a.trials, "rb").read()).hexdigest()}

    def do(cond, build):
        nonlocal sysm
        f = "%s/cells/%s.json" % (a.out, cond)
        if os.path.exists(f) and not a.redo:
            d = json.load(open(f))
            if d["opts"] != opts:
                sys.exit("%s was made with other options or another trial list: use a new --out or --redo" % f)
            res[cond], lst[cond] = d["cells"], d["lists"]; print("%-20s done before, kept" % cond); return
        if not ok(cond):
            return
        if sysm is None:
            sysm = X.AllSystems(groups, a.device)
        args = build()
        if args is None:
            return
        res[cond], lst[cond] = run_cond(cond, sysm, *args, ctx, y)
        json.dump({"opts": opts, "cells": res[cond], "lists": lst[cond]}, open(f + ".tmp", "w")); os.replace(f + ".tmp", f)

    spec = [("available", c) for c in SUBS] + ([("common", c) for c in SUBS] if not both.all() else []) + [("pooled", None)]
    do("clean", lambda: (raw, q, n, have[ei], have[ti], ei, ti, spec))
    tu = np.unique(ti); tpos = np.full(n, -1); tpos[tu] = np.arange(len(tu))
    for m in FU.MODS:
        for c in D.CONDS[m] if a.emb_deg else []:
            def build(m=m, c=c):
                dd = os.path.join(a.emb_deg, c)
                if not os.path.isdir(dd):
                    return None
                r2 = {k: v[tu].copy() for k, v in raw.items()}; me = {k: v[tu].copy() for k, v in meta.items()}
                r2[m] = np.stack([load_vec(os.path.join(dd, keys[i] + ".npy"), FU.DIM[m]) for i in tu]); r2[m][~have[tu, FU.MODS.index(m)]] = np.nan
                nd, nc = int(np.isfinite(r2[m][:, 0]).sum()), int(have[tu, FU.MODS.index(m)].sum())
                if nd < nc:
                    print("NOTE: %s exists for %d of the %d test utterances with that modality; the others count as missing on the test side" % (c, nd, nc))
                if m == "voice":
                    mv = load_meta([os.path.join(a.emb_deg, "quality", c, keys[i] + ".json") for i in tu])
                    for k in ("dur_s", "speech_dur_s", "energy_snr_db", "wada_snr_db"):
                        me[k] = mv[k]
                q2 = FU.quality_matrix(r2, me); R = {k: np.concatenate([raw[k], r2[k]]) for k in raw}; Q = {k: np.concatenate([q[k], q2[k]]) for k in q}
                ht = np.stack([np.isfinite(r2[k][:, 0]) for k in FU.MODS], 1)
                return R, Q, n, have[ei], ht[tpos[ti]], ei, n + tpos[ti], [("available", s) for s in SUBS if SHORT[m] in s] + [("pooled", None)]
            do(c, build)
    for rate in (0.1, 0.3, 0.5):
        for s in range(5):
            def build(rate=rate, s=s):
                av = random_drop(have.T, rate, s).T
                R = {m: np.where(av[:, [i]], raw[m], np.nan).astype(np.float32) for i, m in enumerate(FU.MODS)}
                Q = {m: np.where(av[:, [i]], q[m], np.nan).astype(np.float32) for i, m in enumerate(FU.MODS)}
                return R, Q, n, av[ei], av[ti], ei, ti, [("pooled", None)]
            do("miss%.1f_s%d" % (rate, s), build)
    info = {"dataset": a.name, "n_trials": int(len(y)), "n_target": int(y.sum()), "n_utts": n, "n_speakers": len({spk[k] for k in keys}),
            "utts_with": dict(zip(("face", "voice", "upper_body"), have.sum(0).tolist())), "trials_all_three": int(both.all(1).sum()), "groups": groups, "bootstrap": a.boot}
    json.dump({"info": info, "conditions": res, "one_threshold": lst}, open(a.out + "/results_all.json", "w"), indent=1)
    report(info, res, lst); print("done in %.0fs -> %s" % (time.time() - t0, a.out))


# ------------------------------------------------------------------ tables
def esc(t):
    for x, z in (("\\", ""), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#"), ("±", "$\\pm$"), ("–", "--"), ("e\\_fus", "$e^{\\mathrm{fus}}$")):
        t = t.replace(x, z)
    return t


class Doc:
    def __init__(self):
        self.L = []; os.makedirs(a.out + "/tex", exist_ok=True)

    def table(self, name, title, hdr, rows, bold=None):
        self.L += ["#### " + title, "", "| " + " | ".join(hdr) + " |", "|---" * len(hdr) + "|"] + ["| " + " | ".join(r) + " |" for r in rows] + [""]
        T = ["\\begin{table*}[!t]", "\\centering", "\\caption{%s.}" % esc(title), "\\label{tab:%s_%s}" % ("".join(ch for ch in a.name.lower() if ch.isalnum()), name.replace("_", "-")),
             "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}", "\\begin{adjustbox}{max width=\\linewidth}", "\\begin{tabular}{l*{%d}{c}}" % (len(hdr) - 1), "\\toprule",
             " & ".join("\\textbf{%s}" % esc(h) for h in hdr) + " \\\\", "\\midrule"] + [" & ".join(esc(c) for c in r) + " \\\\" for r in rows] + \
            ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}", "\\end{table*}", ""]
        open("%s/tex/%s.tex" % (a.out, name), "w").write("\n".join(T))


def f_eer(r):
    return "%.3f" % r["eer_pct"] + (" ± %.3f" % r["eer_sd_pct"] if r["eer_sd_pct"] is not None else "")


def f_dcf(r):
    return "%.3f" % r["min_dcf"] + (" ± %.3f" % r["min_dcf_sd"] if r["min_dcf_sd"] is not None else "")


def f_full(r):
    ci = " [%.2f, %.2f]" % tuple(r["eer_ci95_pct"])
    return f_eer(r) + ci + " / " + f_dcf(r)


def f_p(r, ref):
    return "%s %.3f" % ("+" if ref["eer_pct"] < r["eer_pct"] else "-", r["p_eer"]) if "p_eer" in r else ""


def report(info, res, lst):
    doc = Doc(); L = doc.L; nm = a.name; clean = res.get("clean", {})
    L += ["# %s: all verification tables" % nm, "", "%d trials (%d target), %d utterances, %d speakers; utterances with face / voice / upper body: %s; trials with all three on both sides: %d."
          % (info["n_trials"], info["n_target"], info["n_utts"], info["n_speakers"], " / ".join(str(v) for v in info["utts_with"].values()), info["trials_all_three"]), "",
          "EER in %, mean ± SD over the 3 backbone seeds (RWF-MoE-ens2: 3 backbone pairs; PM raw: 3 training seeds), no SD for single runs. CI: 95 %, one-way speaker bootstrap. p: two-way seed-aware "
          "paired bootstrap against RWF-MoE, uncorrected (+ RWF-MoE better, - worse). minDCF: normalised, P_target 0.01. '–' = row not defined for the column.", ""]
    cell = lambda cond, c, s, f: (f(res[cond][c]["systems"][s]) if cond in res and c in res[cond] and s in res[cond][c].get("systems", {}) else None)
    ntr = lambda r: "%d (%d)" % (r["n_trials"], r["n_target"]) if "systems" in r else "–"

    def full(cond, pol, cols, title, name):
        """rows = all systems; a column without the degraded modality is the clean value ('=')."""
        src = [(cond, c) if c in res[cond] else ("clean", c) for c in cols]
        hdr = [NICE[c.split(":")[1]] if ":" in c else c for c in cols]
        rows_ = [s for _, s in ROWS if any(cell(k, c, s, f_eer) for k, c in src)]
        for what, f, suf in (("EER (%)", f_eer, "eer"), ("minDCF", f_dcf, "mindcf"), ("EER ± SD [95% CI] / minDCF ± SD", f_full, "full"), ("p of the EER difference to RWF-MoE", None, "p")):
            if f is None:
                g = lambda k, c, s: (f_p(res[k][c]["systems"][s], res[k][c]["systems"]["RWF-MoE"]) if cell(k, c, s, f_eer) else None)
            else:
                g = lambda k, c, s: cell(k, c, s, f)
            T = [[s] + [(("=" if k != cond else "") + v) if (v := g(k, c, s)) else "–" for k, c in src] for s in rows_ if not (f is None and s == "RWF-MoE")]
            if suf != "p":
                T.append(["trials (targets)"] + [ntr(res[k][c]) if k in res and c in res[k] else "–" for k, c in src])
            doc.table("%s_%s" % (name, suf), "%s, %s, %s" % (nm, title, what), ["system"] + hdr, T)

    av, cm = ["available:" + c for c in SUBS], ["common:" + c for c in SUBS]
    if clean:
        L += ["## T1. Clean conditions, every modality subset", ""]; full("clean", "available", av + ["pooled"], "clean, policy available", "T1_clean_available")
        if cm[0] in clean:
            full("clean", "common", cm, "clean, policy common (all three modalities on both sides)", "T1_clean_common")
    deg = [(m, [c for c in D.CONDS[m] if c in res]) for m in FU.MODS]
    if clean and any(c for _, c in deg):
        L += ["## T2. Degraded test side (clean enrollment)", "", "'=' marks columns without the degraded modality: identical to clean. The clean reference of the face block equals the clean condition "
              "(the same extraction chain makes both).", ""]
        for m, cs in deg:
            for c in cs:
                full(c, "available", av + ["pooled"], "%s" % c.replace("gesture", "upper body").replace("_", " "), "T2_" + c.replace("gesture", "body"))
        L += ["## T2s. Summary per degradation block", ""]
        ten = [s for s in X.GROUPS["main"] + ["Package own mode", "Package e_fus"] if s in [r for _, r in ROWS]]
        for m, cs in deg:
            if not cs:
                continue
            lab = {"face": "face", "voice": "voice", "gesture": "upper body"}[m]
            for c_, cn in (("available:FVG", "F+V+U"), ("available:" + SHORT[m], NICE[SHORT[m]]), ("pooled", "pooled")):
                doc.table("T2s_%s_%s" % (lab.replace(" ", ""), cn.replace("+", "")), "%s, %s degraded on the test side, cell %s, EER (%%)" % (nm, lab, cn), ["condition"] + ten,
                          [[k.replace("gesture", "body")] + [cell(k, c_, s, f_eer) or "–" for s in ten] for k in ["clean"] + cs])
    miss = {r: [c for c in res if c.startswith("miss%s_" % r)] for r in ("0.1", "0.3", "0.5")}
    if clean and any(miss.values()):
        L += ["## T3. Missing modalities, one threshold over all trials", ""]; T = []
        sys3 = [s for _, s in ROWS if cell("clean", "pooled", s, f_eer)]
        for s in sys3:
            r0 = clean["pooled"]["systems"][s]; row = [s, f_eer(r0) + " / " + f_dcf(r0)]
            for r, cs in miss.items():
                v = [res[c]["pooled"]["systems"][s] for c in cs if s in res[c]["pooled"].get("systems", {})]
                row.append("%.3f ± %.3f / %.3f" % (np.mean([x["eer_pct"] for x in v]), np.std([x["eer_pct"] for x in v], ddof=1), np.mean([x["min_dcf"] for x in v])) if len(v) > 1 else "–")
            T.append(row)
        tn = ["trials per drop list (mean)", str(clean["pooled"]["n_trials"])] + [("%d" % np.mean([res[c]["pooled"]["n_trials"] for c in cs]) if cs else "–") for cs in miss.values()]
        doc.table("T3_missing", "%s, random missing modalities, EER mean ± SD over the 5 drop lists / minDCF" % nm, ["system", "as available (clean)", "r = 0.1", "r = 0.3", "r = 0.5"], T + [tn])
    L += ["## T4. Modality weights and master modality", ""]; T = []
    for c in res:
        for k in ("available:FVG", "pooled"):
            if (k == "pooled" and c != "clean" and not c.endswith("_s0")) or k not in res[c] or "master" not in res[c][k]:
                continue
            row = ["%s" % c.replace("gesture", "body"), "F+V+U" if ":" in k else "pooled"]
            for s in ("RWF-MoE", "RWF-Att", "RWF-Soft"):
                w = res[c][k]["master"][s]; row += [" / ".join("–" if w[i]["mean_w"] is None else "%.2f" % w[i]["mean_w"] for i in "FVU"), " / ".join("%.2f" % w[i]["share"] for i in "FVU")]
            T.append(row)
    doc.table("T4_weights", "%s, mean modality weight and master share (F / V / U)" % nm, ["condition", "cell"] + [x for s in ("RWF-MoE", "RWF-Att", "RWF-Soft") for x in (s + " w", s + " master")], T)
    L += ["## T17. Fixed thresholds and the one-threshold claim", "", "All subset columns of a condition in one list with one threshold; cost = EER(list) - mean subset EER (points) [95 % CI two-way | one-way]. "
          "FAR0 / FRR0 at threshold 0, HTERdev at the CANDOR dev threshold, actDCF at ln 99 and 0, Cllr in bits.", ""]
    for c, d in lst.items():
        for pol, v in d.items():
            T = [[s, "%.3f" % r["eer_pct"], "%.3f" % r["mean_subset_eer_pct"], "%.3f [%.3f, %.3f]" % (r["cost_pp"], *r["cost_ci_twoway"]), "[%.3f, %.3f]" % tuple(r["cost_ci_oneway"]), "%.2f" % r["far_0_pct"],
                  "%.2f" % r["frr_0_pct"], "%.3f" % r["hter_dev_pct"] if "hter_dev_pct" in r else "–", "%.3f" % r["actdcf_ln99"], "%.2f" % r["actdcf_0"], "%.3f" % r["mindcf"], "%.4f" % r["cllr"], "%.4f" % r["mincllr"]] for s, r in v["systems"].items()]
            doc.table("T17_%s_%s" % (c.replace("gesture", "body"), pol), "%s, %s, policy %s, %d subset columns, %d trials in the list" % (nm, c.replace("gesture", "body").replace("_", " "), pol, len(v["cells"]), v["n_trials"]),
                      ["system", "EER list", "mean subset EER", "cost [CI two-way]", "cost CI one-way", "FAR0", "FRR0", "HTERdev", "actDCF ln99", "actDCF 0", "minDCF", "Cllr", "min Cllr"], T)
    open(a.out + "/tables_all.md", "w").write("\n".join(L) + "\n")
    C = [["dataset", "condition", "policy", "subset", "group", "system", "n_trials", "n_target", "eer", "eer_sd", "eer_ci_lo", "eer_ci_hi", "mindcf", "mindcf_sd", "mindcf_ci_lo", "mindcf_ci_hi", "p_eer_vs_RWF-MoE", "p_mindcf_vs_RWF-MoE"]]
    for c in res:
        for k, v in res[c].items():
            for g, s in ROWS:
                if s in v.get("systems", {}):
                    r = v["systems"][s]; pol, sub = (k.split(":") + ["all"])[:2] if ":" in k else (k, "all")
                    C.append([nm, c, pol, NICE.get(sub, sub), g, s, v["n_trials"], v["n_target"], r["eer_pct"], r["eer_sd_pct"], *r["eer_ci95_pct"], r["min_dcf"], r["min_dcf_sd"], *r["min_dcf_ci95"], r.get("p_eer"), r.get("p_min_dcf")])
    csv.writer(open(a.out + "/results_all.csv", "w", newline="")).writerows(C)


if __name__ == "__main__":
    main()
