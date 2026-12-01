#!/usr/bin/env python3
"""Step 2: embeddings + trial list -> the paper's verification results for all 7 modality subsets, as tables ready for the paper.

  python inference/score.py --manifest manifest.csv --emb emb --trials trials.txt --out results --name "MyDataset"

trials.txt: one trial per line, 'label enroll_utt test_utt' (1 = same person, 0 = different), ids as in the manifest.

Columns (the paper's protocol): F, V, U, F+V, F+U, V+U, F+V+U = only these modalities are used, on the trials where both sides have
them ("available"); pooled = every trial with the modalities present on both sides, one threshold. If something is missing anywhere, the
7 subsets are also given on the common trials (all three modalities on both sides).
Rows: all frozen systems of the paper's tables; nothing is fitted on the new data.
Statistics: EER and minDCF (P_target 0.01) as mean +- SD of the 3 backbone seeds; 95 % CI = one-way speaker bootstrap; p-values of every
system against RWF-MoE = two-way seed-aware paired speaker bootstrap (the paper's final test), uncorrected.
Outputs in --out: report.md, report.csv, results.json, scores.npz, paper_table_eer.tex, paper_table_mindcf.tex, paper_rows.tex"""
import argparse, csv, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
import numpy as np

ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
ap.add_argument("--manifest", required=True); ap.add_argument("--emb", required=True); ap.add_argument("--trials", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--device", default="cpu", help="cpu is fine (small networks)")
ap.add_argument("--boot", type=int, default=1000); ap.add_argument("--seeds", default="1,2,3"); ap.add_argument("--tag", default="eval")
ap.add_argument("--name", default="New dataset", help="dataset name used in the tables")
ap.add_argument("--list-name", default=None, help="seed name of the two-way bootstrap (default: --tag)")
a = ap.parse_args()

from rwf import fusion as FU, metrics as M
from rwf.data import read_trials, load_vec, load_meta

def main():
    t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    spk = {r["utt"]: r["speaker"] for r in csv.DictReader(open(a.manifest, newline=""))}
    y, E, T = read_trials(a.trials, spk)
    keys = sorted(set(E) | set(T)); pos = {k: i for i, k in enumerate(keys)}
    ei = np.array([pos[k] for k in E]); ti = np.array([pos[k] for k in T])
    espk = np.array([spk[k] for k in E]); tspk = np.array([spk[k] for k in T])
    bad = int(((espk == tspk) != (y == 1)).sum())
    raw = {m: np.stack([load_vec(os.path.join(a.emb, m, k + ".npy"), FU.DIM[m]) for k in keys]) for m in FU.MODS}
    meta = load_meta([os.path.join(a.emb, "quality", k + ".json") for k in keys])
    q = FU.quality_matrix(raw, meta)
    have = np.stack([np.isfinite(raw[m][:, 0]) for m in FU.MODS], 1)
    both = have[ei] & have[ti]
    notes = []
    if bad:
        notes.append("WARNING: %d trials have a label that disagrees with the speaker ids of the manifest." % bad)
    for m, name in zip(FU.MODS, ("face", "voice", "upper body")):
        qn = np.isnan(q[m][have[:, FU.MODS.index(m)]]).any(1).sum()
        if qn:
            notes.append("NOTE: %d utterances have a %s embedding but an incomplete quality entry (treated as average quality)." % (qn, name))
    models = []
    for s in [int(x) for x in a.seeds.split(",")]:
        mdl = FU.SeedSystems(s, a.device); mdl.embed(raw, q); models.append((s, mdl))
    bim = FU.Bimodal3LR(raw, a.device)
    S_raw_all = FU.raw_cosines(raw, ei, ti, both)
    uniq = np.unique(np.concatenate([espk, tspk])); ec, tc = np.searchsorted(uniq, espk), np.searchsorted(uniq, tspk)
    C2, sdraw = M.list_counts(a.list_name or a.tag, len(uniq), a.boot)
    sdraw = sdraw % len(models)

    cells = [("available", c) for c in FU.SUBSETS] + [("pooled", None)]
    if not both.all():
        cells += [("common", c) for c in FU.SUBSETS]
    res, store = {}, {}
    for pol, c in cells:
        if pol == "pooled":
            rows = np.where(both.any(1))[0]; used = both[rows]
        else:
            mk = np.array(FU.MASK[c], bool)
            rows = np.where(both[:, mk].all(1) if pol == "available" else both.all(1))[0]
            used = np.tile(mk, (len(rows), 1))
        name = pol if c is None else "%s:%s" % (pol, c)
        yy = y[rows]
        if len(rows) == 0 or yy.min() == yy.max():
            res[name] = {"n_trials": int(len(rows)), "skipped": "no trials, or only one class"}; continue
        sub = FU.subset_index(used.astype(int)); SC = {k: [] for k in SYS}; W = []
        for s, mdl in models:
            sc, w = mdl.score_all(mdl.inputs(ei[rows], ti[rows], used)); W.append(w)
            for k in sc:
                SC[k].append(sc[k])
        Sr = np.where(used, S_raw_all[rows], np.nan)
        SC["Bimodal x3 + LR"] = [bim.score(ei[rows], ti[rows], used, sub)]
        SC["Raw-LR"] = [FU.raw_lr(Sr, sub)]; SC["Raw mean"] = [np.nanmean(Sr, 1)]
        counts, inv, nspk = M.bootstrap_counts(espk[rows], a.boot, M.trialset_seed("%s|%s" % (a.tag, name), rows.astype(np.int64)))
        r = {"n_trials": int(len(rows)), "n_target": int(yy.sum()), "n_nontarget": int((yy == 0).sum()), "n_enroll_speakers": int(nspk), "systems": {}}
        two = {}
        for k in SYS:
            assert all(np.isfinite(x).all() for x in SC[k]), (name, k)
            m1 = [M.boot(x, yy, inv, inv, False, counts) for x in SC[k]]; m2 = [M.boot(x, yy, ec[rows], tc[rows], True, C2) for x in SC[k]]
            e = [100 * M.eer_sweep(x, yy) for x in SC[k]]; d = [M.min_dcf(x, yy) for x in SC[k]]; n = len(e)
            two[k] = [np.stack([m2[t][q] for t in range(n)], 1)[np.arange(a.boot)[:, None], sdraw if n > 1 else np.zeros((a.boot, 1), int)].mean(1) for q in (0, 1)]
            r["systems"][k] = {"eer_pct": float(np.mean(e)), "eer_sd_pct": float(np.std(e, ddof=1)) if n > 1 else None, "eer_seeds_pct": e,
                               "eer_ci95_pct": [100 * x for x in M.ci95(np.mean([x[0] for x in m1], 0))],
                               "min_dcf": float(np.mean(d)), "min_dcf_sd": float(np.std(d, ddof=1)) if n > 1 else None, "min_dcf_seeds": d,
                               "min_dcf_ci95": M.ci95(np.mean([x[1] for x in m1], 0)), "rocch_eer_pct": float(np.mean([100 * M.rocch_eer(x, yy) for x in SC[k]]))}
            for t, x in enumerate(SC[k]):
                store["%s/%s%s" % (name, k, "@%d" % models[t][0] if n > 1 else "")] = x.astype(np.float32)
        for k in SYS[1:]:
            for q, mk_ in ((0, "eer"), (1, "min_dcf")):
                r["systems"][k]["p_vs_RWF-MoE_" + mk_] = M.paired_p(two["RWF-MoE"][q], two[k][q])
        wm = np.mean(W, 0)
        r["mean_modality_weight"] = {n: float(wm[used[:, i], i].mean()) if used[:, i].any() else None for i, n in enumerate("FVU")}
        res[name] = r
        store[name + "/trial_row"] = rows.astype(np.int32); store[name + "/label"] = yy.astype(np.int8); store[name + "/weights_FVU"] = wm.astype(np.float32)
        print("%-16s n=%d  " % (name, len(rows)) + "  ".join("%s %.3f" % (k, r["systems"][k]["eer_pct"]) for k in SYS), flush=True)

    info = {"dataset": a.name, "n_trials": int(len(y)), "n_target": int(y.sum()), "n_utts": len(keys), "n_speakers": len(set(spk[k] for k in keys)),
            "utts_with": {n: int(have[:, i].sum()) for i, n in enumerate(("face", "voice", "upper_body"))},
            "trials_all_three": int(both.all(1).sum()), "trials_no_shared_modality": int((~both.any(1)).sum()), "seeds": a.seeds, "bootstrap": a.boot, "notes": notes}
    json.dump({"info": info, "cells": res}, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(a.out, "scores.npz"), **store)
    write_report(info, res); write_latex(info, res)
    print("done in %.0fs -> %s" % (time.time() - t0, a.out))


SYS = ["RWF-MoE", "RWF-Att", "RWF-Soft", "QLR", "LR", "Bimodal x3 + LR", "Raw-LR", "Raw mean"]
TEX = {"RWF-MoE": "RWF-MoE$^{\\star}$", "Bimodal x3 + LR": "Bimodal $\\times 3$ + LR"}


def blocks(res):
    out = [("available", "7 modality subsets (available trials) and pooled", [("available:" + c, FU.NICE[c]) for c in FU.SUBSETS] + [("pooled", "pooled")])]
    if "common:F" in res:
        out.append(("common", "7 modality subsets on the common trials (all three modalities on both sides)", [("common:" + c, FU.NICE[c]) for c in FU.SUBSETS]))
    return out


def pm(v, sd, d):
    return "%.*f" % (d, v) + (" ± %.*f" % (d, sd) if sd is not None else "")


def write_report(info, res):
    L = ["# Verification report: " + a.name, "",
         "%d trials (%d target), %d utterances, %d speakers. Utterances with face / voice / upper body: %d / %d / %d. Trials with all three on both sides: %d. "
         "Trials with no shared modality (excluded): %d." % (info["n_trials"], info["n_target"], info["n_utts"], info["n_speakers"], *info["utts_with"].values(),
         info["trials_all_three"], info["trials_no_shared_modality"]), ""] + info["notes"] + [""] * bool(info["notes"])
    for pol, title, cols in blocks(res):
        cols = [(k, n) for k, n in cols if "systems" in res[k]]; skipped = [n for k, n in blocks(res)[0][2] if "systems" not in res[k]]
        L += ["## " + title, ""] + (["Not scorable (no trials or one class): " + ", ".join(skipped), ""] if skipped and pol == "available" else [])
        hdr = ["| system | " + " | ".join(n for _, n in cols) + " |", "|---" * (len(cols) + 1) + "|"]
        g = lambda f: ["| %s | " % (("**%s**" % s) if s == "RWF-MoE" else s) + " | ".join(f(res[k], s) for k, _ in cols) + " |" for s in SYS]
        L += ["EER %, mean ± SD over 3 seeds", ""] + hdr + g(lambda r, s: pm(r["systems"][s]["eer_pct"], r["systems"][s]["eer_sd_pct"], 3)) + [
            "| trials (targets) | " + " | ".join("%d (%d)" % (res[k]["n_trials"], res[k]["n_target"]) for k, _ in cols) + " |",
            "| RWF-MoE weight F/V/U | " + " | ".join(" / ".join("-" if v is None else "%.2f" % v for v in res[k]["mean_modality_weight"].values()) for k, _ in cols) + " |", "",
            "EER 95 % CI [one-way speaker bootstrap]", ""] + hdr + g(lambda r, s: "[%.2f, %.2f]" % tuple(r["systems"][s]["eer_ci95_pct"])) + [
            "", "minDCF (P_target 0.01)", ""] + hdr + g(lambda r, s: pm(r["systems"][s]["min_dcf"], r["systems"][s]["min_dcf_sd"], 3)) + [
            "", "p-value of the EER difference to RWF-MoE (two-way seed-aware bootstrap, uncorrected; + = RWF-MoE better, - = worse)", ""] + hdr + [
            "| %s | " % s + " | ".join("%s %.3f" % ("+" if res[k]["systems"]["RWF-MoE"]["eer_pct"] < res[k]["systems"][s]["eer_pct"] else "-", res[k]["systems"][s]["p_vs_RWF-MoE_eer"]) for k, _ in cols) + " |" for s in SYS[1:]] + [""]
    open(os.path.join(a.out, "report.md"), "w").write("\n".join(L) + "\n")
    C = [["policy", "subset", "system", "n_trials", "n_target", "eer", "eer_sd", "eer_ci_lo", "eer_ci_hi", "mindcf", "mindcf_sd", "rocch_eer", "p_eer_vs_RWF-MoE"]]
    for pol, _, cols in blocks(res):
        for k, n in cols:
            for s in SYS if "systems" in res[k] else []:
                r = res[k]["systems"][s]
                C.append([pol if k != "pooled" else "pooled", n, s, res[k]["n_trials"], res[k]["n_target"], r["eer_pct"], r["eer_sd_pct"], *r["eer_ci95_pct"], r["min_dcf"], r["min_dcf_sd"], r["rocch_eer_pct"], r.get("p_vs_RWF-MoE_eer")])
    csv.writer(open(os.path.join(a.out, "report.csv"), "w", newline="")).writerows(C)


def write_latex(info, res):
    esc = lambda t: t.replace("&", "\\&").replace("_", "\\_").replace("%", "\\%")
    nm = esc(a.name); lab = "".join(ch for ch in a.name.lower() if ch.isalnum()) or "new"
    def cellt(k, s, key, sdk, d):
        r = res[k]["systems"]; v = r[s][key]; best = min(r[t][key] for t in SYS)
        x = "%.*f" % (d, v); x = "\\textbf{%s}" % x if x == "%.*f" % (d, best) else x
        mk = ""
        if s != "RWF-MoE" and r[s]["p_vs_RWF-MoE_" + ("eer" if key == "eer_pct" else "min_dcf")] < 0.05:
            mk = "$^{\\dagger}$" if r["RWF-MoE"][key] < v else "$^{\\ddagger}$"
        return x + ("\\,{\\tiny$\\pm$%.*f}" % (d, r[s][sdk]) if r[s][sdk] is not None else "") + mk
    for key, sdk, d, fn, what in (("eer_pct", "eer_sd_pct", 3, "eer", "EER (\\%)"), ("min_dcf", "min_dcf_sd", 3, "mindcf", "minDCF ($P_{\\text{target}}=0.01$)")):
        T = []
        for pol, _, cols in blocks(res):
            cols = [(k, n) for k, n in cols if "systems" in res[k]]
            if not cols:
                continue
            extra = ("available trials" if pol == "available" else "common trials, i.e.\\ all three modalities on both sides")
            T += ["\\begin{table*}[!t]", "\\centering",
                  "\\caption{Verification on %s, %s: %d trials (%d targets), %d speakers; F face, V voice, U upper body. Mean\\,{\\tiny$\\pm$SD} over three seeds, %s. Best value in bold. $^{\\dagger}$/$^{\\ddagger}$: RWF-MoE significantly better/worse ($p<0.05$, uncorrected, two-way seed-aware speaker bootstrap). $^{\\star}$ proposed.}"
                  % (nm, what, info["n_trials"], info["n_target"], info["n_speakers"], extra),
                  "\\label{tab:verif_%s_%s%s}" % (lab, fn, "" if pol == "available" else "_common"), "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}", "\\begin{adjustbox}{max width=\\linewidth}",
                  "\\begin{tabular}{l*{%d}{c}}" % len(cols), "\\toprule", "\\textbf{System} & " + " & ".join("\\textbf{%s}" % n for _, n in cols) + " \\\\", "\\midrule"]
            for s in SYS[::-1]:
                T.append(TEX.get(s, s) + " & " + " & ".join(cellt(k, s, key, sdk, d) for k, _ in cols) + " \\\\")
            T += ["\\midrule", "Trials (targets) & " + " & ".join("%d (%d)" % (res[k]["n_trials"], res[k]["n_target"]) for k, _ in cols) + " \\\\", "\\bottomrule", "\\end{tabular}", "\\end{adjustbox}", "\\end{table*}", ""]
        open(os.path.join(a.out, "paper_table_%s.tex" % fn), "w").write("\n".join(T))
    L = ["%% %s: columns to add to the existing cross-dataset tables (EER %% mean +- SD | minDCF mean)" % a.name]
    for k, n in (("available:FVG", "F+V+U"), ("pooled", "pooled")):
        if "systems" in res.get(k, {}):
            L += ["%% --- " + n] + ["%s & %s & %.3f \\\\" % (TEX.get(s, s), cellt(k, s, "eer_pct", "eer_sd_pct", 3), res[k]["systems"][s]["min_dcf"]) for s in SYS[::-1]]
    open(os.path.join(a.out, "paper_rows.tex"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
