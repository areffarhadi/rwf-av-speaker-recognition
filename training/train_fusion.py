#!/usr/bin/env python3
"""Fusion models on top of a trained backbone: LR, QLR, RWF-Soft, RWF-Att and the proposed RWF-MoE (verification).

  python training/train_fusion.py --manifest train.csv --emb emb --emb-deg emb_dev_deg --fit split/dev_fit.txt --select split/dev_select.txt
                                  --weights weights --seed 1

Needs WEIGHTS/backbone_seed<SEED>.safetensors (train_backbone.py); writes rwf_moe_seed<SEED>.npz and paper_systems_seed<SEED>.npz in the
format read by the inference scripts. With --baselines also raw_lr.json, and bimodal_lr.json if the bimodal models are in WEIGHTS.
All models are fitted on the same augmented dev_fit sample (fusion_data.py) with binary cross-entropy; early stopping on the mean log EER of
the dev_select panel (at most 30 epochs, patience 6)."""
import argparse, copy, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from common import M
from fusion_data import BIM_COLS, BackboneInputs, DevSet, MASKS, bimodal_scores
from rwf import fusion as FU
from rwf.fusion import Gate, MODS, QF, SUBSETS
from rwf.token_fusion import TokenFusion


# ------------------------------------------------------------------ logistic regression
def fit_lr(X, y, C=1e4):
    mu, sd = X.mean(0), X.std(0) + 1e-12
    lr = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit((X - mu) / sd, y)
    w = lr.coef_[0] / sd
    return w, float(lr.intercept_[0] - (w * mu).sum())


def fit_sublr(nm, x, out):
    """One LR per subset on the backbone and raw cosines; QLR adds the reliability features and all score x feature products."""
    for s in np.unique(x["sub"]):
        j = np.where(x["sub"] == s)[0]; cols = []
        for i, m in enumerate(MODS):
            if not MASKS[s][i]:
                continue
            sc = [x["S"][j, i], x["S"][j, 3 + i]]; cols += sc
            if nm == "QLR":
                F = x["F"][m][j].astype(np.float64); mu, sd = np.nanmean(F, 0), np.nanstd(F, 0) + 1e-12
                out["QLR/mu/%d/%s" % (s, m)], out["QLR/sd/%d/%s" % (s, m)] = mu, sd
                Z = np.nan_to_num((F - mu) / sd, nan=0.0)
                for k in range(Z.shape[1]):
                    cols += [Z[:, k], sc[0] * Z[:, k], sc[1] * Z[:, k]]
        out["%s/w/%d" % (nm, s)], out["%s/b/%d" % (nm, s)] = fit_lr(np.stack(cols, 1), x["y"][j])
        out["%s/b/%d" % (nm, s)] = np.array(out["%s/b/%d" % (nm, s)])


# ------------------------------------------------------------------ models
class SoftHead(nn.Module):
    """RWF-Soft: one MLP per modality maps its reliability features to a logit (weight) and an offset."""

    def __init__(self, fdims, a, b, hidden=32):
        super().__init__()
        self.mlps = nn.ModuleList([nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, 2)) for d in fdims])
        for net in self.mlps:
            nn.init.zeros_(net[2].weight); nn.init.zeros_(net[2].bias)
        self.u = nn.Parameter(torch.zeros(7, 3)); self.beta = nn.Parameter(torch.zeros(7))
        self.register_buffer("a", torch.as_tensor(a, dtype=torch.float32)); self.register_buffer("b", torch.as_tensor(b, dtype=torch.float32))

    def forward(self, d):
        o = torch.stack([net(f) for net, f in zip(self.mlps, d["F"])], 1)
        l = (self.u[d["sub"]] + o[..., 0]).clamp(-15, 15)
        v = (self.a[None] * d["S"]).sum(-1) + self.b[None] + o[..., 1]
        return (torch.exp(l) * d["used"].float() * v).sum(1) + self.beta[d["sub"]]


class MoE(Gate):
    """RWF-MoE: one gate over the reliability features of all used modalities gives a logit and an offset per score expert."""

    def __init__(self, in_dim, a, b, hidden=64):
        super().__init__(in_dim, hidden, n_exp=len(a))
        nn.init.zeros_(self.mlp[2].weight); nn.init.zeros_(self.mlp[2].bias)
        self.a.copy_(torch.as_tensor(a, dtype=torch.float32)); self.b.copy_(torch.as_tensor(b, dtype=torch.float32))

    def forward(self, d):
        return super().forward(d["S"], d["avail"], d["X"], d["sub"])[0]


class Att(TokenFusion):
    """RWF-Att: attention over modality tokens of both sides."""

    def forward(self, d):
        return super().forward(d["eE"], d["eT"], d["rE"], d["rT"], d["used"], d["sub"], d["S"])[0]


# ------------------------------------------------------------------ inputs per model
class Arrays:
    def __init__(self, y, device, **t):
        self.dev, self.n = device, len(y); cv = lambda v: [cv(x) for x in v] if isinstance(v, list) else torch.as_tensor(np.ascontiguousarray(v), device=device)
        self.t = {k: cv(v) for k, v in t.items()}; self.y = np.asarray(y); self.yt = torch.as_tensor(self.y, dtype=torch.float32, device=device)

    def batch(self, j):
        g = lambda v: [x[j] for x in v] if isinstance(v, list) else v[j]
        return {k: g(v) for k, v in self.t.items()}


class TokenArrays(Arrays):
    """Looks the token inputs (embedding, reliability features) of both sides up in the per-condition tables."""

    def __init__(self, x, tabs, device):
        super().__init__(x["y"], device, sub=x["sub"].astype(np.int64), used=x["used"], S=two_scores(x), ei=x["ei"], ti=x["ti"], cE=x["cE"], cT=x["cT"])
        self.tabs = tabs

    def batch(self, j):
        t = {k: v[j] for k, v in self.t.items()}; d = {k: t[k] for k in ("sub", "used", "S")}
        for side, c, k in (("E", t["cE"], t["ei"]), ("T", t["cT"], t["ti"])):
            d["e" + side] = [self.tabs[m][0][c[:, i].clamp(min=0), k] for i, m in enumerate(MODS)]
            d["r" + side] = [self.tabs[m][1][c[:, i].clamp(min=0), k] for i, m in enumerate(MODS)]
        return d


def two_scores(x):
    return np.nan_to_num(np.stack([x["S"][:, :3], x["S"][:, 3:6]], 2)).astype(np.float32)


def standardizer(F):
    ok = np.isfinite(F); mu = np.array([F[ok[:, k], k].mean() if ok[:, k].any() else 0.0 for k in range(F.shape[1])], np.float32)
    return mu, np.array([F[ok[:, k], k].std() + 1e-6 if ok[:, k].any() else 1.0 for k in range(F.shape[1])], np.float32)


def z(F, st):
    return np.nan_to_num(np.clip((F - st[0]) / st[1], -8, 8), nan=0.0).astype(np.float32)


# ------------------------------------------------------------------ training
@torch.no_grad()
def predict(model, A, bs=65536):
    model.eval()
    return np.concatenate([model(A.batch(torch.arange(s, min(A.n, s + bs), device=A.dev))).double().cpu().numpy() for s in range(0, A.n, bs)])


def panel_metric(model, cells):
    e = [M.eer_sweep(predict(model, A), A.y) for A in cells]
    return float(np.mean(np.log(np.maximum(e, 1e-4)))), 100 * float(np.mean(e))


def fit(name, model, tr, cells, lr, wd, adamw=False, clip=0.0, epochs=30, patience=6, bs=4096, seed=0):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed); model.to(tr.dev)
    if adamw:
        dec = [p for n, p in model.named_parameters() if p.dim() >= 2 and not n.startswith("mtype") and n != "u"]
    else:
        dec = [p for n, p in model.named_parameters() if n.startswith("mlp")]
    ids = {id(p) for p in dec}; rest = [p for p in model.parameters() if id(p) not in ids]
    opt = (torch.optim.AdamW if adamw else torch.optim.Adam)([{"params": dec, "weight_decay": wd}, {"params": rest, "weight_decay": 0.0}], lr=lr)
    best = (panel_metric(model, cells)[0], copy.deepcopy(model.state_dict()), 0); bad = 0; bce = nn.BCEWithLogitsLoss()
    print("%s: epoch 0 select mean log EER %.4f, %d parameters" % (name, best[0], sum(p.numel() for p in model.parameters())), flush=True)
    for ep in range(1, epochs + 1):
        model.train(); t0 = time.time(); tot = 0.0; perm = torch.randperm(tr.n, generator=gen).to(tr.dev)
        for s in range(0, tr.n, bs):
            j = perm[s:s + bs]; loss = bce(model(tr.batch(j)), tr.yt[j])
            opt.zero_grad(set_to_none=True); loss.backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step(); tot += float(loss) * len(j)
        m, e = panel_metric(model, cells)
        print("%s: epoch %d bce %.4f select mean log EER %.4f, mean EER %.3f %% (%.0fs)" % (name, ep, tot / tr.n, m, e, time.time() - t0), flush=True)
        if not math.isfinite(tot):
            break
        if m < best[0] - 1e-4:
            best = (m, copy.deepcopy(model.state_dict()), ep); bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best[1]); model.eval(); print("%s: kept epoch %d" % (name, best[2]), flush=True)
    return {k: v.cpu().numpy() for k, v in model.state_dict().items()}


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    for k in ("manifest", "emb", "emb-deg", "fit", "select"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--weights", default="weights"); ap.add_argument("--seed", type=int, default=1, help="backbone seed")
    ap.add_argument("--systems", default="LR,QLR,RWF-Soft,RWF-Att,RWF-MoE"); ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(); dev = a.device; todo = a.systems.split(","); W = lambda f: os.path.join(a.weights, f)
    ds = DevSet(a.manifest, a.emb, a.emb_deg, {"fit": a.fit, "select": a.select})
    aug = ds.train_examples(); cells = ds.panel(); print("%d training examples, %d panel cells" % (len(aug["y"]), len(cells)), flush=True)

    inp = BackboneInputs(ds, FU.load_backbone(W("backbone_seed%d.safetensors" % a.seed)), dev)
    x = inp(aug); xc = [inp(ex) for _, ex in cells]; y = x["y"]; ps = {}
    f_ps, f_moe = W("paper_systems_seed%d.npz" % a.seed), W("rwf_moe_seed%d.npz" % a.seed)
    if os.path.exists(f_ps):
        ps = dict(np.load(f_ps))  # systems that are not fitted now are kept
    # frozen single-modality calibration of the backbone and raw cosine
    S2 = two_scores(x); ab = [fit_lr(S2[x["used"][:, i], i].astype(np.float64), y[x["used"][:, i]]) for i in range(3)]
    A2, B2 = np.stack([w for w, _ in ab]), np.array([b for _, b in ab])
    st = {m: standardizer(x["F"][m][x["used"][:, i]]) for i, m in enumerate(MODS)}

    for nm in ("LR", "QLR"):
        if nm in todo:
            fit_sublr(nm, x, ps); print("%s fitted" % nm, flush=True)
    if "RWF-Soft" in todo:
        mk = lambda v: Arrays(v["y"], dev, S=two_scores(v), F=[z(v["F"][m], st[m]) for m in MODS], used=v["used"], sub=v["sub"].astype(np.int64))
        torch.manual_seed(0)
        sd = fit("RWF-Soft", SoftHead([x["F"][m].shape[1] for m in MODS], A2, B2), mk(x), [mk(v) for v in xc], 3e-3, 1e-4, epochs=a.epochs)
        ps.update({"SOFT/sd/" + k: v for k, v in sd.items()})
        for m in MODS:
            ps["SOFT/mu/" + m], ps["SOFT/std/" + m] = st[m]
    if "RWF-Att" in todo:
        tabs = {}
        for i, m in enumerate(MODS):
            T = np.concatenate([ds.q[m], inp.B[m]], 2).astype(np.float32); u = x["used"][:, i]
            V = np.concatenate([T[x["cE"][u, i], x["ei"][u]], T[x["cT"][u, i], x["ti"][u]]]).astype(np.float64); s1 = standardizer(V)
            ps["ATT/mu/" + m], ps["ATT/std/" + m] = s1
            tabs[m] = (torch.from_numpy(np.nan_to_num(inp.E[m])).to(dev), torch.from_numpy(z(T, s1)).to(dev))
        torch.manual_seed(0)
        mdl = Att([tabs[m][1].shape[2] for m in MODS], A2, B2, d=32, heads=4, ff=64, n_self=1, n_cross=1, n_pair=1, p=0.1, n_scores=2)
        sd = fit("RWF-Att", mdl, TokenArrays(x, tabs, dev), [TokenArrays(v, tabs, dev) for v in xc], 1e-3, 1e-2, adamw=True, clip=1.0, epochs=a.epochs)
        ps.update({"ATT/sd/" + k: v for k, v in sd.items()})
    if "RWF-MoE" in todo:
        av = np.isfinite(x["S"]); cal = [fit_lr(x["S"][av[:, k], k][:, None], y[av[:, k]]) for k in range(11)]

        def mk(v):
            X = np.concatenate([z(v["F"][m], st[m]) * v["used"][:, [i]] for i, m in enumerate(MODS)] + [v["used"]], 1).astype(np.float32)
            return Arrays(v["y"], dev, S=np.nan_to_num(v["S"]).astype(np.float32), avail=np.isfinite(v["S"]), X=X, sub=v["sub"].astype(np.int64))
        tr = mk(x); torch.manual_seed(0); hidden = 64
        sd = fit("RWF-MoE", MoE(tr.t["X"].shape[1], [w[0] for w, _ in cal], [b for _, b in cal], hidden), tr, [mk(v) for v in xc], 3e-3, 1e-4, epochs=a.epochs)
        out = {"sd/" + k: v for k, v in sd.items()}
        for m in MODS:
            out["mu/" + m], out["std/" + m] = st[m]
        np.savez(f_moe, hidden=np.array(hidden), in_dim=np.array(tr.t["X"].shape[1]), **out)
    if ps:
        np.savez(f_ps, **ps)
    if a.baselines:
        R = ds.raw_cos(aug); d = {}
        for s, name in enumerate(SUBSETS):
            j = aug["sub"] == s; w, b = fit_lr(R[j][:, MASKS[s]], y[j]); d[name] = {"w": w.tolist(), "b": b}
        json.dump({"mod_order": "face, voice, gesture restricted to the subset", "lr": d}, open(W("raw_lr.json"), "w"), indent=1)
        if all(os.path.exists(W("bimodal_%s.safetensors" % p)) for p in ("fv", "gf", "gv")):
            models = {p: FU.load_bimodal(p, W("bimodal_%s.safetensors" % p)).to(dev) for p in ("fv", "gf", "gv")}
            B = bimodal_scores(ds, aug, models, dev); o = {"cols": {}, "w": {}, "b": {}}
            for s in range(7):
                mods = {m for m, k in zip(MODS, MASKS[s]) if k}
                c = [k for k, (p, m) in enumerate(BIM_COLS) if set(FU.Bimodal3LR.PAIR[p] if m is None else (m,)) <= mods]
                j = aug["sub"] == s; w, b = fit_lr(B[j][:, c], y[j]); o["cols"][str(s)], o["w"][str(s)], o["b"][str(s)] = c, w.tolist(), b
            json.dump(o, open(W("bimodal_lr.json"), "w"), indent=1)
        print("baselines fitted", flush=True)
    print("done -> %s" % a.weights)


if __name__ == "__main__":
    main()
