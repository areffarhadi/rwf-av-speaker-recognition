"""All remaining rows of the paper's verification tables (inference only, nothing is fitted):
  T1 extras      package checkpoint (own mode, e^fus), backbone own joint embedding and e^fus, Raw-QLR, H0
  T5b            fusion ablation: bb-LR, H1, H2, H4, H5 (orig / package backbone), Hraw, H3sep
  T11            QLR+J, RWF-MoE-sep, RWF-MoE@orig, Bim3 + QLR / RWF-Soft / RWF-MoE, RWF-MoE-ens2
  T12            PM-Att, PM-ModDrop (8 faithful variants) and the 7 labelled diagnostics; '+cal' = per-subset calibration, pooled only
  T14            AS-norm: LR-AS, Raw-LR-AS, single-modality cosines with and without AS-norm
  phase 5        NLR (Nandakumar-style likelihood-ratio fusion)
Every function takes trial inputs x = SeedSystems.inputs(...) and returns one score per trial (NaN where the row is not defined)."""
import hashlib, json, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from safetensors.torch import load_file
from . import fusion as FU
from .backbone import TrimodalSpeakerClassifier
from .fusion import MODS, SUBSETS, MASK, QF, rowcos, l2n

X = os.path.join(FU.W, "extra")
_c = {}


def _npz(n):
    if n not in _c:
        z = np.load(os.path.join(X, n + ".npz")); _c[n] = {k: z[k] for k in z.files}
    return _c[n]


def _js(n):
    return json.load(open(os.path.join(X, n + ".json")))


def mods_of(s):
    return [i for i in range(3) if MASK[SUBSETS[s]][i]]


def std(F, mu, sd):
    return np.nan_to_num(np.clip((F - mu) / sd, -8, 8), nan=0.0).astype(np.float32)


class PlainBackbone(FU.SeedSystems):
    """orig_heldout (original recipe, held-out) and package (original checkpoint): embeddings only."""

    def __init__(self, name, device="cpu"):
        sd = load_file(os.path.join(X, "backbone_%s.safetensors" % name)); self.dev = device
        self.bb = TrimodalSpeakerClassifier(sd["face_classifier.weight"].shape[0], gesture_input_dim=768, gesture_embed_dim=128)
        self.bb.load_state_dict(sd, strict=True); self.bb.to(device).eval()
        self.ps = {"ATT/%s/%s" % (k, m): np.float32(v) for m in MODS for k, v in (("mu", 0.0), ("std", 1.0))}


OWN = [0, 1, 2, 6, 7, 8, 9]  # columns of x['S'] = the backbone's own embedding of each subset


def own(x):
    out = np.full(len(x["ei"]), np.nan)
    for s in np.unique(x["sub"]):
        j = x["sub"] == s; out[j] = x["S"][j, OWN[s]]
    return out


def fus(x):
    return np.where(x["used"].all(1), x["S"][:, 10], np.nan)


# ------------------------------------------------------------------ weights of the main systems (T4)
@torch.no_grad()
def att(mdl, x, bs=16384):
    n = len(x["ei"]); out = np.zeros(n); w = np.zeros((n, 3)); T = torch.from_numpy
    S = np.nan_to_num(np.stack([x["S"][:, :3], x["S"][:, 3:6]], 2)).astype(np.float32)
    for s in range(0, n, bs):
        sl = slice(s, s + bs)
        d = [([T(mdl.tok_e[m][k]) for m in MODS], [T(mdl.tok_r[m][k]) for m in MODS]) for k in (x["ei"][sl], x["ti"][sl])]
        sc, wt = mdl.tf(d[0][0], d[1][0], d[0][1], d[1][1], T(x["used"][sl]), T(x["sub"][sl]), T(S[sl]))
        out[sl] = sc.double().numpy(); w[sl] = wt.numpy()
    return out, w


@torch.no_grad()
def head(g, fdim, S, feats, used, sub, sep=False, use_feats=True, bs=65536):
    """The paper's reliability head. g(name) -> tensor; S (n,3,k); feats: list of 3 standardised arrays (sep: [enroll | test])."""
    n = len(sub); out = np.zeros(n); w = np.zeros((n, 3)); S = np.nan_to_num(S).astype(np.float32); T = torch.from_numpy
    def mlp(i, z):
        h = Fn.gelu(z @ g("mlps.%d.0.weight" % i).T + g("mlps.%d.0.bias" % i))
        return h @ g("mlps.%d.2.weight" % i).T + g("mlps.%d.2.bias" % i)
    for s in range(0, n, bs):
        sl = slice(s, s + bs); u = T(used[sl]); sb = T(sub[sl]); l = g("u")[sb]; de = torch.zeros(len(sb), 3)
        if use_feats:
            o = []
            for i in range(3):
                z = T(feats[i][sl])
                if sep:
                    h = z.shape[1] // 2; o.append(mlp(i, z[:, :h]) + mlp(i, z[:, h:]))
                else:
                    o.append(mlp(i, z))
            l = l + torch.stack([y[:, 0] for y in o], 1); de = torch.stack([y[:, 1] for y in o], 1)
        l = l.clamp(-15, 15)
        shat = (g("a")[None] * T(S[sl])).sum(-1) + g("b")[None] + de
        out[sl] = ((torch.exp(l) * u.float() * shat).sum(1) + g("beta")[sb]).double().numpy()
        w[sl] = torch.softmax(l.masked_fill(~u, -1e9), 1).numpy()
    return out, w


def bbraw(x):
    return np.stack([x["S"][:, :3], x["S"][:, 3:6]], 2)


def soft(mdl, x):
    P = mdl.ps
    return head(lambda k: torch.from_numpy(P["SOFT/sd/" + k]), None, bbraw(x),
                [std(x["F"][m], P["SOFT/mu/" + m], P["SOFT/std/" + m]) for m in MODS], x["used"], x["sub"])


# ------------------------------------------------------------------ T5b heads
def _side(mdl, x, i, m):
    """per-side features of modality m: (enroll, test), columns q, conf, log_nproc, log_ntr."""
    a, b = mdl.feat[m][x["ei"]].copy(), mdl.feat[m][x["ti"]].copy(); a[~x["used"][:, i]] = np.nan; b[~x["used"][:, i]] = np.nan
    return a, b


def hvariant(nm, mdl, x):
    d = _npz("heads"); c = json.loads(str(d[nm + "/cfg"])); F = []
    for i, m in enumerate(MODS):
        nq = 2 * len(QF[m]); f = x["F"][m]
        if not c["kinds"]:
            F.append(np.zeros((len(x["ei"]), 0), np.float32)); continue
        if c["sep"]:
            f = np.concatenate(_side(mdl, x, i, m), 1)
        else:
            f = np.concatenate(([f[:, :nq]] if "q" in c["kinds"] else []) + ([f[:, nq:]] if "bb" in c["kinds"] else []), 1)
        F.append(std(f, d["%s/mu/%s" % (nm, m)], d["%s/sd/%s" % (nm, m)]))
    S = bbraw(x) if c["scores"] == "bb+raw" else (x["S"][:, 3:6] if c["scores"] == "raw" else x["S"][:, :3])[:, :, None]
    return head(lambda k: torch.from_numpy(d["%s/sd_/%s" % (nm, k)]), None, S, F, x["used"], x["sub"], c["sep"], bool(c["kinds"]))[0]


# ------------------------------------------------------------------ per-subset logistic regressions
def lr(nm, x, cols):
    """cols(j, s) -> design matrix of the rows j of subset s."""
    d = _npz("lrs"); out = np.full(len(x["ei"]), np.nan)
    for s in np.unique(x["sub"]):
        j = np.where(x["sub"] == s)[0]; out[j] = cols(j, int(s)) @ d["%s/w/%d" % (nm, s)] + float(d["%s/b/%d" % (nm, s)])
    return out


def bb_lr(nm, x):
    return lr(nm, x, lambda j, s: x["S"][j][:, mods_of(s)])


def raw_qlr(x):
    d = _npz("lrs")
    def cols(j, s):
        c = []
        for i in mods_of(s):
            sc = x["S"][j, 3 + i]; c.append(sc)
            for k in range(len(QF[MODS[i]])):
                mu, sd = d["RAWQLR/q/%d/%s/%d" % (s, MODS[i], k)]; z = (x["F"][MODS[i]][j, k].astype(np.float64) - mu) / sd; z = np.nan_to_num(z, nan=0.0)
                c += [z, sc * z]
        return np.stack(c, 1)
    return lr("RAWQLR", x, cols)


def qlr_j(nm, x):
    d = _npz("lrs")
    def cols(j, s):
        c, Z = [], {}
        for i in mods_of(s):
            m = MODS[i]; sc = [x["S"][j, i], x["S"][j, 3 + i]]; c += [v[:, None] for v in sc]
            Z[i] = np.nan_to_num((x["F"][m][j].astype(np.float64) - d["%s/mu/%d/%s" % (nm, s, m)]) / d["%s/sd/%d/%s" % (nm, s, m)], nan=0.0)
            for k in range(Z[i].shape[1]):
                c += [Z[i][:, [k]]] + [(v * Z[i][:, k])[:, None] for v in sc]
        for q, (_, ms) in enumerate(FU.JOINT):
            if all(i in Z for i in ms):
                J = x["S"][j, 6 + q][:, None]; c.append(J); c += [J * Z[i] for i in ms]
        return np.concatenate(c, 1)
    return lr(nm, x, cols)


# ------------------------------------------------------------------ gated mixtures
@torch.no_grad()
def moe(nm, S, Xs, sub, bs=65536):
    """Xs: one gate input, or two (side-separable: the gate outputs are added)."""
    d = _npz("fair"); g = lambda k: torch.from_numpy(d["%s/sd_/%s" % (nm, k)]); K = S.shape[1]; n = len(sub); out = np.zeros(n)
    av = np.isfinite(S); S = np.nan_to_num(S).astype(np.float32); T = torch.from_numpy
    for s in range(0, n, bs):
        sl = slice(s, s + bs); o = 0
        for Z in Xs:
            o = o + Fn.gelu(T(Z[sl]) @ g("mlp.0.weight").T + g("mlp.0.bias")) @ g("mlp.2.weight").T + g("mlp.2.bias")
        sb = T(sub[sl]); l = (g("u")[sb] + o[:, :K]).clamp(-15, 15); v = g("a")[None] * T(S[sl]) + g("b")[None] + o[:, K:]
        out[sl] = ((torch.exp(l) * T(av[sl]).float() * v).sum(1) + g("beta")[sb]).double().numpy()
    return out


def gate_X(nm, F, used):
    d = _npz("fair")
    return np.concatenate([std(F[m], d["%s/mu/%s" % (nm, m)], d["%s/sd/%s" % (nm, m)]) * used[:, [i]] for i, m in enumerate(MODS)] + [used.astype(np.float32)], 1).astype(np.float32)


def moe_plain(nm, x):
    return moe(nm, x["S"], [gate_X(nm, x["F"], x["used"])], x["sub"])


def moe_sep(nm, mdl, x):
    sd = {m: _side(mdl, x, i, m) for i, m in enumerate(MODS)}
    return moe(nm, x["S"], [gate_X(nm, {m: sd[m][k] for m in MODS}, x["used"]) for k in (0, 1)], x["sub"])


def ens2(nm, xa, xb):
    S = np.concatenate([xa["S"][:, :3], xb["S"][:, :3], xa["S"][:, 3:6], xa["S"][:, 6:], xb["S"][:, 6:]], 1)
    F = {m: np.concatenate([xa["F"][m], xb["F"][m][:, 2 * len(QF[m]):]], 1) for m in MODS}
    return moe(nm, S, [gate_X(nm, F, xa["used"])], xa["sub"])


# ------------------------------------------------------------------ equally fed bimodal models (T11)
class BimEq(FU.Bimodal3LR):
    UNI = [("fv", "face"), ("gf", "face"), ("fv", "voice"), ("gv", "voice"), ("gf", "gesture"), ("gv", "gesture")]
    MOD_UNI = {0: [0, 1], 1: [2, 3], 2: [4, 5]}
    PAIRS = [("fv", (0, 1)), ("gf", (0, 2)), ("gv", (1, 2))]

    @torch.no_grad()
    def __init__(self, raw, device="cpu", bs=8192):
        super().__init__(raw, device, bs)
        self.bf = {}; n = len(raw["face"])
        for name in ("fv", "gf", "gv"):
            mdl = FU.load_bimodal(name).to(device)
            for m in self.PAIR[name]:
                cap = {}; h = getattr(mdl, m + "_path").register_forward_hook(lambda a, i, o: cap.__setitem__("o", o)); F = np.full((n, 3), np.nan, np.float32)
                ok = np.where(np.isfinite(raw[m][:, 0]))[0]
                for s in range(0, len(ok), bs):
                    j = ok[s:s + bs]; mdl.extract_embeddings(**{m + "_in": torch.from_numpy(np.ascontiguousarray(raw[m][j])).float().to(device)})
                    proc, conf = cap["o"]; tr = getattr(mdl, m + "_embed_norm")(getattr(mdl, m + "_embed_proj")(proc))
                    F[j] = torch.stack([conf[:, 0], torch.log(proc.norm(dim=1)), torch.log(tr.norm(dim=1))], 1).cpu().numpy()
                h.remove(); self.bf[(name, m)] = F

    def inputs(self, x):
        ei, ti, used = x["ei"], x["ti"], x["used"]; n = len(ei); U = np.full((n, 6), np.nan); P = np.full((n, 3), np.nan)
        for k, key in enumerate(self.UNI):
            u = used[:, MODS.index(key[1])]
            if u.any():
                U[:, k] = np.where(u, rowcos(self.emb[key], self.emb[key], ei, ti), np.nan)
        for q, (nm, ms) in enumerate(self.PAIRS):
            u = used[:, list(ms)].all(1)
            if u.any():
                P[:, q] = np.where(u, rowcos(self.emb[(nm, None)], self.emb[(nm, None)], ei, ti), np.nan)
        F = {}
        for i, m in enumerate(MODS):
            parts = [x["F"][m][:, :2 * len(QF[m])]]
            for k in self.MOD_UNI[i]:
                f = self.bf[self.UNI[k]]; a, b = f[ei], f[ti]; parts += [np.minimum(a, b), np.maximum(a, b)]
            f = np.concatenate(parts, 1); f[~used[:, i]] = np.nan; F[m] = f
        return {"U": U, "P": P, "F": F, "raw": x["S"][:, 3:6], "used": used, "sub": x["sub"], "ei": ei}

    def qlr(self, b):
        d = _npz("lrs")
        def cols(j, s):
            c, Z = [], {}
            for i in mods_of(s):
                m = MODS[i]; sc = [b["U"][j, k] for k in self.MOD_UNI[i]] + [b["raw"][j, i]]; c += sc
                Z[i] = np.nan_to_num((b["F"][m][j].astype(np.float64) - d["BIMQLR/mu/%d/%s" % (s, m)]) / d["BIMQLR/sd/%d/%s" % (s, m)], nan=0.0)
                for k in range(Z[i].shape[1]):
                    c += [Z[i][:, k]] + [v * Z[i][:, k] for v in sc]
            for q, (_, ms) in enumerate(self.PAIRS):
                if all(i in Z for i in ms):
                    p = b["P"][j, q]; c.append(p)
                    for i in ms:
                        c += [p * Z[i][:, k] for k in range(Z[i].shape[1])]
            return np.stack(c, 1)
        return lr("BIMQLR", b, cols)

    def soft(self, b):
        d = _npz("fair"); S = np.stack([np.stack([b["U"][:, self.MOD_UNI[i][0]], b["U"][:, self.MOD_UNI[i][1]], b["raw"][:, i]], 1) for i in range(3)], 1)
        F = [std(b["F"][m], d["BIMSOFT/mu/" + m], d["BIMSOFT/sd/" + m]) for m in MODS]
        return head(lambda k: torch.from_numpy(d["BIMSOFT/sd_/" + k]), None, S, F, b["used"], b["sub"])[0]

    def moe(self, b):
        return moe("BIMMOE", np.concatenate([b["U"], b["raw"], b["P"]], 1), [gate_X("BIMMOE", b["F"], b["used"])], b["sub"])


# ------------------------------------------------------------------ published methods (T12)
class PM:
    """One re-implemented published fusion network (PM-Att, PM-ModDrop or a diagnostic) for one seed."""

    def __init__(self, variant, st):
        self.v, self.st = variant, st; self.method, self.kind, _ = variant.split("_")
        self.sd = load_file(os.path.join(X, "pm_%s__%s.safetensors" % (variant, st))); self.meta = _js("pm")["%s__%s" % (variant, st)]
        if self.method == "moddrop":
            Fk, N = self.sd["paths.0.weight"].shape[0], self.sd["W1.weight"].shape[0] // 3; blk = torch.zeros(3 * N, 3 * Fk)
            for k in range(3):
                blk[k * N:(k + 1) * N, k * Fk:(k + 1) * Fk] = 1
            self.W = self.sd["W1.weight"] * (blk + self.sd["gamma"] * (1 - blk))

    @torch.no_grad()
    def embed(self, xs, used):
        d = self.sd
        if self.method == "moddrop":
            z = Fn.linear(torch.cat([torch.relu(Fn.linear(xs[m], d["paths.%d.weight" % m], d["paths.%d.bias" % m])) for m in range(3)], 1), self.W, d["W1.bias"])
        else:
            al = torch.softmax(Fn.linear(torch.cat(xs, 1), d["att.weight"], d["att.bias"]).masked_fill(~used, -1e9), 1)
            if self.method in ("att", "attbce"):
                z = sum(al[:, m:m + 1] * Fn.linear(xs[m], d["proj.%d.weight" % m], d["proj.%d.bias" % m]) for m in range(3))
            else:
                z = torch.cat([al[:, m:m + 1] * xs[m] for m in range(3)], 1)
        return Fn.normalize(z, dim=1)

    @torch.no_grad()
    def score(self, tabs, x, bs=50000):
        code = x["used"] @ np.array([4, 2, 1]); n = len(code); k = np.concatenate([x["ei"], x["ti"]]) * 8 + np.concatenate([code, code])
        uq, inv = np.unique(k, return_inverse=True); key, c = uq // 8, uq % 8; u = np.stack([c & 4, c & 2, c & 1], 1) > 0; Z = []
        for s in range(0, len(uq), bs):
            sl = slice(s, s + bs); ut = torch.from_numpy(u[sl])
            Z.append(self.embed([torch.from_numpy(tabs[m][key[sl]]) * ut[:, m:m + 1].float() for m in range(3)], ut))
        Z = torch.cat(Z).numpy(); inv = inv.reshape(-1); out = np.empty(n)
        for s in range(0, n, 200000):
            out[s:s + 200000] = (torch.from_numpy(Z[inv[s:min(n, s + 200000)]]) * torch.from_numpy(Z[inv[n + s:n + min(n, s + 200000)]])).sum(1).double().numpy()
        return out

    def cal(self, s, sub):
        out = np.full(len(s), np.nan)
        for k, (w, b) in self.meta["calib"].items():
            j = sub == int(k); out[j] = w * s[j] + b
        return out


# ------------------------------------------------------------------ AS-norm (T14)
_AS, _Q = {}, {}


def as_stats(kind, m, A, chunk=1024):
    """mean and SD of the N highest cosines to the CANDOR dev_fit cohort. A: (n,d) L2-normalised, NaN rows where absent."""
    key = (kind, m, hashlib.md5(np.ascontiguousarray(A).tobytes()).hexdigest())
    if key not in _AS:
        if (kind, m) not in _Q:
            _Q[(kind, m)] = np.ascontiguousarray(np.load(os.path.join(X, "cohort_%s_%s.npy" % (kind, m))).T.astype(np.float32))
        Q, N = _Q[(kind, m)], _js("cohort")["%s_%s" % (kind, m)]; out = np.full((len(A), 2), np.nan); ok = np.where(np.isfinite(A[:, 0]))[0]
        for s in range(0, len(ok), chunk):
            j = ok[s:s + chunk]; S = A[j].astype(np.float32) @ Q; k = min(N, S.shape[1])
            top = -np.sort(np.partition(-S, k - 1, axis=1)[:, :k].astype(np.float64), axis=1)
            mu = top.sum(1) / N; out[j, 0] = mu; out[j, 1] = np.sqrt(np.maximum((top ** 2).sum(1) / N - mu ** 2, 1e-12))
        _AS[key] = out
    return _AS[key]


def as_cos(kind, tabs, n0, x, off):
    """(n,3) AS-normed cosines. tabs: dict m -> (n,d). Statistics are computed for rows [0:n0) and [n0:) separately (cached)."""
    out = np.full((len(x["ei"]), 3), np.nan)
    for i, m in enumerate(MODS):
        u = x["used"][:, i]
        if u.any():
            A = tabs[m]; st = np.concatenate([as_stats(kind, m, A[:n0])] + ([as_stats(kind, m, A[n0:])] if len(A) > n0 else []))
            a, b, c = st[x["ei"]], st[x["ti"]], x["S"][:, off + i]
            out[:, i] = np.where(u, 0.5 * ((c - a[:, 0]) / a[:, 1] + (c - b[:, 0]) / b[:, 1]), np.nan)
    return out


# ------------------------------------------------------------------ NLR (phase 5)
def nlr(seed, x):
    d = _npz("nlr_fixed%d" % seed); out = np.full(len(x["ei"]), np.nan)
    def logp(Z, s, c):
        w, M, P = d["w/%d/%d" % (s, c)], d["m/%d/%d" % (s, c)], d["p/%d/%d" % (s, c)]; D = Z.shape[1]; L = np.empty((len(Z), len(w)))
        for k in range(len(w)):
            y = Z @ P[k] - M[k] @ P[k]; L[:, k] = np.log(w[k]) + np.log(np.diag(P[k])).sum() - 0.5 * (D * np.log(2 * np.pi) + (y * y).sum(1))
        t = L.max(1, keepdims=True)
        return t[:, 0] + np.log(np.exp(L - t).sum(1))
    for s in np.unique(x["sub"]):
        j = np.where(x["sub"] == s)[0]; c = []
        for i in mods_of(s):
            c += [x["S"][j, i], x["S"][j, 3 + i]] + [x["F"][MODS[i]][j, k] for k in range(len(QF[MODS[i]]))]
        Z = np.stack(c, 1).astype(np.float64); Z = np.nan_to_num(np.clip((Z - d["mu/%d" % s]) / d["sd/%d" % s], -8, 8), nan=0.0)
        out[j] = logp(Z, s, 1) - logp(Z, s, 0)
    return out


# ------------------------------------------------------------------ all systems
PMV = [("att_bb_devfit", "PM-Att bb devfit"), ("att_bb_big", "PM-Att bb big"), ("att_raw_devfit", "PM-Att raw devfit"), ("att_raw_big", "PM-Att raw big"),
       ("moddrop_bb_devfit", "PM-ModDrop bb devfit"), ("moddrop_bb_big", "PM-ModDrop bb big"), ("moddrop_raw_devfit", "PM-ModDrop raw devfit"),
       ("moddrop_raw_big", "PM-ModDrop raw big")]
PMD = [("attfix_bb_devfit", "diag. attention only, bb"), ("attfix_raw_devfit", "diag. attention only, raw"), ("attbce_bb_devfit", "diag. PM-Att + BCE, bb"),
       ("attbce_raw_devfit", "diag. PM-Att + BCE, raw"), ("attbce_raw_big", "diag. PM-Att + BCE, raw big"), ("attfixbce_bb_devfit", "diag. attention only + BCE, bb"),
       ("attfixbce_raw_devfit", "diag. attention only + BCE, raw")]
MAIN = ["RWF-MoE", "RWF-Att", "RWF-Soft", "QLR", "LR", "Raw-LR", "Raw mean", "Bimodal x3 + LR"]
GROUPS = {"main": MAIN,
          "t1": ["Package own mode", "Package e_fus", "Raw-QLR", "H0 equal-weight sum", "Backbone own embedding", "Backbone e_fus"],
          "ablation": ["LR on backbone cosines only", "H1 quality only", "H2 backbone features only", "H4 no degradation augmentation", "H5 orig backbone",
                       "H5 package backbone", "Hraw raw cosines", "H3sep side-separable"],
          "fair": ["QLR+J", "RWF-MoE-sep", "RWF-MoE@orig", "Bim3+QLR", "Bim3+RWF-Soft", "Bim3+RWF-MoE", "RWF-MoE-ens2"],
          "published": [n for _, n in PMV] + [n + " +cal" for _, n in PMV],
          "diagnostics": [n for _, n in PMD] + [n + " +cal" for _, n in PMD],
          "asnorm": ["LR-AS", "Raw-LR-AS", "Raw cosine", "Raw cosine AS", "Backbone cosine", "Backbone cosine AS"],
          "nlr": ["NLR"]}


class AllSystems:
    """Loads every network once; set_data() embeds the utterances of a condition; score() returns all rows of one cell."""

    def __init__(self, groups, device="cpu"):
        self.g = set(groups); self.dev = device; self.seeds = (1, 2, 3)
        self.S = {s: FU.SeedSystems(s, device) for s in self.seeds}; self.B = {}
        if self.g & {"t1", "ablation"}:
            self.B["package"] = PlainBackbone("package", device)
        if self.g & {"ablation", "fair"}:
            self.B["orig_heldout"] = PlainBackbone("orig_heldout", device)
        self.pm = [(v, n, [PM(v, st) for st in (["fixed1", "fixed2", "fixed3"] if v.split("_")[1] == "bb" else ["seed0", "seed1", "seed2"])])
                   for grp, lst in (("published", PMV), ("diagnostics", PMD)) if grp in self.g for v, n in lst]

    def set_data(self, raw, q, n0):
        self.raw, self.n0 = raw, n0
        for m in list(self.S.values()) + list(self.B.values()):
            m.embed(raw, q)
        self.bim = BimEq(raw, self.dev)
        z = lambda A: np.nan_to_num(np.asarray(A, np.float32))
        self.rawn = {m: l2n(raw[m]) for m in MODS}; self.trw = [z(self.rawn[m]) for m in MODS]
        self.tbb = {s: [z(self.S[s].uni[m]) for m in MODS] for s in self.seeds}

    def score(self, ei, ti, used, pooled):
        """-> dict row -> list of score vectors (one per seed or run), dict system -> list of (n,3) modality weights."""
        R, W = {}, {}; add = lambda n, v: R.setdefault(n, []).append(v); g = self.g
        x = {s: self.S[s].inputs(ei, ti, used) for s in self.seeds}; xb = {k: m.inputs(ei, ti, used) for k, m in self.B.items()}
        x1 = x[1]; sub = x1["sub"]; Sr = x1["S"][:, 3:6]; single = (not pooled) and sub.max() < 3
        for s in self.seeds:
            m, xs = self.S[s], x[s]
            for n, (sc, w) in (("RWF-MoE", m.moe(xs)), ("RWF-Att", att(m, xs)), ("RWF-Soft", soft(m, xs))):
                add(n, sc); W.setdefault(n, []).append(w)
            add("QLR", m.sublr("QLR", xs)); add("LR", m.sublr("LR", xs))
            if "t1" in g:
                add("H0 equal-weight sum", hvariant("H0__fixed%d" % s, m, xs)); add("Backbone own embedding", own(xs)); add("Backbone e_fus", fus(xs))
            if "ablation" in g:
                add("LR on backbone cosines only", bb_lr("BBLR@fixed%d" % s, xs))
                for h, n in (("H1", "H1 quality only"), ("H2", "H2 backbone features only"), ("H4", "H4 no degradation augmentation"), ("Hraw", "Hraw raw cosines"), ("H3sep", "H3sep side-separable")):
                    add(n, hvariant("%s__fixed%d" % (h, s), m, xs))
            if "fair" in g:
                add("QLR+J", qlr_j("QLRJ@fixed%d" % s, xs)); add("RWF-MoE-sep", moe_sep("SEP@fixed%d" % s, m, xs))
            if "nlr" in g:
                add("NLR", nlr(s, xs))
            if "asnorm" in g:
                sb = as_cos("fixed%d" % s, m.uni, self.n0, xs, 0)
                if s == 1:
                    sraw = as_cos("raw", self.rawn, self.n0, xs, 3)
                add("LR-AS", lr("LRAS@fixed%d" % s, xs, lambda j, k: np.stack([v for i in mods_of(k) for v in (sb[j, i], sraw[j, i])], 1)))
                if single:
                    add("Backbone cosine", xs["S"][:, sub[0]]); add("Backbone cosine AS", sb[:, sub[0]])
        add("Raw-LR", FU.raw_lr(Sr, sub)); add("Raw mean", np.nanmean(Sr, 1)); add("Bimodal x3 + LR", self.bim.score(ei, ti, used, sub))
        if "t1" in g:
            add("Package own mode", own(xb["package"])); add("Package e_fus", fus(xb["package"])); add("Raw-QLR", raw_qlr(x1))
        if "ablation" in g:
            add("H5 orig backbone", hvariant("H5__orig_heldout", self.B["orig_heldout"], xb["orig_heldout"])); add("H5 package backbone", hvariant("H5__package", self.B["package"], xb["package"]))
        if "fair" in g:
            b = self.bim.inputs(x1); add("RWF-MoE@orig", moe_plain("ORIG", xb["orig_heldout"]))
            add("Bim3+QLR", self.bim.qlr(b)); add("Bim3+RWF-Soft", self.bim.soft(b)); add("Bim3+RWF-MoE", self.bim.moe(b))
            for p, q_ in ((1, 2), (1, 3), (2, 3)):
                add("RWF-MoE-ens2", ens2("ENS@fixed%d+fixed%d" % (p, q_), x[p], x[q_]))
        if "asnorm" in g:
            add("Raw-LR-AS", lr("RAWLRAS", x1, lambda j, k: sraw[j][:, mods_of(k)]))
            if single:
                add("Raw cosine", Sr[:, sub[0]]); add("Raw cosine AS", sraw[:, sub[0]])
        for v, n, nets in self.pm:
            for k, net in enumerate(nets):
                sc = net.score(self.tbb[k + 1] if net.kind == "bb" else self.trw, x1); add(n, sc)
                if pooled:
                    add(n + " +cal", net.cal(sc, sub))
        return R, W
