"""RWF-MoE (proposed) and every other frozen system of the paper's verification tables (inference only).

score = sum_{k available} exp(l_k) * (a_k s_k + b_k + delta_k) + beta[S]
  experts s_k : backbone unimodal cosines F V U | raw-encoder cosines F V U | backbone joint cosines FV FU VU TRI FUSION
  l_k, delta_k: one gate MLP on the [min, max] (over enrollment and test) reliability features of the modalities in use
One model handles all 7 modality subsets; an absent modality is masked, never imputed. 3 seeds (3 backbones) are averaged in the report."""
import json, os
import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file
from .backbone import TrimodalSpeakerClassifier
from .token_fusion import TokenFusion
from .paths import WEIGHTS as W

MODS = ("face", "voice", "gesture")              # gesture = upper body (U)
DIM = {"face": 512, "voice": 256, "gesture": 768}
SUBSETS = ["F", "V", "G", "FV", "FG", "GV", "FVG"]  # internal order of the trained model
NICE = {"F": "F", "V": "V", "G": "U", "FV": "F+V", "FG": "F+U", "GV": "V+U", "FVG": "F+V+U"}
MASK = {"F": (1, 0, 0), "V": (0, 1, 0), "G": (0, 0, 1), "FV": (1, 1, 0), "FG": (1, 0, 1), "GV": (0, 1, 1), "FVG": (1, 1, 1)}
QF = {"face": ["adanorm"], "voice": ["lognorm", "log_dur", "log_sdur", "esnr", "wada"], "gesture": ["lognorm", "log_vdur"]}
JOINT = [("face_voice_embedding", (0, 1)), ("face_gesture_embedding", (0, 2)), ("voice_gesture_embedding", (1, 2)),
         ("trimodal_embedding", (0, 1, 2)), ("fusion_embedding", (0, 1, 2))]
EXPERT_MODS = [(0,), (1,), (2,), (0,), (1,), (2,)] + [m for _, m in JOINT]


def is_speaker_head(k):
    """Weights with one row per training speaker. Scoring does not use them, so released model files leave them out."""
    return "_classifier." in k and (not k.startswith("fusion_classifier.") or k.startswith("fusion_classifier.8."))


def load_weights(m, sd):
    miss, extra = m.load_state_dict(sd, strict=False)
    miss = [k for k in miss if not is_speaker_head(k)]
    if miss or extra:
        raise RuntimeError("weights do not fit the model: missing %s, unexpected %s" % (miss[:5], extra[:5]))
    return m.eval()


def load_backbone(path):
    sd = load_file(path)
    n = sd["face_classifier.weight"].shape[0] if "face_classifier.weight" in sd else 1
    return load_weights(TrimodalSpeakerClassifier(n, gesture_input_dim=768, gesture_embed_dim=128), sd)


def load_bimodal(name, path=None):
    """name: fv, gf or gv."""
    from . import bimodal_fv, bimodal_gf, bimodal_gv
    mod = {"fv": bimodal_fv, "gf": bimodal_gf, "gv": bimodal_gv}[name]
    sd = load_file(path or os.path.join(W, "bimodal_%s.safetensors" % name))
    n = sd["embed_classifier.weight"].shape[0] if "embed_classifier.weight" in sd else 1
    return load_weights(mod.BimodalSpeakerClassifier(n, **BIMODAL_KW[name]), sd)


BIMODAL_KW = {"fv": {}, "gf": dict(gesture_input_dim=768, gesture_embed_dim=256, face_dim=512), "gv": dict(gesture_input_dim=768, gesture_embed_dim=256)}


@torch.no_grad()
def backbone_unimodal(bb, m, X, device="cpu", bs=8192):
    """X: (n,d) raw embeddings of modality m, NaN rows where absent -> unimodal backbone embeddings (n,D) and the three backbone
    reliability features (confidence, log norm of the pathway output, log norm of the transformed branch)."""
    n = len(X); cap = {}; h = getattr(bb, m + "_path").register_forward_hook(lambda mod, i, o: cap.__setitem__("o", o))
    E = np.full((n, {"face": 512, "voice": 256, "gesture": 128}[m]), np.nan, np.float32); Fb = np.full((n, 3), np.nan, np.float32)
    ok = np.where(np.isfinite(X[:, 0]))[0]
    for s in range(0, len(ok), bs):
        j = ok[s:s + bs]
        x = torch.from_numpy(np.ascontiguousarray(X[j])).float().to(device)
        E[j] = bb.extract_embeddings(**{m + "_in": x})[m + "_embedding"].cpu().numpy()
        proc, conf = cap["o"]
        tr = getattr(bb, m + "_embed_norm")(getattr(bb, m + "_embed_proj")(proc))
        Fb[j] = torch.stack([conf[:, 0], torch.log(proc.norm(dim=1)), torch.log(tr.norm(dim=1))], 1).cpu().numpy()
    h.remove()
    return E, Fb


def subset_index(used):
    lut = np.array([-1, 2, 1, 5, 0, 4, 3, 6])  # code = 4F + 2V + G
    return lut[used[:, 0] * 4 + used[:, 1] * 2 + used[:, 2] * 1]


def quality_matrix(raw, meta):
    """raw: dict mod -> (n,d) with NaN rows for absent. meta: dict of (n,) arrays dur_s, speech_dur_s, energy_snr_db, wada_snr_db, video_s."""
    q = {}
    for m in MODS:
        X = raw[m].astype(np.float64); pres = np.isfinite(X[:, 0])
        nrm = np.linalg.norm(np.nan_to_num(X), axis=1); nrm[~pres] = np.nan
        if m == "face":
            c = [nrm]
        elif m == "voice":
            c = [np.log(nrm), np.log(np.maximum(meta["dur_s"], 1e-2)), np.log(meta["speech_dur_s"] + 0.1), meta["energy_snr_db"],
                 np.clip(meta["wada_snr_db"], -20, 50)]
        else:
            c = [np.log(nrm), np.log(np.clip(meta["video_s"], 1e-2, 16.0))]
        Q = np.stack([np.where(pres, np.asarray(v, np.float64), np.nan) for v in c], 1)
        q[m] = Q.astype(np.float32)
    return q


def l2n(X):
    n = np.linalg.norm(np.nan_to_num(X), axis=1, keepdims=True)
    Y = X.astype(np.float32) / np.maximum(n, 1e-12)
    Y[~np.isfinite(X[:, 0])] = np.nan
    return Y.astype(np.float32)


def rowcos(A, B, ei, ti, chunk=200000):
    out = np.full(len(ei), np.nan)
    for s in range(0, len(ei), chunk):
        a, b = A[ei[s:s + chunk]], B[ti[s:s + chunk]]
        out[s:s + chunk] = (a * b).sum(1)  # NaN rows stay NaN
    return out


class Gate(nn.Module):
    def __init__(self, in_dim, hidden, n_exp=11):
        super().__init__()
        self.n_exp = n_exp
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, 2 * n_exp))
        self.u = nn.Parameter(torch.zeros(7, n_exp)); self.beta = nn.Parameter(torch.zeros(7))
        self.register_buffer("a", torch.zeros(n_exp)); self.register_buffer("b", torch.zeros(n_exp))

    def forward(self, S, avail, X, sub):
        o = self.mlp(X); lo, de = o[:, :self.n_exp], o[:, self.n_exp:]
        l = (self.u[sub] + lo).clamp(-15, 15)
        v = self.a[None] * S + self.b[None] + de
        g = torch.exp(l) * avail.float()
        return (g * v).sum(1) + self.beta[sub], torch.softmax(l.masked_fill(~avail, -1e9), 1)


class SeedSystems:
    """One backbone seed and the five fusion systems fitted on it."""

    def __init__(self, seed, device="cpu"):
        self.dev = device
        self.bb = load_backbone(os.path.join(W, "backbone_seed%d.safetensors" % seed))
        self.bb.to(device).eval()
        z = np.load(os.path.join(W, "rwf_moe_seed%d.npz" % seed))
        self.gate = Gate(int(z["in_dim"]), int(z["hidden"]))
        self.gate.load_state_dict({k[3:]: torch.from_numpy(z[k]) for k in z.files if k.startswith("sd/")}, strict=True)
        self.gate.eval()
        self.mu = {m: z["mu/" + m] for m in MODS}; self.sd = {m: z["std/" + m] for m in MODS}
        self.ps = dict(np.load(os.path.join(W, "paper_systems_seed%d.npz" % seed)))
        sd = {k[len("ATT/sd/"):]: torch.from_numpy(v) for k, v in self.ps.items() if k.startswith("ATT/sd/")}
        self.tf = TokenFusion([4, 8, 5], sd["a"].numpy(), sd["b"].numpy(), d=32, heads=4, ff=64, n_self=1, n_cross=1, n_pair=1, p=0.1, n_scores=2)
        self.tf.load_state_dict(sd, strict=True); self.tf.eval()

    # ---- per-utterance outputs
    @torch.no_grad()
    def embed(self, raw, q, bs=8192):
        n = len(raw["face"]); T = lambda X: torch.from_numpy(np.ascontiguousarray(X)).float().to(self.dev)
        self.raw_n = {m: l2n(raw[m]) for m in MODS}
        self.uni, self.feat = {}, {}
        for m in MODS:
            E, Fb = backbone_unimodal(self.bb, m, raw[m], self.dev, bs)
            R = np.concatenate([q[m], Fb], 1).astype(np.float32)
            self.tok_e = getattr(self, "tok_e", {}); self.tok_r = getattr(self, "tok_r", {}); self.tok_e[m] = np.nan_to_num(E)
            self.tok_r[m] = np.nan_to_num(np.clip((R - self.ps["ATT/mu/" + m]) / self.ps["ATT/std/" + m], -8, 8), nan=0.0).astype(np.float32)
            self.uni[m] = E; self.feat[m] = np.concatenate([q[m], Fb], 1)  # q features, then conf, log_nproc, log_ntr
        av = np.stack([np.isfinite(raw[m][:, 0]) for m in MODS], 1)
        self.joint = {k: np.full((n, 512), np.nan, np.float32) for k, _ in JOINT}
        for p in np.unique(av, axis=0):
            if p.sum() < 2:
                continue
            idx = np.where((av == p).all(1))[0]
            for s in range(0, len(idx), bs):
                j = idx[s:s + bs]
                o = self.bb.extract_embeddings(**{m + "_in": (T(raw[m][j]) if p[i] else None) for i, m in enumerate(MODS)})
                for k, need in JOINT:
                    if all(p[i] for i in need):
                        self.joint[k][j] = o[k].float().cpu().numpy()

    # ---- per-trial inputs shared by all systems; used: (n,3) bool, modalities allowed and present on both sides
    def inputs(self, ei, ti, used):
        n = len(ei); Sx = np.full((n, 11), np.nan)
        for i, m in enumerate(MODS):
            Sx[:, i] = np.where(used[:, i], rowcos(self.uni[m], self.uni[m], ei, ti), np.nan)
            Sx[:, 3 + i] = np.where(used[:, i], rowcos(self.raw_n[m], self.raw_n[m], ei, ti), np.nan)
        for q, (k, need) in enumerate(JOINT):
            u = used[:, list(need)].all(1)
            if u.any():
                Sx[:, 6 + q] = np.where(u, rowcos(self.joint[k], self.joint[k], ei, ti), np.nan)
        F = {}
        for i, m in enumerate(MODS):  # [min q, max q, min bb, max bb] over the two sides, NaN where the modality is unused
            a, b = self.feat[m][ei], self.feat[m][ti]; mn, mx = np.minimum(a, b), np.maximum(a, b); nq = len(QF[m])
            f = np.concatenate([mn[:, :nq], mx[:, :nq], mn[:, nq:], mx[:, nq:]], 1); f[~used[:, i]] = np.nan; F[m] = f
        return {"S": Sx, "F": F, "used": used, "sub": subset_index(used.astype(int)), "ei": ei, "ti": ti}

    def score_all(self, x):
        """dict system -> scores, and the RWF-MoE modality weights (n,3)."""
        sc, w = self.moe(x)
        return {"RWF-MoE": sc, "RWF-Att": self.att(x), "RWF-Soft": self.soft(x), "QLR": self.sublr("QLR", x), "LR": self.sublr("LR", x)}, w

    @torch.no_grad()
    def moe(self, x, bs=65536):
        n = len(x["ei"]); used, Sx = x["used"], x["S"]
        parts = [z * used[:, [i]] for i, z in enumerate(self._z(x, self.mu, self.sd))]
        X = np.concatenate(parts + [used.astype(np.float32)], 1).astype(np.float32)
        av = np.isfinite(Sx); S = np.nan_to_num(Sx).astype(np.float32); out = np.zeros(n); w = np.zeros((n, 3))
        for s in range(0, n, bs):
            sl = slice(s, s + bs)
            sc, we = self.gate(torch.from_numpy(S[sl]), torch.from_numpy(av[sl]), torch.from_numpy(X[sl]), torch.from_numpy(x["sub"][sl]))
            we = we.numpy() * av[sl]; out[sl] = sc.double().numpy()
            for k, ms in enumerate(EXPERT_MODS):
                for mi in ms:
                    w[sl, mi] += we[:, k] / len(ms)
        return out, w

    @staticmethod
    def _z(x, mu, sd):
        return [np.nan_to_num(np.clip((x["F"][m] - mu[m]) / sd[m], -8, 8), nan=0.0).astype(np.float32) for m in MODS]

    @torch.no_grad()
    def soft(self, x, bs=65536):
        P = self.ps; n = len(x["ei"]); mu = {m: P["SOFT/mu/" + m] for m in MODS}; sd = {m: P["SOFT/std/" + m] for m in MODS}
        Z = self._z(x, mu, sd); S = np.nan_to_num(np.stack([x["S"][:, :3], x["S"][:, 3:6]], 2)).astype(np.float32); out = np.zeros(n)
        g = lambda k: torch.from_numpy(P["SOFT/sd/" + k])
        for s in range(0, n, bs):
            sl = slice(s, s + bs); lo, de = [], []
            for i in range(3):
                h = nn.functional.gelu(torch.from_numpy(Z[i][sl]) @ g("mlps.%d.0.weight" % i).T + g("mlps.%d.0.bias" % i))
                o = h @ g("mlps.%d.2.weight" % i).T + g("mlps.%d.2.bias" % i); lo.append(o[:, 0]); de.append(o[:, 1])
            sub = torch.from_numpy(x["sub"][sl]); u = torch.from_numpy(x["used"][sl])
            l = (g("u")[sub] + torch.stack(lo, 1)).clamp(-15, 15)
            shat = (g("a")[None] * torch.from_numpy(S[sl])).sum(-1) + g("b")[None] + torch.stack(de, 1)
            out[sl] = ((torch.exp(l) * u.float() * shat).sum(1) + g("beta")[sub]).double().numpy()
        return out

    @torch.no_grad()
    def att(self, x, bs=16384):
        n = len(x["ei"]); out = np.zeros(n); T = torch.from_numpy
        S = np.nan_to_num(np.stack([x["S"][:, :3], x["S"][:, 3:6]], 2)).astype(np.float32)
        for s in range(0, n, bs):
            sl = slice(s, s + bs); d = []
            for k in (x["ei"][sl], x["ti"][sl]):
                d.append(([T(self.tok_e[m][k]) for m in MODS], [T(self.tok_r[m][k]) for m in MODS]))
            sc, _ = self.tf(d[0][0], d[1][0], d[0][1], d[1][1], T(x["used"][sl]), T(x["sub"][sl]), T(S[sl]))
            out[sl] = sc.double().numpy()
        return out

    def sublr(self, nm, x):
        P = self.ps; out = np.full(len(x["ei"]), np.nan)
        for s in np.unique(x["sub"]):
            j = np.where(x["sub"] == s)[0]; cols = []
            for i, m in enumerate(MODS):
                if not MASK[SUBSETS[s]][i]:
                    continue
                sc = [x["S"][j, i], x["S"][j, 3 + i]]; cols += sc
                if nm == "QLR":
                    Z = np.nan_to_num((x["F"][m][j].astype(np.float64) - P["QLR/mu/%d/%s" % (s, m)]) / P["QLR/sd/%d/%s" % (s, m)], nan=0.0)
                    for k in range(Z.shape[1]):
                        cols += [Z[:, k], sc[0] * Z[:, k], sc[1] * Z[:, k]]
            out[j] = np.stack(cols, 1) @ P["%s/w/%d" % (nm, s)] + float(P["%s/b/%d" % (nm, s)])
        return out


# ---- reference systems without the backbone
def raw_cosines(raw, ei, ti, used):
    return np.stack([np.where(used[:, i], rowcos(l2n(raw[m]), l2n(raw[m]), ei, ti), np.nan) for i, m in enumerate(MODS)], 1)


def raw_lr(S, sub):
    lr = json.load(open(os.path.join(W, "raw_lr.json")))["lr"]; out = np.full(len(S), np.nan)
    for s, name in enumerate(SUBSETS):
        j = np.where(sub == s)[0]
        if len(j):
            out[j] = S[j][:, np.array(MASK[name], bool)] @ np.array(lr[name]["w"]) + lr[name]["b"]
    return out


class Bimodal3LR:
    """Baseline: three bimodal MHFA models (F+V, U+F, U+V) + per-subset logistic regression of their available scores."""
    COLS = [("fv", "face"), ("fv", "voice"), ("fv", None), ("gf", "face"), ("gf", "gesture"), ("gf", None), ("gv", "voice"), ("gv", "gesture"), ("gv", None)]
    PAIR = {"fv": ("face", "voice"), "gf": ("gesture", "face"), "gv": ("gesture", "voice")}

    @torch.no_grad()
    def __init__(self, raw, device="cpu", bs=8192):
        self.lr = json.load(open(os.path.join(W, "bimodal_lr.json"))); n = len(raw["face"]); self.emb = {}
        self.have = np.stack([np.isfinite(raw[m][:, 0]) for m in MODS], 1)
        for name in ("fv", "gf", "gv"):
            mdl = load_bimodal(name).to(device)
            T = lambda X: torch.from_numpy(np.ascontiguousarray(X)).float().to(device)
            for ms, key in [((m,), m + "_embedding") for m in self.PAIR[name]] + [(self.PAIR[name], "fusion_embedding")]:
                ok = np.where(np.all([np.isfinite(raw[m][:, 0]) for m in ms], 0))[0]; E = None
                for s in range(0, len(ok), bs):
                    j = ok[s:s + bs]; e = mdl.extract_embeddings(**{m + "_in": T(raw[m][j]) for m in ms})[key].float().cpu().numpy()
                    E = np.full((n, e.shape[1]), np.nan, np.float32) if E is None else E; E[j] = e
                self.emb[(name, ms[0] if len(ms) == 1 else None)] = E if E is not None else np.full((n, 1), np.nan, np.float32)

    def score(self, ei, ti, used, sub):
        C = np.full((len(ei), 9), np.nan)
        for c, (name, m) in enumerate(self.COLS):
            u = used[:, [MODS.index(x) for x in (self.PAIR[name] if m is None else (m,))]].all(1)
            if u.any():
                C[:, c] = np.where(u, rowcos(self.emb[(name, m)], self.emb[(name, m)], ei, ti), np.nan)
        out = np.full(len(ei), np.nan)
        for s in np.unique(sub):
            j = np.where(sub == s)[0]
            out[j] = C[j][:, self.lr["cols"][str(s)]] @ np.array(self.lr["w"][str(s)]) + self.lr["b"][str(s)]
        return out
