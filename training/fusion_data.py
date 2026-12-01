"""Training sample, selection panel and system inputs for the fusion models.

A trial example = (enroll index, test index, label, subset, and the condition of every modality on both sides; -1 = not used).
  training sample   every dev_fit trial is drawn 8 times: random subset of the modalities, and each side and modality is independently
                    clean (p = 0.5) or has one of the dev degradations
  selection panel   42 cells on the held-out dev_select speakers: the 7 subsets clean, 4 voice, 3 face and 1 upper-body degradation of the
                    test side on the subsets that contain the modality, and 3 rates of random missing modalities
Face condition 'reext_clean' is the clean face of the degradation pipeline; it equals the clean embedding unless <emb-deg>/face_clean
exists (needed when the clean vectors come from another extraction run, as for the CANDOR vectors of the paper)."""
import csv, json, os
import numpy as np
import torch
from common import DT
from rwf import degrade as D, fusion as FU
from rwf.fusion import MASK, MODS, QF, SUBSETS, subset_index

SEED, K_DRAWS = 20261022, 8
COND = {"face": ["stored", "reext_clean"] + [c[5:] for c in D.DEV["face"]], "voice": ["stored"] + [c[6:] for c in D.DEV["voice"]],
        "gesture": ["stored"] + [c[8:] for c in D.DEV["gesture"]]}
FIRST_DEG = {"face": 2, "voice": 1, "gesture": 1}
MASKS = np.array([MASK[s] for s in SUBSETS], bool)
PANEL_COLS = {"clean": SUBSETS, "voice": ["V", "FV", "GV", "FVG"], "face": ["F", "FV", "FG", "FVG"], "gesture": ["G", "FG", "GV", "FVG"]}


class DevSet:
    """Raw embeddings and quality features of the dev utterances for every condition: raw[m] (n_cond, n, d), q[m] (n_cond, n, F)."""

    def __init__(self, manifest, emb, emb_deg, trial_files):
        spk = {r["utt"]: r["speaker"] for r in csv.DictReader(open(manifest, newline=""))}
        self.trials = {k: DT.read_trials(f, spk) for k, f in trial_files.items()}
        self.keys = sorted({u for _, E, T in self.trials.values() for u in E + T}); pos = {u: i for i, u in enumerate(self.keys)}
        self.index = {k: (y, np.array([pos[u] for u in E]), np.array([pos[u] for u in T])) for k, (y, E, T) in self.trials.items()}
        n = len(self.keys); clean = DT.load_embeddings(emb, self.keys); meta = DT.load_meta([os.path.join(emb, "quality", k + ".json") for k in self.keys])
        q0 = FU.quality_matrix(clean, meta); self.raw, self.q = {}, {}
        for m in MODS:
            R, Q = [], []
            for c in COND[m]:
                folder = os.path.join(emb_deg, "face_clean" if c == "reext_clean" else "%s_%s" % (m, c))
                if c == "stored" or (c == "reext_clean" and not os.path.isdir(folder)):
                    R.append(clean[m]); Q.append(q0[m]); continue
                x = np.stack([DT.load_vec(os.path.join(folder, k + ".npy"), FU.DIM[m]) for k in self.keys]); me = dict(meta)
                if m == "voice":
                    me = DT.load_meta([os.path.join(emb_deg, "quality", "voice_" + c, k + ".json") for k in self.keys])
                r = {k: np.full((n, FU.DIM[k]), np.nan, np.float32) for k in MODS}; r[m] = x
                if not np.isfinite(x[:, 0]).any():
                    print("WARNING: no embeddings in %s" % folder, flush=True)
                R.append(x); Q.append(FU.quality_matrix(r, me)[m])
            self.raw[m], self.q[m] = np.stack(R), np.stack(Q)
        self.rawn = {m: np.stack([FU.l2n(x) for x in self.raw[m]]) for m in MODS}
        self.av = {m: np.isfinite(self.raw[m][:, :, 0]) for m in MODS}

    # ---- training sample
    def train_examples(self, clean_only=False):
        y0, e0, t0 = self.index["fit"]; rng = np.random.default_rng(SEED); n = len(y0) * K_DRAWS; tid = np.repeat(np.arange(len(y0)), K_DRAWS)
        ei, ti = e0[tid], t0[tid]; sub = rng.integers(0, 7, size=n); cE = np.full((n, 3), -1, np.int64); cT = cE.copy()
        for i, m in enumerate(MODS):
            deg = np.arange(FIRST_DEG[m], len(COND[m]))
            dE, dT = rng.random(n) >= 0.5, rng.random(n) >= 0.5
            pE, pT = rng.integers(0, len(deg), size=n), rng.integers(0, len(deg), size=n); stored = rng.random(n) < 0.5
            if clean_only:
                dE[:] = dT[:] = False
            cl = np.zeros(n, np.int64)
            if m == "face":  # both sides clean: either clean face version; otherwise the one of the degradation pipeline
                cl = np.where(~dE & ~dT & stored & self.av[m][0][ei] & self.av[m][0][ti], 0, 1)
            ce, ct = np.where(dE, deg[pE], cl), np.where(dT, deg[pT], cl)
            ok = MASKS[sub][:, i] & self.av[m][ce, ei] & self.av[m][ct, ti]
            cE[:, i], cT[:, i] = np.where(ok, ce, -1), np.where(ok, ct, -1)
        return self._examples(ei, ti, y0[tid], cE, cT)

    @staticmethod
    def _examples(ei, ti, y, cE, cT):
        used = (cE >= 0) & (cT >= 0); k = used.any(1)
        return {"ei": ei[k], "ti": ti[k], "y": y[k], "cE": np.where(used, cE, -1)[k], "cT": np.where(used, cT, -1)[k], "used": used[k], "sub": subset_index(used[k].astype(int))}

    # ---- selection panel
    def panel(self):
        y, ei, ti = self.index["select"]; n = len(self.keys)
        base = lambda face: np.stack([np.where(self.av[m][face if m == "face" else 0], face if m == "face" else 0, -1) for m in MODS])
        conds = [("clean", base(0), base(0))]
        for m, names in (("voice", ["snr10", "snr0", "babble_snr10", "babble_snr0"]), ("face", ["blur4", "down28", "occl50"]), ("gesture", ["blur4"])):
            for c in names:
                E = base(1 if m == "face" else 0); T = E.copy(); i, k = MODS.index(m), COND[m].index(c)
                T[i] = np.where(self.av[m][k] & (E[i] >= 0), k, -1); conds.append((m + "_" + c, E, T))
        for r in (0.1, 0.3, 0.5):
            rng = np.random.default_rng(1000 + int(r * 10)); c = base(0); av = c >= 0; drop = (rng.random(c.shape) < r) & av
            for j in np.where(av.any(0) & ~(av & ~drop).any(0))[0]:
                drop[rng.choice(np.where(av[:, j])[0]), j] = False
            c[drop] = -1; conds.append(("miss%.1f" % r, c, c))
        cells = []
        for name, E, T in conds:
            cE, cT = E[:, ei].T, T[:, ti].T; both = (cE >= 0) & (cT >= 0)
            for col in [None] if name.startswith("miss") else PANEL_COLS[name.split("_")[0]]:
                mk = both if col is None else np.tile(np.array(MASK[col], bool), (len(y), 1)); sel = both.any(1) if col is None else both[:, np.array(MASK[col], bool)].all(1)
                if sel.any() and 0 < y[sel].sum() < sel.sum():
                    cells.append(("%s|%s" % (name, col or "pooled"), self._examples(ei[sel], ti[sel], y[sel], np.where(mk, cE, -1)[sel], np.where(mk, cT, -1)[sel])))
        return cells

    # ---- inputs of the fusion systems
    def cosine(self, tab, ex, i, chunk=200000):
        out = np.full(len(ex["y"]), np.nan); idx = np.where(ex["used"][:, i])[0]
        for s in range(0, len(idx), chunk):
            j = idx[s:s + chunk]; out[j] = (tab[ex["cE"][j, i], ex["ei"][j]] * tab[ex["cT"][j, i], ex["ti"][j]]).sum(1)
        return out

    @torch.no_grad()
    def joint(self, model, ex, keys, device, order=MODS, bs=16384):
        """Cosines of joint embeddings, computed from the modalities used by each example (NaN where undefined). keys: (output, modalities)."""
        out = np.full((len(ex["y"]), len(keys)), np.nan); ii = [MODS.index(m) for m in order]; used = np.zeros_like(ex["used"]); used[:, ii] = ex["used"][:, ii]
        for p in np.unique(used, axis=0):
            if p.sum() < 2:
                continue
            idx = np.where((used == p).all(1))[0]
            for s in range(0, len(idx), bs):
                j = idx[s:s + bs]; o = []
                for c, k in ((ex["cE"], ex["ei"]), (ex["cT"], ex["ti"])):
                    o.append(model.extract_embeddings(**{m + "_in": torch.from_numpy(self.raw[m][c[j, i], k[j]]).to(device) if p[i] else None for m, i in zip(order, ii)}))
                for q, (key, need) in enumerate(keys):
                    if all(p[i] for i in need):
                        out[j, q] = (o[0][key].float() * o[1][key].float()).sum(1).double().cpu().numpy()
        return out

    def raw_cos(self, ex):
        return np.stack([self.cosine(self.rawn[m], ex, i) for i, m in enumerate(MODS)], 1)

    def minmax(self, tab, ex, i):
        a = tab[np.maximum(ex["cE"][:, i], 0), ex["ei"]]; b = tab[np.maximum(ex["cT"][:, i], 0), ex["ti"]]
        mn, mx = np.minimum(a, b), np.maximum(a, b); mn[~ex["used"][:, i]] = np.nan; mx[~ex["used"][:, i]] = np.nan
        return mn, mx


class BackboneInputs:
    """Per-utterance outputs of one backbone for every condition, and the inputs of all fusion systems for an example set."""

    def __init__(self, ds, bb, device):
        self.ds, self.bb, self.dev = ds, bb.to(device).eval(), device; self.E, self.B = {}, {}
        for m in MODS:
            o = [FU.backbone_unimodal(self.bb, m, x, device) for x in ds.raw[m]]
            self.E[m], self.B[m] = np.stack([a for a, _ in o]), np.stack([b for _, b in o])

    def __call__(self, ex):
        ds = self.ds; bb = np.stack([ds.cosine(self.E[m], ex, i) for i, m in enumerate(MODS)], 1)
        S = np.concatenate([bb, ds.raw_cos(ex), ds.joint(self.bb, ex, FU.JOINT, self.dev)], 1); F = {}
        for i, m in enumerate(MODS):
            F[m] = np.concatenate(ds.minmax(ds.q[m], ex, i) + ds.minmax(self.B[m], ex, i), 1)
        return dict(ex, S=S, F=F)


BIM_COLS = [("fv", "face"), ("fv", "voice"), ("fv", None), ("gf", "face"), ("gf", "gesture"), ("gf", None), ("gv", "voice"), ("gv", "gesture"), ("gv", None)]


def bimodal_scores(ds, ex, models, device):
    """(n, 9) scores of the three bimodal models, NaN where a score is not defined."""
    out = np.full((len(ex["y"]), 9), np.nan); tab = {}
    for c, (name, m) in enumerate(BIM_COLS):
        mdl, pair = models[name], FU.Bimodal3LR.PAIR[name]
        if m is None:
            out[:, c] = ds.joint(mdl, ex, [("fusion_embedding", tuple(MODS.index(x) for x in pair))], device, order=pair)[:, 0]; continue
        E = []
        for x in ds.raw[m]:
            ok = np.where(np.isfinite(x[:, 0]))[0]; e = None
            for s in range(0, len(ok), 8192):
                with torch.no_grad():
                    o = mdl.extract_embeddings(**{m + "_in": torch.from_numpy(x[ok[s:s + 8192]]).to(device)})[m + "_embedding"].float().cpu().numpy()
                e = np.full((len(x), o.shape[1]), np.nan, np.float32) if e is None else e; e[ok[s:s + 8192]] = o
            E.append(e)
        out[:, c] = ds.cosine(np.stack([e if e is not None else np.full((len(ds.keys), FU.DIM[m]), np.nan, np.float32) for e in E]), ex, MODS.index(m))
    return out
