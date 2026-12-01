"""Shared pieces of the identification scripts."""
import hashlib, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rwf import data as DT, identification as R  # noqa: E402,F401

MODS = ["face", "gesture", "voice"]  # gesture = upper-body video U
SHORT = {"face": "F", "gesture": "U", "voice": "V"}
SUBSETS = ["F", "U", "V", "F+V", "F+U", "U+V", "F+V+U"]
PATTERN = {"F": (1, 0, 0), "U": (0, 1, 0), "V": (0, 0, 1), "F+V": (1, 0, 1), "F+U": (1, 1, 0), "U+V": (0, 1, 1), "F+V+U": (1, 1, 1)}


class Data:
    """Embeddings of one or more splits. Only utterances with every modality are used; the seven situations are made by masking."""

    def __init__(self, manifest, emb, splits, mods, classes=None):
        names = {"1": "train", "2": "val", "3": "test"}; rows = []
        for r in DT.read_manifest(manifest):
            s = (r.get("split") or "").strip(); s = names.get(s, s)
            if s in splits:
                rows.append((r["utt"], r["speaker"], s))
        if not rows:
            sys.exit("no rows with split in %s; the manifest needs a 'split' column (train/val/test or 1/2/3)" % (splits,))
        X = DT.load_embeddings(emb, [u for u, _, _ in rows], mods); ok = np.all([np.isfinite(X[m][:, 0]) for m in mods], 0)
        if not ok.all():
            print("NOTE: %d of %d utterances lack a modality and are left out" % (int((~ok).sum()), len(ok)), flush=True)
        rows = [r for r, k in zip(rows, ok) if k]
        self.utt = [u for u, _, _ in rows]; self.spk = [s for _, s, _ in rows]; self.split = np.array([s for _, _, s in rows])
        self.X = {m: X[m][ok] for m in mods}; self.classes = classes or sorted(set(self.spk)); idx = {s: i for i, s in enumerate(self.classes)}
        miss = sorted(set(self.spk) - set(idx))
        if miss:
            sys.exit("closed-set identification: %d speakers are not training speakers" % len(miss))
        self.y = torch.tensor([idx[s] for s in self.spk])
        self.dur = DT.load_meta([os.path.join(emb, "quality", u + ".json") for u in self.utt])["dur_s"]


def val_ab(utts, spk, frac=0.6):
    """Validation utterances of each speaker in md5 order of their id: the first ceil(frac n) fit the gate, the rest select."""
    isA = np.zeros(len(utts), bool); by = {}
    for i, s in enumerate(spk):
        by.setdefault(s, []).append(i)
    for ix in by.values():
        ix = sorted(ix, key=lambda i: hashlib.md5(utts[i].encode()).hexdigest()); isA[ix[:int(np.ceil(frac * len(ix)))]] = True
    return isA


def subsets_of(mods):
    out = []
    for s in SUBSETS:
        p = [PATTERN[s][MODS.index(m)] for m in mods]
        if sum(p) == sum(PATTERN[s]):
            out.append((s, tuple(p)))
    return out


def logdur(d):
    return None if not np.isfinite(d).all() else torch.log(torch.tensor(d, dtype=torch.float32).clamp_min(0.1))


class MLP(torch.nn.Module):
    def __init__(self, d, k, h=1024, p=0.3):
        super().__init__(); self.net = torch.nn.Sequential(torch.nn.Linear(d, h), torch.nn.GELU(), torch.nn.Dropout(p), torch.nn.Linear(h, k))

    def forward(self, x):
        return self.net(x)
