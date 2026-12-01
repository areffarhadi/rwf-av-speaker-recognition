"""Shared pieces of the backbone trainers."""
import os, random, sys
import numpy as np
import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rwf import data as DT, metrics as M  # noqa: E402


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def load_train(manifest, emb, mods, device):
    """Training utterances that have every modality of `mods` -> tensors on the device, labels, number of speakers.
    If the manifest has a filled 'split' column only its training rows (1 or train) are used."""
    rows = DT.read_manifest(manifest)
    if any((r.get("split") or "").strip() for r in rows):
        rows = [r for r in rows if r["split"].strip() in ("1", "train")]
    X = DT.load_embeddings(emb, [r["utt"] for r in rows], mods)
    ok = np.all([np.isfinite(X[m][:, 0]) for m in mods], 0)
    speakers = sorted({r["speaker"] for r, k in zip(rows, ok) if k}); idx = {s: i for i, s in enumerate(speakers)}
    y = torch.tensor([idx[r["speaker"]] for r, k in zip(rows, ok) if k], device=device)
    print("%d training utterances (%d without all of %s), %d speakers" % (int(ok.sum()), int((~ok).sum()), "+".join(mods), len(speakers)), flush=True)
    if not ok.any():
        sys.exit("no training utterance has every modality")
    return {m: torch.from_numpy(X[m][ok]).to(device) for m in mods}, y, len(speakers)


class DevSelect:
    """EER of the unimodal embeddings on held-out speakers: the checkpoint selection rule."""

    def __init__(self, trials, emb, mods, device):
        known = {l.split()[k] for l in open(trials) if l.split() for k in (1, 2)}
        self.y, E, T = DT.read_trials(trials, known); utts = sorted(known); pos = {u: i for i, u in enumerate(utts)}
        self.ei = torch.tensor([pos[u] for u in E]); self.ti = torch.tensor([pos[u] for u in T]); self.mods = mods; self.dev = device
        X = DT.load_embeddings(emb, utts, mods)
        for m in mods:
            if not np.isfinite(X[m]).all():
                sys.exit("%d utterances of %s have no %s embedding" % (int((~np.isfinite(X[m][:, 0])).sum()), trials, m))
        self.X = {m: torch.from_numpy(X[m]) for m in mods}

    @torch.no_grad()
    def __call__(self, model, bs=512):
        model.eval(); out = {}
        for s in range(0, len(self.X[self.mods[0]]), bs):
            o = model.extract_embeddings(**{m + "_in": self.X[m][s:s + bs].to(self.dev) for m in self.mods})
            for k, v in o.items():
                if k.endswith("_embedding") and v is not None:
                    out.setdefault(k[:-len("_embedding")], []).append(v.float().cpu())
        eer = {}
        for k, v in out.items():
            e = torch.cat(v); eer[k] = 100 * M.eer_sweep((e[self.ei] * e[self.ti]).sum(1).numpy(), self.y)
        return float(np.mean([eer[m] for m in self.mods])), eer


def warmup_cosine(opt, warmup, total, floor=1e-6):
    f = lambda s: s / max(1, warmup) if s < warmup else max(floor, 0.5 * (1 + np.cos(np.pi * (s - warmup) / max(1, total - warmup))))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def mixup(x, p=0.3, alpha=0.2):
    """MixUp of the inputs without mixing the labels, applied to a batch with probability p."""
    if torch.rand(1).item() < p and len(x) > 1:
        lam = np.random.beta(alpha, alpha)
        x = lam * x + (1 - lam) * x[torch.randperm(len(x), device=x.device)]
    return x


def save(model, path, **meta):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sd = {k: v.detach().cpu().clone().contiguous() for k, v in model.state_dict().items() if not k.startswith("subset_aam_heads.")}
    save_file(sd, path, metadata={k: str(v) for k, v in meta.items()})
