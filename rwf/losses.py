"""Training losses of the backbones: label-smoothed focal loss, AAM (ArcFace), contrastive and triplet losses, and their
multi-task combinations for the trimodal and the bimodal models."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, label_smoothing=0.1):
        super().__init__()
        self.gamma, self.eps = gamma, label_smoothing

    def forward(self, logits, y):
        n = logits.size(-1)
        t = torch.zeros_like(logits).scatter_(1, y[:, None], 1.0) * (1 - self.eps) + self.eps / n
        lp = F.log_softmax(logits, -1)
        pt = lp.exp().gather(1, y[:, None]).squeeze(1)
        return ((1 - pt) ** self.gamma * -(t * lp).sum(-1)).mean()


class AAM(nn.Module):
    """Additive angular margin cross-entropy with an external class-weight matrix."""

    def __init__(self, margin, scale):
        super().__init__()
        self.scale = scale
        self.cos_m, self.sin_m = float(np.cos(margin)), float(np.sin(margin))
        self.th, self.mm = float(np.cos(np.pi - margin)), float(np.sin(np.pi - margin) * margin)

    def forward(self, emb, y, weight):
        c = F.linear(F.normalize(emb), F.normalize(weight))
        s = torch.sqrt((1.0 - c ** 2).clamp_min(1e-12))
        phi = torch.where(c > self.th, c * self.cos_m - s * self.sin_m, c - self.mm)
        hot = torch.zeros_like(c).scatter_(1, y[:, None], 1)
        return F.cross_entropy((hot * phi + (1 - hot) * c) * self.scale, y)


class ContrastiveLoss(nn.Module):
    def __init__(self, margin=0.2):
        super().__init__()
        self.margin = margin

    def forward(self, emb, y):
        e = F.normalize(emb, dim=1); sim = e @ e.t()
        same = (y[:, None] == y[None]).float()
        pos = same - torch.eye(len(y), device=emb.device); neg = 1 - same
        return ((1 - sim * pos) * pos).sum() / (pos.sum() + 1e-6) + (F.relu(sim * neg - self.margin) * neg).sum() / (neg.sum() + 1e-6)


class TripletLoss(nn.Module):
    """Batch-hard triplet loss on cosine distances."""

    def __init__(self, margin=0.3):
        super().__init__()
        self.margin = margin

    def forward(self, emb, y):
        e = F.normalize(emb, dim=1); d = 1.0 - e @ e.t()
        same = (y[:, None] == y[None]).float()
        hard_pos = (d * same + (1 - same) * -1e9).max(1).values
        hard_neg = (d + same * 1e9).min(1).values
        return F.relu(hard_pos - hard_neg + self.margin).mean()


def _conf_reg(confs):
    r = 0.0
    for c in confs:
        r = r + torch.abs(c * (c < 0.2).float()) + torch.abs((c - 1) * (c > 0.8).float())
    return torch.mean(r) * 0.05


def _unit_reg(e):
    return torch.mean(torch.abs(e.norm(dim=1) - 1.0)) * 0.01


def _preserve(x, e, w=0.1):
    return (1.0 - (F.normalize(x, dim=1) * e).sum(1).mean()) * w


class TrimodalSubsetLoss(nn.Module):
    """Every loss term of the modalities that are present in the batch; a term whose input is absent is skipped."""

    def __init__(self):
        super().__init__()
        self.focal, self.con, self.tri = FocalLoss(), ContrastiveLoss(0.2), TripletLoss(0.3)
        self.aam = {"face": AAM(0.3, 32), "voice": AAM(0.3, 32), "gesture": AAM(0.2, 24), "fused": AAM(0.35, 36)}
        self.subset_aam = {"F": AAM(0.3, 32), "V": AAM(0.3, 32), "G": AAM(0.2, 24), "FV": AAM(0.35, 36), "FG": AAM(0.35, 36),
                           "VG": AAM(0.35, 36), "FVG": AAM(0.35, 36)}

    def forward(self, model, out, emb, x, y):
        """out: model.forward_subset(...), emb: model.extract_embeddings(...), x: dict modality -> input (present ones only)."""
        wt = {"face": model.face_embed_classifier.weight, "voice": model.voice_embed_classifier.weight,
              "gesture": model.gesture_embed_classifier.weight, "fused": model.embed_classifier.weight}
        half = lambda m: 0.5 if m == "gesture" else 1.0  # the upper body counts as an auxiliary modality
        L = self.focal(out["confidence_weighted_logits"], y)
        if out["fusion_logits"] is not None:
            L = L + self.focal(out["fusion_logits"], y)
        for m in x:
            e = emb[m + "_embedding"]
            L = L + half(m) * self.focal(out[m + "_logits"], y)
            metric = self.con(e, y) + self.aam[m](e, y, wt[m])
            if m == "face":
                metric = metric + self.tri(e, y); L = L + _unit_reg(e)
            if m in ("face", "voice"):
                L = L + _preserve(x[m], e)
            L = L + half(m) * metric
        fu = emb.get("fusion_embedding")
        if fu is not None:
            L = L + 0.5 * (self.con(fu, y) + self.aam["fused"](fu, y, wt["fused"]))
        return L + _conf_reg([out[m + "_conf"] for m in x])

    def subset_term(self, model, name, e, y):
        """AAM loss on the embedding that is scored for this modality subset, with its own class weights."""
        return self.subset_aam[name](e, y, model.subset_aam_heads[name].weight)


class BimodalLoss(nn.Module):
    """Loss of the bimodal baselines. m1 (face for F+V, upper body otherwise) also gets the triplet and unit-norm terms."""

    def __init__(self, m1, m2):
        super().__init__()
        self.m = (m1, m2)
        self.focal, self.con, self.tri, self.aam, self.aam_fused = FocalLoss(), ContrastiveLoss(0.2), TripletLoss(0.3), AAM(0.3, 32), AAM(0.35, 36)

    def forward(self, model, out, emb, x, y):
        L = self.focal(out["confidence_weighted_logits"], y) + self.focal(out["fusion_logits"], y)
        for k, m in enumerate(self.m):
            e = emb[m + "_embedding"]
            L = L + self.focal(out[m + "_logits"], y) + self.con(e, y) + self.aam(e, y, getattr(model, m + "_embed_classifier").weight)
            if k == 0:
                L = L + self.tri(e, y) + _unit_reg(e)
            if x[m].shape[1] == e.shape[1]:
                L = L + _preserve(x[m], e)
        fu = emb["fusion_embedding"]
        L = L + 0.5 * (self.con(fu, y) + self.aam_fused(fu, y, model.embed_classifier.weight))
        return L + _conf_reg([out[m + "_conf"] for m in self.m])
