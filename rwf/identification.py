"""RWF-ID: reliability-weighted fusion for closed-set identification.

Experts are fixed linear probes, one per modality; for an utterance with availability mask a every available expert gives a log-posterior
l_m over the speakers. Reliability features per modality (5): max log-probability, normalised entropy, top-1 minus top-2 margin, log L2 norm
of the raw embedding, cross-modal agreement (mean over the other available modalities j of l_m[argmax l_j] - max l_m; 0 if m is alone).
They are standardised with clean statistics and multiplied by a_m. Gate input: [a_m, a_m r_m]_m and the log clip duration (6M + 1 values).
Nothing of an unavailable modality reaches the gate or the score.
Variants: softmax (the reported model), mixture, logistic. Master modality = argmax_m w_m."""
import copy, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

NF = 5


def expert_logp(Z, W, b):
    return Fn.log_softmax(Z @ W.t() + b, 1)


def base_feats(lp, raw_norm):
    K = lp.shape[1]
    top2 = lp.topk(2, 1).values
    ent = -(lp.exp() * lp).sum(1) / math.log(K)
    return torch.stack([top2[:, 0], ent, top2[:, 0] - top2[:, 1], torch.log(raw_norm.clamp_min(1e-6))], 1)


def agreement(lps, mask):
    M = len(lps)
    arg = [lp.argmax(1) for lp in lps]
    mx = [lp.max(1).values for lp in lps]
    out = []
    for m in range(M):
        num = torch.zeros_like(mx[m]); den = torch.zeros_like(mx[m])
        for j in range(M):
            if j == m:
                continue
            v = lps[m].gather(1, arg[j][:, None]).squeeze(1) - mx[m]
            num = num + mask[:, j] * v; den = den + mask[:, j]
        out.append(torch.where(den > 0, num / den.clamp_min(1.0), torch.zeros_like(num)))
    return torch.stack(out, 1)


def raw_feats(lps, bfs, mask):
    """lps: list of (n,K); bfs: list of (n,4) base feats -> (n, M, 5)."""
    A = agreement(lps, mask)
    return torch.cat([torch.stack(bfs, 1), A[:, :, None]], 2)


def gate_input(R, mask, logdur, fstats, mode):
    """R (n,M,5) raw features, mask (n,M) float, logdur (n,) or None. mode in full|mask|noagree|nomask|nocorr."""
    r = (R - fstats["mu"]) / fstats["sd"]
    if mode == "noagree":
        r = r.clone(); r[:, :, 4] = 0
    if mode == "mask":
        r = torch.zeros_like(r)
    r = r * mask[:, :, None]
    n, M = mask.shape
    cols = []
    for m in range(M):
        cols += [mask[:, m:m + 1], r[:, m]]
    if logdur is None or mode == "mask" or fstats.get("dur") is None:
        d = torch.zeros(n, 1)
    else:
        d = ((logdur - fstats["dur"][0]) / fstats["dur"][1])[:, None]
    cols.append(d)
    return torch.cat(cols, 1)


class SoftmaxGate(nn.Module):
    def __init__(s, M, h=32):
        super().__init__(); s.M = M
        s.net = nn.Sequential(nn.Linear(6 * M + 1, h), nn.GELU(), nn.Linear(h, M)); s.log_tau = nn.Parameter(torch.zeros(()))

    def weights(s, g, mask):
        z = s.net(g).masked_fill(mask == 0, -1e9)
        return torch.softmax(z, 1) * mask

    def fuse(s, lps, w, mask):
        return s.log_tau.exp() * sum(w[:, j:j + 1] * lps[j] for j in range(s.M))


class MixtureGate(SoftmaxGate):
    def __init__(s, M, h=32):
        super().__init__(M, h); s.log_T = nn.Parameter(torch.zeros(M))

    def fuse(s, lps, w, mask):
        terms = []
        for j in range(s.M):
            t = torch.log(w[:, j:j + 1].clamp_min(1e-12)) + Fn.log_softmax(lps[j] / s.log_T[j].exp(), 1)
            terms.append(torch.where(mask[:, j:j + 1] > 0, t, torch.full_like(t, -1e9)))
        return torch.logsumexp(torch.stack(terms, 0), 0)


class LogisticGate(nn.Module):
    """w_m = softplus(alpha_m . [r_m, logdur] + b_m) * a_m, own-modality features only. Init = equal weights 1."""
    def __init__(s, M):
        super().__init__(); s.M = M
        s.a = nn.Parameter(torch.zeros(M, NF + 1)); s.b = nn.Parameter(torch.full((M,), 0.5413))  # softplus(0.5413) = 1

    def weights(s, g, mask):
        cols = []
        for j in range(s.M):
            r = torch.cat([g[:, 6 * j + 1:6 * j + 6], g[:, -1:]], 1)
            cols.append(Fn.softplus((r * s.a[j]).sum(1) + s.b[j]))
        return torch.stack(cols, 1) * mask

    def fuse(s, lps, w, mask):
        return sum(w[:, j:j + 1] * lps[j] for j in range(s.M))


VARIANTS = {"softmax": SoftmaxGate, "mixture": MixtureGate, "logistic": LogisticGate}


def n_params(m):
    return int(sum(p.numel() for p in m.parameters()))


def corrupt(Z, gen, p_corr=0.3):
    """Per sample with prob p_corr: half Gaussian noise in z-space (sigma ~ U(0.5, 3)), half feature dropout (a fraction
    U(0.3, 0.9) of the dims set to 0 = the train mean)."""
    n, d = Z.shape
    hit = torch.rand(n, generator=gen) < p_corr
    kind = torch.rand(n, generator=gen) < 0.5
    sig = 0.5 + 2.5 * torch.rand(n, 1, generator=gen)
    r = 0.3 + 0.6 * torch.rand(n, 1, generator=gen)
    noise = torch.randn(n, d, generator=gen) * sig
    drop = (torch.rand(n, d, generator=gen) < r).float()
    out = torch.where((hit & kind)[:, None], Z + noise, Z)
    return torch.where((hit & ~kind)[:, None], Z * (1 - drop), out)


class Experts:
    """Fixed probes. P: list of (W, b); ZS: list of (mu, sd) torch tensors of the raw embedding (train statistics)."""
    def __init__(s, P, ZS):
        s.P, s.ZS = P, ZS

    def __call__(s, Zs):
        lps, bfs = [], []
        for (W, b), (mu, sd), z in zip(s.P, s.ZS, Zs):
            lp = expert_logp(z, W, b); raw = z * sd + mu
            lps.append(lp); bfs.append(base_feats(lp, raw.norm(dim=1)))
        return lps, bfs


def score(gate, fstats, mode, lps, bfs, mask, logdur):
    R = raw_feats(lps, bfs, mask)
    g = gate_input(R, mask, logdur, fstats, mode)
    w = gate.weights(g, mask)
    return gate.fuse(lps, w, mask), w


def train_gate(Zva, Y, isA, experts, pats, logdur, variant, abl, seed, log=print, max_ep=100, patience=8, bs=256):
    """Zva: list of (n,d_m) z-scored validation embeddings; Y (n,); isA (n,) bool (gate fitting, the rest is for early stopping); pats (P,M) float tensor of the availability
    patterns; logdur (n,) or None. abl in full|mask|nomask|nocorr|noagree. Returns gate state, fstats, val_B record."""
    M = len(Zva); vA = np.where(isA)[0]; vB = np.where(~isA)[0]
    mode = abl if abl in ("mask", "noagree") else "full"
    with torch.no_grad():
        lpsC, bfsC = experts(Zva)
        ones = torch.ones(len(Y), M)
        RC = raw_feats(lpsC, bfsC, ones)
    fstats = {"mu": RC[vA].mean(0), "sd": RC[vA].std(0) + 1e-6,
              "dur": None if logdur is None else (logdur[vA].mean(), logdur[vA].std() + 1e-6)}
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(1000 + seed)
    gate = VARIANTS[variant](M)
    opt = torch.optim.AdamW(gate.parameters(), lr=3e-3, weight_decay=1e-4)
    LD = (lambda ix: None) if logdur is None else (lambda ix: logdur[ix])

    def evalB():
        out = {}
        with torch.no_grad():
            for i in range(len(pats)):
                mask = pats[i].expand(len(vB), M).contiguous()
                sc, w = score(gate, fstats, mode, [l[vB] for l in lpsC], [b[vB] for b in bfsC], mask, LD(vB))
                out[i] = {"top1": 100 * (sc.argmax(1) == Y[vB]).float().mean().item(), "mean_w": w.mean(0).tolist(),
                          "master_share": [float((w.argmax(1) == j).float().mean()) for j in range(M)]}
        return out

    best, bst, pc, hist, bres = -1.0, None, 0, [], None
    for ep in range(max_ep):
        gate.train(); perm = vA[torch.randperm(len(vA), generator=gen).numpy()]
        for k in range(0, len(perm), bs):
            b = perm[k:k + bs]; n = len(b)
            mask = pats[torch.randint(0, len(pats), (n,), generator=gen)] if abl != "nomask" else torch.ones(n, M)
            with torch.no_grad():
                Zb = [z[b] if abl == "nocorr" else corrupt(z[b], gen) for z in Zva]
                lps, bfs = experts(Zb)
            sc, w = score(gate, fstats, mode, lps, bfs, mask, LD(b))
            loss = Fn.cross_entropy(sc, Y[b])
            opt.zero_grad(); loss.backward(); opt.step()
        gate.eval(); r = evalB(); m7 = float(np.mean([r[i]["top1"] for i in r]))
        hist.append(round(m7, 4))
        if m7 > best + 1e-9:
            best, bst, pc, bres = m7, copy.deepcopy(gate.state_dict()), 0, r
        else:
            pc += 1
            if pc >= patience:
                break
    gate.load_state_dict(bst); gate.eval()
    log("gate", variant, abl, "seed", seed, "valB mean", round(best, 3), "epochs", len(hist), "best", int(np.argmax(hist)) + 1)
    return gate, fstats, mode, {"valB_mean": round(best, 4), "valB": bres, "hist": hist, "epochs": len(hist),
                                "best_epoch": int(np.argmax(hist)) + 1, "n_params": n_params(gate), "valA_n": int(len(vA)), "valB_n": int(len(vB))}
