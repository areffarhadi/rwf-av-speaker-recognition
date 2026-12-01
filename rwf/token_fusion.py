"""RWF-Att: modality-token attention fusion (siamese, symmetric in enrollment and test)."""
import torch
import torch.nn as nn


class Block(nn.Module):
    """Pre-LN attention block; ctx=None -> self-attention, else queries x attend to ctx."""

    def __init__(self, d, h, ff, p):
        super().__init__()
        self.ln1 = nn.LayerNorm(d); self.lnc = nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, h, dropout=p, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(p), nn.Linear(ff, d))
        self.drop = nn.Dropout(p)

    def forward(self, x, pad, ctx=None):
        q = self.ln1(x)
        kv = q if ctx is None else self.lnc(ctx)
        a, _ = self.att(q, kv, kv, key_padding_mask=pad, need_weights=False)
        x = x + self.drop(a)
        return x + self.drop(self.ff(self.ln2(x)))


class TokenFusion(nn.Module):
    def __init__(self, fdims, a, b, emb_dims=(512, 256, 128), d=64, heads=4, ff=128, n_self=1, n_cross=1, n_pair=1, p=0.1,
                 use_emb=True, use_res=True, n_scores=2):
        super().__init__()
        self.use_emb, self.use_res, self.fdims = use_emb, use_res, list(fdims)
        self.inp = nn.ModuleList([nn.Linear(D, d, bias=False) for D in emb_dims]) if use_emb else None
        self.finp = nn.ModuleList([nn.Linear(F, d) if F > 0 else None for F in fdims])
        self.mtype = nn.Parameter(torch.randn(3, d) * 0.02)
        self.ln0 = nn.LayerNorm(d)
        self.selfb = nn.ModuleList([Block(d, heads, ff, p) for _ in range(n_self)])
        self.crossb = nn.ModuleList([Block(d, heads, ff, p) for _ in range(n_cross)])
        self.pair_in = nn.Sequential(nn.Linear(3 * d + n_scores, d), nn.GELU(), nn.Linear(d, d))
        self.pairb = nn.ModuleList([Block(d, heads, ff, p) for _ in range(n_pair)])
        self.ln_out = nn.LayerNorm(d)
        self.out = nn.Linear(d, 2)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.u = nn.Parameter(torch.zeros(7, 3)); self.beta = nn.Parameter(torch.zeros(7))
        self.register_buffer("a", torch.as_tensor(a, dtype=torch.float32))  # (3, n_scores)
        self.register_buffer("b", torch.as_tensor(b, dtype=torch.float32))  # (3,)

    def tokens(self, es, rs):
        t = []
        for m in range(3):
            x = self.mtype[m].expand(es[m].shape[0], -1)
            if self.use_emb:
                x = x + self.inp[m](es[m])
            if self.finp[m] is not None:
                x = x + self.finp[m](rs[m])
            t.append(x)
        return self.ln0(torch.stack(t, 1))

    def forward(self, eE, eT, rE, rT, used, sub, S):
        pad = ~used
        hE, hT = self.tokens(eE, rE), self.tokens(eT, rT)
        for blk in self.selfb:
            hE, hT = blk(hE, pad), blk(hT, pad)
        for blk in self.crossb:
            hE, hT = blk(hE, pad, hT), blk(hT, pad, hE)
        P = self.pair_in(torch.cat([hE + hT, hE * hT, (hE - hT).abs(), S], -1))
        for blk in self.pairb:
            P = blk(P, pad)
        o = self.out(self.ln_out(P))
        l = (self.u[sub] + o[..., 0]).clamp(-15, 15)
        v = (self.a[None] * S).sum(-1) + self.b[None]
        if self.use_res:
            v = v + o[..., 1]
        g = torch.exp(l) * used.float()
        score = (g * v).sum(1) + self.beta[sub]
        w = torch.softmax(l.masked_fill(pad, -1e9), 1)
        return score, w

    def run(self, d):
        return self(d["eE"], d["eT"], d["rE"], d["rT"], d["used"], d["sub"], d["S"])
