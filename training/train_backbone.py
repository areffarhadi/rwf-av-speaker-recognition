#!/usr/bin/env python3
"""Trimodal backbone on frozen encoder embeddings (verification).

  python training/train_backbone.py --manifest split/backbone_train.csv --emb emb --select split/dev_select.txt --seed 1 --out weights

Every batch uses one of the seven modality subsets drawn uniformly; absent modalities are passed as None, as at test time. The loss is the
multi-task loss of the present modalities plus an AAM loss on the embedding that is scored for that subset. 5 epochs, AdamW 1e-4, batch 64.
The epoch with the lowest mean unimodal EER on the held-out select speakers is kept -> OUT/backbone_seed<SEED>.safetensors"""
import argparse, json, os
import numpy as np
import torch
from common import DevSelect, load_train, mixup, save, seed_all, warmup_cosine
from rwf.backbone import TrimodalSpeakerClassifier
from rwf.losses import TrimodalSubsetLoss

SUBSETS = [("F", ("face",), "face_embedding"), ("V", ("voice",), "voice_embedding"), ("G", ("gesture",), "gesture_embedding"),
           ("FV", ("face", "voice"), "face_voice_embedding"), ("FG", ("face", "gesture"), "face_gesture_embedding"),
           ("VG", ("voice", "gesture"), "voice_gesture_embedding"), ("FVG", ("face", "voice", "gesture"), "trimodal_embedding")]
MODS = ("face", "voice", "gesture")


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--manifest", required=True); ap.add_argument("--emb", required=True); ap.add_argument("--select", required=True)
    ap.add_argument("--out", default="weights"); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=64); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(); seed_all(a.seed)
    X, y, n_spk = load_train(a.manifest, a.emb, MODS, a.device); n = len(y)
    select = DevSelect(a.select, a.emb, MODS, a.device)
    model = TrimodalSpeakerClassifier(n_spk, gesture_input_dim=X["gesture"].shape[1], subset_heads=True).to(a.device)
    crit = TrimodalSubsetLoss(); opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-5)
    steps = (n + a.batch - 1) // a.batch; sched = warmup_cosine(opt, 2 * steps, a.epochs * steps)
    path = os.path.join(a.out, "backbone_seed%d.safetensors" % a.seed); best, hist = float("inf"), []
    for ep in range(1, a.epochs + 1):
        model.train(); tot = 0.0; perm = torch.randperm(n, device=a.device)
        for s in range(0, n, a.batch):
            j = perm[s:s + a.batch]
            if len(j) < 2:
                continue  # batch normalisation needs two samples
            name, mods, key = SUBSETS[int(torch.randint(0, 7, (1,)))]
            x = {m: X[m][j] + 0.05 * torch.randn_like(X[m][j]) for m in mods}
            if "face" in x:
                x["face"] = mixup(x["face"])
            kw = {m + "_in": x.get(m) for m in MODS}
            out, emb = model.forward_subset(**kw), model.extract_embeddings(**kw)
            loss = crit(model, out, emb, x, y[j]) + crit.subset_term(model, name, emb[key], y[j])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); tot += float(loss)
        sel, eer = select(model); hist.append({"epoch": ep, "loss": tot / steps, "select_mean_unimodal_eer": sel, "select_eer": eer})
        print("epoch %d loss %.3f  select mean unimodal EER %.3f %%  %s" % (ep, tot / steps, sel, {k: round(v, 2) for k, v in eer.items()}), flush=True)
        if sel < best:
            best = sel; save(model, path, epoch=ep, seed=a.seed)
    json.dump(hist, open(path.replace(".safetensors", "_history.json"), "w"), indent=1)
    print("saved %s (epoch %d)" % (path, 1 + int(np.argmin([h["select_mean_unimodal_eer"] for h in hist]))))


if __name__ == "__main__":
    main()
