#!/usr/bin/env python3
"""Converts the public encoder checkpoints to the files in weights/ (see README, section Encoders).
  python scripts/convert_encoders.py --voice model_ft.pt --magface magface_epoch_00025.pth --adaface adaface/model.safetensors
                                     --dfa dfa/model.safetensors --yolo yolov8n-face.pt --timesformer [--out weights]
Every option is independent; --timesformer downloads facebook/timesformer-base-finetuned-k600."""
import argparse, os, shutil
import torch
from safetensors.torch import load_file, save_file

ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
for k in ("voice", "magface", "adaface", "dfa", "yolo"):
    ap.add_argument("--" + k)
ap.add_argument("--timesformer", action="store_true"); ap.add_argument("--out", default="weights")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); dst = lambda f: os.path.join(a.out, f)


def write(sd, f):
    save_file({k: v.detach().clone().contiguous() for k, v in sd.items()}, dst(f)); print("wrote %s (%d tensors)" % (dst(f), len(sd)))


def strip(sd, prefix):
    return {k[len(prefix):] if k.startswith(prefix) else k: v for k, v in sd.items()}


if a.voice:
    sd = strip(torch.load(a.voice, map_location="cpu", weights_only=True), "module.")
    write({k: v for k, v in sd.items() if k.startswith(("front.", "pooling.", "bottleneck."))}, "voice_resnet293.safetensors")
if a.magface:
    sd = torch.load(a.magface, map_location="cpu", weights_only=False)["state_dict"]; out = {}
    for k, v in sd.items():
        for p in ("features.module.", "module.features."):
            if k.startswith(p):
                out[k[len(p):]] = v
    write(out, "magface_iresnet100.safetensors")
if a.adaface:
    write(strip(load_file(a.adaface), "model."), "adaface_ir101.safetensors")
if a.dfa:
    write(strip(load_file(a.dfa), "model."), "dfa_mobilenet.safetensors")
if a.yolo:
    shutil.copy(a.yolo, dst("yolov8n-face.pt"))
if a.timesformer:
    from transformers import TimesformerForVideoClassification
    TimesformerForVideoClassification.from_pretrained("facebook/timesformer-base-finetuned-k600").save_pretrained(dst("timesformer"))
