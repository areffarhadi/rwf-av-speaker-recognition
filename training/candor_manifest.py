#!/usr/bin/env python3
"""Manifest of CANDOR segments stored as ROOT/<speaker>/<clip>.mp4 and <clip>.wav (one speaker per clip). The first five characters of
the clip name identify the conversation and are used as the session id.
  python training/candor_manifest.py --root CANDOR_RF --out candor.csv [--split-file split.txt]
--split-file: optional lines 'split_id speaker/clip.wav' (1 train, 2 validation, 3 test) -> column 'split'; other clips are left out."""
import argparse, csv, os, sys

ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
ap.add_argument("--root", required=True); ap.add_argument("--out", required=True); ap.add_argument("--split-file", default=None)
a = ap.parse_args()
split = None
if a.split_file:
    split = {os.path.splitext(p[1])[0]: p[0] for p in (l.split() for l in open(a.split_file)) if len(p) == 2}
rows = []
for spk in sorted(os.listdir(a.root)):
    d = os.path.join(a.root, spk)
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        clip, ext = os.path.splitext(f); utt = "%s/%s" % (spk, clip)
        if ext == ".mp4" and (split is None or utt in split):
            wav = utt + ".wav" if os.path.exists(os.path.join(d, clip + ".wav")) else ""
            rows.append([utt, spk, utt + ".mp4", wav, clip[:5], split[utt] if split else ""])
if not rows:
    sys.exit("no <speaker>/<clip>.mp4 found under %s" % a.root)
with open(a.out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["utt", "speaker", "video", "audio", "session", "split"]); w.writerows(rows)
print("%d utterances of %d speakers -> %s" % (len(rows), len({r[1] for r in rows}), a.out))
