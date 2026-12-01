#!/usr/bin/env python3
"""Step 1: raw media -> embeddings + quality features (resumable; finished files are skipped).

  python inference/extract.py --manifest manifest.csv --out emb [--device cuda] [--root /data/mydataset] [--only face,voice,gesture]
                    [--shard 0/1]   (run several processes with --shard 0/4 ... 3/4 to use several GPUs)

manifest.csv (header required):
  utt,speaker,video[,audio][,face_video][,face_image][,body_video]
    utt      unique id, used in the trial list (may contain '/')
    speaker  speaker id (used for the bootstrap confidence intervals)
    video    the clip: source of face, upper body and, if 'audio' is empty, of the voice
    audio / face_video / face_image / body_video   optional per-modality overrides (e.g. a person-cropped body clip)
  Empty cells or unreadable files simply make that modality missing for the utterance.

Output: <out>/{face,voice,gesture}/<utt>.npy, <out>/quality/<utt>.json, <out>/failures_<shard>.tsv"""
import argparse, csv, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
import numpy as np
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
ap.add_argument("--manifest", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--root", default="", help="prefix for relative media paths")
ap.add_argument("--device", default=None); ap.add_argument("--only", default="face,voice,gesture")
ap.add_argument("--shard", default="0/1"); ap.add_argument("--readers", type=int, default=4, help="decoding threads")
a = ap.parse_args()

import torch
from rwf import encoders as E, quality as Q
dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
mods = [m.strip() for m in a.only.split(",")]; sh, ns = map(int, a.shard.split("/"))


def save(p, x):
    os.makedirs(os.path.dirname(p), exist_ok=True); t = p + ".tmp%d.npy" % os.getpid(); np.save(t, x); os.replace(t, p)


def read_json(p):
    return json.load(open(p)) if os.path.exists(p) else {}


def main():
    rows = list(csv.DictReader(open(a.manifest, newline="")))
    ids = [r["utt"] for r in rows]
    assert len(set(ids)) == len(ids), "duplicate utt ids in the manifest"
    assert not any(os.path.isabs(u) or ".." in u.split("/") for u in ids), "utt ids must be relative names"
    rows = rows[sh::ns]
    g = lambda r, *ks: next((os.path.join(a.root, r[k].strip()) for k in ks if (r.get(k) or "").strip()), None)
    os.makedirs(a.out, exist_ok=True)
    fail = open(os.path.join(a.out, "failures_%d.tsv" % sh), "a")
    enc = {}
    def encoder(m):
        if m not in enc:
            enc[m] = {"voice": E.VoiceEncoder, "face": E.FaceEncoder, "gesture": E.BodyEncoder}[m](dev)
        return enc[m]
    path = lambda m, u: os.path.join(a.out, m, u + ".npy")
    qpath = lambda u: os.path.join(a.out, "quality", u + ".json")

    def prep(r):
        """CPU part in threads: audio decode + voice quality, body frames."""
        u = r["utt"]; d = {"row": r, "err": []}; q0 = read_json(qpath(u))  # an embedding without its quality entry is redone
        if "voice" in mods and not (os.path.exists(path("voice", u)) and "dur_s" in q0):
            src = g(r, "audio", "video")
            if src:
                try:
                    w = E.load_audio_16k(src)
                    if w.numel() == 0:
                        raise ValueError("empty audio")
                    d["wav"] = w; d["vq"] = Q.voice_quality(w.numpy())
                except Exception as ex:
                    d["err"].append(("voice", repr(ex)))
        if "gesture" in mods and not (os.path.exists(path("gesture", u)) and "video_s" in q0):
            src = g(r, "body_video", "video")
            if src:
                try:
                    d["frames"] = E.read_video16(src); d["video_s"] = E.probe_duration(src)
                except Exception as ex:
                    d["err"].append(("gesture", repr(ex)))
        return d

    t0 = time.time(); nf = 0
    with ThreadPoolExecutor(a.readers) as pool:
        futs = []; it = iter(rows); done = 0
        for r in it:
            futs.append(pool.submit(prep, r))
            if len(futs) >= 2 * a.readers:
                break
        while futs:
            d = futs.pop(0).result(); r = d["row"]; u = r["utt"]
            nxt = next(it, None)
            if nxt is not None:
                futs.append(pool.submit(prep, nxt))
            q = read_json(qpath(u)); errs = d["err"]
            def run(m, fn):
                try:
                    e = fn()
                    if not np.isfinite(e).all():
                        raise ValueError("non-finite embedding")
                    save(path(m, u), e); return True
                except Exception as ex:
                    errs.append((m, repr(ex))); return False
            if "wav" in d and run("voice", lambda: encoder("voice")(d["wav"])):
                q.update(d["vq"])
            if "frames" in d and run("gesture", lambda: encoder("gesture")(d["frames"])):
                q["video_s"] = d["video_s"]
            if "face" in mods and not os.path.exists(path("face", u)):
                v, im = g(r, "face_video", "video"), g(r, "face_image")
                if im:
                    run("face", lambda: encoder("face").from_image(im))
                elif v:
                    run("face", lambda: encoder("face")(v))
            if q:
                os.makedirs(os.path.dirname(qpath(u)), exist_ok=True); json.dump(q, open(qpath(u), "w"))
            for m, x in errs:
                fail.write("%s\t%s\t%s\n" % (u, m, x.replace("\n", " ")[:300])); fail.flush(); nf += 1
            done += 1
            if done % 50 == 0 or done == len(rows):
                print("%d/%d  %.1f utt/s  failures %d" % (done, len(rows), done / (time.time() - t0), nf), flush=True)
    for m in mods:
        print(m, sum(os.path.exists(path(m, r["utt"])) for r in rows), "of", len(rows), "utterances have an embedding")


if __name__ == "__main__":
    main()
