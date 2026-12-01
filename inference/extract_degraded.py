#!/usr/bin/env python3
"""Step 1b: degraded embeddings (resumable).

  test protocol (evaluation: clean enrollment, only the test side of the trial list is degraded)
    python inference/extract_degraded.py --manifest manifest.csv --trials trials.txt --emb out/emb --out out/emb_deg --musan /data/musan
  dev protocol (fitting the fusion: every utterance of the dev lists, other noise recordings than at test)
    python inference/extract_degraded.py --protocol dev --manifest manifest.csv --trials dev_fit.txt dev_select.txt --emb emb --out emb_dev_deg
                                         --noise-dir /data/audioset_nonspeech --babble-manifest backbone_train.csv

Run extract.py first (--emb is only used to check that the clean embedding is reproduced). Without noise recordings the voice conditions are skipped.
Output: <out>/<condition>/<utt>.npy and <out>/quality/<voice condition>/<utt>.json. Conditions: see rwf/degrade.py."""
import argparse, csv, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
import numpy as np
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
ap.add_argument("--manifest", required=True); ap.add_argument("--trials", required=True, nargs="+"); ap.add_argument("--emb", required=True)
ap.add_argument("--protocol", default="test", choices=["test", "dev"])
ap.add_argument("--noise-dir", default=None, help="dev protocol: folder with 16 kHz noise wav files")
ap.add_argument("--babble-manifest", default=None, help="dev protocol: manifest of the training speakers used as babble talkers (audio column)")
ap.add_argument("--out", required=True); ap.add_argument("--musan", default=None); ap.add_argument("--root", default="")
ap.add_argument("--device", default=None); ap.add_argument("--only", default="face,voice,gesture")
ap.add_argument("--shard", default="0/1"); ap.add_argument("--readers", type=int, default=4)
a = ap.parse_args()

import torch
from rwf import encoders as E, quality as Q, degrade as D
dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
mods = [m.strip() for m in a.only.split(",")]; sh, ns = map(int, a.shard.split("/"))
CONDS = D.PROTOCOLS[a.protocol]
if "voice" in mods and not (a.musan if a.protocol == "test" else a.noise_dir and a.babble_manifest):
    print("NOTE: no noise recordings given (%s), the voice conditions are skipped" % ("--musan" if a.protocol == "test" else "--noise-dir, --babble-manifest")); mods.remove("voice")


def make_noise():
    if a.protocol == "test":
        return D.Musan(a.musan)
    talk = {}
    for r in csv.DictReader(open(a.babble_manifest, newline="")):
        if (r.get("audio") or "").endswith(".wav"):
            talk.setdefault(r["speaker"], []).append(os.path.join(a.root, r["audio"]))
    return D.DevNoise(a.noise_dir, talk)


noise = make_noise() if "voice" in mods else None


def save(p, x):
    os.makedirs(os.path.dirname(p), exist_ok=True); t = p + ".tmp%d.npy" % os.getpid(); np.save(t, x); os.replace(t, p)


path = lambda c, u: os.path.join(a.out, c, u + ".npy")
qpath = lambda c, u: os.path.join(a.out, "quality", c, u + ".json")
marker = lambda m, u: os.path.join(a.out, "done", m, u)          # an utterance is finished for modality m (also if a condition is undefined)


def mark(m, u):
    os.makedirs(os.path.dirname(marker(m, u)), exist_ok=True); open(marker(m, u), "w").close()


def main():
    rows = {r["utt"]: r for r in csv.DictReader(open(a.manifest, newline=""))}
    def norm(u):
        return u if u in rows else next((u[:-len(e)] for e in (".wav", ".npy", ".mp4", ".flac") if u.endswith(e) and u[:-len(e)] in rows), u)
    cols = (2,) if a.protocol == "test" else (1, 2)  # test: only the test side is degraded
    test = sorted({norm(l.split()[c]) for f in a.trials for l in open(f) if l.split() for c in cols})
    miss = [u for u in test if u not in rows]
    if miss:
        sys.exit("%d utterances are not in the manifest, e.g. %s" % (len(miss), miss[:3]))
    todo = [rows[u] for u in test][sh::ns]
    g = lambda r, *ks: next((os.path.join(a.root, r[k].strip()) for k in ks if (r.get(k) or "").strip()), None)
    os.makedirs(a.out, exist_ok=True)
    fail = open(os.path.join(a.out, "failures_%d.tsv" % sh), "a"); enc = {}; low = {m: [] for m in mods}; nchk = {m: 0 for m in mods}
    def encoder(m):
        if m not in enc:
            enc[m] = {"voice": E.VoiceEncoder, "face": E.FaceEncoder, "gesture": E.BodyEncoder}[m](dev)
        return enc[m]
    need = lambda m, u: m in mods and not os.path.exists(marker(m, u)) and os.path.exists(os.path.join(a.emb, m, u + ".npy"))

    def prep(r):
        u = r["utt"]; d = {"row": r, "err": []}
        if need("voice", u):
            try:
                w = E.load_audio_16k(g(r, "audio", "video")); dg = noise.degrade(u, w.numpy())
                d["voice"] = {c: (x, Q.voice_quality(x)) for c, x in dg.items()}; d["clean_wav"] = w
            except Exception as ex:
                d["err"].append(("voice", repr(ex)))
        if need("gesture", u):
            try:
                d["frames"] = E.read_video16(g(r, "body_video", "video"))
            except Exception as ex:
                d["err"].append(("gesture", repr(ex)))
        return d

    def check(m, u, e):
        c = np.load(os.path.join(a.emb, m, u + ".npy")).ravel(); nchk[m] += 1
        cs = float(c @ e / np.linalg.norm(c) / np.linalg.norm(e))
        if cs < 0.999:
            low[m].append((u, cs))

    t0 = time.time(); done = 0; it = iter(todo)
    with ThreadPoolExecutor(a.readers) as pool:
        futs = [pool.submit(prep, r) for _, r in zip(range(2 * a.readers), it)]
        while futs:
            d = futs.pop(0).result(); r = d["row"]; u = r["utt"]; nxt = next(it, None)
            if nxt is not None:
                futs.append(pool.submit(prep, nxt))
            try:
                if "voice" in d:
                    if nchk["voice"] < 20:
                        check("voice", u, encoder("voice")(d["clean_wav"]))
                    for c, (x, q) in d["voice"].items():
                        e = encoder("voice")(torch.from_numpy(x))
                        os.makedirs(os.path.dirname(qpath(c, u)), exist_ok=True); json.dump(q, open(qpath(c, u), "w")); save(path(c, u), e)
                    mark("voice", u)
            except Exception as ex:
                d["err"].append(("voice", repr(ex)))
            try:
                if "frames" in d:
                    if nchk["gesture"] < 20:
                        check("gesture", u, encoder("gesture")(d["frames"]))
                    for c in CONDS["gesture"]:
                        save(path(c, u), encoder("gesture")(D.body_frames(d["frames"], c)))
                    mark("gesture", u)
            except Exception as ex:
                d["err"].append(("gesture", repr(ex)))
            try:
                if need("face", u):
                    fe = encoder("face"); im, v = g(r, "face_image"), g(r, "face_video", "video")
                    if im:
                        import cv2
                        cr, fps = fe._detect([cv2.imread(im)], 0.001, 0.3), 25.0
                    else:
                        cr, fps = fe.crops(v)
                    if not cr:
                        raise ValueError("no face found")
                    o = D.face_embeddings(fe, fe.best_crop(cr, fps), CONDS["face"]); check("face", u, o["clean"])
                    for c in CONDS["face"]:
                        save(path(c, u), o[c])
                    mark("face", u)
            except Exception as ex:
                d["err"].append(("face", repr(ex)))
            for m, x in d["err"]:
                fail.write("%s\t%s\t%s\n" % (u, m, x.replace("\n", " ")[:300])); fail.flush()
            done += 1
            if done % 50 == 0 or done == len(todo):
                print("%d/%d utterances  %.2f/s" % (done, len(todo), done / (time.time() - t0)), flush=True)
    for m in mods:
        print("%s: clean embedding re-checked on %d utterances, %d differ (cosine < 0.999)%s" % (m, nchk[m], len(low[m]), "  e.g. %s" % low[m][:3] if low[m] else ""))
        for c in CONDS[m]:
            print("  %-20s %d of %d" % (c, sum(os.path.exists(path(c, r["utt"])) for r in todo), len(todo)))


if __name__ == "__main__":
    main()
