"""Reading manifests, trial lists and embedding folders.

manifest.csv   utt,speaker,video[,audio,face_video,face_image,body_video,session,split]
trials.txt     label enroll_utt test_utt      (1 = same speaker, 0 = different speakers), plain text or .gz
embeddings     <emb>/{face,voice,gesture}/<utt>.npy and <emb>/quality/<utt>.json, as written by inference/extract.py"""
import csv, gzip, json, os, sys
import numpy as np
from .fusion import DIM, MODS

EXT = (".wav", ".npy", ".mp4", ".flac")
META = ("dur_s", "speech_dur_s", "energy_snr_db", "wada_snr_db", "video_s")


def read_manifest(path):
    rows = list(csv.DictReader(open(path, newline="")))
    if len({r["utt"] for r in rows}) != len(rows):
        sys.exit("duplicate utterance ids in %s" % path)
    return rows


def read_trials(path, known):
    """-> labels (n,), enroll ids, test ids. A file extension that is not part of the manifest id is dropped."""
    nm = lambda u: u if u in known else next((u[:-len(e)] for e in EXT if u.endswith(e)), u)
    L, E, T = [], [], []
    for k, line in enumerate(gzip.open(path, "rt") if path.endswith(".gz") else open(path)):
        x = line.split()
        if not x:
            continue
        if len(x) != 3 or x[0] not in ("0", "1"):
            sys.exit("bad trial line %d in %s: %r (expected: label enroll test)" % (k + 1, path, line.strip()))
        L.append(int(x[0])); E.append(nm(x[1])); T.append(nm(x[2]))
    miss = sorted((set(E) | set(T)) - set(known))
    if miss:
        sys.exit("%d utterances of %s are not in the manifest, e.g. %s" % (len(miss), path, miss[:5]))
    return np.array(L), E, T


def load_vec(path, d):
    """One embedding, NaN if it is missing, has another size or is not finite."""
    if not os.path.exists(path):
        return np.full(d, np.nan, np.float32)
    x = np.load(path).astype(np.float32).squeeze(); x = x.mean(0) if x.ndim == 2 else x
    return x if x.shape == (d,) and np.isfinite(x).all() else np.full(d, np.nan, np.float32)


def load_embeddings(emb, utts, mods=MODS):
    """dict modality -> (n,d) float32 with NaN rows for missing embeddings."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(16) as ex:
        return {m: np.stack(list(ex.map(lambda u: load_vec(os.path.join(emb, m, u + ".npy"), DIM[m]), utts))) for m in mods}


def load_meta(paths):
    q = [json.load(open(p)) if os.path.exists(p) else {} for p in paths]
    return {k: np.array([float(d[k]) if d.get(k) is not None else np.nan for d in q]) for k in META}
