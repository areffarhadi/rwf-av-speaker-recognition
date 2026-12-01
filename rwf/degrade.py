"""Degradations. Two protocols:
  test  the paper's evaluation conditions: clean enrollment, degraded test utterance, voice noise and babble from MUSAN
  dev   the conditions used to fit and select the fusion on held-out development speakers, with other noise recordings than at test
Operations
  voice       noise or babble at a given SNR, added to the 16 kHz waveform before peak normalisation
  face        on the aligned 112x112 crop (recogniser input): Gaussian blur, down/up-sampling, black lower part, blur + down
  upper body  on the 16 decoded frames at native resolution, before the model transform: down-sampling or Gaussian blur
Condition names: voice_snr<dB>, voice_babble_snr<dB>, face_blur<sigma>, face_down<pixels>, face_occl<percent>, face_combo,
gesture_down<factor>, gesture_blur<sigma>."""
import hashlib, os
import numpy as np

TEST = {"voice": ["voice_snr10", "voice_snr0", "voice_babble_snr10", "voice_babble_snr0"],
        "face": ["face_blur4", "face_down28", "face_occl50", "face_blur8", "face_blur12", "face_down14", "face_down10", "face_occl70", "face_combo"],
        "gesture": ["gesture_down4", "gesture_blur4", "gesture_down8", "gesture_blur8", "gesture_down16", "gesture_blur16"]}
DEV = {"voice": ["voice_snr20", "voice_snr10", "voice_snr5", "voice_snr0", "voice_babble_snr20", "voice_babble_snr10", "voice_babble_snr5", "voice_babble_snr0"],
       "face": ["face_blur2", "face_blur4", "face_blur6", "face_down56", "face_down28", "face_down14", "face_occl30", "face_occl50", "face_occl70"],
       "gesture": ["gesture_down4", "gesture_blur4"]}
PROTOCOLS = {"test": TEST, "dev": DEV}
CONDS = TEST
BASE_SEED = 20261022


# ------------------------------------------------------------------ face
def _gblur(img, s):
    import cv2
    k = int(8 * s + 1)
    return cv2.GaussianBlur(img, (k, k), sigmaX=s, sigmaY=s, borderType=cv2.BORDER_REFLECT_101)


def _downup(img, p):
    import cv2
    return cv2.resize(cv2.resize(img, (p, p), interpolation=cv2.INTER_AREA), (112, 112), interpolation=cv2.INTER_CUBIC)


def _occlude(img, percent):
    o = img.copy(); o[112 - int(round(percent / 100.0 * 112)):, :, :] = 0.0
    return o


def degrade_face(img, cond):
    """img: aligned (112,112,3) float32 RGB in [0,1]."""
    k = cond[len("face_"):]
    if k == "combo":
        return _downup(_gblur(img, 6), 14)
    for name, f in (("blur", _gblur), ("down", _downup), ("occl", _occlude)):
        if k.startswith(name):
            return f(img, int(k[len(name):]))
    raise ValueError(cond)


def face_embeddings(fe, pil, conds):
    """fe: encoders.FaceEncoder, pil: best face crop. -> dict: 'clean' and every condition, (512,) float32."""
    import torch
    if pil.size != (112, 112):
        pil = pil.resize((112, 112))
    with torch.no_grad():
        xs = fe.dfa(fe.tf(pil)[None].to(fe.dev))[0]
        img = ((xs[0].permute(1, 2, 0).float().cpu().numpy() + 1.0) / 2.0).astype(np.float32)
        out = {"clean": fe.ada(xs).cpu().numpy()[0].astype(np.float32)}
        for c in conds:
            d = np.ascontiguousarray(np.clip(degrade_face(img, c), 0, 1) * 2.0 - 1.0).astype(np.float32)
            out[c] = fe.ada(torch.from_numpy(d).permute(2, 0, 1)[None].contiguous().to(fe.dev)).cpu().numpy()[0].astype(np.float32)
    return out


# ------------------------------------------------------------------ upper body
def body_frames(fr, cond):
    """fr: (16,H,W,3) uint8 RGB."""
    import cv2
    _, h, w, _ = fr.shape
    if cond.startswith("gesture_down"):
        k = int(cond[len("gesture_down"):])
        return np.stack([cv2.resize(f, (max(1, w // k), max(1, h // k)), interpolation=cv2.INTER_AREA) for f in fr])
    s = int(cond[len("gesture_blur"):]); k = 8 * s + 1
    return np.stack([cv2.GaussianBlur(f, (k, k), sigmaX=s, sigmaY=s, borderType=cv2.BORDER_REFLECT_101) for f in fr])


# ------------------------------------------------------------------ voice
def _wavs(root):
    out = []
    for r, _, fs in os.walk(root):
        out += [os.path.join(r, f) for f in fs if f.endswith(".wav")]
    return sorted(out)


def _rng(utt, kind):  # depends only on the utterance id, so the noise does not depend on order or number of processes
    return np.random.default_rng((BASE_SEED + int(hashlib.md5(("%s|%s" % (utt, kind)).encode()).hexdigest()[:8], 16)) % (2 ** 32))


def _read(path, **kw):
    import soundfile as sf
    x, sr = sf.read(path, dtype="float64", always_2d=True, **kw)
    assert sr == 16000, "%s: noise must be sampled at 16 kHz, found %d" % (path, sr)
    return x.mean(1)


def _segment(path, L, rng):
    """L samples from a random position; a shorter file is repeated."""
    import soundfile as sf
    n = sf.info(path).frames
    if n >= L:
        return _read(path, start=int(rng.integers(0, n - L + 1)), frames=L)[:L]
    rng.integers(0, n)  # keeps the random stream independent of the file length
    x = _read(path)
    return np.take(x, np.arange(L) % len(x))


def _unit(x):
    r = np.sqrt(np.mean(x ** 2))
    return x / r if r > 0 else x


class _VoiceNoise:
    snrs = ()

    def noise(self, utt, L):
        raise NotImplementedError

    def babble(self, utt, L):
        raise NotImplementedError

    def degrade(self, utt, wav):
        """wav: (T,) float32 at 16 kHz -> dict condition -> (T,) float32 (a condition is absent if signal or noise is silent)."""
        s = np.asarray(wav, np.float64); L = len(s); ps = float(np.mean(s ** 2)); out = {}
        if ps <= 0:
            return out
        for tag, nz in (("voice", self.noise(utt, L)), ("voice_babble", self.babble(utt, L))):
            pn = float(np.mean(nz ** 2))
            if pn <= 0:
                continue
            for snr in self.snrs:
                out["%s_snr%d" % (tag, snr)] = (s + np.sqrt(ps / (pn * 10 ** (snr / 10))) * nz).astype(np.float32)
        return out


class Musan(_VoiceNoise):
    """Test protocol: one MUSAN noise file, or babble of 3-5 MUSAN speech recordings."""
    snrs = (10, 0)

    def __init__(self, root):
        self.files, self.speech = _wavs(os.path.join(root, "noise")), _wavs(os.path.join(root, "speech"))
        if not self.files or not self.speech:
            raise SystemExit("MUSAN not found: %s must contain noise/ and speech/ (see scripts/get_musan.sh)" % root)
        if (len(self.files), len(self.speech)) != (930, 426):
            print("WARNING: MUSAN has %d noise and %d speech files; the paper used 930 and 426" % (len(self.files), len(self.speech)), flush=True)

    def noise(self, utt, L):
        r = _rng(utt, "musan_noise")
        return _segment(self.files[int(r.integers(0, len(self.files)))], L, r)

    def babble(self, utt, L):
        r = _rng(utt, "musan_babble"); k = int(r.integers(3, 6)); b = np.zeros(L)
        for j in r.choice(len(self.speech), k, replace=False):
            b += _unit(_segment(self.speech[j], L, r))
        return b


class DevNoise(_VoiceNoise):
    """Dev protocol: one file of noise_dir (the paper used AudioSet non-speech clips, 16 kHz wav), or babble of 3-5 training speakers.
    talkers: dict speaker -> list of 16 kHz wav files (backbone-training speakers only, at least 30 s each)."""
    snrs = (20, 10, 5, 0)

    def __init__(self, noise_dir, talkers):
        self.files = _wavs(noise_dir); self.talkers = {s: sorted(f) for s, f in talkers.items()}; self.names = sorted(self.talkers)
        if not self.files or len(self.names) < 5:
            raise SystemExit("dev noise: need wav files in --noise-dir and at least 5 babble talkers")

    def noise(self, utt, L):
        for j in range(50):  # a digitally silent segment is drawn again
            r = _rng(utt, "dev_noise" if j == 0 else "dev_noise_redraw%d" % j)
            n = _segment(self.files[int(r.integers(0, len(self.files)))], L, r)
            if np.sqrt(np.mean(n ** 2)) >= 1e-4:
                break
        return n

    def babble(self, utt, L):
        r = _rng(utt, "dev_babble"); k = int(r.integers(3, 6)); b = np.zeros(L)
        for j in r.choice(len(self.names), k, replace=False):
            clips = self.talkers[self.names[j]]; xs, n = [], 0
            for i, c in enumerate(r.permutation(len(clips))):
                x = _read(clips[c]); x = x[int(r.integers(0, len(x))):] if i == 0 else x
                xs.append(x); n += len(x)
                if n >= L:
                    break
            x = np.concatenate(xs)
            b += _unit(np.take(x, np.arange(L) % len(x)) if len(x) < L else x[:L])
        return b
