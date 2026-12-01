"""Per-utterance reliability features used by the fusion gates.
Voice measures take the 16 kHz waveform BEFORE peak normalisation / pre-emphasis."""
import json, os
import numpy as np

_TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wada_table.json")
_DB = _G = None


def _g_stat(z, eps=1e-10):
    a = np.abs(z); m = a.max()
    if m <= 0:
        return None
    a = a / m; a[a < eps] = eps
    return float(np.log(max(eps, a.mean())) - np.log(a).mean())


def wada_snr_db(x):
    global _DB, _G
    if _DB is None:
        t = json.load(open(_TABLE)); g = np.array(t["g_vals"])
        _G = np.maximum.accumulate(g) + 1e-9 * np.arange(len(g)); _DB = np.array(t["db_vals"])
    v = _g_stat(np.asarray(x, np.float64))
    return float("nan") if v is None else float(np.interp(v, _G, _DB))


def _frame_powers(x, sr=16000, win=0.025, hop=0.010):
    x = np.asarray(x, np.float64); W, H = int(win * sr), int(hop * sr)
    if len(x) < W:
        return np.array([np.mean(x ** 2)])
    c = np.lib.stride_tricks.sliding_window_view(x, W)[::H]
    return np.mean(c ** 2, axis=1)


def energy_snr_db(x):
    p = _frame_powers(x); p10, p90 = np.percentile(p, 10), np.percentile(p, 90)
    if p10 <= 0:
        return 100.0
    return float(np.clip(10 * np.log10(max(p90 - p10, 1e-20) / p10), -20, 100))


def speech_dur_s(x):
    p = _frame_powers(x); d = 10 * np.log10(p + 1e-20)
    thr = max(d.max() - 30.0, np.percentile(d, 10) + 6.0)
    return float((d > thr).sum() * 0.010)


def voice_quality(x):
    """-> dict(dur_s, wada_snr_db, energy_snr_db, speech_dur_s)"""
    x = np.asarray(x, np.float64)
    return {"dur_s": len(x) / 16000.0, "wada_snr_db": wada_snr_db(x), "energy_snr_db": energy_snr_db(x), "speech_dur_s": speech_dur_s(x)}
