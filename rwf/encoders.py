"""Raw media -> encoder embeddings, the extraction chain of the paper's cross-domain sets (UA-Speech / CREMA-D):
  voice   ResNet293-SimAM-ASP, whole utterance, 16 kHz mono, peak norm, pre-emphasis 0.97               -> 256-d
  face    YOLOv8n-face crops of the first 10 s (224x224, mp4v round trip) -> MagFace-best of the first 50 crops (jpg round trip)
          -> 112x112 -> DFA aligner -> AdaFace IR-101 (raw vector; its norm is a quality feature)        -> 512-d
  upper body  TimeSformer-base-K600, 16 frames over the first 16 s, mean of the last hidden state        -> 768-d
Batch size 1 per utterance."""
import io, os, subprocess, sys, tempfile
os.environ.setdefault("YOLO_AUTOINSTALL", "false"); os.environ.setdefault("YOLO_OFFLINE", "1"); os.environ.setdefault("YOLO_VERBOSE", "false")
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(tempfile.gettempdir(), "yolo_config_%d" % os.getuid()))
os.makedirs(os.environ["YOLO_CONFIG_DIR"], exist_ok=True)
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import numpy as np
import torch
from safetensors.torch import load_file

from .paths import WEIGHTS as W
VIDEO_EXT = (".mp4", ".mov", ".mkv", ".avi", ".flv", ".webm", ".m4v", ".mpg", ".mpeg")


# ------------------------------------------------------------------ media reading
def load_audio_16k(path):
    """(T,) float32 mono 16 kHz. wav/flac via soundfile, anything else via ffmpeg at its native rate, then torchaudio resample."""
    import torchaudio, soundfile as sf
    if path.lower().endswith((".wav", ".flac", ".ogg")):
        x, sr = sf.read(path, dtype="float32", always_2d=True)
    else:
        r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-vn", "-c:a", "pcm_f32le", "-f", "wav", "pipe:1"],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if r.returncode != 0 or not r.stdout:
            raise RuntimeError("no audio: " + r.stderr.decode(errors="replace").strip()[-200:])
        x, sr = _read_wav_bytes(r.stdout)
    w = torch.from_numpy(np.ascontiguousarray(x.T))
    if w.size(0) > 1:
        w = w.mean(0, keepdim=True)
    if sr != 16000:
        w = torchaudio.functional.resample(w, sr, 16000)
    return w.squeeze(0)


def _read_wav_bytes(b):
    """ffmpeg's piped wav has no sizes in the header; parse fmt and take everything after 'data'."""
    import struct
    i = b.index(b"fmt "); n = struct.unpack("<I", b[i + 4:i + 8])[0]
    ch, sr = struct.unpack("<HI", b[i + 10:i + 16])
    j = b.index(b"data", i + 8 + n) + 8
    x = np.frombuffer(b[j:j + (len(b) - j) // 4 * 4], dtype="<f4")
    return x[:len(x) // ch * ch].reshape(-1, ch), sr


def probe_duration(path):
    """Container duration in seconds (ffprobe format=duration, as in the paper); NaN if unknown."""
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", path],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        return float(r.stdout.decode().strip().splitlines()[0])
    except Exception:
        return float("nan")


def read_video16(path, num_frames=16, max_dur=16.0, min_dur=0.2):
    """16 RGB frames (uint8, 16xHxWx3) evenly over the first 16 s; identical to torchvision read_video + linspace of the original."""
    try:
        return _read_video16_av(path, num_frames, max_dur, min_dur)
    except Exception:
        fd, tmp = tempfile.mkstemp(suffix=".mp4", prefix="rwf_"); os.close(fd)
        try:  # same fallback as the original script: re-encode to H.264 and retry
            r = subprocess.run(["ffmpeg", "-nostdin", "-i", path, "-c:v", "libx264", "-c:a", "aac", "-preset", "fast", "-y", "-loglevel", "error", tmp],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if r.returncode != 0:
                raise RuntimeError("cannot decode video: " + r.stderr.decode(errors="replace").strip()[-200:])
            return _read_video16_av(tmp, num_frames, max_dur, min_dur)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)


def _read_video16_av(path, num_frames, max_dur, min_dur):
    import av
    frames = {}
    with av.open(path) as c:
        st = c.streams.video[0]
        fps = float(st.average_rate); lim = int(max_dur * fps)
        c.seek(0, any_frame=False, backward=True, stream=st)
        for fr in c.decode(video=0):
            if fr.pts is None or fr.pts < 0:
                continue
            frames[fr.pts] = fr
            if len(frames) >= lim + 16:
                break
    keys = sorted(frames)
    if not keys:
        raise RuntimeError("no video frames")
    if len(keys) / fps < min_dur:
        raise ValueError("video shorter than %.1f s" % min_dur)
    keys = keys[:lim]
    idx = np.linspace(0, len(keys) - 1, num_frames).astype(int)
    return np.stack([frames[keys[i]].to_rgb().to_ndarray() for i in idx])


# ------------------------------------------------------------------ encoders
class VoiceEncoder:
    def __init__(self, dev):
        from .voice_resnet import VoiceResNet293
        self.dev = dev; self.model = VoiceResNet293()
        sd = {k: v for k, v in load_file(os.path.join(W, "voice_resnet293.safetensors")).items() if not k.startswith("featCal.")}
        r = self.model.load_state_dict(sd, strict=False)  # only the Mel filter bank buffers are not in the checkpoint
        assert all(k.startswith("mel.") for k in r.missing_keys) and not r.unexpected_keys, r
        self.model.to(dev).eval()

    @torch.no_grad()
    def __call__(self, wav16k):
        w = wav16k / (wav16k.abs().max() + 1e-4)
        w = w.numpy(); w = np.append(w[0], w[1:] - 0.97 * w[:-1]).astype("float32")
        x = torch.from_numpy(w)[None]
        try:
            e = self.model(x.to(self.dev))
        except torch.cuda.OutOfMemoryError:  # very long recording: do this one on the CPU
            torch.cuda.empty_cache(); self.model.cpu(); e = self.model(x); self.model.to(self.dev)
        return e.cpu().numpy()[0].astype(np.float32)


class BodyEncoder:
    def __init__(self, dev):
        from transformers import TimesformerForVideoClassification
        from torchvision.transforms import Compose, Resize, Normalize
        self.dev = dev
        d = os.path.join(W, "timesformer")
        self.model = TimesformerForVideoClassification.from_pretrained(d, local_files_only=True).to(dev).eval()
        self.tf = Compose([Resize((224, 224)), Normalize(mean=[0.45] * 3, std=[0.225] * 3)])

    @torch.no_grad()
    def __call__(self, frames_uint8):
        t = torch.from_numpy(np.ascontiguousarray(frames_uint8))
        x = torch.stack([self.tf(f.permute(2, 0, 1).float() / 255.0) for f in t])[None]
        o = self.model(pixel_values=x.to(self.dev), output_hidden_states=True)
        return o.hidden_states[-1].mean(dim=1).cpu().numpy()[0].astype(np.float32)


class FaceEncoder:
    CROP = (224, 224)

    def __init__(self, dev, yolo_batch=128):
        from ultralytics import YOLO
        from omegaconf import OmegaConf
        from torchvision.transforms import Compose, ToTensor, Normalize
        from .vendor import magface_iresnet
        from .vendor.adaface import IR_101
        from .vendor.dfa import DifferentiableFaceAligner
        self.dev, self.yb = dev, yolo_batch
        self.yolo = YOLO(os.path.join(W, "yolov8n-face.pt")); self.yolo_dev = 0 if str(dev).startswith("cuda") else "cpu"
        self.mag = magface_iresnet.iresnet100(pretrained=False, num_classes=512)
        self.mag.load_state_dict(load_file(os.path.join(W, "magface_iresnet100.safetensors")), strict=True); self.mag.to(dev).eval()
        sd = load_file(os.path.join(W, "adaface_ir101.safetensors"))
        self.ada = IR_101(input_size=(112, 112), output_dim=512)
        self.ada.load_state_dict({k[len("net."):]: v for k, v in sd.items()}, strict=True); self.ada.to(dev).eval()
        cfg = OmegaConf.create(dict(arch="mobile0.25", freeze=True, input_padding_ratio=0, input_padding_val="zero", input_size=160,
                                    output_size=112, color_space="RGB"))
        self.dfa = DifferentiableFaceAligner.from_config(cfg)
        self.dfa.load_state_dict(load_file(os.path.join(W, "dfa_mobilenet.safetensors")), strict=True); self.dfa.to(dev).eval()
        self.tf = Compose([ToTensor(), Normalize([0.5] * 3, [0.5] * 3)])

    # stage 1: face crops
    def crops(self, path, max_dur=10.0, area_thr=0.001, conf_thr=0.3):
        import cv2
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise RuntimeError("cannot open video")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); lim = int(max_dur * fps)
        if 0 < total < lim:
            lim = total
        out, buf, n = [], [], 0
        while n < lim:
            ok, f = cap.read()
            if not ok:
                break
            buf.append(f); n += 1
            if len(buf) == self.yb:
                out += self._detect(buf, area_thr, conf_thr); buf = []
        if buf:
            out += self._detect(buf, area_thr, conf_thr)
        cap.release()
        return out, fps

    def _detect(self, frames, area_thr, conf_thr):
        import cv2
        h, w = frames[0].shape[:2]; out = []
        for img, r in zip(frames, self.yolo(frames, verbose=False, device=self.yolo_dev)):
            best_area, best_box, best_conf = 0, None, 0
            if r.boxes is not None and len(r.boxes):
                boxes = r.boxes.xyxy.cpu().numpy(); confs = r.boxes.conf.cpu().numpy(); cls = r.boxes.cls.cpu().numpy()
                for i in [i for i, c in enumerate(cls) if c == 0]:
                    x1, y1, x2, y2 = map(int, boxes[i][:4]); a = (x2 - x1) * (y2 - y1)
                    if a > best_area:
                        best_area, best_box, best_conf = a, (x1, y1, x2, y2), confs[i]
            if best_box and best_area / (h * w) >= area_thr and best_conf >= conf_thr:
                x1, y1, x2, y2 = best_box
                crop = img[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
                if crop.size:
                    out.append(cv2.resize(crop, self.CROP))
        return out

    # stage 2: mp4v round trip, MagFace-best crop of the first 50, jpg round trip
    def best_crop(self, crops, fps, max_frames=50):
        import cv2
        from PIL import Image
        fd, p = tempfile.mkstemp(suffix=".mp4", prefix="rwf_", dir="/dev/shm" if os.path.isdir("/dev/shm") else None); os.close(fd)
        try:
            wr = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), fps, self.CROP)
            if not wr.isOpened():
                raise RuntimeError("this OpenCV build cannot write mp4v")
            for c in crops:
                wr.write(c)
            wr.release()
            cap = cv2.VideoCapture(p); fr = []
            while len(fr) < max_frames:
                ok, f = cap.read()
                if not ok:
                    break
                fr.append(f)
            cap.release()
        finally:
            os.remove(p)
        if not fr:
            raise RuntimeError("no frame after mp4v round trip")
        x = torch.stack([torch.from_numpy(cv2.cvtColor(cv2.resize(f, (112, 112)), cv2.COLOR_BGR2RGB)).float().permute(2, 0, 1) / 255.0 for f in fr])
        with torch.no_grad():
            norms = np.linalg.norm(self.mag(x.to(self.dev)).cpu().numpy(), axis=1)
        ok, buf = cv2.imencode(".jpg", fr[int(np.argmax(norms))])
        return Image.open(io.BytesIO(buf.tobytes())).convert("RGB")

    # stage 3: align + AdaFace
    @torch.no_grad()
    def embed_pil(self, pil):
        if pil.size != (112, 112):
            pil = pil.resize((112, 112))
        xs, _, _, _, _, _ = self.dfa(self.tf(pil)[None].to(self.dev))
        return self.ada(xs).cpu().numpy()[0].astype(np.float32)

    def __call__(self, video):
        cr, fps = self.crops(video)
        if not cr:
            raise ValueError("no face found")
        return self.embed_pil(self.best_crop(cr, fps))

    def from_image(self, path):
        """For corpora that only have face images: the image is treated as one video frame (same detector and thresholds)."""
        import cv2
        img = cv2.imread(path)
        if img is None:
            raise RuntimeError("cannot read image")
        cr = self._detect([img], 0.001, 0.3)
        if not cr:
            raise ValueError("no face found")
        return self.embed_pil(self.best_crop(cr, 25.0))
