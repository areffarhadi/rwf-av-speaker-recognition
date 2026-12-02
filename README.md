# Reliability-Weighted Fusion for audio-visual speaker recognition

Code for *Reliability-Weighted Score Fusion for Audio-Visual Speaker Identification and Verification with Missing Modalities*.

Reliability-Weighted Fusion (RWF) combines face (F), voice (V) and upper-body video (U). Each modality is weighted by how reliable it is in the
given recording. A missing modality is masked, not imputed, so **one model handles all seven situations**: F, V, U, F+V, F+U, V+U and F+V+U.

| | verification (open set) | identification (closed set) |
|---|---|---|
| proposed model | **RWF-MoE**: a gate over 11 score experts | **RWF-ID**: a gate over one linear probe per modality |
| other fusion models | RWF-Att, RWF-Soft, QLR, LR | late fusion, dedicated model per subset |
| baselines | three bimodal models + LR, raw-encoder LR, raw mean | equal weights, mask-only gate |
| train | `training/` | `identification/train.py` |
| run | `inference/` | `identification/evaluate.py` |

## Installation

Python 3.11, Linux; `ffmpeg` and `ffprobe` on the PATH. A GPU is recommended for feature extraction and backbone training.

```bash
git clone https://github.com/areffarhadi/rwf-av-speaker-recognition.git && cd rwf-av-speaker-recognition
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
pip install --no-deps ultralytics==8.3.128 ultralytics-thop==2.0.14   # --no-deps: keeps the headless OpenCV build
```

Model files are read from `weights/`; set `RWF_WEIGHTS` to use another folder.

## Encoders

All models work on embeddings of frozen public encoders. Download the checkpoints and convert them:

| modality | encoder | source | embedding |
|---|---|---|---|
| voice | ResNet293 (SimAM, ASP) | [VoxBlink2](https://github.com/VoxBlink2/ScriptsForVoxBlink2), `model_ft.pt` | 256 |
| face | YOLOv8n-face (crops), MagFace iResNet100 (frame choice) | a YOLOv8n face-detection checkpoint (`yolov8n-face.pt`), [MagFace](https://github.com/IrvingMeng/MagFace) `magface_epoch_00025.pth` | |
| face | DFA aligner and AdaFace IR-101 (WebFace12M) | `minchul/cvlface_DFA_mobilenet`, `minchul/cvlface_adaface_ir101_webface12m` on Hugging Face | 512 |
| upper body | TimeSformer-base, Kinetics-600 | `facebook/timesformer-base-finetuned-k600` on Hugging Face | 768 |

```bash
python scripts/convert_encoders.py --voice model_ft.pt --magface magface_epoch_00025.pth --adaface adaface/model.safetensors \
       --dfa dfa/model.safetensors --yolo yolov8n-face.pt --timesformer
```

## Data format

`manifest.csv` (header required, see `examples/`):

| column | content |
|---|---|
| `utt`, `speaker` | unique utterance id, speaker id |
| `video` | the clip: source of face and upper body, and of the voice if `audio` is empty |
| `audio`, `face_video`, `face_image`, `body_video` | optional sources per modality |
| `session` | optional; needed by `training/make_split.py` |
| `split` | `train`/`val`/`test` (or 1/2/3); needed for identification |

An empty cell or unreadable file makes the modality missing. One person per clip is assumed. Trial lists have one line `label enroll_utt test_utt`
per trial (1 = same speaker). In the code the upper body is called `gesture` or `G`.

## Inference: verification on a new dataset

```bash
bash inference/run.sh manifest.csv trials.txt out/MyDataset /path/to/media                          # clean, seven situations
bash scripts/get_musan.sh /data                                                                    # noise for the voice degradations (11 GB)
bash inference/run_all.sh manifest.csv trials.txt out/MyDataset /path/to/media /data/musan          # + degradations, missing modalities
```

Nothing is fitted on the new data. If there is no trial list: `python inference/make_trials.py --manifest manifest.csv --out trials.txt`.

| step | script | output |
|---|---|---|
| media to embeddings | `inference/extract.py` | `emb/{face,voice,gesture}/<utt>.npy`, `emb/quality/<utt>.json` |
| degraded embeddings (test side) | `inference/extract_degraded.py` | `emb_deg/<condition>/<utt>.npy` |
| clean tables | `inference/score.py` | `results/`: Markdown, CSV, JSON, LaTeX tables, scores |
| all tables | `inference/score_all.py` | `results_all/`: the same for every condition, modality weights, fixed thresholds |

Conditions: clean; MUSAN noise and babble at 10 and 0 dB; face blur (σ 4, 8, 12), down-sampling (28, 14, 10 px), occlusion (50, 70 %), blur +
down-sampling; upper-body down-sampling and blur (4, 8, 16); random missing modalities with rates 0.1, 0.3 and 0.5.
Metrics: EER and minDCF (P = 0.01), mean and SD over three backbone seeds, 95 % CI from a speaker bootstrap (1,000 draws), p-values against RWF-MoE
from a paired two-way speaker bootstrap (10,000 draws in `score_all.py`, `--boot-p`; before correction).

`score_all.py --groups` adds the ablations, AS-norm, NLR and the re-implemented published methods (`rwf/extra.py`). They need additional model files
in `weights/extra`, which the training scripts of this repository do not create.

## Trial lists

`trials/` contains the verification lists of the article: CANDOR (standard, expanded, hard-impostor, dev-fit, dev-select), AVA-AVD,
CREMA-D and VoxCeleb1-O, and the NIST SRE21 + SRE24 cross-lingual video pairs. See `trials/README.md`.

```bash
python inference/score.py --manifest crema.csv --emb crema_emb --trials trials/crema_d/test.txt.gz --out out/crema --name CREMA-D
```

## Training: verification

```bash
bash training/run_training.sh train.csv /path/to/media work /path/to/noise_wavs
```

| step | script | note |
|---|---|---|
| 1 | `inference/extract.py` | embeddings of the training corpus |
| 2 | `training/make_split.py` | backbone speakers / 120 fusion-fit / 30 fusion-select speakers; cross-session trial lists |
| 3 | `inference/extract_degraded.py --protocol dev` | degraded embeddings of the dev speakers (noise recordings other than at test) |
| 4 | `training/train_bimodal.py` | the three bimodal baselines |
| 5 | `training/train_backbone.py` | trimodal backbone, one random modality subset per batch, seeds 1 to 3 |
| 6 | `training/train_fusion.py` | LR, QLR, RWF-Soft, RWF-Att, RWF-MoE, and the LR baselines |

The fusion is fitted and selected on speakers the backbone never saw. Every model is written to `weights/` in the format read by the inference scripts.
For CANDOR segments stored as `<speaker>/<clip>.mp4`, `training/candor_manifest.py` writes the manifest.

These scripts are a cleaned version of the code used for the article, with the same models, losses and hyper-parameters. Their random streams differ,
so a retrained model is not bit-identical to the reported one.

## Identification

```bash
python inference/extract.py --manifest id.csv --root /path/to/media --out id_emb
bash identification/run.sh id.csv id_emb out/identification
```

This trains the linear probes, the dedicated models and the RWF-ID gate for three seeds and reports Top-1 and Top-5 accuracy for every subset.
Use `--mods face,voice` for corpora without upper body, and `--ablation mask` for the gate that sees only which modalities are available.

## Pretrained models

The trained models are not part of this repository. Train them with the scripts above, or put released model files into `weights/`.

## Repository layout

```
rwf/              models, fusion, encoders, quality features, degradations, metrics
inference/        feature extraction and scoring
training/         verification: split, backbones, fusion
identification/   identification: training and evaluation
scripts/          encoder conversion, MUSAN download
examples/         manifest and trial list
trials/           trial lists of the article
```

## Third-party code

`rwf/vendor/` contains code from CVLface (MIT) and MagFace (Apache-2.0); see `third_party_licenses/`. The encoders, the corpora and MUSAN have their
own licenses, some of them non-commercial.
