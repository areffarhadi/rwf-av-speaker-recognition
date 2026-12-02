# Trial lists

One line per trial, `label enroll_utt test_utt` (1 = same speaker, 0 = different speakers), gzip-compressed. `--trials`, `--fit` and `--select`
read the `.gz` files directly.

| file | use | trials | targets | utterances | speakers |
|---|---|---:|---:|---:|---:|
| `candor/test_standard.txt.gz` | test, standard list | 93,000 | 46,500 | 12,608 | 93 |
| `candor/test_expanded.txt.gz` | test, expanded list (X) | 1,209,000 | 279,000 | 12,608 | 93 |
| `candor/test_hard.txt.gz` | test, hard-impostor list (H) | 487,615 | 279,000 | 12,608 | 93 |
| `candor/dev_fit.txt.gz` | fitting of the fusion models | 100,104 | 50,052 | 11,499 | 120 |
| `candor/dev_select.txt.gz` | model selection | 30,052 | 15,026 | 2,920 | 30 |
| `ava_avd/test_cross_movie.txt.gz` | test, cross-movie list | 102,346 | 2,346 | 817 | 153 |
| `ava_avd/test_official.txt.gz` | test, official split | 3,142 | 1,754 | 813 | 153 |
| `crema_d/test.txt.gz` | test | 300,000 | 100,000 | 7,440 | 91 |
| `voxceleb1_o/test_cleaned.txt.gz` | reference, official cleaned VoxCeleb1-O list | 37,611 | 18,802 | 4,708 | 40 |

## Utterance ids

| corpus | id | meaning |
|---|---|---|
| CANDOR | `<speaker>/<conversation>_<start>_<end>_<label>.wav` | corpus participant id; first characters of the conversation id; segment start and end in the recording; label of the segment |
| AVA-AVD | `<video>_<start>_<end>:<entity>` | movie clip and face-track entity |
| CREMA-D | `<actor>/<actor>_<sentence>_<emotion>_<level>.wav` | ids of the corpus |
| VoxCeleb1-O | `<speaker>/<video>/<utterance>.wav` | ids of the corpus |
| NIST SRE | `<segmentid>` (the `.mp4` of the NIST segment id left out) | NIST segment id of the test video; it ends in `_sre21` or `_sre24` |

The file extension may be left out in the manifest. The expanded and the hard-impostor list use the utterances of the standard list. Their targets
are the same; the non-targets of the hard-impostor list are the most similar voices and faces under the raw encoders. Media files and embeddings are
not included; they come from the original providers of the corpora.

## NIST SRE21 + SRE24: cross-lingual video pairs

`nist_sre/multilingual_video_pairs_1M.tsv.gz` has 1,000,000 video-against-video trials made from the test videos of SRE24 evaluation
(LDC2024E11), SRE24 development and SRE21 evaluation (LDC2024E10). It is not an official NIST list. It holds ids and labels only; the videos
and keys come from LDC. Unlike the lists above, it is a tab-separated table with a header line:

| column | meaning |
|---|---|
| `segmentid1`, `segmentid2` | NIST segment ids of the two videos (enrollment side, test side) |
| `label` | `target` or `nontarget` |
| `language_match`, `gender_match` | `same` or `different` |
| `subjectid1`, `subjectid2` | NIST subject ids |
| `gender1`, `gender2` | gender in the NIST keys |
| `language1`, `language2` | `arabic`, `french`, `english`, `cantonese` or `mandarin` (SRE21 `english` and SRE24 `eng-eng` are both `english`) |
| `dataset1`, `dataset2` | `sre24_eval`, `sre24_dev` or `sre21_eval` |

| trials | targets | non-targets | videos | speakers |
|---:|---:|---:|---:|---:|
| 1,000,000 | 102,091 (44,569 same-language, 57,522 different-language) | 897,909 | 10,156 | 481 (SRE24 eval 287, SRE24 dev 20, SRE21 eval 174) |

How it was made:

- Speakers: the multilingual speakers of the three sets with at least two test videos. 480 of the 481 have files in at least two languages in
  the corpus. SRE21 videos whose language is `other` are left out.
- Targets: every same-speaker pair from different recordings. In SRE24 the two videos have different conversation ids. SRE21 has no recording
  ids: videos that share identical compressed video packets count as one recording and are never paired, and the other pairs need a different
  language or a different source-file signature (codec headers and similar file properties). Pairs with no evidence either way are left out.
- Non-targets: random different-speaker pairs without repeats, the same number (224,477 or 224,478) in each of the four cells same/different
  language by same/different gender. Random seed 20261130; the order of the pairs and the two sides of each pair are random.
- No target pairs an SRE21 video with an SRE24 video, and no speaker is in both corpora. The 259,844 non-targets that do pair the two corpora can
  be left out with the `dataset` columns: that leaves 740,156 trials (SRE24 only 639,718, SRE21 only 100,438), with all targets.

For the scoring code, make a list in the format above (segment ids without `.mp4`):

```bash
zcat trials/nist_sre/multilingual_video_pairs_1M.tsv.gz | awk -F'\t' 'NR>1{sub(/\.mp4$/,"",$1); sub(/\.mp4$/,"",$2); print ($3=="target"), $1, $2}' > nist_sre_1M.txt
```
