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

The file extension may be left out in the manifest. The expanded and the hard-impostor list use the utterances of the standard list. Their targets
are the same; the non-targets of the hard-impostor list are the most similar voices and faces under the raw encoders. Media files and embeddings are
not included; they come from the original providers of the corpora.
