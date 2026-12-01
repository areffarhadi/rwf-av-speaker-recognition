# Third-party code

| path | source | license |
|---|---|---|
| `rwf/vendor/adaface/`, `rwf/vendor/dfa/` | [CVLface](https://github.com/mk-minchul/CVLface) (AdaFace IR-101, differentiable face aligner) | MIT, `CVLface_LICENSE.txt` |
| `rwf/vendor/magface_iresnet.py` | [MagFace](https://github.com/IrvingMeng/MagFace) (iResNet) | Apache-2.0, `MagFace_LICENSE.txt` |

`rwf/vendor/base.py` is a small stand-in for the aligner base class of CVLface. Imports in the vendored files were adapted to this package.
`ultralytics` (face detector runtime) is an external dependency under AGPL-3.0. Model weights have their own licenses; see the sources in the main README.
