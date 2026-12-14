# Third-party notices

The existing [MIT license](LICENSE), including its original copyright attribution,
is retained unchanged. It does not replace the licenses of incorporated code,
datasets or pretrained weights. No new copyright ownership is asserted here.

## Incorporated or adapted source

| Source | Retained source and attribution basis | License |
|---|---|---|
| [DRIVE](https://github.com/Cogito2012/DRIVE) | Adapted observation environment, foveation and pretrained network container in `models/frontend/`, `DADA2KS` in `datasets/dada_base.py`, and driving-specific preprocessing in `datasets/transforms.py`. These retain source implementations, not just the DRIVE algorithm. Separately licensed upstream portions are identified below. | MIT, Copyright (c) 2020 Wentao Bao; [full text](licenses/DRIVE.txt). Package interfaces and the supervised pipeline have been adapted. |
| [MLNet-Pytorch](https://github.com/immortal3/MLNet-Pytorch) | `MLNet` and `ModMSELoss` in `models/frontend/mlnet.py`, adapted through DRIVE. The retained VGG feature extraction, multi-scale concatenation, learned prior and modified loss implementation preserve the upstream implementation lineage. DRIVE interfaces/feature outputs have been added. | Apache-2.0; [full text](licenses/MLNet-Pytorch.txt). The original source reference remains in the file. |
| [pytorch-i3d](https://github.com/piergiaj/pytorch-i3d) | Transformation-file ancestry only: `datasets/transforms.py` retains the DRIVE `data_transform.py` implementation, whose original header identifies adaptation from `videotransforms.py`. Its driving-specific padding, image and coordinate processing is through DRIVE. This is not distribution of an I3D network, and the notice does not attribute DRIVE's added functions to I3D. | Apache-2.0; [full text](licenses/pytorch-i3d.txt). The inherited transformation-file attribution is retained. |
| [pytorch-soft-actor-critic](https://github.com/pranz24/pytorch-soft-actor-critic) | `models/frontend/sac/agents.py` retains adapted `QNetwork`, policy action-rescaling and Gaussian sampling/log-probability implementation; `models/frontend/sac/utils.py` retains `hard_update`. These match concrete upstream source portions through DRIVE, even though the current container no longer trains SAC. RAE/LSTM and supervised heads are later adaptations. | MIT, Copyright (c) 2018 Pranjal Tandon; [full text](licenses/pytorch-soft-actor-critic.txt). The exact historical fork revision is not established. |

Upstream license texts are retained without modification. Source URLs, license
verification revisions and SHA-256 values are in
[licenses/upstream_sources.json](licenses/upstream_sources.json). Verification
revisions do not establish the original fork date. No root NOTICE file was found
at those checked revisions; notices supplied by a specific imported distribution
must also be retained.

## Separately installed dependencies and external resources

- Python packages are installed separately; this repository does not vendor
  PyTorch, torchvision, NumPy, OpenCV, Kornia, Gym, scikit-learn, Transformers or
  Accelerate. Their distributions retain their own licenses. Algorithm or network
  structure usage alone is not a declaration that another project's source is
  incorporated here.
- [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)
  declares Apache-2.0 in its model card. Obtain the complete model distribution
  from the provider and retain its license; no Qwen weights are bundled.
- [torchvision's pretrained-model notice](https://github.com/pytorch/vision#pre-trained-models)
  distinguishes code licensing from training-data/resource conditions. External
  VGG16/MLNet weights are not cleared for redistribution by the source license.
- DADA-2000 videos, fixation annotations and split metadata are external. Obtain
  them under the [provider's terms](https://github.com/JWFangit/LOTVS-DADA) and
  [processed-data instructions](https://github.com/Cogito2012/DRIVE#datasets).
  No dataset or local split files are bundled.
- DAD videos and annotations are external; use the
  [official project](https://aliensunmin.github.io/project/dashcam/) and
  [authors' data instructions](https://github.com/smallcorgi/Anticipating-Accidents#dataset--features).
  Provider terms govern access/redistribution, not this code's MIT license.
- MLNet/DRIVE initialization weights, paper-specific checkpoints and semantic
  caches are excluded. Their exact provenance and redistribution rights require
  author confirmation; upstream code licensing does not establish asset rights.

Required third-party attributions remain visible during anonymous review and do
not identify the submitting authors. Authors must confirm their authority to
release new contributions and any future bundled assets.
