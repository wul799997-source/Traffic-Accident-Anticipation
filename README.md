# Early Driving Risk Recognition via Interval-Conditioned Learning and Semantics-Gated Hard Negative Supervision

## Abstract

Traffic accident prediction aims to identify potential hazards from incomplete driving videos, including whether the collision is imminent, how the risk evolves and how soon the accident is expected. Many existing methods select hard negatives by response score, which cannot distinguish frames genuinely related to an accident from safe frames that merely respond strongly, so normal safe frames are suppressed as hazards and false alarms rise. Therefore, this paper proposes a semantically selective event-time risk learning framework. Specifically, a hierarchical temporal risk representation combines short-term future risk estimation with historical risk evolution modeling to describe the risk indicated by current observations and its evolution over time. And then, we design an event-time hierarchical risk branch to model risk across different accident-proximity stages. The branch combines short-term future risk estimation, historical risk evolution modeling, and an auxiliary multi-interval classification task, and uses stop-gradient to avoid auxiliary gradients interfering with the main accident risk estimate. Finally, a frozen event-time risk teacher and a vision-language model are used to construct offline semantically selective hard-negative supervision, together with a time-aware pre-accident response preservation constraint. The proposed method improves the relevance of hard-negative supervision while preserving responses to genuine pre-accident states. Extensive experiments on public datasets show that our method can improve the early recognition ability of accident-approaching states and the frame-level risk discrimination ability, without requiring the vision-language model during online inference. On DADA-2000, our method achieves an AUC of 0.7261 and an mTTA of 3.377 s, while maintaining negligible additional online inference cost.

**Keywords:** Accident anticipation, Hard-negative supervision, Event-time risk modeling, Vision-language model.

## Installation

The reference environment is Python 3.10.20 on Linux/WSL with an NVIDIA GPU,
PyTorch 2.8.0 and torchvision 0.23.0 with CUDA 12.8. From the repository root:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Only offline Qwen supervision generation requires these additional packages:

```bash
python -m pip install transformers==5.12.1 accelerate==1.14.0
```

`requirements.txt` records the reference core versions, not a complete lockfile.
Fresh installation, other platforms and CPU training have not received the same
runtime coverage. Stage 3 and evaluation do not require Qwen or Transformers.

## Data and Resources

Obtain data under the providers' terms; no datasets or weights are bundled:

- **DADA-2000**: [provider](https://github.com/JWFangit/LOTVS-DADA) and
  [compatible processed-data instructions](https://github.com/Cogito2012/DRIVE#datasets).
- **DAD**: [official project](https://aliensunmin.github.io/project/dashcam/) and
  [data/annotation instructions](https://github.com/smallcorgi/Anticipating-Accidents#dataset--features).
  The paper specifies cross-dataset evaluation, but this release has **no validated
  DAD adapter or evaluation protocol**. Do not use DAD with the DADA-only reader.

The default root `data/DADA-2000/` requires the compatible **preprocessed** videos,
coordinates and split lists, not raw full-length source videos:

```text
data/DADA-2000/
├── training/
│   ├── training.txt
│   ├── rgb_videos/<category>/<video>.avi
│   └── coordinate/<category>/<video>_coordinate.txt
├── validation/   # validation.txt and the same subdirectories
└── testing/      # testing.txt and the same subdirectories
```

Provide your own nonempty split lists at the paths above. No experimental split,
fixed sample count or reference list checksum is bundled. Each UTF-8 list contains
one clip per line, with five whitespace-separated columns:

```text
source_id label start_frame end_frame accident_frame
```

The header above describes the format and must not be included in the file.
`source_id` is a numeric category and three-digit video ID (for example `1/001`).
Labels are `0` (safe) or `1` (accident); frame columns are integers and clip bounds
are inclusive. A safe clip has accident frame `-1`; a positive clip's accident
frame lies within its bounds. At interval 5, each clip must yield 30 observations
(for example an inclusive 150-frame window). Blank lines are ignored. Duplicate
`(source_id, start_frame)` identities are rejected for unambiguous cache alignment.
Keep onset timestamps in the original 30-fps frame indexing, without rounding
them to the sampled grid.

Training and validation retain all supplied rows; test evaluation retains the
first row for each `(source_id, label)` in supplied order. **This is the evaluation
selection rule, not random split generation.** Users choose split membership and
must check independence at the original-video level. Only the lists needed by a
stage are read; test inference does not require training/validation lists.
See [preprocessing details](docs/reproducibility.md#data-protocol).

Configure resource paths once:

```bash
cp resources.example.json resources.local.json
# Edit resources.local.json for your machine.
python -B scripts/check_resources.py --stage temporal --check-files
```

| Resource JSON key | Content |
|---|---|
| `dataset` | Compatible processed DADA-2000 root, at any existing location |
| `config` | Frontend YAML; default `configs/frontend.yml` |
| `visual_checkpoint` | MLNet `mlnet_25.pth` |
| `drive_checkpoint` | Compatible pretrained RAE/fixation/accident initialization |
| `stage1_checkpoint` | Temporal initialization checkpoint, produced by Stage 1 |
| `hn_cache` | Complete training semantic HN supervision, produced by Stage 2 |
| `stage3_checkpoint` | Joint student checkpoint for evaluation |
| `qwen_model` | Complete local Qwen3-VL-2B-Instruct model directory, Stage 2 only |
| `observation_cache` | Optional root containing complete `train/` and `val/` caches |
| `hn_attestation` | Optional verification sidecar for legacy HN; leave empty for new HN |
| `original_observation_cache` | Optional source cache for verified cache import |

JSON paths resolve relative to the JSON file; CLI paths resolve from the repository
root and override JSON values. Select another file with `--resources path/to/resources.json`.
Do not commit local resource bindings. Keep existing data at its current location;
set `dataset` or `--dataset` rather than moving or preprocessing it again.

Obtain base weights through [DRIVE's pretrained-model instructions](https://github.com/Cogito2012/DRIVE#testing).
Obtain the complete Qwen model/processor/tokenizer files from the
[provider](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct), retaining its terms and
recording the revision. No cloud API key is needed. The visual constructor also
requires torchvision's VGG16 cache; prepare it on an online machine before offline use:

```bash
python -c 'from torchvision.models import vgg16, VGG16_Weights; vgg16(weights=VGG16_Weights.IMAGENET1K_V1)'
```

Keep the Torch Hub cache outside the repository. **Exact paper-specific checkpoint
and supervision downloads are pending author release.** Upstream links do not
guarantee the exact experimental bytes. Legacy artifacts require their original
byte-identical YAML selected through `config` or `--config`; do not bypass strict
hash checks. See [artifact compatibility](docs/reproducibility.md#artifact-compatibility).

## Training

The three explicit stages are temporal initialization, fixed-teacher/offline
semantic supervision, and student joint training:

```bash
python -B train.py --stage temporal \
  --output_dir runs/temporal --epochs 50 --val_every 2 \
  --micro_batch_size 4 --grad_accum_steps 8 --device cuda:0

python -B train.py --stage semantic \
  --stage1_checkpoint runs/temporal/best_time_risk_init.pt \
  --output_dir runs/semantic --batch_size 4 --device cuda:0

python -B train.py --stage joint \
  --stage1_checkpoint runs/temporal/best_time_risk_init.pt \
  --hn_cache runs/semantic/semantic_hard_negative_cache_train.npz \
  --output_dir runs/joint --epochs 50 \
  --micro_batch_size 4 --grad_accum_steps 8 --device cuda:0
```

With compatible Stage 1 weights and HN already configured, run only Stage 3.
Joint training is the default stage. Defaults are effective batch size 32,
AdamW, learning rate `1e-4`, weight decay `1e-5`, gradient clip `5`, and seed `2026`.
MLNet and fixation components stay frozen; the accident encoder and student risk
modules are jointly optimized. Teacher/Qwen supervision remains fixed and offline.
[Detailed training scope and objective](docs/reproducibility.md#training-graph)
describe the optimized modules and fixed reference mapping.

Optional fixed-observation acceleration preserves the trainable student graph:

```bash
python -B scripts/cache.py build --split train --output_dir runs/observations/train
python -B scripts/cache.py build --split val --output_dir runs/observations/val
python -B scripts/cache.py validate --cache_root runs/observations --report runs/observations/alignment.json

python -B train.py --stage joint \
  --observation_cache_dir runs/observations \
  --output_dir runs/joint_cached --epochs 50 \
  --micro_batch_size 4 --grad_accum_steps 8 --device cuda:0
```

Cache construction requires the configured Stage 1 checkpoint. Paths above match
`resources.example.json`. Use fresh output directories; caches are checked against
data, frontend code, weights and environment.

Resume joint training at a saved epoch boundary with the same resources/options:

```bash
python -B train.py --resume runs/joint/last.pt \
  --output_dir runs/joint --epochs 50 \
  --micro_batch_size 4 --grad_accum_steps 8 --device cuda:0
```

`--epochs` is the total target, not additional epochs, and must exceed the saved
epoch. Include the same cache option for a cached run. Temporal initialization
has no exact mid-run resume. Validation frequency affects RNG and is part of the
experiment configuration.

Joint outputs include step/epoch losses, validation metrics, learning rate,
gradient/update diagnostics and configuration/resource/source manifests.
`best.pt` uses validation Warning AP; `last.pt` is the latest completed epoch.
The test set is never used for checkpoint selection.

## Evaluation

```bash
python -B test.py --split test --checkpoint runs/joint/best.pt \
  --output_dir runs/test --micro_batch_size 4 --device cuda:0
```

Use `--split val` for validation. Test evaluation reads raw videos rather than a
train/validation observation cache. It writes `metrics.json`, `test_predictions.npz`
and `inference_manifest.json`. Final predictions are `warning_prob` and
`final_future3_prob`; auxiliary outputs are also saved. This interface evaluates
dataset-listed clips, not arbitrary live video streams.

```bash
python -I -B -m unittest discover -s tests -v
```

Use `train.py --help`, `train.py --stage temporal --help`,
`train.py --stage semantic --help` and `test.py --help` for argument details.

## Code and Reproducibility

`models/`, `datasets/`, `losses/` and `utils/` contain the method and runtime;
`scripts/` contains stage/cache workflows and correctness diagnostics; `tests/`
contains executable contracts. `configs/frontend.yml` specifies the observation
frontend and pretrained dimensions. `configs/cache_relocation_reference.json`
pins supported cache import profiles, not dataset membership. Actual user-list
hashes are generated per run to protect supervision, cache and resume alignment;
there is no hard-coded reference split. Rebuild supervision/caches after changing
their input lists, and start a new run rather than silently resuming on new data.

No supplied split is asserted to reproduce the paper's experimental partition.
The historical semantic cache retained all candidates, and not all paper
results/artifacts or DAD experiments are reproduced.
See [protocols, compatibility and limitations](docs/reproducibility.md).
Performance values in the abstract are reported by the manuscript; this source-only
release does not establish independent reproduction of those results.

## Citation

```bibtex
@unpublished{early_driving_risk_recognition,
  author = {Wu, Linyan and Ma, Qiqi and He, Pei and Wang, Xiaodong and Fang, Aiqing},
  title  = {{Early Driving Risk Recognition via Interval-Conditioned Learning and Semantics-Gated Hard Negative Supervision}},
  note   = {Manuscript}
}
```

This entry reflects the current manuscript; update it when publication details
become available.

## License

The existing [MIT license](LICENSE) is retained. Incorporated code and external
resources have separate conditions; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
and `licenses/`. Required third-party attributions remain visible.
