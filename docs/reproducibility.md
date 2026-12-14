# Reproducibility Details

Installation, resource keys and runnable commands are in the [README](../README.md).
This document specifies the data, computation and artifact contracts needed to
interpret or reproduce a run.

## Data Protocol

The compatible processed DADA-2000 distribution was historically named
`DADA-2000-small`; the public default `data/DADA-2000/` names that same processed
representation. Raw full-length source videos are not interchangeable with it.

The [upstream reduction script](https://github.com/Cogito2012/DRIVE/blob/master/data/reduce_data.py)
scales images and fixation coordinates by 0.5, retains a window ending up to 16
frames after the last valid fixation and caps it at 450 original frames, writes
30-fps videos, and skips videos with no coordinate satisfying both x>0 and y>0.
Thus the old name indicates spatial reduction/temporal trimming and possible
source exclusions, not just a name-only alias or arbitrary sample fraction.
That script does not create the experimental split lists; it alone does not
establish the exact historical generation of every local file.

Use the compatible processed representation with user-supplied split lists as
specified in the README. Do not reduce already processed videos again. The reader
retains original-frame/OpenCV indexing; negative onset is -1. Do not renumber
frames or round onset to the sampling grid. Clips are sampled every 5 frames into
30 steps and transformed to 480x640. No split membership is defined by this code.

Coordinate files contain per-frame `x,y` values and remain required by the reader.
The frozen observation path does not use GT fixation as a student input or online
reward. Saliency-map videos are not needed.

The resource preflight validates supplied list formats, clip bounds and labels,
and optionally the listed video/coordinate files. Runtime fingerprints bind
supervision/caches and exact resume to the user's actual list bytes, not a bundled
reference split. Changing list bytes, including whitespace, requires matching
artifact provenance. The preflight does not decode every video or establish
annotation redistribution rights.

DAD denotes the dataset from *Anticipating Accidents in Dashcam Videos* (ACCV
2016). The paper specifies transfer evaluation with the DADA-trained model fixed,
without DAD training/fine-tuning. No validated DAD preprocessing/metric adapter is
included; DADA frame rates, lists, onset and fixation conventions must not be
assumed valid for DAD.

## Training Graph

Raw video or fixed 128-dimensional observations enter the same trainable accident
RAE/MLP/LSTM encoder, producing 64-dimensional shared states. Future3, reference
plus temporal-increment TCN, conditional interval Softmax (`q = p3s * pi`), fusion
and the causal final dual head are in `models/paper_aligned_risk.py`. Targets are
in `datasets/targets.py`; initialization/joint objectives are in
`losses/temporal.py` and `losses/joint.py`; evaluation is in `utils/metrics.py`.

MLNet and fixation components are fixed. The accident encoder (16 parameter
tensors / 58,304 parameters) and student risk feature/fusion/final modules are
jointly optimized. The Stage 3 reference Linear is frozen but transmits input
gradients. Base readout is only for initialization. Teacher and Qwen supply fixed
offline supervision; neither is in student backpropagation or online inference.
Observation caching precedes the trainable encoder; discarded fixation sampling
and RNG calls are preserved.

The joint objective is:

`1.25*(L_warn + 0.9*L_HN + 0.45*L_PM) + L_final3 + 0.5*(L_aux3 + L_TCN + L_interval)`.

Each task uses its own logical-batch denominator. The current temporal initializer
uses integer original-frame labels and logical-batch normalization, identified
by `paper_stage1_integer_frames_logical_den_v2`. Older initialization artifacts
used microbatch-mean normalization; loading them does not reproduce the corrected
initializer. Stage 3 weights remain compatible, but exact historical optimization
requires the recorded initialization, supervision, resources, validation frequency
and environment.

## Evaluation Protocol

Training/validation retain all explicit clip rows. Test retains the first
`(source_id,label)` occurrence. Metrics use pre-accident valid positions, Warning
for AP/precision/recall and Final3 for final Future-3s AUC; auxiliary predictions
are not substituted. Video AUC uses the valid Warning maximum; mTTA averages
successfully warned positive videos. Interval evaluation is conditional on actual
Future-3s positive positions. Model selection uses validation Warning AP.
Configurations, hashes, predictions and metric protocol are recorded by entries.

## Artifact Compatibility

`SAC` names a pretrained checkpoint container, not an RL training route. Frozen
critic/target/decoder construction and encoder tying retain initialization order
and RNG. Legacy policy scalar slots preserve full state-dictionary compatibility;
they are not final prediction heads. A missing legacy scalar-slot notice during
base loading does not replace strict loading of the student checkpoint.

The public YAML contains current frontend settings and pretrained dimensions,
without obsolete optimizer/mode fields. Old checkpoints, HN attestations and caches
retain strict configuration hashes: keep their original byte-identical YAML
externally and select it with `config` or `--config`, independently overriding the
dataset location. Extra legacy fields do not enable another training route.
Never edit provenance hashes or overwrite manifests to force acceptance.

Experimental initialization reference SHA-256 values:

- MLNet: `ec3033134775b42a2c26693c19d8d3b300f1417f2236e20409bb728a5ceb243d`
- DRIVE: `a8ee104fbcf2a6335aa7a99162ff702c1812effa09c7f8f7c2ce64f3ec77854a`

These identify experimental inputs, not independently validated downloads from
upstream links. Exact historical reproduction awaits paper-specific artifacts,
approved download locations and terms; a new three-stage run is a distinct
experiment. Load only trusted checkpoints: this format uses PyTorch pickle.

New HN embeds Stage 1/DRIVE/visual/config/list hashes; changing the teacher requires
matching supervision. Legacy HN requires a full-score attestation generated by
`scripts/attest_semantic_cache.py`, which recomputes all training negative teacher
scores without Qwen. No local attestation or cache is bundled.

Optional cache import checks immutable data, known source fingerprints and the
module/unroll profiles in `configs/cache_relocation_reference.json`. Changed
frontend settings or unrecognized code are rejected. Import writes new descriptors
and leaves source arrays untouched; content/identity checks remain mandatory.
Environment/dependency changes can alter numerics and cache contracts.
`scripts/verify_training_paths.py` compares raw/cached observations, features,
losses, final-loss gradients, updates and restoration. Revalidate equivalence
after relevant frontend/environment changes before claiming identical training.
`scripts/verify_runtime.py` checks a real-video graph. Keep diagnostic outputs
separate from formal experiment results; neither tool establishes performance.

## Limitations

- Split membership is supplied by the user; check source-level independence and
  report the actual partition and evaluation selection rule for each experiment.
- The historical semantic cache retained all candidates. This demonstrates neither
  effective semantic rejection nor a measured gain over score-only HN. Explicit
  semantic decisions can be generated, but their efficacy needs a controlled
  experiment with appropriate labels.
- Paper-specific artifacts and historical table/figure provenance are not fully
  distributed. Runnable code/tests do not prove reproduction of all results,
  DAD experiments or ablations.
- Joint resume is at saved epoch boundaries; temporal initialization has no exact
  mid-run resume. Validation consumes RNG, so its frequency is part of the run.
- Entries evaluate dataset-listed clips, not arbitrary live streams. Fresh-install
  and cross-platform/environment reproducibility remain incompletely validated.
