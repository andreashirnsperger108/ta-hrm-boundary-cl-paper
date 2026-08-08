# TA-HRM Boundary Detection and Continual Learning

Research code for **TA-HRM — Temporally Aware Hierarchical Reasoning Model for Motion Boundary Detection**. The repository supports reproducible IID boundary detection and task-incremental learning on CompMo.

## Models

- **TA-HRM** (`ta_hrm`): a fixed-depth hierarchical motion reasoner with three high cycles, two low steps per high cycle, one-step gradients, and Wang-style sequential deep supervision.
- **TA-HRM-ACT** (`ta_hrm_act`): TA-HRM plus a Q-head for adaptive high-cycle selection. Training is explicitly two-stage: train TA-HRM first, then freeze it and train only the Q-head.
- **Transformer** (`transition_transformer`): a non-hierarchical baseline using the same motion features, temporal encoder, boundary head, loss, and data protocol.

All models predict one boundary logit for every valid transition between consecutive motion frames. Root-relative joint positions, velocities, and accelerations are enabled in all reference configurations.

## Repository layout

```text
configs/
  iid/                     Reference configurations for the three models
  continual/               Task taxonomy plus locked main and smoke protocols
  evaluation/              Versioned IID/CL test, calibration, and compute locks
scripts/
  prepare_compmo.py        Download and verify CompMo
  prepare_continual_tasks.py  Build sequence-disjoint task manifests
  train.py                 IID training, recovery, and validation calibration
  train_chunked.py         Memory-safe process restarts for long runs
  calibrate.py             Decoder and ACT halting sweeps on validation data
  evaluate.py              Frozen validation/test evaluation with a test gate
  train_continual.py       Naive Task-IL training from random initialization
  calibrate_continual.py   Locked macro-task CL validation sweeps
  evaluate_continual_locked.py  Locked calibrated validation trajectories
  evaluate_continual_test_locked.py  One-time locked CL test trajectories
  run_seeds.py             Reproducible multi-seed IID launcher
  profile_compute.py       Inference latency, memory, FLOPs, and throughput
  profile_continual_compute_locked.py  Locked 12-profile CL compute launcher
  aggregate_compute.py     Cross-seed compute summaries and relative savings
  build_publication_results.py  Deterministic curated IID/CL result snapshot
results/                   Versioned publication aggregates and SHA-256 manifest
src/ta_hrm/
  data/                    Features, labels, datasets, and deterministic sampling
  models/                  TA-HRM, TA-HRM-ACT, and Transformer
  training/                Loss, optimization, recovery, and evaluation loops
  evaluation/              Event decoding, matching, AP, and calibration
  continual/               Task construction and continual-learning metrics
tests/                     Unit and integration tests
```

## Installation

Python 3.10 or newer and a CUDA-enabled PyTorch installation are recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Data preparation

```bash
python scripts/prepare_compmo.py --output-dir data_raw/compmo
```

CompMo validation IDs are read from `val.txt` but their motion files reside in the extracted `train/` directory. The held-out test split is not used for model selection or calibration.

## IID experiments

Train fixed-depth TA-HRM:

```bash
python scripts/train_chunked.py \
  --config configs/iid/ta_hrm.yaml \
  --data-root data_raw/compmo \
  --output-dir outputs/iid \
  --device cuda
```

Train TA-HRM-ACT stage 2 from the selected TA-HRM checkpoint:

```bash
python scripts/train_chunked.py \
  --config configs/iid/ta_hrm_act.yaml \
  --data-root data_raw/compmo \
  --output-dir outputs/iid \
  --init-checkpoint outputs/iid/<ta_hrm_run>/checkpoints/best.pt \
  --device cuda
```

Train the Transformer baseline:

```bash
python scripts/train_chunked.py \
  --config configs/iid/transformer.yaml \
  --data-root data_raw/compmo \
  --output-dir outputs/iid \
  --device cuda
```

Each run saves its effective and launch configurations, append-only training log,
Git revision, hardware and Python environment, recovery and best checkpoints,
epoch history, gradient diagnostics, decoder sweep, and selected validation
decoder. Metadata capture is performed inside the Python training entry points and
is therefore independent of the surrounding shell command. Run at least three
predefined seeds for reported results; do not tune on the test split.

For TA-HRM-ACT, jointly sweep the halting policy and decoder after Q-head training:

```bash
python scripts/calibrate.py \
  --config outputs/iid/<act_run>/config.json \
  --data-root data_raw/compmo \
  --checkpoint outputs/iid/<act_run>/checkpoints/best.pt \
  --act-halt-thresholds 0.35 0.45 0.55 0.65 0.75 \
  --device cuda
```

The reference three-seed launcher is:

```bash
python scripts/run_seeds.py \
  --config configs/iid/ta_hrm.yaml \
  --data-root data_raw/compmo \
  --output-dir outputs/iid \
  --seeds 42 123 456
```

## Task-incremental experiments

Create the four sequence-disjoint semantic boundary tasks for the locked main
protocol. The manifest seed controls task allocation and remains fixed at 42;
the model seed is supplied separately during training.

```bash
python scripts/prepare_continual_tasks.py \
  --protocol-config configs/continual/task_il_main.yaml \
  --definition configs/continual/semantic_tasks.yaml \
  --data-root data_raw/compmo \
  --output outputs/manifests/task_il_main_v1.json \
  --seed 42
```

Run naive Task-IL from random initialization:

```bash
python scripts/train_continual.py \
  --config configs/iid/ta_hrm.yaml \
  --protocol-config configs/continual/task_il_main.yaml \
  --task-manifest outputs/manifests/task_il_main_v1.json \
  --data-root data_raw/compmo \
  --output-dir outputs/continual \
  --seed 42 \
  --device cuda
```

Use `configs/iid/ta_hrm_act.yaml` or `configs/iid/transformer.yaml` to select the other model. The runner performs task-local validation and early stopping, restores the best checkpoint for each task, and evaluates the complete task matrix after every stage with the working decoder (`threshold = 0.45`, `minimum distance = 30` frames). These raw matrices provide checkpoint-selection and pre-calibration reference results; they are not the final validation-calibrated CL analysis. No replay, regularization, adapters, or distillation are applied in the primary comparison.

TA-HRM-ACT is evaluated during training with working halt thresholds of `0.55`
and `0.05`; the raw artifacts retain the policy labels `best_quality` and
`compute_efficient`. Final ACT operating points are selected by the separate
validation-calibration protocol below. Quality and compute-efficient matrices
and summaries remain separate throughout reporting.

### Locked CL validation calibration

The completed main runs are calibrated under
`configs/evaluation/cl_validation_calibration_v1.yaml`. This lock preserves the
original training protocol and working-decoder artifacts while fixing the nine
model-seed runs and all 36 after-task checkpoints by SHA-256 before any sweep is
performed. The test split remains closed.

For each model and seed, one operating point is selected on the four equally
weighted validation tasks at the final (`after_04`) checkpoint. The selected
decoder is then held constant across stages 0--4 and all four tasks when the CL
matrix is reconstructed; per-stage and per-task recalibration are prohibited.
Fixed TA-HRM and Transformer sweep decoder thresholds `0.20--0.90` in steps of
`0.05` and minimum distances `5/10/15/20/30`. TA-HRM-ACT additionally sweeps
halt thresholds `0.05--0.95` in steps of `0.05`, recalibrating the decoder for
each halt value. Its compute-efficient policy permits at most `0.01` absolute
F1@5 loss from the validation-best quality policy.

Validation-calibrated matrices are the primary CL analysis. The original
`0.45/30` matrices remain an explicitly labelled working-decoder reference.
Cross-seed results are reported as mean plus/minus sample standard deviation for
seeds 42, 123, and 456.

After all nine training runs and their checkpoint hashes are present, run the
locked validation sweep on the publication GPU:

```bash
python scripts/calibrate_continual.py \
  --protocol-config configs/evaluation/cl_validation_calibration_v1.yaml \
  --data-root data_raw/compmo \
  --device cuda
```

The command verifies the protocol, manifest, and all 36 checkpoint hashes before
loading data. It writes one candidate selection per model and seed plus the full
decoder/ACT sweeps under `outputs/continual_calibration/`. It does not access the
test split or reconstruct the final CL matrices. After review, the selected
policies and calibration-artifact hashes are frozen in
`configs/evaluation/cl_validation_policies_locked_v1.yaml`. Only this separate
post-validation lock may be used to reconstruct the complete calibrated
trajectories.

Reconstruct the complete validation trajectory only after the policy lock and
evaluator are committed:

```bash
python scripts/evaluate_continual_locked.py \
  --lock-config configs/evaluation/cl_validation_policies_locked_v1.yaml \
  --data-root data_raw/compmo \
  --device cuda
```

The evaluator first reproduces stage 0 and requires exact F1@5 agreement with
the original `0.45/30` working-decoder matrix. It then applies each seed-specific
locked policy without recalibration to stages 0--4 and every validation task,
writing per-seed matrices, CL summaries, and mean plus/minus sample standard
deviation aggregates. The command has no test-split option and records
`test_accessed: false` in its outputs.

### Locked final continual-learning test

After the calibrated validation trajectories and their reports are frozen, the
CL final-test protocol is committed as
`configs/evaluation/cl_test_locked_v1.yaml`. It references the immutable
training, calibration, validation-policy, and task-definition locks by SHA-256;
therefore the 36 after-task checkpoints and all 12 model-policy trajectories
remain exactly those selected before test access.

The final test uses every held-out sequence that can be assigned unambiguously
to one semantic task by the locked taxonomy. Source sequences remain disjoint
across tasks, ambiguous captions are excluded, and the four task metrics are
combined by equal macro averaging. No per-task test sample count is selected or
tuned. The deterministic test-task manifest is created only after the explicit
test gate is opened, then stored together with its audit and SHA-256 digest.

After committing the lock, runner, tests, and documentation, verify all source
locks and checkpoints without reading test data:

```bash
python scripts/evaluate_continual_test_locked.py \
  --lock-config configs/evaluation/cl_test_locked_v1.yaml \
  --data-root data_raw/compmo \
  --preflight
```

Run the one-time final CL test on the publication RTX 4090 only after the
preflight succeeds:

```bash
python scripts/evaluate_continual_test_locked.py \
  --lock-config configs/evaluation/cl_test_locked_v1.yaml \
  --data-root data_raw/compmo \
  --output-dir outputs/final_test/cl_final_test_v1 \
  --device cuda \
  --allow-test
```

The runner rejects an uncommitted lock, modified tracked code, mismatched source
locks or checkpoint hashes, a changed test split, and the wrong GPU. It
reconstructs stages 0--4 on all four held-out semantic tasks with the unchanged
validation-selected policies, saves predictions for every one of the 240 matrix
cells, and writes per-seed CL summaries plus cross-seed mean and sample standard
deviation. Add `--resume` after an interruption; a completed model trajectory is
not repeated. Test outputs record `test_accessed: true` and may not be used to
revise checkpoints, thresholds, halt policies, task rules, or reporting choices.

The runner writes `checkpoints/recovery.pt` throughout every task stage. Resume
an interrupted run with the same protocol, model config, manifest, and seed:

```bash
python scripts/train_continual.py \
  --config configs/iid/ta_hrm.yaml \
  --protocol-config configs/continual/task_il_main.yaml \
  --task-manifest outputs/manifests/task_il_main_v1.json \
  --data-root data_raw/compmo \
  --seed 42 \
  --resume outputs/continual/<run>/checkpoints/recovery.pt \
  --device cuda
```

Before the main experiments, generate a separate development manifest with
`configs/continual/task_il_smoke.yaml` and run one seed. This smoke protocol is
explicitly marked as development-only and uses 100/25 instances and one epoch
per task; its results must not be mixed with the main experiment.

## Evaluation protocol

Decoder thresholds and minimum peak distances are selected only on validation data. Test evaluation requires an explicit gate:

```bash
python scripts/evaluate.py \
  --checkpoint outputs/iid/<run>/checkpoints/best.pt \
  --data-root data_raw/compmo \
  --split test \
  --allow-test \
  --tolerances 0 1 3 5 10 \
  --device cuda
```

Primary event metrics are precision, recall, F1, AP, count error, and localization MAE at predefined temporal tolerances. `F1@0` denotes exact-frame boundary matching. TA-HRM-ACT additionally reports mean high cycles and the fraction of sequences assigned to every depth.

### Locked final IID test

After model selection, the final protocol is frozen in
`configs/evaluation/iid_test_locked.yaml`. It records every selected checkpoint,
its SHA-256 digest, its validation calibration and digest, the seed-specific
decoder policy, the ACT quality and compute policies, the test-split digest, and
the complete metric set. Commit the lock before opening the held-out split.

Run the complete three-model, three-seed evaluation with one command:

```bash
python scripts/evaluate_locked_test.py \
  --lock-config configs/evaluation/iid_test_locked.yaml \
  --data-root data_raw/compmo \
  --output-dir outputs/final_test/iid_final_test_v1 \
  --device cuda \
  --allow-test
```

The runner rejects modified tracked code, an uncommitted lock, mismatched
checkpoint or calibration hashes, a changed test split, and the wrong GPU. It
saves per-sequence predictions, per-run metrics and timing, provenance, and
cross-seed JSON/CSV summaries. An interrupted evaluation can be continued by
adding `--resume`; completed jobs are not repeated.

For model-only compute measurements, profile the same validation batch and
tensor length for every checkpoint. ACT policies must pass their locked halting
threshold explicitly:

```bash
python scripts/profile_compute.py \
  --checkpoint outputs/iid/<run>/checkpoints/best.pt \
  --data-root data_raw/compmo \
  --output outputs/compute/<profile>.json \
  --batch-size 4 \
  --frames 512 \
  --warmup 50 \
  --iterations 200 \
  --act-halt-threshold 0.65 \
  --policy-name best_quality \
  --device cuda
```

Omit `--act-halt-threshold` for Fixed TA-HRM and Transformer checkpoints. The
profile records checkpoint hash, Git revision, GPU, input sequence IDs, valid
lengths, latency, throughput, peak memory, FLOPs, and mean high cycles.

Aggregate the locked profiles after all seeds and ACT policies have completed:

```bash
python scripts/aggregate_compute.py \
  --input-dir outputs/compute/<compute_run>
```

The command first verifies identical Git revision, GPU, input batch, tensor
length, warm-up, and iteration count across profiles. It then writes
`aggregate.json` and `aggregate.csv` containing cross-seed means, sample
standard deviations, per-seed provenance, and relative compute changes against
Fixed TA-HRM.

The completed continual-learning experiment uses the same controlled workload.
Its locked orchestrator resolves all nine final Stage-4 checkpoints and all
twelve model/policy profiles directly from the committed validation-policy lock:

```bash
python scripts/profile_continual_compute_locked.py \
  --protocol-config configs/evaluation/cl_compute_locked_v1.yaml \
  --data-root data_raw/compmo
```

The runner rejects dirty tracked code, an uncommitted protocol, changed policy
or checkpoint hashes, a non-RTX-4090 device, and any profile set that does not
contain exactly three Fixed TA-HRM, three ACT Best Quality, three ACT
Compute-efficient, and three Transformer measurements. It records the exact
validation input-tensor digest and crop positions so the aggregator can enforce
an identical batch across all twelve profiles. Add `--resume` together with the
previous `--output-dir` to continue an interrupted run.

## Curated publication results

The compact, versioned thesis/paper snapshot is stored in [`results/`](results/).
It contains the final IID and CL validation, test, and controlled-compute
aggregates, an analysis-ready cross-regime CSV, source provenance, and SHA-256
integrity manifests. Raw predictions, checkpoints, datasets, and large logs
remain under ignored `outputs/` paths or may be published as release artifacts.

Rebuild the snapshot from the frozen local outputs with:

```bash
python scripts/build_publication_results.py
```

## Reproducibility

- Store the exact Git commit, configuration, task manifest, seed, and calibrated decoder with every result.
- Use identical split IDs, feature settings, batch size, epoch budget, early stopping, and decoder protocol across model comparisons.
- Report mean and standard deviation across seeds.
- Keep the test split closed until the model family and hyperparameters are frozen.

## Method references

- Xu et al., [Dense Motion Captioning](https://openreview.net/forum?id=e4Hyvre4Wa), 3DV 2026. This work introduces the CompMo dataset used here.
- Wang et al., [Hierarchical Reasoning Model](https://arxiv.org/abs/2506.21734), 2025. The official implementation is available at [sapientinc/HRM](https://github.com/sapientinc/HRM). TA-HRM transfers its multi-timescale recurrence, one-step gradient approximation, sequential deep supervision, and Q-based halting ideas to temporal motion boundaries; it is not a drop-in reproduction of the puzzle model.
- Graves, [Adaptive Computation Time for Recurrent Neural Networks](https://arxiv.org/abs/1603.08983), 2016.
- Lin et al., [Focal Loss for Dense Object Detection](https://openaccess.thecvf.com/content_iccv_2017/html/Lin_Focal_Loss_for_ICCV_2017_paper.html), ICCV 2017.

## License

This project is released under the MIT License. CompMo and cited model implementations remain subject to their respective licenses and terms.
