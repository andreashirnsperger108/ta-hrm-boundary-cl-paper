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
  continual/               Semantic Task-IL taxonomy and manifest example
scripts/
  prepare_compmo.py        Download and verify CompMo
  prepare_continual_tasks.py  Build sequence-disjoint task manifests
  train.py                 IID training, recovery, and validation calibration
  train_chunked.py         Memory-safe process restarts for long runs
  calibrate.py             Decoder and ACT halting sweeps on validation data
  evaluate.py              Frozen validation/test evaluation with a test gate
  train_continual.py       Naive Task-IL training from random initialization
  run_seeds.py             Reproducible multi-seed IID launcher
  profile_compute.py       Inference latency, memory, FLOPs, and throughput
  aggregate_compute.py     Cross-seed compute summaries and relative savings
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

Create the four sequence-disjoint semantic boundary tasks:

```bash
python scripts/prepare_continual_tasks.py \
  --definition configs/continual/semantic_tasks.yaml \
  --data-root data_raw/compmo \
  --output outputs/manifests/task_manifest_seed42.json \
  --train-per-task 5000 \
  --val-per-task 625 \
  --seed 42
```

Run naive Task-IL from random initialization:

```bash
python scripts/train_continual.py \
  --config configs/iid/ta_hrm.yaml \
  --task-manifest outputs/manifests/<manifest>.json \
  --data-root data_raw/compmo \
  --output-dir outputs/continual \
  --device cuda
```

Use `configs/iid/ta_hrm_act.yaml` or `configs/iid/transformer.yaml` to select the other model. The runner performs task-local validation and early stopping, restores the best checkpoint for each task, evaluates the complete task matrix after every stage, and reports final average F1, average forgetting, backward transfer, and forward transfer. No replay, regularization, adapters, or distillation are applied in the primary comparison.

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
