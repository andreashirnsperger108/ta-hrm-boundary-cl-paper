# Motion Boundary Detection with Pooled Global Context: Early Exit and Continual Learning on CompMo

**Andreas Hirnsperger and Bertram Taetz** · [Manuscript](paper/main.tex) · [Figures](paper/figures/) · [Analysis protocols](paper/analysis/)

This repository contains the paper and research code for TA-HRM (Temporally Aware Hierarchical Reasoning Model).
We study where one action ends and another begins in 3D motion sequences, how early the model can stop processing an input, and how performance changes as it learns four motion domains in sequence.

Hugging Face: [Model checkpoints](https://huggingface.co/andreashirnsperger108/ta-hrm-compmo-checkpoints) · [Per-sequence predictions](https://huggingface.co/datasets/andreashirnsperger108/ta-hrm-compmo-predictions)

## Main results

F1@5 counts a predicted boundary as correct if it matches a reference within five frames, with one-to-one matching.
Values are test means ± sample standard deviations across seeds 42, 123, and 456.

| Model or policy | IID F1@5 | Final CL macro-F1@5 |
|---|---:|---:|
| Fixed TA-HRM (three cycles) | 0.9541 ± 0.0029 | 0.9536 ± 0.0060 |
| TA-HRM-ACT, quality (ACT-Q) | 0.9570 ± 0.0019 | 0.9481 ± 0.0056 |
| TA-HRM-ACT, compute-efficient (ACT-E) | 0.9569 ± 0.0017 | 0.9470 ± 0.0048 |
| Local Transformer | 0.8096 ± 0.0085 | 0.9209 ± 0.0200 |

Compare rows **within** a column. IID evaluates all boundaries in full sequences. Domain-incremental continual learning (CL) evaluates designated boundaries in cropped windows and weights the four domains equally after the last training stage.

## Paper analyses

- **[Early exit](paper/analysis/early_exit.md):** On the same frozen ACT backbone, we calibrated a separate decoder for each fixed depth (one, two, or three cycles) and compared these exits with ACT-Q, ACT-E, a confidence rule, and a reference-based oracle. One cycle was fastest (4.60 ms per batch of four in both regimes) and nearly matched the best deployable policy: 0.95688 vs. 0.95703 IID and 0.94700 vs. 0.94837 final CL. ACT-E always stopped after one cycle. The oracle reached 0.96319 and 0.95629, respectively, but requires ground truth.
- **[Transformer windows](paper/analysis/transformer_window_test.md):** With frozen weights and the original decoder, we compared aligned 256-frame windows, a 128-frame shift, alternating shifts (0/128/0), and overlapping windows (stride 128). Overlap raised IID F1@5 from 0.8096 to 0.8162 at about 31% higher forward latency. This comparison tests window placement, not the effect of recurrence in isolation.
- **[CL center prior](paper/analysis/cl_center_prior.md):** Predicting the midpoint of each unpadded window without motion features yielded 0.4000 macro-F1@5. This quantifies the positional information supplied by window construction.
- **[Paired bootstrap](paper/analysis/bootstrap_all_predictions.md) and [early-exit contrasts](paper/analysis/bootstrap_early_exit.md):** We report 95% percentile intervals from 20,000 paired sequence resamples. Each draw uses the same sequences across policies and seeds. CL resamples within each task, keeping windows from a sequence together. The intervals reflect test-set sampling uncertainty for the fitted models, not variability from retraining.
- **[CompMo validity audit](paper/analysis/compmo_validity.md):** We checked source-clip reuse, possible stitching cues, reference spacing, and signed localization errors.

## Models

- **TA-HRM** (`ta_hrm`): a fixed-depth hierarchical motion reasoner with three high cycles, two low steps per high cycle, one-step gradients, and Wang-style sequential deep supervision.
- **TA-HRM-ACT** (`ta_hrm_act`): a halt–continue head selects between one and three cycles. We train the backbone first, then freeze it and train the head. In IID, ACT reuses the seed-matched Fixed TA-HRM backbone; in CL, it follows its own training trajectory.
- **Transformer** (`transition_transformer`): a non-hierarchical baseline using the same motion features, temporal encoder, boundary head, loss, and data protocol.

All models predict one boundary logit for every valid transition between consecutive motion frames. Root-relative joint positions, velocities, and accelerations are enabled in all reference configurations.

The code sometimes calls the halt–continue head the **Q-head** (`q_head`).

## Repository layout

```text
paper/         Manuscript, references, and figures
paper/analysis/  Protocols for the supplementary experiments and audits
configs/       IID, continual-learning, and locked evaluation protocols
scripts/       Data preparation, training, evaluation, profiling, and figures
src/ta_hrm/    Models and experiment implementation
results/       Versioned result aggregates and SHA-256 manifests
figure_data/   Curated values for the CL matrix figures
tests/         Automated tests
```

| Task | Main scripts |
|---|---|
| Prepare data | `prepare_compmo.py`, `prepare_continual_tasks.py` |
| Train models | `run_seeds.py`, `train_continual.py` |
| Calibrate policies | `calibrate.py`, `calibrate_continual.py` |
| Evaluate locked tests | `evaluate_locked_test.py`, `evaluate_continual_test_locked.py` |
| Profile compute | `profile_compute.py`, `profile_continual_compute_locked.py` |
| Produce results and figures | `build_publication_results.py`, `generate_thesis_figures.py` |
| Compare early exits | `run_early_exit.py`, `summarize_early_exit.py` |
| Test Transformer windows | `run_transformer_window_test.py` |
| Evaluate the CL center prior | `evaluate_cl_center_prior.py` |
| Estimate paired intervals | `bootstrap_all_predictions.py`, `bootstrap_early_exit.py` |
| Audit CompMo | `audit_compmo_validity.py` |

## Figures

To rebuild the paper's [signed-offset figure](paper/figures/iid_signed_offsets.pdf), first run the [validity audit](paper/analysis/compmo_validity.md) with the locked evaluation artifacts and CompMo. Then render the resulting `outputs/paper/compmo_validity/offset_histogram.csv`:

```bash
python scripts/generate_thesis_figures.py --paper-offset-only --output-dir outputs/paper/figures_rebuilt
```

### Thesis figures

All 16 figures used in the thesis, plus two supplementary diagnostic charts, are
generated by a single deterministic Matplotlib script. Empirical charts read
the curated, versioned aggregates in `results/`; CL matrix plots additionally
read `figure_data/figure_matrices.json`. Architecture diagrams are drawn from
the documented model configurations. The script does not require private
training outputs or a text-to-image generator.

```bash
python scripts/generate_thesis_figures.py --output-dir outputs/reports/figures_ueberarbeitet
```

The command writes each figure as PNG and PDF and emits `dateien.json` to map
figure names to files. Figure production was assisted by Codex; the author
verified the code, source values, diagram labels, and final renders.

## Installation

Python 3.10 or newer and a CUDA-enabled PyTorch installation are recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev,figures]"
```

The `figures` extra installs pandas, Matplotlib, and ReportLab for
`scripts/generate_thesis_figures.py`; the training code does not require them.

## Data preparation

```bash
python scripts/prepare_compmo.py --output-dir data_raw/compmo
```

[CompMo](https://huggingface.co/datasets/Xusy2333/DEMO) provides disjoint train, validation, and test sequences. Individual source clips may recur across splits. See the [paper](paper/main.tex) for a detailed analysis.

CompMo validation IDs are read from `val.txt` but their motion files reside in the extracted `train/` directory. The held-out test split is not used for model selection or calibration.

## IID experiments

The historical `configs/iid/*.yaml` files specify 5,000 training and 625
validation sequences and remain unchanged because the locked CL protocol
references their hashes. They are **not** the configurations of the reported
IID runs reported in the paper. Reproduction recipes for the latter are under
`configs/iid/thesis_main/` and specify 20,000 training and 2,500 validation
sequences. These recipes were reconstructed after the runs from their saved
effective configurations; they are not presented as files committed before
training. The retained `outputs/iid/<run>/config.json` files are the historical
per-run records. Fixed TA-HRM seed 42 used `[1, 3, 5, 10]` for its training-time
decoder tolerance list, while seeds 123 and 456 used `[0, 1, 3, 5, 10]`.
The final locked IID test evaluates the declared test tolerances for every seed.

Train fixed-depth TA-HRM:

```bash
python scripts/train_chunked.py \
  --config configs/iid/thesis_main/ta_hrm_seed42.yaml \
  --data-root data_raw/compmo \
  --output-dir outputs/iid \
  --device cuda
```

Train TA-HRM-ACT stage 2 from the selected TA-HRM checkpoint:

```bash
python scripts/train_chunked.py \
  --config configs/iid/thesis_main/ta_hrm_act.yaml \
  --data-root data_raw/compmo \
  --output-dir outputs/iid \
  --init-checkpoint outputs/iid/<ta_hrm_run>/checkpoints/best.pt \
  --device cuda
```

Train the Transformer baseline:

```bash
python scripts/train_chunked.py \
  --config configs/iid/thesis_main/transformer.yaml \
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

For TA-HRM-ACT, jointly sweep the halting policy and decoder after training the halt–continue head:

```bash
python scripts/calibrate.py \
  --config outputs/iid/<act_run>/config.json \
  --data-root data_raw/compmo \
  --checkpoint outputs/iid/<act_run>/checkpoints/best.pt \
  --act-halt-thresholds 0.35 0.45 0.55 0.65 0.75 \
  --device cuda
```

For all three predefined seeds, launch Fixed TA-HRM in two batches to preserve
the seed-42 training-time tolerance setting:

```bash
python scripts/run_seeds.py \
  --config configs/iid/thesis_main/ta_hrm_seed42.yaml \
  --data-root data_raw/compmo \
  --output-dir outputs/iid \
  --seeds 42
python scripts/run_seeds.py \
  --config configs/iid/thesis_main/ta_hrm.yaml \
  --data-root data_raw/compmo \
  --output-dir outputs/iid \
  --seeds 123 456
```

The same launcher can run the Transformer with
`configs/iid/thesis_main/transformer.yaml` and seeds `42 123 456`. For ACT,
use `configs/iid/thesis_main/ta_hrm_act.yaml`, seeds `42 123 456`, and
`--init-checkpoints` followed by the three **seed-matched** Fixed TA-HRM
`best.pt` paths in that order. The published checkpoint and calibration hashes remain
in `configs/evaluation/iid_test_locked.yaml`; rerunning training creates new
artifacts and does not replace those historical locks.

## Domain-incremental continual learning

All domains share one boundary output. The training runner knows the task order, but the model receives no task ID and does not switch heads. Historical filenames and configuration keys retain the `task_il` label.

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

Train sequentially from random initialization:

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
to one semantic task by the locked taxonomy. Complete CompMo sequences remain disjoint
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

The exploratory attention-window edge diagnostic reuses these frozen
per-sequence predictions and does not train, recalibrate, or select a model. It
first reconstructs each locked run's global one-to-one TP/FP/FN counts and then
stratifies matched reference boundaries by their distance to a 256-frame window
edge. Run it with:

```bash
python scripts/analyze_attention_window_edges.py
```

The compact CSV and JSON outputs are written to
`results/iid/window_edge_analysis/`. The JSON records the source hashes, the
index convention, and the exploratory, non-causal status of the comparison.

For model-only compute measurements, profile the same validation batch and
tensor length for every checkpoint. ACT policies must pass their locked halting
threshold explicitly. The following example uses the IID ACT Best Quality
policy for **seed 42**, whose locked halt threshold is `0.65`:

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

For IID ACT Best Quality, the locked thresholds for seeds 123 and 456 are
`0.40` and `0.50`, respectively; the ACT Compute-efficient threshold is `0.05`
for all three seeds. Read the selected policy for the corresponding checkpoint
from `configs/evaluation/iid_test_locked.yaml` and set `--policy-name` to
`compute_efficient` for that policy. Omit `--act-halt-threshold` for Fixed TA-HRM
and Transformer checkpoints. The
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
integrity manifests. The [manuscript](paper/main.tex) reports the supplementary analyses alongside these original results.

### Using the Hugging Face artifacts

- [Checkpoints](https://huggingface.co/andreashirnsperger108/ta-hrm-compmo-checkpoints): 9 IID checkpoints and 36 CL checkpoints (stages 1–4), with configurations, calibration records, and protocol locks. Use `checkpoint_index.json` to locate a model, seed, and stage. CL stage 0 uses seeded initialization.
- [Predictions](https://huggingface.co/datasets/andreashirnsperger108/ta-hrm-compmo-predictions): 345 decoded JSONL files covering IID, CL, early exits, and Transformer windows. Use `index.json` to identify the experiment. The export omits reference targets, literal sequence IDs, and motion arrays. Follow the dataset card to run `restore_predictions.py` with a separate copy of CompMo before scoring.

The Git repository does not bundle these artifacts, training logs, or CompMo. Local workflows expect experiment files under `outputs/` and CompMo under `data_raw/compmo/`. Restoring predictions for analysis does not require retraining. Rerunning locked inference requires the original checkpoints, calibration records, manifests, and dataset in the expected locations. Fresh training produces new checkpoint hashes and requires a new evaluation lock.

Rebuild the snapshot from the frozen local outputs with:

```bash
python scripts/build_publication_results.py
```

## Reproducibility

Run the repository tests with `python -m unittest discover -s tests -v`.
GitHub CI verifies the public protocols and publication files in a fresh checkout.
Three additional integration tests require the retained local manifests,
calibration artifacts, and checkpoints under `outputs/`. Set the environment
variable `TA_HRM_LOCAL_ARTIFACT_TESTS=1` to run those audits as well; missing or
modified locked inputs then cause a failure. The audits do not run model inference.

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

- Repository code: [MIT](LICENSE).
- Model checkpoints: MIT.
- Per-sequence predictions: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

CompMo and third-party implementations remain subject to their respective terms.
