# Paired bootstrap across retained test experiments

This post-hoc analysis uses all 252 locked test prediction files: 12 IID jobs and 240 CL cells across Fixed TA-HRM, ACT-Q, ACT-E and the Transformer at seeds 42, 123 and 456. No model is trained, run, or recalibrated. Training diagnostics, validation aggregates without per-instance predictions, and GPU timing records are not test predictions and are outside this bootstrap. New inference experiments will need their own saved predictions and corresponding paired analyses.

Run from the paper repository root with NumPy (the reference run uses 2.3.5) and the original local files under `outputs/final_test/`:

```powershell
python scripts/bootstrap_all_predictions.py
```

By default the script draws 20,000 replicates with PCG64 initialized from `20261207`. To repeat without overwriting existing outputs, pass `--output-dir outputs/paper/bootstrap_all_predictions_repeat`.

## Pairing and estimators

- **IID:** resample 6,000 sequence IDs from the lexically sorted test IDs. Share each draw across all four policies and three seeds. In each resample, sum event counts at tolerance ±5 frames and compute micro-F1 separately for each seed and policy.
- **CL:** resample sequence IDs independently within each task, keeping all associated windows from a drawn sequence together. Share draws across stages 0–4, policies and seeds. Compute micro-F1 within each stage/task cell. Compute final macro-F1 with equal task weights, and Forgetting, BWT and FWT from the paired F1 matrices, using the original definitions.
- Average each point statistic or paired contrast equally across seeds. Report marginal 95% percentile intervals (not multiplicity-adjusted). These describe variation under test-set resampling conditional on the trained checkpoints, not training-seed variability.

The script checks matching references, sequence IDs, CL window coordinates and the original locked counts and scores before reporting estimates. Throughout, signed contrasts mean policy A minus policy B. For Forgetting, a smaller raw score indicates less forgetting.

## Local outputs

Under `outputs/paper/bootstrap_all_predictions/`, `intervals.csv` contains per-policy and all six pairwise intervals for IID F1@5, all CL stage/task F1@5 cells and the four CL summary metrics. `bootstrap_replicates.npz` stores the per-seed draws as NumPy arrays. `summary.json` records coverage, array axes, software versions and SHA-256 hashes of the inputs. These generated artifacts and raw predictions remain outside Git. For the former standalone IID ACT-Q versus ACT-E comparison, select the IID row with policy A = ACT-Q and policy B = ACT-E.
