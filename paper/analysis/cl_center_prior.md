# CL center-prior baseline

This diagnostic measures how often crop position alone localizes the designated boundary. The original CL test windows were created around annotated boundaries when possible, and clipped against sequence ends. This is not a full-sequence detector, an independently sampled crop benchmark, or a measure of forgetting.

Use the 5,786 retained windows from the immutable CL test manifest. Use the original crop start and the true unpadded window length (at most 512 pose frames); read only the shape of the local CompMo test arrays. Predict one transition at `crop_start + min(window_length // 2, window_length - 2)`, consistent with the crop construction's integer center and clamped to a valid transition for very short inputs. Do not query motion, a task label, the annotation-defined decoder cell, the target, or a learned model to choose the prediction. The annotated target and independently reconstructed crop start are used only to validate and score the test instance. The supplied window itself still carries annotation-derived position information.

Compare against the original locked **final-stage** predictions (Fixed TA-HRM, ACT-Q, ACT-E, and Transformer, seeds 42/123/456). Recompute the published matching at ±5 frames and verify the saved counts and final mean scores. With one target and one baseline prediction per window, baseline precision, recall and F1@5 are all the hit fraction within each task. Report the mean of the four task-level F1 scores, not the fraction pooled across tasks.

From the paper-repository root, using the local CompMo test data (no training archive or GPU needed):

```powershell
python scripts/evaluate_cl_center_prior.py --data-root '..\Masterarbeit_hrm_compmo\data_raw\compmo'
```

Default: 20,000 paired sequence draws (seed `20261207`), independently within each task; all windows from one sampled sequence are kept together. Compare all policies and seeds on the same resampled sequences. Average tasks equally and then average the three model seeds. The table contains individual point estimates and marginal 95% percentile intervals, plus model-minus-baseline differences. Those contrasts measure evaluation uncertainty conditional on fitted runs, not training variability. They do not measure forgetting, backward transfer, or the causal effect of the decoder mask.

Local outputs under `outputs/paper/cl_center_prior/`: `intervals.csv` (overall and per task), `window_predictions.csv` (geometry, reference, prediction and signed error), `bootstrap_replicates.npz` (task/seed scores), and `summary.json` (configuration, coverage and file fingerprints). Use a fresh `--output-dir` to rerun without overwriting existing results.
