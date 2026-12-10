# Paired bootstrap for the frozen backbone early exit comparison

The analysis reuses all 105 RunPod test prediction files for the six regime-and-seed combinations. It trains no models, runs no inference, and does not change any evaluation policy. It validates the frozen calibration fingerprints and reconstructs the saved event counts and test F1@5 before resampling.

From the paper repository root with NumPy 2.3.5 and the retained RunPod files under `outputs/paper/early_exit/`:

```powershell
python scripts/bootstrap_early_exit.py
```

Default: 20,000 percentile-bootstrap replicates, random seed `20261207`, test sequences as units, and a common draw across policies and model seeds. CL draws are independent by task. If a sequence contains several windows, they are drawn together. Compute micro-F1 at ±5 frames per seed and task, then use an equal task mean for CL and average equally over the three seeds. Random indices are drawn from lexically sorted sequence IDs with NumPy PCG64.

The output includes per-policy and all pairwise intervals; for the main comparisons, the sign is **alternative minus fixed one-cycle exit**. The diagnostic Oracle is reoptimized in each draw within the three frozen decoded fixed-exit choices, separately by seed and CL task. Its interval describes a resampled diagnostic ceiling, not the expected quality of a deployable policy or an operational latency. Latency uses the separate GPU profile and is not resampled here.

Intervals describe test-set sampling uncertainty conditional on the three trained seeds and are not adjusted for multiple comparisons. They are not equivalence or non-inferiority tests.

Outputs in `outputs/paper/bootstrap_early_exit/`: `intervals.csv` (overall IID/CL and individual CL tasks), `bootstrap_replicates.npz` (per-seed arrays), and `summary.json` (settings and input fingerprints). To repeat without overwriting outputs, use a fresh `--output-dir`.
