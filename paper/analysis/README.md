# Post-hoc IID bootstrap for ACT-Q versus ACT-E

This analysis compares the two previously locked IID ACT policies using their saved test predictions. It runs neither inference nor training and makes no changes to thresholds, checkpoints, or the original results.

## Reproduce the analysis

From the paper repository root, with the original IID evaluation artifacts available:

```powershell
python -m pip install numpy==2.3.5
python scripts/bootstrap_iid_act.py
```

Only NumPy is needed for this script. The default inputs are the six ACT policy jobs under `outputs/final_test/iid_final_test_v1_20260807_113225/evaluations/`. Each job supplies `predictions.jsonl` and the locked `result.json`. To regenerate the analysis after the default output folder has been populated, use a fresh folder:

```powershell
python scripts/bootstrap_iid_act.py --output-dir outputs/paper/bootstrap_iid_act_repeat
```

## Estimator and resampling

- The script verifies identical sequence IDs and reference boundaries across both policies and all three checkpoint seeds (42, 123, 456). It also checks that the two policies use the same checkpoint within a seed, and reconstructs the original true-positive, false-positive, and false-negative counts with one-to-one matching within five frames.
- Each of the 20,000 replicates draws 6,000 sequence IDs with replacement from the lexically sorted test IDs. The same draw is used across both policies and all three seeds. Random indices come from NumPy PCG64 initialized with seed `20261207`.
- Within each seed, event counts are summed over the sampled sequences and converted to micro-F1. The statistic is ACT-Q minus ACT-E, averaged equally across the three seeds. The 2.5th and 97.5th percentiles give the 95% percentile interval.

The interval measures evaluation-set sampling uncertainty conditional on the three trained seeds. It does not measure variability from training additional seeds, and an interval crossing zero does not establish equivalence.

## Outputs

The default local output folder is `outputs/paper/bootstrap_iid_act/`. The `summary.json` records software versions, input SHA-256 digests, settings, point estimates, and the interval. The `bootstrap_deltas.csv` records the aggregate and per-seed F1 differences of each replicate. Existing output files are not overwritten. The raw predictions and generated run files remain outside Git.
