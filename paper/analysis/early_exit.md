# Frozen backbone early exit protocol

This post-hoc experiment uses the original ACT checkpoint for each combination of regime (IID or final-stage CL) and model seed (42, 123, 456). No weights are fitted. The fixed views load the exact ACT backbone parameters, excluding the Q-head, into the existing fixed-depth TA-HRM implementation.

## Policies and estimators

- **Fixed 1, 2, 3:** One validation-selected decoder per depth. For quality, one forced three-cycle rollout provides all intermediate scores. For latency, the fixed model genuinely executes only the specified number of cycles.
- **Confidence:** Without a learned controller, halt at the first cycle where the maximum boundary probability inside the valid transition mask reaches the cutoff. Otherwise halt at cycle 3. This is a simple peak-based heuristic; one confident peak need not mean that all boundaries have been found. The online implementation removes halted inputs before the next cycle.
- **ACT-Q and ACT-E:** Keep their historical halt and decoder policies unchanged and evaluate them using actual online halting as anchors in the new comparison.
- **Oracle:** For each input, select one of the outputs of the three validation-calibrated fixed policies. Optimize the exact pooled micro-F1 over the choices using fractional optimization; in CL, optimize separately per task and then take the equal task macro-average. This is a bound within that set of three outputs, not over all possible classifiers or decoder parameters. The oracle uses references, so no operational latency is reported.

The fixed-depth decoder grid is the historical threshold grid 0.20–0.90 in steps of 0.05 and minimum distances 5, 10, 15, 20, and 30 frames. Confidence uses the same grid and peak-probability cutoffs 0.65, 0.75, 0.85, 0.90 and 0.95; cutoffs smaller than the decoder threshold are excluded. Each policy maximizes validation F1@5. For confidence ties, prefer fewer mean cycles, then the documented grid order. For fixed-policy ties, use the same threshold-then-distance grid order.

In IID, use the original per-seed validation membership and the complete untrimmed IID test sequences. In CL, use the retained stage-4 checkpoint, original per-task validation membership, and locked test-task windows and masks. Compute event micro-F1 at ±5 frames per IID split or per CL task, then use an equally weighted mean across CL tasks. Across seeds, report the mean and sample standard deviation.

## Local implementation check

From the paper repository root with its Python dependencies installed:

```powershell
python scripts/run_early_exit.py verify --regime iid --seed 42 --data-root '<CompMo root>'
python scripts/run_early_exit.py verify --regime cl --seed 42 --data-root '<CompMo root>'
```

The check uses two validation samples per task, not test data. It compares genuine fixed cycle counts and logits with the corresponding full rollout, confirms that the cached calibration decoder agrees with the existing decoder, and checks the online confidence rule against cached decisions. Repeat with seeds 123 and 456. Small floating-point differences in intermediate states can occur in an adaptively reduced batch; the check uses explicit numerical tolerances for logits.

## Full GPU workflow

The commands below show IID for seed 42. Run the same sequence for all three model seeds in both regimes by changing the `iid` and `42` path components and arguments. These commands require CompMo, the original locally retained checkpoints and validation membership files, and the original CL test manifest. Use separate output folders. Calibration does not start the test; check and freeze all six calibration JSON files before permitting the corresponding test commands.

```bash
python scripts/run_early_exit.py verify --regime iid --seed 42 --data-root data_raw/compmo --device cuda
python scripts/run_early_exit.py calibrate --regime iid --seed 42 --data-root data_raw/compmo --device cuda --output-dir outputs/paper/early_exit/iid/seed42/calibrate
python scripts/run_early_exit.py profile --regime iid --seed 42 --data-root data_raw/compmo --device cuda --calibration outputs/paper/early_exit/iid/seed42/calibrate/calibration.json --output-dir outputs/paper/early_exit/iid/seed42/profile
python scripts/run_early_exit.py test --regime iid --seed 42 --data-root data_raw/compmo --device cuda --calibration outputs/paper/early_exit/iid/seed42/calibrate/calibration.json --allow-test --output-dir outputs/paper/early_exit/iid/seed42/test
python scripts/summarize_early_exit.py
```

Latency is a synchronized FP32 model-forward measurement on an RTX 4090, using the same fixed validation batch of four instances padded to 512 frames across policies and runs. It includes the decision mechanism of each policy but excludes the common final decoder and I/O. It uses 30 warm-up calls and 200 measured calls per policy. These are new measurements for the matched comparison, not replacements for the original profiling results.

The test saves per-instance predictions and depth selections, task-level and aggregate quality, and the calibration and test-manifest fingerprints. The final script combines the six completed profiles and test outputs into `outputs/paper/early_exit/summary.csv`. Outputs are ignored by Git.
