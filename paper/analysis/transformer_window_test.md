# Frozen Transformer attention-window diagnostic

This IID-only experiment asks whether the original attention-window grid contributes to the Transformer's localization errors. Freeze the original checkpoints and run on full sequences. No training, changes to the input features or positional encoding, new global path, larger window, or ensemble. This does not resolve the matched-compute or hyperparameter limitations of the architecture comparison.

- **Aligned**: the exact original forward, three layers with non-overlapping 256-frame windows starting at frame 0.
- **Shifted**: the same window size and three layers, with the grid shifted by 128 frames in all three. Sequences are padded in already encoded state space, and padding is masked; neither ends nor positions wrap around.
- **Alternating**: original / shifted / original grid across the three layers. Windows do not overlap *within* a layer; the second layer crosses the first layer's seams. This is not a sliding-window ensemble.
- **Overlap**: in every layer, 256-frame windows start every 128 frames from frame 0. Stop adding windows once the entire sequence is covered; mask partial tails and padded batch rows. Average each valid frame's one or two attention outputs **before** the attention residual, then apply the same feed-forward sublayer once. This is one model forward with the same weights, not an ensemble of decoded predictions. Attention processes overlapping frames more than once.

The primary track uses the same original, seed-specific decoder for all four variants. The sensitivity track calibrates each variant on the same recorded 2,500 full validation sequences per seed: thresholds 0.20–0.90 in 0.05 steps, minimum distances 5/10/15/20/30 frames, maximize micro-F1@5, and break ties with the first grid point (lower threshold, then smaller distance). Both tracks use the same logits at test time. Do not select variants, stride, fusion or thresholds on test.

The primary quality endpoints are overall F1@5 and recall among references at most five frames from an **internal edge of the original grid**. Also report overall recall and the reference bins 6–20 and >20 frames from an original internal edge. Use identical bins for all variants; sequence ends are not internal edges, so these numbers need not exactly match the earlier periodic-edge audit. Report paired 95% percentile intervals (20,000 sequence draws, same draws across variants and seeds), with equal seed weighting. These intervals reflect evaluation uncertainty, not variability over newly trained seeds.

The latency profile uses the same 64 full sequences (first 64 unique IDs in lexical order from the official validation split) for all variants and seeds, in 16 batches of four. It uses two untimed rounds and eight measured rounds, rotating variant order by round and batch. Synchronize before and after each forward on the same CUDA device. Report **forward latency per batch**, with mean, median, p95 and median ratio to Aligned. This excludes data loading, input transfer and the decoder, and must not be mixed with end-to-end or per-sequence latency. Profiles include raw times, batch lengths and device metadata.

## Local preflight (no test split)

From the paper-repository root with PyTorch installed:

```powershell
python scripts/run_transformer_window_test.py verify --data-root '..\Masterarbeit_hrm_compmo\data_raw\compmo' --seed 42 --device cpu
```

Repeat with `123` and `456`. This checks locked input hashes, stock/aligned logit identity, shifted-window isolation, no wrap-around, padding, and decoder parity on eight validation sequences per seed. The preflight also independently verifies overlap coverage and averages against one-window-at-a-time attention, including lengths on either side of window boundaries and a fully padded row.

## Future GPU run

Keep the original relative paths when transferring inputs. The original lock is `configs/evaluation/iid_test_locked.yaml`. For each Transformer seed, transfer the locked `best.pt` and `decoder_calibration.json`, plus `data_selection.json` in the same run directory. Also transfer the original `result.json` and `predictions.jsonl` for the three `transformer_seed*__validation_selected` jobs under `outputs/final_test/iid_final_test_v1_20260807_113225/evaluations/`. No ACT or TA-HRM checkpoints are needed. Reuse the same class of GPU and preferably the original software environment (the historical capture records PyTorch 2.8.0+cu128). Use the same device and software runtime for calibration and test. CompMo data can be prepared on the pod with `scripts/prepare_compmo.py`; keep the held-out test archive unopened until the calibration outputs are frozen.

From the pod's paper-repository root, first use validation only:

```bash
set -e
for s in 42 123 456; do
  python scripts/run_transformer_window_test.py verify --data-root data_raw/compmo --seed "$s" --device cuda
  python scripts/run_transformer_window_test.py calibrate --data-root data_raw/compmo --seed "$s" --device cuda
  python scripts/run_transformer_window_test.py profile --data-root data_raw/compmo --seed "$s" --device cuda
done
sha256sum outputs/paper/transformer_window_test/calibrate/seed*/calibration.json \
  > outputs/paper/transformer_window_test/calibrations.sha256
```

Back up the calibration files, hash manifest and `profile/seed*/profile.json`, check the selected policies, then prepare the held-out test data. After approval to run the test:

```bash
set -e
sha256sum -c outputs/paper/transformer_window_test/calibrations.sha256
for s in 42 123 456; do
  cal="outputs/paper/transformer_window_test/calibrate/seed$s/calibration.json"
  digest=$(awk -v path="$cal" '$2 == path {print $1}' outputs/paper/transformer_window_test/calibrations.sha256)
  python scripts/run_transformer_window_test.py test --data-root data_raw/compmo --seed "$s" \
    --device cuda --calibration "$cal" --calibration-sha256 "$digest" --allow-test
done
python scripts/run_transformer_window_test.py summarize --results-dir outputs/paper/transformer_window_test/test
```

The test checks all sequence IDs and targets against the original predictions. The summarizer refuses to publish the comparison if the aligned run's decoded positions or counts differ from the historical reference. If that happens, inspect the saved parity diagnostics and check the environment before interpreting the window variants. Save the entire `outputs/paper/transformer_window_test/` folder, including calibration, profiles, predictions, summaries and bootstrap draws, outside Git.
