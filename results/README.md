# Curated publication results

This directory is the compact, versionable result snapshot for the thesis and
potential follow-up paper. It contains deterministic copies of the final IID
and continual-learning aggregates; raw predictions, checkpoints, and large
logs remain outside Git under the local `outputs/` directory, while the
CompMo dataset remains under local `data_raw/`. They are not part of this
versioned snapshot. The snapshot permits independent inspection of the
published aggregates and their hashes, but repeating the exact locked
evaluations requires the original local checkpoints and dataset. The separate
window-edge analysis requires saved IID predictions. New training runs produce
new checkpoint hashes and need a new evaluation lock.

## Contents

- `primary_results.csv`: one analysis-ready row per IID/CL model policy,
  combining final quality, continual-learning metrics, and controlled compute.
- `iid/final_test/`: locked three-seed IID test aggregates and completion marker.
- `iid/compute/`: controlled IID RTX-4090 compute aggregates.
- `iid/window_edge_analysis/`: exploratory post-hoc recall stratification by
  distance to the 256-frame attention-window edge, including source hashes.
- `continual/validation/`: validation-calibrated CL trajectory aggregates.
- `continual/final_test/`: locked three-seed CL test aggregates and completion marker.
- `continual/compute/`: controlled CL RTX-4090 compute aggregates.
- `manifest.json`: source path, byte count, and SHA-256 for every copied artifact.
- `manifest.sha256`: integrity hashes for the complete snapshot except itself.

Published CSV and JSON files use UTF-8 with LF line endings. In `manifest.json`,
`sha256` and `bytes` describe the published file; `source_sha256` and
`source_bytes` retain the exact fingerprint of the original local source before
line-ending normalization. This packaging step changes no numerical values or
historical checkpoint, calibration, or test locks.

All uncertainty values use the sample standard deviation across seeds 42, 123,
and 456. ACT Compute-efficient is a secondary efficiency policy; the other
reported model policies are primary comparisons. The controlled compute runs
use a shared validation batch of four sequences with 512 frames on an NVIDIA
GeForce RTX 4090, 50 warm-up passes, and 200 measured passes.

The IID and continual rows in `primary_results.csv` are intentionally colocated
for reporting convenience but are not a paired cross-regime test. IID quality
uses 6,000 full-sequence test evaluations per job, whereas CL quality is the
equal-macro final average over four semantic, boundary-centered Task-IL test
sets containing 5,786 eligible instances. Absolute IID-versus-CL differences
must therefore not be interpreted as causal forgetting or improvement.

Rebuild from the retained local outputs with:

```bash
python scripts/build_publication_results.py
```

The script requires the exact frozen source runs named in its source map and
fails if any source is missing or a copied hash differs.

The window-edge diagnostic is generated separately from the retained locked IID
predictions with `python scripts/analyze_attention_window_edges.py`. It verifies
the official TP/FP/FN totals before stratification and must be interpreted as a
descriptive sensitivity analysis rather than a causal architecture ablation.
