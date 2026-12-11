# CompMo validity audit

## Rebuild the paper's signed-offset figure

With the project's `figures` dependencies installed, run from the paper repository root:

`python scripts/generate_thesis_figures.py --paper-offset-only --output-dir outputs/paper/figures_rebuilt`

This reads the pooled IID rows of `offset_histogram.csv` and writes `iid_signed_offsets.pdf` without changing the manuscript copy or rebuilding the other figures. Use `--offset-histogram` to point to a different audit output.

This post-hoc audit addresses reference spacing, temporal localization offsets, identifiable source-clip overlap, and possible motion discontinuities around annotated boundaries. It does not run inference, change the splits, or recalibrate any policy.

## Reproduce the audit

From the paper repository root with NumPy installed and the retained IID and CL test files available under `outputs/final_test/`:

```powershell
python scripts/audit_compmo_validity.py --data-root 'C:\Users\User\Desktop\Uni\Data Science M.Sc\Masterarbeit\Masterarbeit_hrm_compmo\data_raw\compmo'
```

For a repeat run, pass a fresh `--output-dir`. The output is local by default, under `outputs/paper/compmo_validity/`. The script checks the released test-split and timeline hashes against the original CL test manifest, reconstructs the reference positions, and verifies all 252 saved prediction files against their official true-positive, false-positive, and false-negative counts.

## Reference spacing and signed offsets

- **IID spacing:** Among all valid, unique consecutive reference transitions in each of the 6,000 test sequences, count gaps strictly below 30 frames. Also report the thresholds actually used by the locked decoders. These are counts of potential competition, not a measured recall loss or a strict recall ceiling at ±5 frames: predictions need not land exactly on their references.
- **CL spacing:** For each designated CL target, find close neighboring annotations in its full sequence and check whether any also falls within the same 512-frame crop. During CL evaluation, the annotation-defined cell mask is applied before score-ordered suppression. A nearby annotated boundary outside the target cell is not another target that the same prediction window must recover.
- **Offsets:** Use the same sorted one-to-one assignment as the official F1@5 scorer and retain the sign (predicted transition minus reference transition). Report histograms and quantiles for matched detections alongside TP, FP, FN and recall, by policy, seed, and CL stage/task. The pooled rows sum counts across seeds. Values outside ±5 frames are not part of the matched-offset histogram.

## Source-clip overlap and stitching cues

- Audit sequence ID intersections and identifiable HumanML3D clip ID intersections across the released logical splits and each retained IID/CL membership snapshot. Both the exact ID and the ID after stripping the documented HumanML3D mirror prefix `M` are reported. This uses the IDs present in the released timeline metadata; segments marked `None` have no auditable ID. The audit does not infer a complete source graph or recover AMASS recording identities.
- The [CompMo paper](https://arxiv.org/html/2511.05369v1#S3.SS2) describes temporal and body-part stitching during motion generation. As an exploratory proxy, compare root step displacement and the RMS second difference of root-relative joint positions at each reference with the mean of two within-sequence controls at −10 and +10 transitions. Controls must be at least six transitions from every annotated boundary. Report the eligible and matched counts, medians, and the fraction where the boundary value exceeds its paired control. The CL rows use the designated targets from the same raw test sequences. This comparison can highlight local cues, but cannot distinguish an assembly artifact from a legitimate action change, assess other kinds of cues, or determine what a trained detector relies on. The mirror naming convention is documented by [HumanML3D](https://github.com/EricGuo5513/HumanML3D#data-structure).

## Output files

- `spacing.csv`: reference-spacing counts and denominators.
- `offset_summary.csv` and `offset_histogram.csv`: localization summaries and signed distributions.
- `source_overlap.csv`: split- and membership-level source overlap and coverage.
- `stitching_proxy.csv`: descriptive paired motion-cue statistics.
- `summary.json`: settings, software versions and SHA-256 digests of the split lists, annotations, prediction files and membership snapshots. The raw motion arrays and output tables are not added to Git.

## Results on the locked data

- **Spacing:** 373 of 24,014 consecutive IID reference pairs are fewer than 30 frames apart, affecting 353 of 6,000 test sequences. In CL, 122 of 5,786 designated targets have a neighbor within 30 frames (48 Locomotion, 31 Posture, 9 Object Interaction, 34 Sports). In all 122 cases, a close neighbor falls within the crop, but the CL decoder is constrained to its target cell.
- **Offsets:** In the pooled IID rows, the median signed offset is zero for all policies and the central 90% of matched offsets runs from −1 to +1 frame. Mean absolute offsets range from 0.44 to 0.51 frames. These are matched-only results; consult the accompanying FN/recall counts before comparing localization quality.
- **Provenance:** The released split lists contain no overlapping composite sequence IDs. The released train and test splits share 2,813 exact IDs from the timeline source field (2,477 after mirror normalization). The actual IID runs share 2,472 mirror-normalized IDs between train and test, covering 5,033 of 6,000 test sequences. The equivalent CL figures are 2,468 IDs and 4,889 of 5,786 test sequences. These are provenance overlaps, not a demonstration of identical resulting CompMo sequences or a quantified effect on the benchmark.
- **Stitching proxy:** Both measures tend to be lower at the annotated transitions than at their paired local controls (30,004 of 30,014 IID references had eligible controls). The boundary exceeds the control in 33.8% of pairs for root displacement and 37.2% for root-relative second differences. There is no descriptive evidence of systematically larger jumps in these two probes, but systematically lower local motion can itself be informative, and no causal inference about stitching or learned shortcuts follows.
