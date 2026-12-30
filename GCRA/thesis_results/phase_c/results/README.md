# Phase C — Results and interpretation

Source: [PR #1 aggregate report](https://github.com/riccardo-5/GCRA-ConfidencePropagation/pull/1#issuecomment-8225463843), run commit `757b5b6df1b5a56d09bf1a9d07a02d142b509994`.
Archived JSON is the exact published payload; timing CSV is a lossless tabular
projection of the reported timing summaries, not the individual measurements.
The case frame IDs below also come from the earlier Colab execution log supplied
by the author. Full `checkpoint_audit.json`, `sequence_09.json`, `sequence_10.json`,
`kiss_cpu.json`, `timing_samples.csv`, PNG/PDF panels and NPZ stay on Drive:
`GCRA/thesis_phase_c_v1/757b5b6df1b5a56d09bf1a9d07a02d142b509994/`.
No raw points, labels, images or credentials are included here.

## Checkpoint and numerical controls

- Internal audit succeeded for all six original 200-scan report manifests:
  original checkpoint digest equals the expected SHA-256, and the converted
  weights digest equals the one recorded for every run. No evidence of
  a checkpoint change between these experiments.
- 120 reproduced count vectors (60 per sequence: 24 qualitative and 36 timing
  controls); maximum integer-bin deviation = 0. Confidence-sum checks also
  passed their configured tolerances. This is a sampled reproducibility
  check, not a full repeat of 600 scans or proof of bitwise identical logits.
- External upstream checkpoint identity and actual training split remain
  unverified. The aggregate Boolean cannot distinguish missing upstream
  checkpoint from a hash mismatch. No claim of absence of training leakage.
- Aggregate verification: 114 consistency assertions passed (counts,
  finite timing values, quartile ordering, expected sample sizes, nonnegative
  unsigned times, additive means, paired mean identity and CPU first-frame
  weighted mean). Individual timing samples and hash audit were not available
  through the published comment; these checks do not independently recompute
  quartiles or inspect checkpoint bytes.

## Timing (Tesla T4; milliseconds)

Each sequence uses six distinct active pairs, two repetitions per pair, after
warmup. The paired column is the median of per-repetition differences in total
transfer time, not the difference of the two method medians.

| Sequence | Current inference | Past inference | Fixed transfer | Geometry transfer | Fixed fusion only | Geometry fusion only | Paired transfer delta [Q1, Q3] |
|---|---:|---:|---:|---:|---:|---:|---:|
| 09 | 249.54 | 255.56 | 391.01 | 391.32 | 0.214 | 0.436 | +0.082 [−0.297, +0.357] |
| 10 | 226.72 | 238.10 | 338.48 | 338.56 | 0.216 | 0.469 | +0.115 [−0.954, +0.928] |

The median fusion kernel section takes about 2.04× and 2.17× as long,
but the absolute increase is only 0.222 and 0.253 ms respectively.
The ratio of median kNN time to median Geometry transfer time is 99.10%
and 98.99%; kNN dominates. Median paired deltas are about 0.021% and
0.034% of median Fixed transfer time. Both paired IQRs span zero;
this experiment does not establish a statistically significant speedup or
a formal equivalence bound. In sequence 10 the paired mean is +9.435 ms
(about +2.81% of Fixed mean), much larger than its median; raw repetitions
would be necessary to diagnose the tail. Sequence 09 paired mean +0.131 ms.
The median cold-pair estimates are Fixed/Geometry 914.24/913.89 ms (09)
and 800.58/800.27 ms (10). This is not end-to-end throughput: synchronized
instrumentation adds overhead, I/O, odometry and visualizations are excluded,
and past inference could be cached. No real-time claim.

One-thread KISS-ICP 1.2.3 on Intel Xeon 2.00 GHz, sequence 09, 200 scans:
median 141.73 ms [116.30, 167.56], mean 145.39 ms; first scan 29.01 ms,
remaining 199 median 141.82 ms. The trajectory exactly matches cached pose
elements (maximum absolute difference 0). This verifies repeatability of
that configuration on that sample, not geometric accuracy against ground
truth. CPU time is separate from GPU timing, with file reads and hashing
excluded. The registration median corresponds numerically to ~7.06 scans/s;
not a sustained or end-to-end FPS measurement.

## Qualitative controls

Signed net counts of additional correct predictions on the same valid
transferred points (not the number of corrections alone):

| Sequence | Frame | Geometry − Fixed | Geometry − Source |
|---|---:|---:|---:|
| 09 | 133 | +610 | +349 |
| 09 | 174 | −1085 | +1784 |
| 10 | 176 | +718 | −439 |
| 10 | 060 | −540 | +1011 |

The extreme cases show why correct confidence calibration and beneficial
label transfer are distinct objectives. Geometry can beat Fixed while
still losing to Source (10/176), and can lose to Fixed while improving over
Source (09/174, 10/060). The four cases were intentionally selected by
extrema, not representatively sampled, and do not establish which semantic
classes or spatial regions explain the errors. PNG/PDF panels were generated
on Drive by the workflow, but their visual contents have not been independently
inspected here. They need visual review before thesis inclusion.

## Implication for the bachelor thesis

Keep frozen Source, Fixed and Geometry as the main narrative; Ratio as a
compact ablation and KITTI/KISS-ICP as a secondary pose comparison, not a
claim that KISS-ICP is always superior. Geometry has lower ECE than Fixed
on transferred points on all three sequences (08/09/10), with global
mIoU trade-offs; it has lower transferred accuracy than Fixed on 08 and
09, higher on 10, and lowers acceptance coverage at the fixed threshold.
The transferred ECE on 10 is still above Source. It improves global mIoU
over Source on all three sampled sequences, not by a large amount on 10.
Thus describe improved local reliability relative to fixed fusion, not
universal segmentation superiority. The timing indicates the extra fusion
arithmetic is inexpensive in this benchmark; no need to introduce additional
architectural complexity for the thesis. See the parent Phase A tables.
09 was evaluated after parameter freeze; 08 and 10 helped select the method.
7-class mapping, 200 scans/sequence, no statistical significance or external
checkpoint provenance claims. Actual images and training lineage remain
limitations. No algorithm, hyperparameter, checkpoint or baseline changes.
