# Experimental results and discussion

English thesis chapter draft, consistent with the [frozen methodology](methodology.md).
The results are derived exclusively from the original reports archived during
phases A–C; no new run, pipeline modification or hyperparameter selection was
performed. Tables are derived from the final and ablation CSVs and the phase C
JSON report. All mIoU, accuracy, ECE and coverage values are percentages; pp
denotes percentage points, not relative percentage change. Values are rounded
for presentation only; differences are calculated before rounding.

## 1. Protocol and objectives

The experimental analysis distinguishes three aspects: the effect of test-time
augmentation and target selection, the semantic and calibration contribution
of fusion variants, and the impact of estimated poses instead of official KITTI
poses. Evaluation covers the first 200 scans of each of sequences 08, 09 and
10, for 600 distinct scans. A frozen seven-superclass MinkUNet18 model is used
without weight updates. Non-evaluable labels are ignored.

| Sequence | Global points | KISS-ICP transferred points | Transferred share (%) |
|---|---:|---:|---:|
| 08 | 23,358,158 | 1,234,717 | 5.29 |
| 09 | 24,876,343 | 1,574,503 | 6.33 |
| 10 | 24,077,046 | 1,036,037 | 4.30 |

The total support comprises 72,311,547 valid point observations (not unique
physical points in space) and 3,845,257 observations transferred with KISS-ICP.
The regions `all`, `far` and `transferred` overlap and their counts must not
be added together. The project's seven-class mapping differs from official
SemanticKITTI and upstream GIPSO, precluding direct leaderboard comparisons.
Sequence 08 guided ablations, 10 informed method selection, and 09 was evaluated
after configuration freeze. "Independent" refers to experimental order, not
certified absence of overlap with historical checkpoint training.

## 2. Preliminary ablations: TTA and target selection

On sequence 08 the single-view Source network achieves 41.004% mIoU and
27.781% global ECE. Arithmetic aggregation of four views (TTA) decreases
global ECE to 19.001%, but also mIoU to 40.359%; global accuracy decreases
from 60.208% to 58.856%. Aggregation is therefore better calibrated according
to the ECE used, but less accurate. Individual transformed views yield
38.511%, 36.471% and 35.323% mIoU, below the identity view. This does not imply
TTA is inherently ineffective: it concerns the transformations, model and
aggregation evaluated here.

With OR selection and fixed fusion, single-view propagation with KISS-ICP
achieves 42.247% mIoU versus 41.549% with KITTI. With four views the
corresponding variants achieve 40.701% and 40.700%. The KISS-ICP advantage
over KITTI decreases from approximately 0.698 pp to 0.0005 pp. This suggests
that multiview aggregation attenuates the observed geometric effect in this
protocol, without identifying a unique cause or demonstrating a generalizable
causal interaction.

The second ablation distinguishes target eligibility criteria. The table
reports global mIoU (%) on sequence 08 only, using the original gate names.

| Gate | KITTI (1 view) | KISS-ICP (1 view) | SuMa (1 view) | KISS-ICP (4 views) |
|---|---:|---:|---:|---:|
| or | 41.549 | 42.247 | 42.226 | 40.701 |
| distance | 40.991 | 41.003 | 41.003 | 40.356 |
| confidence | 41.565 | 42.258 | 42.235 | 40.701 |
| and | 41.006 | 41.014 | 41.013 | 40.357 |
| agree | 41.078 | 41.127 | 41.122 | 40.297 |
| disagree | 41.476 | 42.127 | 42.111 | 40.766 |

Distance gating yields results close to Source; confidence gating reproduces
or slightly exceeds OR for all three single-view backends. AND is restrictive
and yields results close to the initial network. View disagreement is more
useful than agreement in the observed protocol; however, it does not exceed
confidence gating in the single-view KISS-ICP configuration and requires
multiview inference. With four views, the KISS-ICP disagree gate slightly
outperforms confidence (40.766% versus 40.701%), but not single-view Source.
For simplicity and based on sequence 08 evidence, a single view and confidence
gate are retained in the final protocol. No new losses, prototypes, EMA or
online adaptation mechanisms are implemented: they are unnecessary to answer
the experimental question.

## 3. Final fusion results

### 3.1. Global performance

Source, Fixed, Ratio and Geometry share the same network and initial
predictions; the three fusion variants use the same pairs and correspondences
for a given backend. Source is reported only once because it is independent
of poses. The table summarizes the final KISS-ICP protocol on three sequences.

| Sequence | Source mIoU | Fixed mIoU | Ratio mIoU | Geometry mIoU | Geometry − Source (pp) | Geometry − Fixed (pp) |
|---|---:|---:|---:|---:|---:|---:|
| 08 | 41.004 | 42.258 | 42.254 | 42.049 | +1.044 | −0.209 |
| 09 | 38.088 | 39.146 | 39.159 | 39.014 | +0.926 | −0.132 |
| 10 | 29.983 | 29.994 | 29.992 | 30.137 | +0.154 | +0.144 |

Fixed improves global mIoU over Source on all three sequences, but on 10 the
gain is only +0.010 pp (and global accuracy is slightly below Source).
Geometry improves over Source in each sample: +1.044 pp, +0.926 pp and
+0.154 pp. Relative to Fixed, it loses 0.209 pp on 08 and 0.132 pp on 09, but
gains 0.144 pp on 10. Ratio is very close to Fixed in global mIoU. These
results do not establish universal superiority of Geometry; modulation aims
at a trade-off between semantic performance and reliability.

Global Geometry ECE is 27.138%, 11.727% and 32.119%, consistently lower than
Fixed (27.493%, 11.786%, 33.083%). On 10, however, it remains slightly above
Source (32.034%). The transferred region accounts for only 4.30–6.33% of
valid points: global metrics can obscure substantial local changes.

In the `far` region (radius above 25 m), Geometry vs Source mIoU changes
are only +0.090, +0.037 and −0.019 pp on the three sequences. Final propagation
uses confidence gating rather than a target distance requirement. We therefore
do not claim a consistent improvement in strictly long-range segmentation.

Plot: [mIoU differences](../figures/delta_miou.pdf).
LaTeX table with global ECE: [fusion_comparison.tex](../tables/fusion_comparison.tex).

### 3.2. Reliability on transferred points

To isolate the fusion effect, valid points on the same KISS-ICP transferred
mask are examined. Fixed can increase confidence even when semantic transfer
is incorrect. The table compares ECE (15 bins).

| Sequence | Source ECE | Fixed ECE | Ratio ECE | Geometry ECE | Relative reduction vs Fixed |
|---|---:|---:|---:|---:|---:|
| 08 | 12.810 | 22.487 | 7.075 | 3.477 | 84.54% |
| 09 | 11.669 | 23.853 | 8.796 | 5.128 | 78.50% |
| 10 | 13.967 | 38.239 | 22.516 | 15.910 | 58.39% |

Moving from Fixed to Ratio already reduces ECE in all three samples; Geometry
adds a further absolute reduction of 3.598, 3.667 and 6.606 pp versus Ratio.
The geometric factor is thus associated with further improvement in local
calibration over the confidence ratio alone, in a controlled fixed-mask
comparison. Relative benefit over Fixed is 84.54%, 78.50% and 58.39%.
These are relative reductions, not percentage points.

On 10, Geometry nevertheless retains a local ECE 1.943 pp above Source.
Source is an important reference: a method may mitigate the overconfidence
introduced by Fixed without improving calibration over the original prediction.

Plot: [ECE on transferred points](../figures/transferred_ece.pdf).

### 3.3. Relationship between accuracy, confidence and pseudo-label selection

| Seq. | Variant | Accuracy (%) | Mean confidence (%) | Coverage (%) | Pseudo-label accuracy (%) |
|---|---|---:|---:|---:|---:|
| 08 | Source | 42.31 | 55.12 | 36.76 | 46.86 |
| 08 | Fixed | 57.64 | 80.13 | 98.45 | 57.89 |
| 08 | Ratio | 57.63 | 62.85 | 58.07 | 62.10 |
| 08 | Geometry | 55.03 | 57.96 | 45.06 | 63.83 |
| 09 | Source | 44.41 | 56.08 | 38.48 | 49.49 |
| 09 | Fixed | 56.11 | 79.96 | 95.80 | 56.90 |
| 09 | Ratio | 56.12 | 64.70 | 65.60 | 65.30 |
| 09 | Geometry | 55.02 | 60.08 | 51.75 | 65.93 |
| 10 | Source | 41.79 | 55.76 | 37.47 | 44.43 |
| 10 | Fixed | 41.55 | 79.79 | 95.80 | 41.78 |
| 10 | Ratio | 41.55 | 64.07 | 63.51 | 47.72 |
| 10 | Geometry | 43.79 | 59.70 | 50.35 | 49.90 |

Fixed fusion raises mean confidence of transferred points towards 80% in all
sequences while accuracy ranges from 41.55% to 57.64%. This represents substantial
average overestimation of correctness, especially on 10. Geometry reduces mean
confidence towards 58–60%. On 08 and 09 local accuracy is below Fixed (by 2.62
and 1.08 pp), while on 10 it is higher by 2.24 pp. It is higher than Source on
all sequences. Local Geometry mIoU is above Fixed and Ratio in all three
samples, but mIoU and accuracy measure different aspects of class-level errors.

Relative to Source, Geometry yields net gains of 157,008, 167,090 and 20,694
correctly classified observations on the same transferred points. These are
not counts of corrections alone: some initially correct points are harmed.
Net gains are derived from support × accuracy difference and rounded to the
nearest integer. The net contribution to global accuracy agrees, within
numerical precision, with the net gain in the transferred region.

At the 0.60 acceptance threshold, Geometry increases accepted pseudo-label
precision over Fixed but reduces local coverage from 98.45% to 45.06% on 08,
95.80% to 51.75% on 09 and 95.80% to 50.35% on 10. This is selectivity,
not demonstrated superiority at equal coverage. Risk–coverage curves or
measurements at additional thresholds would be needed; archived data do not
permit reconstructing these curves. Furthermore, ECE is computed over all
points on the mask, not just accepted points: higher precision on the selected
subset alone cannot explain the ECE reduction.

Plot: [precision/coverage at fixed threshold](../figures/precision_coverage.pdf).
LaTeX table: [transferred_comparison.tex](../tables/transferred_comparison.tex).

## 4. KITTI and KISS-ICP pose comparison

KISS-ICP pose estimation was evaluated as a possible alternative for geometric
alignment. Temporal pair selection remains anchored to KITTI poses: changing
backend compares relative transformation effects without demonstrating a system
fully independent of KITTI.

| Seq. | Variant | KITTI mIoU (%) | KISS-ICP mIoU (%) | KISS − KITTI (pp) |
|---|---|---:|---:|---:|
| 09 | Fixed | 39.149 | 39.146 | −0.003 |
| 09 | Ratio | 39.163 | 39.159 | −0.005 |
| 09 | Geometry | 38.963 | 39.014 | +0.051 |
| 10 | Fixed | 29.986 | 29.994 | +0.008 |
| 10 | Ratio | 29.986 | 29.992 | +0.006 |
| 10 | Geometry | 30.131 | 30.137 | +0.007 |

The maximum absolute global mIoU difference in this comparison is approximately
0.051 pp. Differences may change sign across sequences and variants.
On the common mask of 09 (1,509,589 points), Geometry achieves 21.015% mIoU
with KISS-ICP and 21.337% with KITTI; on 10 (1,012,314 points), respectively
17.555% and 17.556%. These results support feasibility of the alternative
backend, not systematic superiority. The common-mask comparison controls
support, not the identity of specific correspondences.

The thesis contribution should therefore be identified in fusion modulation,
not odometry. KISS-ICP remains a useful reproducible instrumental comparison,
not a requirement for the proposed method. See [pose_comparison.tex](../tables/pose_comparison.tex)
and the complete CSVs for other metrics.

## 5. Qualitative results

Figures illustrate four extreme frames by net Geometry − Fixed change on
valid transferred points. A maximum and minimum were intentionally selected
per sequence, not representative samples.

| Seq./frame | Source (%) | Fixed (%) | Geometry (%) | Net Geometry − Source | Net Geometry − Fixed |
|---|---:|---:|---:|---:|---:|
| 09/133 | 42.0 | 40.4 | 44.2 | +349 | +610 |
| 09/174 | 38.2 | 65.5 | 55.2 | +1784 | −1085 |
| 10/176 | 43.1 | 30.6 | 38.4 | −439 | +718 |
| 10/060 | 42.3 | 62.2 | 55.3 | +1011 | −540 |

Frame 09/133 shows localized corrections near the road branch and semantic
boundaries. In 10/176, attenuation improves Fixed but does not restore Source
performance: an example of negative transfer. Frames 09/174 and 10/060 show
the opposite case: Geometry improves Source but relinquishes some useful
Fixed corrections. A terrain/vegetation disagreement remains in 10/060.
The top-down panels alone cannot establish whether the effect is caused by
object motion, drift, vertical error or specific correspondences.

All eight net counts were reconciled with the JSON and PNGs supplied by the
author. Frames 09/133 and 10/176 are proposed for the chapter, the other two
for an appendix. Images remain on Drive; captions, counts and layout limitations
are in the [qualitative review](qualitative_review.md). Panels do not measure
ECE directly; quantitative tables should be used to discuss ECE.

## 6. Computational cost and reproducibility

Median timings (ms) were measured on a Tesla T4, with six distinct active
pairs per sequence, two repetitions per pair after warm-up, CUDA synchronization
and alternating method order.

| Seq. | Current inference | Past inference | Fixed total | Geometry total | Fixed fusion | Geometry fusion |
|---|---:|---:|---:|---:|---:|---:|
| 09 | 249.54 | 255.56 | 391.01 | 391.32 | 0.214 | 0.436 |
| 10 | 226.72 | 238.10 | 338.48 | 338.56 | 0.216 | 0.469 |

Additional fusion-only cost is approximately 0.222 ms and 0.253 ms (differences
between medians). Paired median Geometry − Fixed times for full propagation
are +0.082 ms on 09 and +0.115 ms on 10; interquartile ranges
[−0.297; +0.357] and [−0.954; +0.928] ms cross zero. On 10 the mean paired
difference is +9.435 ms, indicating variability that cannot be diagnosed from
aggregates alone. We do not claim statistical timing equivalence. The ratio
of median kNN search to median Geometry propagation is approximately 99%
in both samples: neighbor search, not alpha modulation, dominates the benchmark.

Estimated median cold-pair cost (two inferences + propagation) is 913.89 ms
on 09 and 800.27 ms on 10 for Geometry. It excludes I/O, odometry and
visualization; previous inference could be reused. It is not end-to-end
latency or a real-time result.

KISS-ICP 1.2.3 was independently benchmarked on CPU with one thread,
200 scans of 09 and deskew disabled. Median time is 141.73 ms and mean
145.39 ms; the reproduced trajectory exactly matches the cached trajectory.
CPU cost must not be mechanically added to GPU timing without measuring
the integrated pipeline. Reproduction demonstrates consistency of the
configuration, not absolute odometry accuracy.

Phase C verified internal checkpoint identity across six manifests and
reproduced 120 sampled count vectors, with maximum integer-bin deviation
of zero. This corroborates reproducibility, not a complete repetition of all
600 scans or bitwise logit identity. See the [phase C report](../phase_c/results/README.md).

## 7. Discussion and limitations

The principal result is reduction of calibration error introduced by fixed
weight propagation through deterministic, local geometric modulation.
Global semantic prediction is not always better than Fixed, but Geometry
retains an advantage over Source in all three samples and reduces local ECE
relative to Fixed and Ratio. Additional Gaussian penalization is simple
to compute and needs no training. These results motivate adaptive weights
when confidence quality is a priority, not guaranteed superiority for every
objective or sequence.

Main limitations:

- Only 200 scans per sequence; 08 and 10 contributed to method selection.
  Sequence-level confidence intervals are unavailable.
- Project-specific seven-superclass mapping precludes direct comparison
  with official/upstream benchmarks.
- Binary identity with the original checkpoint release and the historical
  training split are not certified. Internal consistency does not exclude
  historical overlap.
- Fifteen-bin top-label ECE does not characterize all calibration; unequal
  coverage makes pseudo-label precision conditional. Equal-coverage curves
  are unavailable.
- Final gating does not guarantee distant targets. Pairing remains dependent
  on KITTI, and geometry does not resolve independent object motion or
  occlusions.
- Qualitative comparisons are selected extremes and timings are sampled;
  no statistical equivalence or real-time performance is established.
- No weight updates or retraining experiments with pseudo-labels. It cannot
  be concluded that pseudo-labels would improve later model adaptation.

For a bachelor's thesis, the most natural future work, rather than adding
complexity to the present pipeline, is validation on longer sequences, pairing
derived entirely from KISS-ICP and calibration/coverage comparisons at
equivalent thresholds.

## 8. Summary

A working temporal semantic-distribution transfer pipeline with a frozen
network has been implemented. Adaptive fusion chiefly improves local
calibration over fixed fusion, with small global mIoU changes (and gains over
Source in the samples considered). KISS-ICP is a possible alignment backend,
not the central contribution. Results support the method as an empirical
proposal for more conservative transfer, with modest additional cost in the
benchmark, and clearly identify cases where transfer can be harmful.

## Reproducible material

- [Report index](../report_index.csv), [final metrics](../metrics.csv),
  [ablations](../ablation_metrics.csv), [phase A verification](../verification.json).
- [Provenance and references](../provenance/README.md),
  [bibliography](../provenance/references.bib).
- [Phase C JSON](../phase_c/results/summary.json),
  [aggregate timing](../phase_c/results/timing_summary.csv).
- [Review and captions](qualitative_review.md).
