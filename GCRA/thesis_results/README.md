# GCRA-Adapted — consolidated thesis results

Consolidated on 2026-12-30 from the six published aggregate reports on
[PR #1](https://github.com/riccardo-5/GCRA-ConfidencePropagation/pull/1).
The experiments are frozen; this directory contains only reporting artifacts
and a CPU post-processing script.

## Files and reproduction

- **metrics.csv**: 72 canonical final rows, with full-precision fractions and counts.
- **ablation_metrics.csv**: 256 rows from the initial TTA/pose and target gate
  ablations on sequence 08. Keep these out of the final comparisons.
- **raw_reports/**: all six JSON payloads, with original comment ID, URL,
  heading and experiment commit. The JSON is reformatted, not recomputed.
- **report_index.csv**: all 348 original row keys mapped to their CSV row,
  including aliases. Use (report_id, raw_key, csv) to follow the provenance.
- **verification.json**: source file SHA-256, validation results and row totals.
- **figure_data.csv**: numerical inputs to the three charts, with units in the
  column names.
- **tables/**: LaTeX table snippets (requires `booktabs`) with percentages,
  rounded to three decimal places. No synthetic results for untested variants.
- **figures/**: vector PDF and SVG for mIoU gain, transferred-point ECE and
  coverage versus pseudo-label accuracy.
- **build.py**: regenerate all derived artifacts with Python 3, NumPy and
  Matplotlib (used NumPy 2.3.5 and Matplotlib 3.10.8). From repository root:

```sh
python GCRA/thesis_results/build.py
```

No GPU, dataset download, checkpoint or GitHub token is required to reproduce
the tables and figures. This does not rerun inference.

## Source selection and deduplication

| Report | Sequence | Role | Experiment commit |
|---|---|---|---|
| [7809161754](https://github.com/riccardo-5/GCRA-ConfidencePropagation/pull/1#issuecomment-7809161754) | 08 | Baseline/TTA/pose ablation | d1f46c48811c047588be436f370ec3e29ab83f65 |
| [7810266168](https://github.com/riccardo-5/GCRA-ConfidencePropagation/pull/1#issuecomment-7810266168) | 08 | Target gate ablation | e0258796193e1c262d127df1c74ae39e13d7a496 |
| [7811100109](https://github.com/riccardo-5/GCRA-ConfidencePropagation/pull/1#issuecomment-7811100109) | 08 | Final KISS-ICP fusion | 5371f330874541fc94ea6eb892fea20a82b080b2 |
| [7811614486](https://github.com/riccardo-5/GCRA-ConfidencePropagation/pull/1#issuecomment-7811614486) | 10 | Reproduction control | 5d53d76658cb1dbbc6abd9eda61fed3a67910fa8 |
| [7812075227](https://github.com/riccardo-5/GCRA-ConfidencePropagation/pull/1#issuecomment-7812075227) | 09 | Final pose/fusion comparison | 9f7575e089c45b7a861f71dff1a109bd7da0fde5 |
| [7812245740](https://github.com/riccardo-5/GCRA-ConfidencePropagation/pull/1#issuecomment-7812245740) | 10 | Final pose/fusion comparison | 9f7575e089c45b7a861f71dff1a109bd7da0fde5 |

The 10 reproduction run matches all 12 corresponding final KISS-ICP rows
exactly, including per-class IoU. It remains archived but is excluded from
the canonical CSV. Source predictions on all/far points are identical
across poses and are stored once per sequence (pose=shared).
The two earlier 08 reports reference the canonical Source all/far
rows; their original values remain in the JSON. The gate report rounds the
per-class IoU to eight decimals, so alias checks allow 5e-9 there.
Pose-specific Source transferred/common rows remain available for paired
comparisons. Common is duplicated by pose in the final table to preserve
the comparison keys; do not sum it across poses.

Counts: 348 raw rows = 72 final + 256 ablation + 20 alias rows
(12 reproduction, 4 final shared Source, 4 ablation Source references).
There are 3 canonical global Source rows. The primary KISS-ICP comparisons
use 600 scans, 72,311,547 evaluated point observations and 3,845,257
transferred point observations. Counts are not summed over methods.

## Metric definitions and protocol

The evaluation is on the first 200 scans of SemanticKITTI odometry
sequences 08, 09 and 10; the repository uses **seven remapped classes**
(vehicle, pedestrian, road, sidewalk, terrain, manmade, vegetation).
The result therefore must not be presented as standard 19-class
SemanticKITTI leaderboard mIoU. Ignored labels are excluded.

The implementation at the final experimental commit is
[`metrics08.py`](../scripts/metrics08.py),
[`fusion08.py`](../scripts/fusion08.py), and
[`semantic-kitti.yaml`](../utils/_resources/semantic-kitti.yaml).
mIoU is the unweighted mean of the per-class IoUs with nonempty unions;
accuracy is the fraction of correct predictions; confidence is max
class probability; coverage is the fraction with confidence >= 0.60;
pseudo_accuracy is the accuracy among accepted points. ECE uses 15
equal-width confidence bins and pools point counts within each reported
region. All scalar values and class IoUs are fractions in the CSV.
Figures and LaTeX tables convert them to percentages. Differences between
percentages are in percentage points (pp).

Regions: all = valid labelled points; far = points beyond 25 m;
transferred = active match mask; common = intersection of KITTI and
KISS-ICP transfer masks on 09/10. Matching neighbours can differ on the
intersection. The ablation file retains the original method and region
names because its masks and TTA protocol differ; "unspecified" means
no unambiguous single pose backend in that original key.

The final protocol uses single-view predictions, frozen model weights and
confidence-only target selection. The original source scan must have
range < 20 m and confidence > 0.85; target confidence < 0.70;
k=5, valid distance < 0.30 m; alpha_max=0.80, sigma=0.15 m.
Fixed uses constant alpha, Ratio uses alpha_max times the transferred
confidence divided by the sum of transferred and current confidence,
and Geometry multiplies Ratio by a Gaussian of the closest valid
matching distance. All three are evaluated on the same transfer mask for
a given pose backend and pairing. Frame pair selection uses KITTI poses
even when KISS-ICP transforms the scans. See the original frozen
[configuration](../configs/adaptation/temporal_tta_synth4d2kitti.yaml). The current [single-view configuration](../configs/adaptation/temporal_confidence_synth4d2kitti.yaml) retains these evaluated values and removes view-count and training options. The archived results remain unchanged; see [historical tooling](../legacy/README.md).

Checkpoint provenance: the repository configuration points to
`../pre_trained_model/source/synth4dkitti/epoch=99-step=12499.ckpt`
and [GCRA README](../README.md) links the pretrained weights. The model
configuration is MinkUNet18, 7 classes. The Colab workflow uses PyTorch
1.13.1+cu117, MinkowskiEngine 0.5.4 and a converted weight-only checkpoint.
The final experiment scripts record hashes and pairing information in
Drive manifests. Those manifests, checkpoint bytes, training split and
training dataset membership were not independently inspected for this
consolidation. The exact upstream training lineage and absence of target
data leakage therefore remain open; the configuration path alone does
not prove provenance. Dataset/pose bytes and GPU runs were not rerun.

## Interpretation for the thesis

| Sequence | Source mIoU (%) | Fixed mIoU (%) | Ratio mIoU (%) | Geometry mIoU (%) | Fixed ECE on transferred (%) | Geometry ECE on transferred (%) |
|---|---:|---:|---:|---:|---:|---:|
| 08 | 41.004 | 42.258 | 42.254 | 42.049 | 22.487 | 3.477 |
| 09 | 38.088 | 39.146 | 39.159 | 39.014 | 23.853 | 5.128 |
| 10 | 29.983 | 29.994 | 29.992 | 30.137 | 38.239 | 15.910 |

Geometry reduces ECE relative to Fixed on matched points in all three
samples (approximately 84.5%, 78.5%, 58.4% relative reductions).
It sacrifices some global mIoU relative to Fixed on 08 and 09, but improves
it on 10 and yields a positive net correct-prediction count there.
On 10 its transferred-point ECE remains above Source. It also accepts
fewer pseudo-labels at the fixed threshold; the accuracy increase among
accepted points does not establish a matched-coverage advantage. The
pose comparison on 09/10 shows very small global mIoU differences. Do not
claim KISS-ICP dominance or full independence from ground-truth odometry.

The 08 sample guided development, 10 informed the method choice and 09
was evaluated after parameters were frozen. These are sample-level
findings, with no uncertainty intervals or significance claims. Global
and transferred regions overlap and should not be pooled by summing
their point counts. Sequence-average mIoU/ECE is descriptive only;
pooled metrics cannot be reconstructed from these aggregate ratios
without underlying confusion matrices and bin counts. Phase A alone does not establish timing or qualitative findings; see the archived Phase C results below.

## Phase B: provenance and bibliography

See [checkpoint provenance and limitations](provenance/README.md), [machine-readable evidence](provenance/evidence.json), and [verified BibTeX references](provenance/references.bib). The CPU-only [checkpoint audit](provenance/audit_checkpoint.py) checks Drive manifests against the cached files without unpickling weights or rerunning inference. External training lineage is not yet certified. GCRA evaluates 17 raw label IDs that GIPSO excludes; see the provenance note for the exact differences.

## Phase C: qualitative and timing protocol

See [Phase C README](phase_c/README.md). Run the pinned Colab entry point [run_colab.py](phase_c/run_colab.py) to audit checkpoint identity, reproduce selected archived frames and measure runtime. Outputs are isolated on Drive; only aggregate results can be published to PR #1. The audit paths for 09/10 were corrected to include `fusion_v1/`. No baseline changes or additional training.

## Phase C and thesis draft

See [Phase C archived aggregate and analysis](phase_c/results/README.md), [methodology draft](thesis/methodology.md) and [qualitative review sheet](thesis/qualitative_review.md). The internal checkpoint audit and sampled reproducibility checks are now complete; upstream identity and training membership remain open. The four author-provided PNG panels have now been visually inspected and their displayed aggregate counts reconciled with Phase C. See the qualitative review for findings, captions and layout limitations. No experiment parameters were changed.

## Thesis results and discussion

See [the results and discussion chapter](thesis/results_discussion.md) for the frozen numerical comparisons, local/global calibration trade-offs, pose comparison, qualitative findings, timing and limitations. No new experiments or parameter changes.
