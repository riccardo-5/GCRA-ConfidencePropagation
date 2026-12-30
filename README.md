# GCRA-Adapted — Temporal Confidence Transfer for LiDAR Semantic Segmentation

Bachelor's thesis project investigating whether temporal geometric confidence
transfer can improve frozen-network semantic segmentation and confidence
reliability under domain shift (Synth4D → SemanticKITTI).

The final method uses a single-view MinkUNet18 prediction, SE(3) alignment,
3D k-nearest-neighbor matching and confidence-gated probability fusion.
Geometry modulates the fusion weight using confidence and matching distance.
KITTI and KISS-ICP are compared as alignment backends; temporal pairing
remains KITTI-dependent. Earlier multiview test-time augmentation (TTA)
and target-gate ablations are retained separately. The final protocol does
not update model weights. Its inference module has no multi-view augmentation or aggregation.

## Thesis and results

- [Methodology](GCRA/thesis_results/thesis/methodology.md)
- [Experimental results and discussion](GCRA/thesis_results/thesis/results_discussion.md)
- [Qualitative review and figure captions](GCRA/thesis_results/thesis/qualitative_review.md)
- [Consolidated results, tables, figures and reproduction guide](GCRA/thesis_results/README.md)
- [Checkpoint provenance and references](GCRA/thesis_results/provenance/README.md)
- [Phase C checkpoint, qualitative and runtime results](GCRA/thesis_results/phase_c/results/README.md)

The frozen experiments evaluate the first 200 scans of each of sequences
08, 09 and 10 using seven project-specific semantic classes. Geometry
reduces transferred-point ECE relative to Fixed on all three samples;
global mIoU is not uniformly better than Fixed. These are sample-level
findings, not official SemanticKITTI leaderboard results or proof of
absolute pose accuracy.

## Repository layout

| Location | Purpose |
|---|---|
| `GCRA/models/`, `GCRA/utils/` | Sparse model, geometry, datasets and inference utilities |
| `GCRA/configs/` | Original and experimental configuration files |
| `GCRA/scripts/` | Colab preparation, pose audits and final single-view experiment drivers |
| `GCRA/legacy/` | Historical multi-view implementation and ablation driver |
| `GCRA/reports/` | CPU geometry, provenance and semantic correspondence audits |
| `GCRA/thesis_results/` | Archived original reports, canonical CSVs, plots, LaTeX and thesis text |
| `cluster/` | Optional historical cluster build workflow |
| `CHANGES_TEMPORAL_TTA.md`, `TEST_REPORT.md`, `RELIABILITY_FIXES.md` | Development and validation history |

## Reproduce the reporting artifacts

With Python, NumPy and Matplotlib installed, run from the repository root:

```bash
python GCRA/thesis_results/build.py
```

This regenerates the Phase A reporting artifacts from archived JSON without
GPU, dataset, checkpoint or GitHub token. The original reports and final
metrics are kept separate from ablations.

For the synthetic pipeline sanity checks, run from `GCRA/` in a compatible
environment:

```bash
cd GCRA
python test_pipeline_sanity.py
```

## Final single-view entry points

- [`utils/single_view.py`](GCRA/utils/single_view.py): identity-only sparse inference and de-voxelization.
- [`utils/model_loader.py`](GCRA/utils/model_loader.py): unchanged checkpoint loading and validation.
- [`scripts/fusion08.py`](GCRA/scripts/fusion08.py): unchanged Fixed, Ratio and Geometry fusion.
- [`temporal_confidence_synth4d2kitti.yaml`](GCRA/configs/adaptation/temporal_confidence_synth4d2kitti.yaml): inference-only configuration; all evaluated parameter values are retained.
- [`scripts/run_colab_t4.py`](GCRA/scripts/run_colab_t4.py): default sequence 08 final fusion; `--compare 09` or `--compare 10` for pose comparison.

## Reproduce inference

Use the pinned experimental commits listed in the [report index and protocol](GCRA/thesis_results/README.md)
and the [Phase C reproduction guide](GCRA/thesis_results/phase_c/README.md).
The original Colab T4 environment uses Python 3.10, PyTorch 1.13.1+cu117,
CUDA 11.7 and MinkowskiEngine 0.5.4. The verified dataset, original trusted
checkpoint, converted weights, wheel cache and logs are stored on Drive
under `MyDrive/GCRA/`. See [model weights](GCRA/README.md). Historical
launchers may publish aggregates to the now-merged PR #1 when a token is
configured; publication is not required for reproduction.

The standalone `generate_pseudo_labels.py` now uses single-view fixed-fusion inference; it is a development utility, not the final Geometry evaluation. The earlier Mean Teacher and multi-view implementation are historical only. See [legacy code and pinned experiments](GCRA/legacy/README.md). Historical reported metrics are not recomputed by this refactor. CPU identity-path tests do not establish equivalence of real CUDA inference; the sampled Phase C controls can be rerun to check that separately. The older 20-scan macOS fallback
sample and generated predictions are excluded from the current working tree
because they are not evidence for the final results. They remain available
in [the historical snapshot](https://github.com/riccardo-5/GCRA-ConfidencePropagation/tree/32f2d015eef208983730360e7cd3c177b0f83311).
Raw data and generated predictions should be staged externally; checkpoints
are not tracked in Git.
