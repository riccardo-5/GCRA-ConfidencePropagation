# GCRA — Spatio-Temporal Near-to-Far Confidence Propagation (Temporal TTA)

Unsupervised Domain Adaptation / Test-Time Adaptation (UDA/TTA) for sequential 3D LiDAR semantic segmentation (**Synth4D → SemanticKITTI**), combining multi-view Test-Time Augmentation, $SE(3)$ ego-motion projection, 3D $k$-NN confidence transfer, and a Mean Teacher pipeline.

## Documentation
- **[CHANGES_TEMPORAL_TTA.md](CHANGES_TEMPORAL_TTA.md)** — Architecture, mathematical formulation, and implementation details.
- **[TEST_REPORT.md](TEST_REPORT.md)** — Sanity checks, offline pseudo-label generation results, and pipeline smoke test report.
- **[GCRA/README.md](GCRA/README.md)** — Pretrained source model weights download link.

## Repository Structure
```text
.
├── CHANGES_TEMPORAL_TTA.md
├── TEST_REPORT.md
├── README.md
└── GCRA/
    ├── configs/adaptation/temporal_tta_synth4d2kitti.yaml
    ├── generate_pseudo_labels.py
    ├── test_pipeline_sanity.py
    ├── models/
    └── utils/
        ├── confidence_transfer.py
        ├── tta_wrapper.py
        ├── datasets/kitti_paired.py
        └── pipelines/temporal_tta_pipeline.py
```

## Quick Start
Run commands from inside `GCRA/`:

```bash
cd GCRA
python test_pipeline_sanity.py
python generate_pseudo_labels.py \
    --config configs/adaptation/temporal_tta_synth4d2kitti.yaml \
    --sequences 08 \
    --output_dir predictions/temporal_tta \
    --save_confidence
```

> **Note on pretrained weights:** Checkpoints (`*.ckpt`, ~256 MB each) are excluded from git due to GitHub's 100 MB file limit. Download them using the link in [GCRA/README.md](GCRA/README.md) and place them under `pre_trained_model/source/...`.
