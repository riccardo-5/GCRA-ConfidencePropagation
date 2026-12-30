# Historical multi-view TTA and adaptation

The final thesis method uses **single-view frozen inference**. The multi-view
TTA wrapper and original mixed experiment driver are retained here only as
historical research code. They are not imported by the final GPU driver,
model loader or single-view wrapper.

- `tta_wrapper.py`: original wrapper, including identity and augmented views.
- `gpu08_ablation.py`: historical mixed GPU driver, adapted only to locate
  shared modules after the move. For exact published ablation reproduction,
  use the original pinned commits, not this convenience copy.
- `../scripts/colab_validation.py` and
  `../utils/pipelines/temporal_tta_pipeline.py`: older exploratory
  evaluation and Mean Teacher training tools. They use the archived wrapper.
- `../configs/adaptation/temporal_tta_synth4d2kitti.yaml` and
  `../configs/adaptation/synth4d2kitti_adaptation_model_features.yaml`:
  historical configuration, not the final configuration.

Exact reproduction of the published reports remains via the original commits
in the [report index](../thesis_results/README.md), including
[d1f46c4](https://github.com/riccardo-5/GCRA-ConfidencePropagation/tree/d1f46c48811c047588be436f370ec3e29ab83f65)
(initial TTA/pose ablation) and
[e025879](https://github.com/riccardo-5/GCRA-ConfidencePropagation/tree/e0258796193e1c262d127df1c74ae39e13d7a496)
(target gate ablation). The complete
[pre-refactor snapshot](https://github.com/riccardo-5/GCRA-ConfidencePropagation/tree/ee21137e3a5d0121ecfffe2294aea6901f961ffa)
also remains accessible. All archived results, configs, model weights and
fusion code retain their provenance.

Use the [final pipeline](../../README.md) for new single-view runs. The Colab
launcher rejects new multi-view experiments on the current branch; historical
publish-only operations remain supported.

The single-view extraction is tested against the original identity path using
synthetic inputs with duplicate voxels. Real checkpoint/CUDA equivalence
requires the existing sampled Phase C verification; it is not inferred solely
from these tests.
