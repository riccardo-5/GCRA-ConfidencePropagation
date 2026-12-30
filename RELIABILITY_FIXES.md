# Reliability fixes — Temporal TTA

This branch hardens the pseudo-label and adaptation paths without changing the `main` branch.

## Changes

- Pseudo-label generation now requires PyTorch, MinkowskiEngine, the configured model implementation, and an existing pretrained checkpoint. The geometric height-threshold fallback has been removed from the production generator.
- Checkpoint loading reports parameter-tensor coverage and rejects substantial missing/unexpected-key mismatches for both the offline generator and Student/Teacher pipeline.
- The configured checkpoint path has been restored to `../pre_trained_model/...`, consistent with the README instruction to run commands from inside `GCRA/`.
- Temporal pairing returns no predecessor when history is insufficient. Missing calibration/pose metadata marks the pair invalid instead of treating identity matrices as measured ego-motion.
- The temporal dataset sample carries `temporal_pair_valid` through `CollateTemporalPair`. The pipeline and offline generator skip transfer for invalid pairs and retain only current-frame TTA predictions subject to `tau_pseudo`.
- Confidence weights now multiply both the intersection and denominator terms in confidence-weighted Soft Dice.
- The option named `handle_dynamic_icp` now fails explicitly if enabled: the previous implementation was centroid translation, not ICP. It remains disabled by default until a genuine instance-level alignment method is implemented.
- The unused scheduler subsection was removed from the default YAML. `configure_optimizers` supports `ExponentialLR` only when explicitly enabled in the optimizer config and configured with a scheduler section.
- Added regression tests for missing temporal history and confidence-weighted Soft Dice.

## Validation status

The tests in `GCRA/test_reliability_fixes.py` should be run from the `GCRA/` directory:

```bash
python -m unittest test_reliability_fixes
python test_pipeline_sanity.py
```

This GitHub editing session can update repository files but does not provide a local Python/MinkowskiEngine runtime. Therefore these tests have been added but **have not been executed here**. A full integration run with the actual checkpoint, MinkowskiEngine build, and SemanticKITTI data is still required before using generated labels in experiments.

## Deliberate limitations

- No true dynamic-object ICP has been introduced; the misleading centroid-only behavior is blocked.
- Softmax maxima are confidence scores, not calibrated probabilities. ECE/reliability diagrams/Brier score require labeled validation data and are not claimed as completed by this patch.
- The source checkpoint itself is external to Git and must be present at the configured path.
