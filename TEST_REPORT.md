# Test & Validation Report — GCRA Temporal TTA

> **Historical development record.** The fallback sample and generated smoke-test predictions described here predate the final frozen GPU experiments. They have been removed from the current working tree, but are available in [the historical snapshot](https://github.com/riccardo-5/GCRA-ConfidencePropagation/tree/32f2d015eef208983730360e7cd3c177b0f83311). Do not treat fallback outputs as trained-model results. See the [consolidated thesis results](GCRA/thesis_results/README.md) for the final protocol and measured evidence.

**Date:** 2026-12-09  
**Environment:** macOS (`gcra` Miniforge env, Python 3.9, PyTorch 2.6+, CPU, without `MinkowskiEngine`)

---

## 1. Summary of Executed Checks

### 1.1 Python Syntax Check
All `.py` files under `GCRA/` were compiled with:
```bash
find GCRA -name '*.py' -exec python3 -B -m py_compile {} +
```
- **Result:** Passed (exit code `0`, no syntax errors).

### 1.2 Offline Pseudo-Label Generation (SemanticKITTI Sequence `08`)
Executed [generate_pseudo_labels.py](GCRA/generate_pseudo_labels.py) on the 20 sample scans in `GCRA/data/SemanticKITTI/data/sequences/08` using `FallbackModel` (since `MinkowskiEngine` is not installed on macOS):
- **Point-count & class-distribution check on `000000.bin` / `000000.label`:**
  - Points in `000000.bin`: `121,015`
  - Labels in `000000.label`: `121,015`
  - Class distribution (`SemanticKITTI` ontology IDs):
    - `40` (road): `88,317`
    - `10` (vehicle): `25,323`
    - `70` (vegetation): `7,339`
    - `0` (unlabeled): `36`

### 1.3 `TemporalTTAPipeline` Smoke Test (1-Batch Forward, Backward, EMA)
Executed a 1-batch smoke test of [TemporalTTAPipeline](GCRA/utils/pipelines/temporal_tta_pipeline.py) with `DummyNet` (`nn.Linear(1, 7)`) and `cfg['pipeline']['source_model'] = None`:
- `pipe.training_step(batch, 0)` → `loss.backward()` → `pipe.on_train_batch_end(None, batch, 0)`
- **Result:** `Smoke test OK, loss: 0.0`
- Confirmed `SoftDICELoss` handles empty valid-target masks (when all points fall below `tau_pseudo = 0.60`) without breaking `grad_fn` or crashing `loss.backward()`.

---

## 2. Generated Files for Validation

You can inspect the generated outputs and compare them against the input scans at:

- **Generated `.label` predictions (`.uint32` SemanticKITTI format):**  
  `GCRA/predictions/temporal_tta/sequences/08/predictions/` (`000000.label` – `000019.label`)
- **Generated `.npy` confidence vectors (`float32`):**  
  `GCRA/predictions/temporal_tta/sequences/08/confidence/` (`000000.npy` – `000019.npy`)
- **Input LiDAR scans (for 1-to-1 point count verification):**  
  `GCRA/data/SemanticKITTI/data/sequences/08/velodyne/` (`000000.bin` – `000019.bin`)
