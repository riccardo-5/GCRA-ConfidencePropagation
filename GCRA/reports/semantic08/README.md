# Pose comparison on 08

## Completed CPU measurement

Of 23,358,158 total valid points, the 185 paired targets contain 2,883,990 valid points beyond 25 m. For each, the nearest source neighbor within 20 m of the sensor at source time is sought. A neighbor less than 30 cm away with a valid label is considered valid. Agreement uses the seven GCRA classes. Points are aggregated before calculating ratios.

| Pose | Valid neighbors | Target fraction | Native agreement | Agreement on 63,920 common points |
|---|---:|---:|---:|---:|
| KITTI | 74,148 | 2.571% | 93.405% | 93.917% |
| KISS-ICP | 232,328 | 8.056% | 97.098% | 97.936% |
| SuMa | 224,985 | 7.801% | 98.083% | 98.786% |

Official labels on both sides. No model, confidence filtering, five-neighbor voting or fusion. The first geometric audit averaged per-pair fractions before semantic filtering. Only 1,534 common points come from targets 15–99. SuMa is the annotation trajectory and may benefit from this dependence. Pairs are correlated. No mIoU conclusion.

Reproduce in GCRA with NumPy, SciPy and PyYAML, specifying the sequence, official label ZIP and a new folder.

```bash
python scripts/semantic08.py "$ROOT" reports/kiss08 "$LABEL_ZIP" utils/_resources/semantic-kitti.yaml "$OUT"
```

## Historical GPU protocol

In T4 Colab run %run scripts/run_colab_t4.py from the desired checkout. Requires a trusted gcra-base.tar.gz archive and original checkpoint in MyDrive/GCRA. The build uses gcc-11, CUDA 11.7.1 from NVIDIA redistrib_11.7.1.json, and MinkowskiEngine 0.5.4 compiled at O1 for sm75. Wheel and converted weights are cached in gpu_cache_v1. Logs, manifest, per-frame counts and results.json are stored in gpu_runs by commit. Rerun the same checkout to resume. Resuming reuses written counts, may recompute previous inference and does not guarantee bitwise GPU identity. Each run concerns one commit; no automatic upgrade to later code.

Optional notebook access to the Colab GCRA_PR_TOKEN secret enabled publication of aggregate metrics only to public PR #1 upon completion. Use a repository-scoped token with appropriate pull-request comment write access. Without the secret, results remain on Drive. PR #1 is historical; existing reports are archived in [thesis results](../../thesis_results/README.md), so do not republish unless explicitly required.

Fixed-model comparison of source, TTA, propagation and GCRA for each pose, using the same KITTI sampling verified against the loader. Single views and KITTI alpha 0.2/0.4/0.6 with linear interpolation of fixed 0.8 fusion. mIoU includes all valid predictions before pseudo-label thresholding. ECE uses 15 bins. transferred denotes the native mask, before the untransferred prediction on the same mask, common_pose the intersection of all three poses with fixed TTA, common the intersection across TTA conditions as well. The original protocol called for checking replication of source, TTA and KITTI against commit ed7bf8c before selecting final hyperparameters on other data. See [final results](../../thesis_results/thesis/results_discussion.md) for the frozen protocol.
