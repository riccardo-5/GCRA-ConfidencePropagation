# CPU pose audit on sequence 08

Exploratory experiment on 000000–000199, GitHub baseline 89ec488. No semantic inference or pipeline changes. Estimated poses in kiss_lidar_to_world.txt are 3×4 matrices per row in LiDAR coordinates, incompatible with the camera-pose reader without conversion.

## Data and method

[KITTI odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) archives data_odometry_velodyne.zip, data_odometry_calib.zip and data_odometry_poses.zip. ZIP member CRC and extracted file SHA-256 were verified. Consult sha256.json to distinguish these inputs from other pose products distributed with SemanticKITTI. Drive files were not directly verified.

Little-endian float32 XYZI, excluding intensity. Increasing frame times, mean interval 103.90 ms. No per-point timestamps. [KISS-ICP](https://arxiv.org/abs/2209.15397) 1.2.3 with scan correction from the official KITTI reader, deskew disabled, one registration thread, one incremental map. Two CPU runs yielded identical pose files. Three unit tests passed. The second run replicated odometry only.

Tr maps LiDAR to camera. KITTI LiDAR pose = inv(Tr) @ P_camera @ Tr. SE(3), KISS reader and GCRA parser were checked. Maximum absolute element difference between the two parsers was below 0.00002. Transformation A = inv(P_t) @ P_s for KITTI and analogous B for KISS. Discrepancy measured from inv(A) @ B, translation norm and principal angle. Same 185 pairs checked against GCRA find_past_frame_idx, backward search up to 45 frames for at least 10 m, fallback to 15 frames. Pairing remains KITTI-dependent.

Direct overlap = fraction of current points with at least one transformed source neighbor within 0.30 m. Identical raw clouds for both poses. Unweighted mean across pairs. The near_far region restricts source to r < 20 m and target to r > 25 m. Confidence filters, classes and five-neighbor voting are absent.

| Measure | KITTI | KISS-ICP |
|---|---:|---:|
| Global overlap | 27.88% | 73.21% |
| Near-far overlap | 2.57% | 6.01% |
| Mean of global 1-NN medians | 2.277 m | 0.140 m |
| Overlap with t from 15 to 99 | 0.59% | 68.84% |
| Overlap with t from 100 to 199 | 51.08% | 76.92% |

Higher overlap with KISS on 185/185 global and 175/185 near-far pairs. Median and P95 relative discrepancies were 1.022 and 8.617 m, 0.167° and 0.318°. Final discrepancy relative to common origin 14.56 m and 1.25°. Neither trajectory is an independent reference for this analysis.

## Follow-up diagnostic

The z component of A[:3,3] − B[:3,3] in target LiDAR accounts for 87.52% of the sum of squared components. Replacing only A[2,3] with B[2,3] raises mean overlap to 63.72%. This is a per-pair control with no guaranteed trajectory consistency. Temporal partitioning is descriptive. Check height, synchronization and pose provenance against an independent source before diagnosing KITTI errors.

Overlapping pairs are correlated and odometry uses the same scans as the measurement. Moving objects and sampling may affect neighbors. Data do not prove better absolute accuracy, mIoU or calibration. The original follow-up plan was to complete TTA ablations with alpha 0.2/0.4/0.6/0.8, ECE and semantic agreement, then cross poses and TTA with a fixed model, comparing common and native masks including beyond 25 m, reserve an independent sequence and separately verify sampling without KITTI. See the [final results](../../thesis_results/thesis/results_discussion.md) for completed work and remaining limitations.

## Reproduction

In CPU Colab run scripts/kiss08.ipynb or scripts/kiss_colab.py from the relevant working checkout. Drive authorization is required. Each start creates a new folder in MyDrive/GCRA/pose_audits. If times.txt is absent, lack of temporal verification is recorded. progress.json is updated every ten frames. Disconnection requires restarting to reconstruct the map. The Colab launcher was not executed in the Google runtime at the time of this audit.

From GCRA/scripts with isolated Python 3.12, ROOT containing velodyne, calib.txt and poses.txt, and OUT not yet existing, run

```bash
python -m pip install -r ../reports/kiss08/requirements.txt
python -m unittest test_validate_kiss
python validate_kiss.py "$ROOT" "$OUT"
python vertical.py "$ROOT" "$OUT"
python control.py "$ROOT" "$OUT"
```

pairs.csv aggregates progress.json measures and the control column from control.csv. summary.json reports KISS minus KITTI differences and positive delta counts. components.csv uses KITTI minus KISS for coordinates.
