# Sequence 08 · Vertical discrepancy investigation

Exploratory result on 200 frames without baseline modifications. The anomaly is already present in Raw navigation. Stereo checks support a height discrepancy in the navigation solution for the initial section. Physical cause and absolute accuracy remain unresolved.

## Identity and synchronization

The [Odometry devkit](https://s3.eu-central-1.amazonaws.com/avg-kitti/devkit_odometry.zip) identifies 08 with 2011_09_30_drive_0028, 1100 to 5170 inclusive. Frames 1100–1299 used. The 200 relative Raw camera times differ from times.txt by at most 4.976 microseconds. All triggers fall within their respective scans. Nominal LiDAR minus camera time ranges from −6.155 to −4.543 ms, OXTS minus camera from −4.899 to +4.935 ms. Number and order of intensities match exactly for six Raw and Odometry scans (0,15,30,40,99,199). Odometry is already motion compensated, so XYZ may differ.

With integer offsets from −3 to +3 between normalized KITTI and OXTS trajectories on frames 3–196, median position discrepancy is minimal at zero (0.0455 m versus 1.073 and 1.085 m at ±1). No evidence of a one-frame shift. No sub-frame interpolation.

## Geometry and provenance

The baseline reads data_odometry_poses.zip, member dataset/poses/08.txt. [SemanticKITTI annotation poses](https://semantic-kitti.org/dataset.html) derive from SuMa and are distinct. Tr = R_rect_00 × T_camera_from_velo in homogeneous coordinates, verified with maximum element error 4.46e-14. For KITTI and SuMa use inv(Tr) P_camera Tr. For [OXTS](https://s3.eu-central-1.amazonaws.com/avg-kitti/devkit_raw_data.zip) apply local Mercator with scale at first segment latitude, altitude, Rz Ry Rx and normalization. With C mapping IMU to LiDAR, obtain C inv(P0) Pi inv(C).

On the 185 pre-established pairs, median translation discrepancies are KITTI–OXTS 0.0355 m, KITTI–SuMa 1.0313 m, KISS–SuMa 0.0680 m. Median angular discrepancy KISS–SuMa 0.438° versus 0.0098° KITTI–OXTS. OXTS verifies numerical provenance with likely dependence on official poses. SuMa and KISS share LiDAR. At frame 100 the OXTS altitude delta is +16.914 m. The z in initial LiDAR is +16.344 m KITTI, +16.342 m OXTS, −0.534 m SuMa and −0.555 m KISS. Geodetic altitude and local z are distinct quantities.

## Independent check using rectified Raw stereo images

Four retrospectively selected diagnostic pairs, additional to the 185-pair protocol. SIFT, ratio 0.75, epipolar error <1 px, disparity >8 px. P0/P1 triangulation, PnP RANSAC at 2 px with LM refinement. No OXTS or LiDAR initialization. Calibration is shared. The reverse column uses triangulation at the second frame followed by inversion. All values are z components in meters of inv(P_target) P_source in target LiDAR.

| Pair | Stereo | Reverse | Direct inliers | KITTI | OXTS | SuMa | KISS |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0→15 | −0.242 | −0.408 | 19/29 | −2.800 | −2.783 | −0.247 | −0.200 |
| 20→30 | −0.028 | −0.028 | 109/121 | −1.884 | −1.885 | −0.049 | −0.048 |
| 30→40 | +0.005 | +0.001 | 135/151 | −1.843 | −1.844 | −0.008 | +0.005 |
| 40→50 | +0.006 | +0.002 | 97/113 | −1.801 | −1.804 | −0.002 | −0.006 |

Between 30 and 40, OXTS altitude increases by 1.823 m and median vertical velocity is 1.625 m/s versus 1.012 m/s horizontal. Direct stereo estimate has median residual 0.319 px. A millimeter-scale value does not imply millimeter precision. On 0→15 support is weak and the directional difference is 0.166 m. The ground proxy in results.txt compares different local strips and does not identify absolute displacement. Possible moving objects, temporal correlation and pair selection limit generalizability. No z correction applied. No mIoU conclusion.

## Replication

In a new local directory supporting sparse files, curl and isolated Python 3.12, set D to this report folder and ROOT to sequence 08 with times.txt. Previous Drive staging may omit times.txt, which is present in data_odometry_calib.zip. R contains the first audit results.

```bash
R="$D/../kiss08"
python -m pip install -r "$R/requirements.txt" opencv-python-headless==4.10.0.84
python "$D/fetch08.py"
sha256sum -c "$D/inputs.sha256"
python "$D/check08.py" "$ROOT" "$R"
```

Inputs were extracted from official archives via HTTP Range requests and verified with ZIP CRC. The consolidated downloader was rechecked against local bytes with 28 matching hashes. z08.csv and results.txt report the CPU run. No raw data included.
