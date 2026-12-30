# Phase C — qualitative validation and timing, frozen model

Run `run_colab.py` from the Colab notebook kernel at this commit on a T4.
The workflow is separate from all `gpu_runs` outputs. No training, changes to
the baseline, parameters, mapping or checkpoint. It first verifies the
original and converted checkpoint SHA-256 against all six prior manifests
(corrected nested paths for sequence 09/10). It also checks the optional
trusted original GIPSO checkpoint at `MyDrive/GCRA/reference_gipso/epoch=99-step=12499.ckpt`
if present, without unpickling it. Training membership remains unknown.

## Cases
09 and 10 only, from archived complete 200-frame pose comparison. Rank
active frames by signed net number of correct predictions on the same
valid transferred points, Geometry minus Fixed. Show highest and lowest
distinct frames per sequence; earliest frame breaks ties. If both have
the same sign, they are extremes, not invented gains/failures. This is
deliberate case selection, not a representative sample or a new metric
on unseen data. Original frame counts are cross-checked against the
published aggregate, and rerun selected outputs compared to archived
98-element count vectors (support exact, max 5 count per integer bin,
confidence sum rtol 1e-5 / atol .01; report any deviation).
The actual qualitative calls use the frozen `fusion08.evaluate` directly.
Verify inputs against original manifest, label hashes, pose hash, KITTI
pairing, config, views, sigma and weight hash. KISS-ICP poses are cached;
the method's frame selection still relies on official KITTI poses.

Each PNG/PDF has identical top-down LiDAR limits ±60 m, GT/Source/Fixed/
Geometry semantic predictions and corrected/harmed overlays relative to
Source and Fixed. Plotted points clipped to panel limits; metrics use all
valid points. PDFs embed rasterized point layers to keep size manageable.
Local NPZ contains full coordinates, predictions and confidence. Not sent
to GitHub. Images, per-frame JSON and timing samples stay on Drive.

## Timing
For each sequence choose six evenly spaced active target frames in frame
order after the first active warmup pair. Two warmup passes, then two
repetitions per sampled pair, alternating Fixed/Geometry order. No
parameter search. CUDA synchronized wall-clock milliseconds. Inference is
one-view wrapper (including voxelization/devoxelization, excluding disk
I/O and initial tensor upload); current and past measured separately.
For method-specific timing, specialize the exact frozen source function
in memory to execute just Fixed or Geometry's final branch. No source
file is edited. Warmup checks exact output equality to the original
function; timing controls compare counts to archived reports. kNN time,
fusion-only time (alpha calculation and scatter/clone, excludes shared
interpolation), and total transfer time (selection, projection, kNN,
interpolation, single fusion, masks) measured with nested synchronization.
Instrumentation changes timing overhead; not a claim of real-time
throughput. Cold-pair estimate = both inference times + total transfer,
excludes data I/O, odometry and visualizations; past-frame caching can
reduce this cost. Paired difference uses individual repetitions, not a
difference of medians. Report median, quartiles and mean; no causal
inference or statistical significance from 12 repetitions per sequence.
CPU KISS-ICP 1.2.3 timed separately on first 200 scans of 09 with original
config and thread settings, excluding file read/hash; first frame and
remaining frames reported. The reproduced trajectory is compared to
the cached trajectory but never substituted. Not an end-to-end system
latency benchmark.

## Outputs and resume
Drive: `GCRA/thesis_phase_c_v1/<git SHA>/`. Audit JSON written before GPU,
completed sequence JSON files reused on rerun, CPU result reused, plots
regenerated if absent. Logs saved on Drive. If any audit/control fails,
stop rather than silently changing the experiment. Only compact aggregate
summary posted to existing PR #1 with the existing secret. No merge.
If token unavailable, rerun same cell to publish without repeating
completed experiments. GPU/MinkowskiEngine integration cannot be tested
outside the user's Colab; local tests cover the CPU selection, synthetic
render and timing source specialization syntax.
