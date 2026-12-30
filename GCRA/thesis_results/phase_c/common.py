"""Phase C helpers: select from archived counts and verify read-only inputs."""
import hashlib
import json
from pathlib import Path
import numpy as np

RUN = "9f7575e089c45b7a861f71dff1a109bd7da0fde5"
METHODS = ("source", "fixed", "ratio", "geometry")
SEQUENCES = ("09", "10")
N = 200
WARMUP = 2
REPEATS = 2
TIMED_PAIRS = 6


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def run_folder(drive, seq):
    if seq not in SEQUENCES:
        raise ValueError(seq)
    return drive / "gpu_runs" / RUN / "fusion_v1" / ("compare" + seq)


def vector(frame, method, region):
    a = np.asarray(frame["kiss_icp_" + method + "/" + region], dtype=np.float64)
    if a.shape != (98,) or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("Invalid archived counts")
    cm = a[:49].reshape(7, 7)
    if cm.sum() != a[-4] or a[-4] != sum(a[49:64]):
        raise ValueError("Inconsistent archived counts")
    return a


def correct(a):
    return int(np.trace(a[:49].reshape(7, 7)))


def select(drive, seq):
    folder = run_folder(drive, seq)
    manifest, report = read(folder / "manifest.json"), read(folder / "results.json")
    if (manifest["commit"] != RUN or manifest["sequence"] != seq
            or manifest["protocol"] != "pose_comparison_v1" or manifest["pairing"] != "kitti"
            or report["complete"] is not True or report["frames"] != N):
        raise ValueError("Archived protocol mismatch")
    pairs = {int(i): int(j) for i, j in manifest["pairs"].items()}
    if not all(0 <= j < i < N for i, j in pairs.items()):
        raise ValueError("Invalid archived temporal schedule")
    rows = []
    total = {m: np.zeros(98) for m in METHODS}
    for i in range(N):
        frame = read(folder / f"frame_{i:03}.json")
        vectors = {m: vector(frame, m, "transferred") for m in METHODS}
        sizes = {int(a[-4]) for a in vectors.values()}
        if len(sizes) != 1:
            raise ValueError("Non-paired transfer counts")
        n = sizes.pop()
        for m, a in vectors.items():
            total[m] += a
        if n:
            if i not in pairs:
                raise ValueError("Transferred frame without predecessor")
            rows.append(dict(frame=i, past=pairs[i], transferred=n,
                             delta_geometry_fixed=correct(vectors["geometry"])-correct(vectors["fixed"]),
                             delta_geometry_source=correct(vectors["geometry"])-correct(vectors["source"])))
    for m, a in total.items():
        expected = report["metrics"]["kiss_icp_" + m + "/transferred"]
        if int(a[-4]) != expected["points"] or not np.isclose(correct(a)/a[-4], expected["accuracy"], atol=1e-12):
            raise ValueError("Per-frame counts do not match complete aggregate")
    if len(rows) < TIMED_PAIRS + 1:
        raise ValueError("Insufficient active frames")
    high = max(rows, key=lambda x: (x["delta_geometry_fixed"], -x["frame"]))
    low = min((x for x in rows if x["frame"] != high["frame"]),
              key=lambda x: (x["delta_geometry_fixed"], x["frame"]))
    chosen = [dict(high, case="highest_delta"), dict(low, case="lowest_delta")]
    warm = rows[0]
    eligible = rows[1:]
    positions = np.linspace(0, len(eligible)-1, TIMED_PAIRS, dtype=int)
    timing = [eligible[k] for k in positions]
    return manifest, dict(cases=chosen, warmup=warm, timing=timing,
                          eligible_frames=len(rows), criterion="net correct Geometry minus Fixed on transferred valid points")


def verify_inputs(drive, seq, manifest):
    source = drive / "verified_dataset" / "sequences" / seq
    index = source / f"inputs{seq}.json"
    if sha(index) != manifest["inputs"]:
        raise ValueError("Input manifest differs from archived GPU run")
    hashes = read(index)
    expected_names = {"poses.txt", "calib.txt", "times.txt", f"kiss{seq}.npy"}
    expected_names.update(f"velodyne/{i:06d}.bin" for i in range(N))
    expected_names.update(f"labels/{i:06d}.label" for i in range(N))
    if set(hashes) != expected_names or len(manifest["labels"]) != N:
        raise ValueError("Unexpected input manifest members")
    for i, digest in enumerate(manifest["labels"]):
        if hashes[f"labels/{i:06d}.label"] != digest:
            raise ValueError("Label digest mismatch")
    return source, hashes


def verified_file(source, hashes, name):
    path = source / name
    if sha(path) != hashes[name]:
        raise ValueError("Archived input changed: " + name)
    return path


def stats(values):
    a = np.asarray(values, dtype=float)
    if not len(a) or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("Invalid timing sample")
    return dict(n=len(a), median_ms=float(np.median(a)), p25_ms=float(np.percentile(a,25)),
                p75_ms=float(np.percentile(a,75)), mean_ms=float(np.mean(a)))
