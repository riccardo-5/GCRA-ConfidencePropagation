"""GPU equivalence gate for the single-view refactor (PR #4).

Run from Colab with %run. No training, no baseline writes, no merge.
Existing reported runs and cached verified inputs are read only.
"""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DRIVE = Path("/content/drive/MyDrive/GCRA")
BASE = "ee21137e3a5d0121ecfffe2294aea6901f961ffa"
PROTOCOL = "single_view_gpu_equivalence_v1"
ATOL, RTOL = 1e-6, 1e-5
ARCHIVE_INTEGER_LIMIT = 5


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT.parent), *args], text=True).strip()


def write(path, obj):
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    hash_ = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hash_.update(chunk)
    return hash_.hexdigest()


def verify_code():
    old = subprocess.check_output(["git", "-C", str(ROOT.parent), "show",
                                   BASE + ":GCRA/utils/tta_wrapper.py"])
    if old != (ROOT / "legacy/tta_wrapper.py").read_bytes():
        raise ValueError("Archived wrapper is not byte-identical to the original")
    frozen = ["GCRA/models", "GCRA/utils/confidence_transfer.py",
              "GCRA/utils/datasets/kitti_paired.py",
              "GCRA/utils/_resources/semantic-kitti.yaml",
              "GCRA/scripts/fusion08.py", "GCRA/scripts/metrics08.py"]
    if git("diff", "--name-only", BASE, "HEAD", "--", *frozen):
        raise ValueError("Frozen model/geometry/metric code changed")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Tracked checkout is not clean")


def bootstrap():
    """Restore the known environment, intercepting before any experiment."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import prepare_t4 as prep
    os.environ.update(GCRA_SEQ10="0", GCRA_COMPARE="", GCRA_FUSION08="1",
                      GCRA_ABLATION08="0")
    original = prep.run
    class Ready(Exception):
        pass
    prep.stage = lambda: print("Equivalence: no dataset staging or baseline run", flush=True)
    def intercept(*args, **kwargs):
        if len(args) >= 3 and str(args[2]) == str(prep.scripts / "gpu08.py"):
            raise Ready()
        return original(*args, **kwargs)
    prep.run = intercept
    try:
        prep.prepare()
    except Ready:
        print("Frozen GPU environment ready", flush=True)
    else:
        raise RuntimeError("Unexpected bootstrap completion")


def child_env():
    env = dict(os.environ)
    for k in ("PYTHONHOME", "PYTHONPATH", "PYTHONSTARTUP"):
        env.pop(k, None)
    work = Path("/content/gcra_t4_v1")
    env.update(PYTHONNOUSERSITE="1", OMP_NUM_THREADS="2",
               CUDA_HOME=str(work / "cuda"),
               PATH=f"{work}/env/bin:{work}/cuda/bin:" + env.get("PATH", ""),
               LD_LIBRARY_PATH=f"{work}/cuda/lib:" + env.get("LD_LIBRARY_PATH", ""))
    return env


def run_logged(args, log, env=None):
    with log.open("a") as stream:
        proc = subprocess.Popen(list(map(str, args)), env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                errors="replace")
        try:
            for line in proc.stdout:
                print(line, end="", flush=True)
                stream.write(line)
                stream.flush()
        finally:
            if proc.poll() is None and sys.exc_info()[0] is not None:
                proc.terminate()
        if proc.wait():
            raise RuntimeError("GPU validation stopped; see " + str(log))


def compare_sequence(seq, weights):
    import numpy as np
    import torch
    import yaml
    from common import select, verify_inputs, verified_file, run_folder, read
    from utils.datasets.kitti_paired import SemanticKITTIPairedDataset
    from utils.model_loader import load_model
    from utils.single_view import SingleViewInference, identity_view_metadata
    from legacy.tta_wrapper import MinkowskiTTAWrapper
    import fusion08

    manifest, plan = select(DRIVE, seq)
    src, hashes = verify_inputs(DRIVE, seq, manifest)
    for name in ("poses.txt", "calib.txt", "times.txt", f"kiss{seq}.npy"):
        verified_file(src, hashes, name)
    cfg = yaml.safe_load((ROOT / "configs/adaptation/temporal_confidence_synth4d2kitti.yaml").read_text())
    t, d = cfg["temporal_transfer"], cfg["dataset"]
    old_params = dict(manifest["params"])
    old_params.pop("tta_num_views", None)
    if (t != old_params or sha(weights) != manifest["weights"]
            or identity_view_metadata() != manifest["views"]
            or str(torch.__version__) != manifest["torch"]
            or torch.cuda.get_device_name() != manifest["gpu"]
            or fusion08.protocol["sigma_m"] != manifest["sigma_m"]):
        raise ValueError("Archived configuration, checkpoint or hardware mismatch")
    ds = SemanticKITTIPairedDataset(dataset_path=str(src.parent), sequence=seq,
                    phase="all", frame_step_s=t["frame_step_s"],
                    min_ego_distance=t["min_ego_distance"],
                    voxel_size=d["voxel_size"], use_intensity=d.get("use_intensity", False))
    if not ds.metadata_valid[seq]:
        raise ValueError("Invalid KITTI metadata")
    pairs = {str(i): j for i in range(200)
             if (j := ds.find_past_frame_idx(seq, i)) is not None}
    if pairs != manifest["pairs"]:
        raise ValueError("KITTI temporal schedule mismatch")
    poses = {"kitti": np.asarray(ds.poses[seq][:200], dtype=np.float64),
             "kiss_icp": np.load(src / f"kiss{seq}.npy", allow_pickle=False)}
    if any(p.shape != (200, 4, 4) or not np.isfinite(p).all() for p in poses.values()):
        raise ValueError("Invalid pose arrays")
    lut = np.full(65536, -2)
    for k, v in yaml.safe_load((ROOT / "utils/_resources/semantic-kitti.yaml").read_text())["learning_map"].items():
        lut[k] = v

    device = torch.device("cuda")
    torch.manual_seed(1234)
    np.random.seed(1234)
    model = load_model(cfg, str(weights), device, voxel_size=d["voxel_size"])
    old = MinkowskiTTAWrapper(model=model, voxel_size=d["voxel_size"],
                              num_views=1, device=device)
    new = SingleViewInference(model=model, voxel_size=d["voxel_size"], device=device)
    # Case selection is fixed by the previous Phase C protocol, not the new outcomes.
    rows = {r["frame"]: r for r in [plan["warmup"], *plan["cases"], *plan["timing"]]}
    checks = []
    ints = np.r_[0:64, 79:97]
    floats = np.r_[64:79, 97]
    verified = set()

    def file(name):
        if name not in verified:
            verified_file(src, hashes, name)
            verified.add(name)
        return src / name

    def scan(i):
        x, f = ds.load_point_cloud(str(file(f"velodyne/{i:06d}.bin")))
        if not len(x) or not np.isfinite(x).all():
            raise ValueError("Invalid scan")
        return torch.from_numpy(x).to(device), torch.from_numpy(f).to(device)

    def difference(a, b):
        if a.shape != b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError("Nonfinite or incompatible tensors")
        return (float((a - b).abs().max().item()),
                bool(torch.equal(a, b)),
                bool(torch.allclose(a, b, atol=ATOL, rtol=RTOL)))

    def count_diff(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        if a.shape != (98,) or b.shape != (98,) or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Invalid count vector")
        return (int(np.max(np.abs(a[ints] - b[ints]))), bool(a[-4] == b[-4]),
                bool(np.allclose(a[floats], b[floats], atol=.01, rtol=1e-5)))

    with torch.no_grad():
        for index, (i, row) in enumerate(sorted(rows.items())):
            j = row["past"]
            current, past = scan(i), scan(j)
            g = lut[np.fromfile(file(f"labels/{i:06d}.label"), "<u4") & 65535]
            if len(g) != len(current[0]) or g.min() < -1 or g.max() > 6:
                raise ValueError("Invalid labels")
            archive = read(run_folder(DRIVE, seq) / f"frame_{i:03}.json")
            record = dict(sequence=seq, frame=i, past=j, pass_gate=True,
                          exact=True, max_probability_delta=0., max_confidence_delta=0.,
                          changed_labels=0, changed_acceptance=0, changed_mask_points=0,
                          count_vectors=0, old_new_integer_bin_max=0,
                          archived_integer_bin_max=0, archived_controls_ok=True)

            def check(ok):
                record["pass_gate"] &= bool(ok)

            def compare_prob(a, b, ca=None, cb=None):
                delta, exact, ok = difference(a, b)
                record["max_probability_delta"] = max(record["max_probability_delta"], delta)
                record["exact"] &= exact
                check(ok)
                ac, ay = a.max(1)
                bc, by = b.max(1)
                if ca is not None:
                    ac, bc = ca, cb
                delta, exact, ok = difference(ac, bc)
                record["max_confidence_delta"] = max(record["max_confidence_delta"], delta)
                record["exact"] &= exact
                check(ok)
                labels_changed = int((ay != by).sum().item())
                acceptance_changed = int(((ac >= t["tau_pseudo"]) != (bc >= t["tau_pseudo"])).sum().item())
                record["changed_labels"] += labels_changed
                record["changed_acceptance"] += acceptance_changed
                check(labels_changed == acceptance_changed == 0)

            def compare_mask(a, b):
                changed = int(np.count_nonzero(a != b))
                record["changed_mask_points"] += changed
                check(changed == 0)

            caches = ({}, {})
            for frame, scan_input in ((i, current), (j, past)):
                # Alternate execution order to avoid systematic ordering bias.
                if index % 2:
                    b, bc = new(*scan_input)
                    a, ac = old(*scan_input)
                else:
                    a, ac = old(*scan_input)
                    b, bc = new(*scan_input)
                compare_prob(a, b, ac, bc)
                caches[0][frame] = (scan_input[0], {1: a})
                caches[1][frame] = (scan_input[0], {1: b})

            runs = [{}, {}]
            for backend, trajectory in poses.items():
                for k, cache in enumerate(caches):
                    runs[k][backend] = fusion08.evaluate(i, j, trajectory, cache.__getitem__,
                                                         g, t, return_masks=True)
                old_preds, old_regions = runs[0][backend]
                new_preds, new_regions = runs[1][backend]
                for region in old_regions:
                    compare_mask(old_regions[region], new_regions[region])
                for method in old_preds:
                    compare_prob(old_preds[method], new_preds[method])
            commons = [r["kitti"][1]["transferred"] & r["kiss_icp"][1]["transferred"] for r in runs]
            compare_mask(*commons)
            for backend in poses:
                summaries = []
                for k in range(2):
                    predictions, regions = runs[k][backend]
                    summaries.append(fusion08.summarize(predictions, dict(regions, common=commons[k]), g, t))
                for key, a in summaries[0].items():
                    b = summaries[1][key]
                    delta, support, ok = count_diff(a, b)
                    record["old_new_integer_bin_max"] = max(record["old_new_integer_bin_max"], delta)
                    record["count_vectors"] += 1
                    check(delta == 0 and support and ok)
                    for observed in (a, b):
                        delta, support, ok = count_diff(observed, archive[backend + "_" + key])
                        record["archived_integer_bin_max"] = max(record["archived_integer_bin_max"], delta)
                        archive_ok = delta <= ARCHIVE_INTEGER_LIMIT and support and ok
                        record["archived_controls_ok"] &= archive_ok
                        check(archive_ok)
            checks.append(record)
            print(json.dumps(record), flush=True)
            del runs, caches, current, past
    del model, old, new
    torch.cuda.empty_cache()
    return checks


def worker(out, revision):
    import numpy as np
    import torch
    import MinkowskiEngine as ME
    sys.path.insert(0, str(ROOT))
    sys.path.insert(1, str(ROOT / "scripts"))
    if (str(torch.__version__) != "1.13.1+cu117" or torch.version.cuda != "11.7"
            or torch.cuda.get_device_capability() != (7, 5) or ME.__version__ != "0.5.4"):
        raise RuntimeError("Expected the frozen T4/PyTorch/MinkowskiEngine environment")
    if git("rev-parse", "HEAD") != revision:
        raise ValueError("Checkout moved")
    verify_code()
    audit = json.loads((out / "checkpoint_audit.json").read_text())
    weights = DRIVE / "gpu_cache_v1" / (audit["expected_original_sha256"] + "-weights-only.ckpt")
    if not audit["all_six_runs_match_current_cache"] or sha(weights) != audit["observed_converted_sha256"]:
        raise ValueError("Checkpoint cache verification failed")
    report = dict(protocol=PROTOCOL, commit=revision, base=BASE, complete=False, passed=False,
                  torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                  minkowski=ME.__version__, weights_sha256=sha(weights),
                  probability_atol=ATOL, probability_rtol=RTOL,
                  archive_integer_limit=ARCHIVE_INTEGER_LIMIT, sequences={})
    # Persist completed sequence results; never overwrite the historical runs.
    for seq in ("09", "10"):
        report["sequences"][seq] = compare_sequence(seq, weights)
        write(out / "equivalence.json", report)
    rows = [r for seq in report["sequences"].values() for r in seq]
    report["complete"] = True
    report["passed"] = bool(rows and all(r["pass_gate"] for r in rows))
    report["summary"] = dict(
        pairs=len(rows), pairs_by_sequence={s:len(r) for s,r in report["sequences"].items()},
        exact=all(r["exact"] for r in rows),
        max_probability_delta=max(r["max_probability_delta"] for r in rows),
        max_confidence_delta=max(r["max_confidence_delta"] for r in rows),
        label_changes=sum(r["changed_labels"] for r in rows),
        acceptance_changes=sum(r["changed_acceptance"] for r in rows),
        mask_changes=sum(r["changed_mask_points"] for r in rows),
        count_vectors=sum(r["count_vectors"] for r in rows),
        old_new_integer_bin_max=max(r["old_new_integer_bin_max"] for r in rows),
        archived_integer_bin_max=max(r["archived_integer_bin_max"] for r in rows),
        archived_controls_ok=all(r["archived_controls_ok"] for r in rows))
    write(out / "equivalence.json", report)


def publish(out, report):
    from google.colab import userdata
    import requests
    payload = {k: v for k, v in report.items() if k != "sequences"}
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    marker = out / ("published-" + hashlib.sha256(serialized.encode()).hexdigest() + ".txt")
    if marker.is_file():
        print("Already published:", marker.read_text())
        return
    body = ("### Single-view GPU equivalence gate · PR #4\n"
            "Aggregate only; pointwise data remain private.\n"
            "```json\n" + serialized + "\n```")
    for secret in ("GCRA_PR_TOKEN", "GITHUB_TOKEN"):
        try:
            token = userdata.get(secret).strip()
        except Exception:
            continue
        if not token:
            continue
        try:
            response = requests.post(
                "https://api.github.com/repos/riccardo-5/GCRA-ConfidencePropagation/issues/4/comments",
                headers={"Authorization": "Bearer " + token},
                json={"body": body}, timeout=30)
        except requests.RequestException:
            print("Publication interrupted; rerun the same cell.")
            return
        if response.status_code == 201:
            url = response.json()["html_url"]
            marker.write_text(url)
            print("Published:", url)
            return
        print("GitHub HTTP", response.status_code, "using", secret)
    print("Drive only; rerun after enabling a repository-scoped PR write token.")


def main():
    from google.colab import drive
    drive.mount("/content/drive")
    revision = git("rev-parse", "HEAD")
    verify_code()
    out = DRIVE / "single_view_equivalence_v1" / revision
    out.mkdir(parents=True, exist_ok=True)
    summary = out / "equivalence.json"
    if summary.is_file():
        saved = json.loads(summary.read_text())
        if saved.get("complete") is True and saved.get("commit") == revision and saved.get("protocol") == PROTOCOL:
            print("Reusing completed verification:", summary)
            print(json.dumps(saved["summary"], indent=2))
            publish(out, saved)
            if not saved["passed"]:
                raise RuntimeError("Equivalence gate failed; do not merge")
            return
    sys.path.insert(0, str(HERE.parent / "provenance"))
    from audit_checkpoint import audit
    result = audit(DRIVE)
    write(out / "checkpoint_audit.json", result)
    if not result["all_six_runs_match_current_cache"]:
        raise RuntimeError("Checkpoint audit failed; no GPU run started")
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                         capture_output=True, text=True)
    if gpu.returncode or "T4" not in gpu.stdout:
        raise RuntimeError("Select a Colab T4 GPU runtime")
    log = out / (datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ".log")
    py = Path("/content/gcra_t4_v1/env/bin/python")
    probe = ("import torch, MinkowskiEngine as M; "
             "assert str(torch.__version__) == '1.13.1+cu117' and torch.version.cuda == '11.7' "
             "and torch.cuda.get_device_capability() == (7,5) and M.__version__ == '0.5.4'; "
             "x=M.SparseTensor(features=torch.ones(2,1),coordinates=torch.IntTensor([[0,0,0,0],[0,1,1,1]]),device='cuda'); "
             "y=M.MinkowskiConvolution(1,2,kernel_size=3,dimension=3).cuda()(x); "
             "torch.cuda.synchronize(); assert y.F.is_cuda and torch.isfinite(y.F).all()")
    if not py.is_file() or subprocess.run([str(py), "-c", probe], env=child_env()).returncode:
        run_logged([sys.executable, "-u", __file__, "--bootstrap"], log)
    else:
        print("Reusing verified T4 environment")
    run_logged([py, "-u", __file__, "--worker", out, revision], log, child_env())
    report = json.loads(summary.read_text())
    if not report["complete"] or report["commit"] != revision:
        raise RuntimeError("Incomplete verification")
    print(json.dumps(report["summary"], indent=2))
    print("Saved:", summary, "\nGate:", "PASS" if report["passed"] else "FAIL")
    publish(out, report)
    if not report["passed"]:
        raise RuntimeError("Equivalence gate failed; do not merge")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--bootstrap":
        bootstrap()
    elif len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(Path(sys.argv[2]), sys.argv[3])
    else:
        main()
