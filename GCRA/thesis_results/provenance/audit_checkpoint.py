"""Read-only input audit; CPU/stdlib only. Never unpickle checkpoints."""
import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

EXPECTED = "752ed814827ad1a80370a0904d80e24f935721f85fe8843501db569b08219910"
NAME = "epoch=99-step=12499.ckpt"
RUNS = [
    ("7809161754", "d1f46c48811c047588be436f370ec3e29ab83f65", ""),
    ("7810266168", "e0258796193e1c262d127df1c74ae39e13d7a496", "target_gates_v1"),
    ("7811100109", "5371f330874541fc94ea6eb892fea20a82b080b2", "fusion_v1"),
    ("7811614486", "5d53d76658cb1dbbc6abd9eda61fed3a67910fa8", "fusion_v1/seq10"),
    ("7812075227", "9f7575e089c45b7a861f71dff1a109bd7da0fde5", "fusion_v1/compare09"),
    ("7812245740", "9f7575e089c45b7a861f71dff1a109bd7da0fde5", "fusion_v1/compare10"),
]


def sha256(path):
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_object(path):
    try:
        x = json.loads(path.read_text())
        if not isinstance(x, dict):
            return {}, "not_object"
        return x, None
    except (OSError, ValueError) as exc:
        return {}, type(exc).__name__


def audit(drive, upstream=None):
    original = sha256(drive / NAME)
    converted = sha256(drive / "gpu_cache_v1" / (EXPECTED + "-weights-only.ckpt"))
    rows = []
    for comment, commit, suffix in RUNS:
        folder = drive / "gpu_runs" / commit / suffix
        manifest, error = read_object(folder / "manifest.json")
        results, result_error = read_object(folder / "results.json")
        recorded = manifest.get("weights")
        valid_digest = isinstance(recorded, str) and bool(re.fullmatch(r"[a-f0-9]{64}", recorded))
        # Export only the fields needed for provenance, not labels, poses, or private paths.
        rows.append(dict(comment_id=comment, commit=commit, folder=suffix or ".",
                         manifest_error=error, results_error=result_error,
                         commit_matches=manifest.get("commit") == commit,
                         complete_200=results.get("complete") is True and results.get("frames") == 200,
                         recorded_converted_sha256=recorded if valid_digest else None,
                         converted_matches=bool(valid_digest and converted and recorded == converted)))
    upstream_hash = sha256(upstream) if upstream is not None else None
    verified = bool(original == EXPECTED and converted and all(
        r["commit_matches"] and r["complete_200"] and r["converted_matches"] for r in rows))
    return dict(
        expected_original_sha256=EXPECTED, observed_original_sha256=original,
        original_matches_expected=original == EXPECTED,
        observed_converted_sha256=converted, runs=rows,
        all_six_runs_match_current_cache=verified,
        upstream_original_sha256=upstream_hash,
        upstream_matches_original=(upstream_hash == original if upstream_hash and original else None),
        actual_training_split_verified=False,
        note="Hash identity only; no deserialization or training-data inspection.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, help="Optional trusted extracted upstream checkpoint")
    args = parser.parse_args()
    if not args.drive.is_dir():
        parser.error("Drive directory does not exist; mount it first")
    result = audit(args.drive, args.upstream)
    out = args.drive / "thesis_provenance"
    out.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = out / ("checkpoint_audit_" + stamp + ".json")
    result["audit_utc"] = stamp
    serialized = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with destination.open("x") as stream:
        stream.write(serialized)
    print(serialized, end="")
    print("Saved:", destination)
    if not result["all_six_runs_match_current_cache"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
