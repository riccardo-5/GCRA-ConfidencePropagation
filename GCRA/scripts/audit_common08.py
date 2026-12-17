"""CPU audit of the frozen Colab sequence 08 results. No inference required."""
import json
from pathlib import Path

REV = "d1f46c48811c047588be436f370ec3e29ab83f65"
ROOT = Path("/content/drive/MyDrive/GCRA/gpu_runs") / REV
POSES = ("kitti", "kiss_icp", "suma")


def correct(row):
    return round(row.get("accuracy", 0) * row["points"])


def audit(folder):
    report = json.loads((folder / "results.json").read_text())
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["commit"] != REV or not report["complete"] or report["frames"] != 200:
        raise ValueError("Wrong revision or incomplete experiment")
    metrics = report["metrics"]
    if metrics["source/all"]["points"] != 23358158:
        raise ValueError("Unexpected label support")
    print("r_far (m)", manifest["params"]["r_far"])
    print("Scores in %, mIoU deltas in pp. Net correct counts are relative to source or TTA.")
    for prefix, base in (("propagation", "source"), ("gcra", "tta")):
        for far in (False, True):
            region = "far" if far else "all"
            suffix = "_far" if far else ""
            common = "common_pose" + suffix
            reference = metrics[f"{base}/{common}"]
            n = reference["points"]
            total = metrics[f"{base}/{region}"]["points"]
            print(f"\n{prefix} {region} | common {n} / {total}")
            print("method             native   common_mIoU  accuracy  coverage  ECE15  net_correct_common  net_correct_outside")
            for name in [base] + [f"{prefix}_{pose}" for pose in POSES]:
                row = metrics[f"{name}/{common}"]
                full = metrics[f"{name}/{region}"]
                if row["points"] != n or full["points"] != total:
                    raise ValueError(f"Inconsistent support: {name}/{region}")
                native = "-" if name == base else metrics[f"{name}/transferred{suffix}"]["points"]
                delta = correct(row) - correct(reference)
                outside = correct(full) - correct(metrics[f"{base}/{region}"]) - delta
                scores = " ".join(f"{100*row[k]:8.3f}" for k in ("miou","accuracy","coverage","ece15")) if n else "empty common support"
                print(f"{name:22} {str(native):>8} {scores} {delta:+9} {outside:+9}")
            for pose in POSES[1:]:
                for mask in (region, common):
                    first = metrics[f"{prefix}_kitti/{mask}"]
                    other = metrics[f"{prefix}_{pose}/{mask}"]
                    if first["points"]:
                        diff = 100 * (other["miou"] - first["miou"])
                        print(f"{pose} minus kitti | {mask} | mIoU {diff:+.4f} pp")
    print("\nAll six transfer masks intersected (same points across TTA conditions)")
    for mask in ("common", "common_far"):
        for name in ("source","tta","propagation_kitti","propagation_kiss_icp","propagation_suma",
                     "gcra_kitti","gcra_kiss_icp","gcra_suma"):
            row = metrics[f"{name}/{mask}"]
            score = f"{100*row['miou']:.4f}%" if row["points"] else "n/a"
            print(mask, name, row["points"], score)


if __name__ == "__main__":
    audit(ROOT)
