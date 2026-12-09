"""Run the fixed GCRA validation suite in an existing Colab gcra environment."""
import json, os, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
OUT = Path("/content/gcra_reports")
OUT.mkdir(exist_ok=True)
run = str(time.time_ns())
report = {"run": run, "commit": subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(), "tests": {}}
def save():
    (OUT / "latest.json").write_text(json.dumps(report, indent=2))
def step(name, args):
    p = subprocess.run([sys.executable, "-u", *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (OUT / (name+".log")).write_text(p.stdout)
    report["tests"][name] = {"returncode": p.returncode, "log_tail": p.stdout[-6000:]}
    save()
    if p.returncode:
        raise RuntimeError(name+" failed")
try:
    step("regression", ["-m","unittest","-v","test_reliability_fixes"])
    output = OUT / run
    dataset = Path("/content/gcra_verified_dataset/sequences")
    step("inference", ["generate_pseudo_labels.py","--config","configs/adaptation/temporal_tta_synth4d2kitti.yaml","--checkpoint","../pre_trained_model/source/synth4dkitti/epoch=99-step=12499-weights-only.ckpt","--dataset_path",str(dataset),"--sequences","08","--device","cuda","--tta_views","4","--save_confidence","--output_dir",str(output)])
    scans = sorted((dataset/"08/velodyne").glob("*.bin"))
    preds = {p.stem:p for p in output.rglob("*.label")}
    confs = {p.stem:p for p in output.rglob("*.npy")}
    assert len(scans)==200 and set(preds)==set(confs)=={p.stem for p in scans}
    total=accepted=0
    confidence=0.
    for scan in scans:
        n=scan.stat().st_size//16
        y=np.fromfile(preds[scan.stem],dtype=np.uint32)
        c=np.load(confs[scan.stem],allow_pickle=False)
        assert y.shape==c.shape==(n,)
        assert np.isfinite(c).all() and ((c>=0)&(c<=1)).all()
        assert np.isin(y,[0,10,30,40,48,72,50,70]).all()
        total+=n
        accepted+=int((y!=0).sum())
        confidence+=float(c.sum(dtype=np.float64))
    report["metrics"]={"frames":len(scans),"points":total,"coverage":accepted/total,"mean_confidence":confidence/total}
    report["status"]="passed"
except Exception as e:
    report["status"]="failed"
    report["error"]=repr(e)
finally:
    save()
    print(json.dumps(report,indent=2))
sys.exit(report["status"]!="passed")
