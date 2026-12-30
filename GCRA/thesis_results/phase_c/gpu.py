"""Phase C GPU worker. Reference fusion is imported unchanged."""
import contextlib
import inspect
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
import yaml

from common import (METHODS, SEQUENCES, WARMUP, REPEATS, select, read, write,
                    vector, run_folder, verify_inputs, verified_file, sha)
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / "scripts"))
import fusion08
from metrics08 import counts, summary
from utils.model_loader import load_model
from utils.datasets.kitti_paired import SemanticKITTIPairedDataset
from utils.single_view import SingleViewInference, identity_view_metadata

REGIONS = ("all", "far", "transferred")
DEVICE = torch.device("cuda")


def elapsed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result, (time.perf_counter() - start) * 1000


def timed_function(method):
    """Specialize only the final variant loop for timing, never edit reference."""
    if method not in ("fixed", "geometry"):
        raise ValueError(method)
    source = inspect.getsource(fusion08.evaluate)
    loop = "for name, alpha in [('fixed', fixed), ('ratio', ratio), ('geometry', geometry)]:"
    begin, end = "            fixed = t['fusion_alpha']", "\n    regions = dict("
    if source.count(loop) != 1 or source.count(begin) != 1 or source.count(end) != 1:
        raise ValueError("Frozen fusion source changed; timing specialization aborted")
    a, b = source.index(begin), source.index(end)
    block = source[a:b].rstrip("\n")
    if method == "fixed":
        block = "\n".join(line for line in block.splitlines()
                          if not line.strip().startswith(("ratio =", "nearest =", "geometry =")))
    block = block.replace(loop, f"for name, alpha in [('{method}', {method})]:")
    wrapped = '            with phase_timer("fusion"):\n' + "\n".join("    "+line for line in block.splitlines()) + "\n"
    source = source[:a] + wrapped + source[b:]
    values = {}

    @contextlib.contextmanager
    def phase_timer(name):
        torch.cuda.synchronize()
        start = time.perf_counter()
        yield
        torch.cuda.synchronize()
        values[name] = (time.perf_counter()-start)*1000

    def knn(*args, **kwargs):
        with phase_timer("knn"):
            return fusion08.compute_knn(*args, **kwargs)

    namespace = dict(vars(fusion08), phase_timer=phase_timer, compute_knn=knn)
    exec(compile(source, "<phase_c_timed_fusion>", "exec"), namespace)
    fn = namespace["evaluate"]

    def measured(*args):
        values.clear()
        result, total = elapsed(lambda: fn(*args, return_masks=True))
        if not {"knn", "fusion"}.issubset(values):
            raise ValueError("Timing frame had no active matches")
        return result, dict(transfer_total_ms=total, knn_ms=values["knn"],
                            fusion_only_ms=values["fusion"])
    return measured


def check_counts(actual, ref, checks, key):
    a, b = np.asarray(actual, float), np.asarray(ref, float)
    integers = np.r_[0:64, 79:97]
    difference = np.max(np.abs(a[integers]-b[integers]))
    # Point support must match exactly; minor GPU numerical boundary differences
    # are explicit and capped, not silently treated as a perfect reproduction.
    if a[-4] != b[-4] or difference > 5 or not np.allclose(
            a[np.r_[64:79,97]], b[np.r_[64:79,97]], rtol=1e-5, atol=0.01):
        raise ValueError("Recomputed counts differ from archived control: " + key)
    checks.append(dict(key=key, max_integer_bin_delta=int(difference)))


def execute_sequence(drive, out, seq, weights):
    manifest, plan = select(drive, seq)
    src, hashes = verify_inputs(drive, seq, manifest)
    for name in ("poses.txt","calib.txt","times.txt",f"kiss{seq}.npy"):
        verified_file(src, hashes, name)
    poses = np.load(src / f"kiss{seq}.npy", allow_pickle=False)
    if poses.shape != (200,4,4) or not np.isfinite(poses).all():
        raise ValueError("Invalid cached pose array")
    cfg = yaml.safe_load((ROOT/"configs/adaptation/temporal_confidence_synth4d2kitti.yaml").read_text())
    t, d = cfg["temporal_transfer"], cfg["dataset"]
    archived_params = dict(manifest["params"])
    archived_params.pop("tta_num_views", None)  # historical unused setting
    if (t != archived_params or sha(weights) != manifest["weights"]
            or str(torch.__version__) != manifest["torch"] or torch.cuda.get_device_name() != manifest["gpu"]):
        raise ValueError("Checkpoint or hyperparameters differ from archived run")
    if fusion08.protocol["sigma_m"] != manifest["sigma_m"]:
        raise ValueError("Fusion sigma mismatch")
    ds = SemanticKITTIPairedDataset(dataset_path=str(src.parent), sequence=seq,
                    phase="all", frame_step_s=t["frame_step_s"], min_ego_distance=t["min_ego_distance"],
                    voxel_size=d["voxel_size"], use_intensity=d.get("use_intensity",False))
    if not ds.metadata_valid[seq]:
        raise ValueError("Invalid KITTI metadata")
    pairs = {i: ds.find_past_frame_idx(seq,i) for i in range(200)}
    pairs = {str(i): j for i,j in pairs.items() if j is not None}
    if pairs != manifest["pairs"]:
        raise ValueError("Frozen KITTI pairing differs")
    torch.manual_seed(1234); np.random.seed(1234)
    model = load_model(cfg, str(weights), DEVICE, voxel_size=d["voxel_size"])
    wrapper = SingleViewInference(model=model, voxel_size=d["voxel_size"], device=DEVICE)
    if identity_view_metadata() != manifest["views"]:
        raise ValueError("Inference view differs from archived run")
    lut = np.full(65536,-2)
    for k,v in yaml.safe_load((ROOT/"utils/_resources/semantic-kitti.yaml").read_text())["learning_map"].items():
        lut[k] = v
    checked = set()
    def file(name):
        if name not in checked:
            verified_file(src, hashes, name)
            checked.add(name)
        return src/name

    def load_scan(i):
        x, features = ds.load_point_cloud(str(file(f"velodyne/{i:06d}.bin")))
        if not len(x) or not np.isfinite(x).all():
            raise ValueError("Invalid scan")
        return torch.from_numpy(x).to(DEVICE), torch.from_numpy(features).to(DEVICE)

    def inputs(row):
        i,j = row["frame"],row["past"]
        current, previous = load_scan(i), load_scan(j)
        g = lut[np.fromfile(file(f"labels/{i:06d}.label"),"<u4") & 65535]
        if len(g) != len(current[0]) or g.min() < -1 or g.max() > 6:
            raise ValueError("Invalid labels")
        return current, previous, g

    def infer_pair(i,j,current,previous):
        (p,_), current_ms = elapsed(lambda: wrapper(*current))
        (q,_), previous_ms = elapsed(lambda: wrapper(*previous))
        cached = {i: (current[0],{1:p}),j:(previous[0],{1:q})}
        return cached.__getitem__, current_ms, previous_ms

    def archived(i):
        return read(run_folder(drive,seq)/f"frame_{i:03}.json")

    timed = {m: timed_function(m) for m in ("fixed","geometry")}
    checks, case_rows, timings = [], [], []
    with torch.no_grad():
        # Warm up on a predetermined active pair. No timing sample retained.
        row=plan["warmup"]; i,j=row["frame"],row["past"]
        current,previous,g=inputs(row)
        for _ in range(WARMUP):
            infer,_,_=infer_pair(i,j,current,previous)
            args=(i,j,poses,infer,g,t)
            reference,regions=fusion08.evaluate(*args,return_masks=True)
            for m, fn in timed.items():
                (special,mask),_=fn(*args)
                if not torch.equal(reference[m],special[m]) or not np.array_equal(regions["transferred"],mask["transferred"]):
                    raise ValueError("Timing specialization differs from reference")
        del reference, regions, special, mask, args, infer, current, previous, g

        # Qualitative outputs use the untouched original fusion function.
        for row in plan["cases"]:
            i,j=row["frame"],row["past"]
            current,previous,g=inputs(row)
            infer,_,_=infer_pair(i,j,current,previous)
            ref,regions=fusion08.evaluate(i,j,poses,infer,g,t,return_masks=True)
            saved=archived(i)
            numerical=fusion08.summarize(ref,regions,g,t)
            for m in METHODS:
                for region in REGIONS:
                    check_counts(numerical[m+"/"+region],vector(saved,m,region),checks,f"{i}/{m}/{region}")
            predictions={}; confidences={}
            for m in METHODS:
                confidence,pred=ref[m].max(1)
                predictions[m]=pred.cpu().numpy().astype(np.int8)
                confidences[m]=confidence.cpu().numpy().astype(np.float32)
            active=regions["transferred"] & (g>=0)
            case=dict(row, observed_transferred=int(active.sum()), metrics={
                m:{region:summary(np.asarray(numerical[m+"/"+region])) for region in REGIONS} for m in METHODS})
            case["observed_delta_geometry_fixed"]=int(((predictions["geometry"]==g)&active).sum()-((predictions["fixed"]==g)&active).sum())
            case["observed_delta_geometry_source"]=int(((predictions["geometry"]==g)&active).sum()-((predictions["source"]==g)&active).sum())
            file_name=f"{seq}_{row['case']}_{i:03}.npz"
            destination=out/file_name
            tmp=destination.with_suffix(".part")
            with tmp.open("wb") as stream:
                np.savez_compressed(stream, xyz=current[0].cpu().numpy(), gt=g.astype(np.int8),
                                    transferred=regions["transferred"], **predictions,
                                    **{"conf_"+m:arr for m,arr in confidences.items()})
            tmp.replace(destination)
            case_rows.append(dict(case,npz=file_name))
            print("Qualitative",seq,row["case"],i,case["observed_delta_geometry_fixed"],flush=True)
            del ref,regions,infer,current,previous,g,confidence,pred

        # 6 deterministic pairs x 2 repetitions per sequence. Alternate order.
        for idx,row in enumerate(plan["timing"]):
            i,j=row["frame"],row["past"]
            current,previous,g=inputs(row)
            saved=archived(i)
            for repeat in range(REPEATS):
                infer,current_ms,previous_ms=infer_pair(i,j,current,previous)
                args=(i,j,poses,infer,g,t)
                item=dict(frame=i,past=j,repeat=repeat,current_inference_ms=current_ms,
                          past_inference_ms=previous_ms)
                order=("fixed","geometry") if (idx+repeat)%2==0 else ("geometry","fixed")
                item["order"]=list(order)
                for m in order:
                    (preds,regions),dur=timed[m](*args)
                    item[m]=dur
                    if repeat==0:
                        c,y=preds[m].max(1)
                        for region in REGIONS:
                            a=counts(y.cpu().numpy(),c.cpu().numpy(),g,regions[region],t["tau_pseudo"])
                            check_counts(a,vector(saved,m,region),checks,f"timing/{i}/{m}/{region}")
                    del preds,regions
                timings.append(item)
                del infer,args
            print("Timing",seq,idx+1,len(plan["timing"]),flush=True)
    write(out/f"sequence_{seq}.json",dict(complete=True,sequence=seq,plan=plan,cases=case_rows,
                                    timings=timings,reproduction_checks=checks,
                                    torch=str(torch.__version__),cuda=torch.version.cuda,
                                    gpu=torch.cuda.get_device_name(),weights_sha256=manifest["weights"]))


def main():
    drive,out,weights=map(Path,sys.argv[1:])
    if str(torch.__version__)!="1.13.1+cu117" or torch.version.cuda!="11.7" or torch.cuda.get_device_capability()!=(7,5):
        raise RuntimeError("Expected the frozen T4/PyTorch environment")
    out.mkdir(parents=True,exist_ok=True)
    for seq in SEQUENCES:
        marker=out/f"sequence_{seq}.json"
        if marker.exists():
            saved=read(marker)
            if (saved.get("complete") is True and saved.get("weights_sha256")==sha(weights)
                   and all((out/c["npz"]).is_file() for c in saved["cases"])):
                print("Reusing completed sequence",seq,flush=True)
                continue
            raise ValueError("Invalid existing sequence result")
        execute_sequence(drive,out,seq,weights)


if __name__=="__main__":
    main()
