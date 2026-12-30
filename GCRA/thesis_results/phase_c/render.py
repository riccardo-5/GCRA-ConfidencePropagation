"""Render local qualitative panels; never publish point data."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common import SEQUENCES, read, write, stats, TIMED_PAIRS, REPEATS

CLASSES=("Vehicle","Pedestrian","Road","Sidewalk","Terrain","Manmade","Vegetation")
COLORS=np.array(["#d55e00","#cc79a7","#686868","#e69f00","#56b4e9","#0072b2","#009e73","#cccccc"])

def render_case(out,seq,case):
    with np.load(out/case["npz"],allow_pickle=False) as data:
        xyz=data["xyz"]; gt=data["gt"]; mask=data["transferred"] & (gt>=0)
        fixed,source,geom=data["fixed"],data["source"],data["geometry"]
        fig,axes=plt.subplots(2,3,figsize=(13,9))
        def points(ax,labels,title):
            ids=np.where((gt>=0)&(labels>=0),labels,7)
            ax.scatter(xyz[:,0],xyz[:,1],s=0.25,c=COLORS[ids],marker=".",linewidths=0,rasterized=True)
            ax.set_title(title)
        points(axes[0,0],gt,"Ground truth")
        for ax,method,arr in [(axes[0,1],"source",source),(axes[0,2],"fixed",fixed),(axes[1,0],"geometry",geom)]:
            acc=100*case["metrics"][method]["transferred"]["accuracy"]
            points(ax,arr,f"{method.title()} · transferred accuracy {acc:.1f}%")
        def change(ax,before,after,title):
            good=mask & (before!=gt)&(after==gt)
            bad=mask & (before==gt)&(after!=gt)
            ax.scatter(xyz[:,0],xyz[:,1],s=.2,c="#dddddd",marker=".",linewidths=0,rasterized=True)
            for sel,color in [(good,"#00866a"),(bad,"#c83b40")]:
                ax.scatter(xyz[sel,0],xyz[sel,1],s=1,c=color,marker=".",linewidths=0,rasterized=True)
            ax.set_title(f"{title} · +{good.sum():,} / −{bad.sum():,}")
        change(axes[1,1],source,geom,"Geometry vs Source")
        change(axes[1,2],fixed,geom,"Geometry vs Fixed")
        for ax in axes.flat:
            ax.set(xlim=(-60,60),ylim=(-60,60),aspect="equal",xlabel="LiDAR x [m]",ylabel="LiDAR y [m]")
            ax.grid(alpha=.14)
        handles=[Line2D([0],[0],marker="o",color="none",markerfacecolor=c,markeredgecolor="none",label=n)
                 for n,c in zip(CLASSES+("Ignored",),COLORS)]
        handles += [Line2D([0],[0],marker="o",color="none",markerfacecolor=c,markeredgecolor="none",label=n)
                    for n,c in [("Corrected","#00866a"),("Harmed","#c83b40")]]
        fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(0.5,0.01),ncol=5,fontsize=9)
        fig.suptitle(f"Sequence {seq} · frame {case['frame']:03} · {case['case'].replace('_',' ')}\n"
                     f"Past frame {case['past']:03} · transferred {case['observed_transferred']:,} · display ±60 m",
                     fontsize=13)
        fig.tight_layout(rect=(0,0.1,1,0.91))
        stem=out/Path(case["npz"]).stem
        fig.savefig(stem.with_suffix(".png"), dpi=200)
        fig.savefig(stem.with_suffix(".pdf"), dpi=220)
        plt.close(fig)

def aggregate(out):
    seqs={}; rows=[]; total_checks=0; max_delta=0
    for seq in SEQUENCES:
        report=read(out/f"sequence_{seq}.json")
        if report["complete"] is not True or len(report["timings"])!=TIMED_PAIRS*REPEATS or len(report["cases"])!=2:
            raise ValueError("Incomplete sequence")
        times=report["timings"]
        for item in times:
            for method in ("fixed","geometry"):
                rows.append(dict(sequence=seq,frame=item["frame"],past=item["past"],repeat=item["repeat"],method=method,
                                 current_inference_ms=item["current_inference_ms"],past_inference_ms=item["past_inference_ms"],**item[method]))
        s=dict(current_inference=stats([x["current_inference_ms"] for x in times]),
               past_inference=stats([x["past_inference_ms"] for x in times]),gpu=report["gpu"],
               paired_geometry_minus_fixed=stats_signed([x["geometry"]["transfer_total_ms"]-x["fixed"]["transfer_total_ms"] for x in times]),
               cases_delta_geometry_fixed=[c["observed_delta_geometry_fixed"] for c in report["cases"]],
               cases_delta_geometry_source=[c["observed_delta_geometry_source"] for c in report["cases"]])
        for method in ("fixed","geometry"):
            s[method]={k:stats([x[method][k] for x in times]) for k in ("transfer_total_ms","knn_ms","fusion_only_ms")}
            s[method]["cold_pair_estimate_ms"]=stats([x["current_inference_ms"]+x["past_inference_ms"]+x[method]["transfer_total_ms"] for x in times])
        seqs[seq]=s
        total_checks+=len(report["reproduction_checks"])
        max_delta=max(max_delta,max(x["max_integer_bin_delta"] for x in report["reproduction_checks"]))
        for case in report["cases"]:
            if not (out/Path(case["npz"]).with_suffix(".png")).exists() or not (out/Path(case["npz"]).with_suffix(".pdf")).exists():
                render_case(out,seq,case)
    with (out/"timing_samples.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    cpu=read(out/"kiss_cpu.json")
    if cpu["complete"] is not True or cpu["frames"]!=200:
        raise ValueError("Incomplete CPU timing")
    audit=read(out/"checkpoint_audit.json")
    if not audit["all_six_runs_match_current_cache"]:
        raise ValueError("Checkpoint verification incomplete")
    # Compact aggregate only: no arrays of points, filenames, hashes of weights, or label digests.
    result=dict(protocol="thesis_phase_c_v1",checkpoint_runs_verified=6,
                training_split_verified=False,upstream_binary_verified=bool(audit["upstream_matches_original"]),
                reproduced_count_vectors=total_checks,max_integer_bin_delta=max_delta,
                sequences=seqs,kiss_cpu={k:cpu[k] for k in ("sequence","version","cpu","frames","threads","first_ms","all_frames","after_first","trajectory_matches","max_pose_element_delta")})
    write(out/"summary.json",result)
    return result

def stats_signed(values):
    a=np.asarray(values,float)
    if not np.isfinite(a).all():
        raise ValueError("Invalid paired timing")
    return dict(n=len(a),median_ms=float(np.median(a)),p25_ms=float(np.percentile(a,25)),p75_ms=float(np.percentile(a,75)),mean_ms=float(np.mean(a)))
