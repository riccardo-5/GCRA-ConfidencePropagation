"""Rebuild thesis tables, CSV and figures from archived PR reports (CPU only)."""
from pathlib import Path
import csv
import json
import math
import hashlib
from statistics import mean

ROOT = Path(__file__).resolve().parent
SPECS = {
    7809161754: ("08", "baseline_tta"),
    7810266168: ("08", "target_gates"),
    7811100109: ("08", "final"),
    7811614486: ("10", "reproduction"),
    7812075227: ("09", "final"),
    7812245740: ("10", "final"),
}
FINAL = {"08": 7811100109, "09": 7812075227, "10": 7812245740}
COLS = ["points", "miou", "accuracy", "coverage", "pseudo_accuracy",
        "mean_confidence", "ece15", "iou"]
CLASSES = ["vehicle", "pedestrian", "road", "sidewalk", "terrain", "manmade", "vegetation"]
METHODS = ["source", "fixed", "ratio", "geometry"]
FIELDS = ["sequence", "stage", "report_id", "commit", "source_url", "raw_key", "pose",
          "method", "region", *COLS[:-1], *["iou_"+c for c in CLASSES]]

def check(condition, message):
    if not condition:
        raise ValueError(message)

def save_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def split_final(key, seq):
    method, region = key.split("/")
    if seq == "08":
        pose = "kiss_icp"
    elif method.startswith("kiss_icp_"):
        pose, method = "kiss_icp", method[len("kiss_icp_"):]
    else:
        check(method.startswith("kitti_"), method)
        pose, method = "kitti", method[len("kitti_"):]
    if method == "source" and region in ("all", "far"):
        pose = "shared"
    return pose, method, region

def vector(row):
    return [row[c] for c in COLS[:-1]] + [[row["iou_"+c] for c in CLASSES]]

def load():
    reports = {}
    manifest = []
    for rid, (seq, stage) in SPECS.items():
        path = ROOT / "raw_reports" / (str(rid)+".json")
        d = json.loads(path.read_text())
        check(d["id"] == rid and d["payload"]["columns"] == COLS, str(rid))
        check("sequence "+seq in d["title"] and "200 scans" in d["title"], d["title"])
        reports[rid] = d
        manifest.append(dict(report_id=rid, sequence=seq, stage=stage, commit=d["commit"],
                             url=d["url"], rows=len(d["payload"]["rows"]),
                             sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        for key, v in d["payload"]["rows"].items():
            check(len(v)==8 and len(v[7])==7 and type(v[0]) is int and v[0]>0, key)
            check(all(math.isfinite(x) and 0<=x<=1 for x in v[1:7]+v[7]), key)
            check(abs(mean(v[7])-v[1]) < 5e-9, "mIoU mismatch: "+key)
    return reports, manifest

def main():
    reports, manifest = load()
    raw = {rid:d["payload"]["rows"] for rid,d in reports.items()}
    final, ablations, index = [], [], []
    canonical = {}
    def row(rid, key, pose, method, region):
        seq, stage = SPECS[rid]
        v = raw[rid][key]
        return dict(zip(FIELDS, [seq,stage,rid,reports[rid]["commit"],reports[rid]["url"],key,
                                 pose,method,region,*v[:7],*v[7]]))
    def record(rid,key,dest,reason):
        index.append(dict(report_id=rid, raw_key=key, canonical_report_id=dest["report_id"],
                          canonical_key=dest["raw_key"], csv="metrics.csv" if dest["stage"]=="final"
                          else "ablation_metrics.csv", reason=reason))
        a,b = raw[rid][key],vector(dest)
        check(a[:7]==b[:7], "scalar alias mismatch")
        check(all(abs(x-y)<=5.000001e-9 for x,y in zip(a[7],b[7])), "IoU alias mismatch")
    for seq,rid in FINAL.items():
        for key in raw[rid]:
            pose,method,region = split_final(key,seq)
            semantic = (seq,pose,method,region)
            if semantic not in canonical:
                dest = row(rid,key,pose,method,region)
                canonical[semantic] = dest
                final.append(dest)
                reason = "canonical"
            else:
                dest = canonical[semantic]
                reason = "shared_source"
                check(raw[rid][key]==vector(dest), "duplicate Source differs")
            record(rid,key,dest,reason)
    for rid in (7809161754,7810266168):
        for key in raw[rid]:
            method,region = key.split("/")
            if method=="source" and region in ("all","far"):
                dest=canonical[("08","shared","source",region)]
                record(rid,key,dest,"source_reference")
                continue
            scope = method if method not in ("source","tta") else region
            pose = next((p for p in ("kiss_icp","kitti","suma") if p in scope), "unspecified")
            dest = row(rid,key,pose,method,region)
            ablations.append(dest)
            record(rid,key,dest,"canonical")
    for key,v in raw[7811614486].items():
        target = canonical[("10",*split_final("kiss_icp_"+key,"10"))]
        check(v==vector(target), "sequence 10 reproduction failed: "+key)
        record(7811614486,key,target,"identical_reproduction")
    check(len(index)==sum(len(r) for r in raw.values()), "incomplete index")
    check(len({(r["report_id"],r["raw_key"]) for r in final+ablations})==len(final+ablations), "duplicates")
    check(len(final)==72 and len(ablations)==256 and len(index)==348,"unexpected row counts")
    save_csv(ROOT/"metrics.csv",final,FIELDS)
    save_csv(ROOT/"ablation_metrics.csv",ablations,FIELDS)
    save_csv(ROOT/"report_index.csv",index,list(index[0]))
    # Verify the on-disk numerical values against the canonical source.
    for name,rows in [("metrics.csv",final),("ablation_metrics.csv",ablations)]:
        with (ROOT/name).open(newline="",encoding="utf-8") as f:
            saved=list(csv.DictReader(f))
        check(len(saved)==len(rows),name)
        for actual,expected in zip(saved,rows):
            check(all(actual[k]==str(v) for k,v in expected.items()), "CSV round trip: "+name)
    def get(seq,pose,method,region="all"):
        if method=="source" and region in ("all","far"):
            pose="shared"
        return canonical[(seq,pose,method,region)]
    for seq in FINAL:
        for pose in (("kiss_icp",) if seq=="08" else ("kiss_icp","kitti")):
            for region in ("all","far","transferred") + (() if seq=="08" else ("common",)):
                sizes={get(seq,pose,m,region)["points"] for m in METHODS}
                check(len(sizes)==1, "population mismatch")
        if seq!="08":
            check(get(seq,"kiss_icp","source","common")["points"]==get(seq,"kitti","source","common")["points"],"common mismatch")
            check(vector(get(seq,"kiss_icp","source","common"))==vector(get(seq,"kitti","source","common")),"common Source mismatch")
    points=sum(get(seq,"kiss_icp","source")["points"] for seq in FINAL)
    transferred=sum(get(seq,"kiss_icp","source","transferred")["points"] for seq in FINAL)
    check(points==72311547 and transferred==3845257,"unexpected totals")
    plot_data = []
    for seq in FINAL:
        base=get(seq,"kiss_icp","source")
        for m in METHODS:
            a=get(seq,"kiss_icp",m)
            t=get(seq,"kiss_icp",m,"transferred")
            b=get(seq,"kiss_icp","fixed","transferred")
            plot_data.append(dict(sequence=seq,method=m,miou_pct=100*a["miou"],
                                  delta_miou_pp=100*(a["miou"]-base["miou"]),
                                  ece_transferred_pct=100*t["ece15"],
                                  coverage_transferred_pct=100*t["coverage"],
                                  pseudo_accuracy_transferred_pct=100*t["pseudo_accuracy"],
                                  accuracy_transferred_pct=100*t["accuracy"],
                                  ece_reduction_vs_fixed_pct=100*(1-t["ece15"]/b["ece15"]),
                                  net_correct=round((a["accuracy"]-base["accuracy"])*a["points"])))
    save_csv(ROOT/"figure_data.csv",plot_data,list(plot_data[0]))
    tables(get)
    figures(plot_data)
    (ROOT/"verification.json").write_text(json.dumps(dict(
        reports=manifest, raw_rows=len(index), final_rows=len(final), ablation_rows=len(ablations),
        alias_rows=len(index)-len(final)-len(ablations),
        source_global_rows=sum(r["method"]=="source" and r["region"]=="all" for r in final),
        sequence10_matching_rows=12, scans=600, evaluated_points=points, kiss_icp_transferred_points=transferred,
        checks=["all raw rows indexed","scalar bounds and finite values","7-class mean IoU (5e-9 tolerance for rounded gate report)",
                "identical global Source per pose","12/12 repeat rows equal","population consistency","CSV exact round trip"],
        scope="Published aggregate metrics only; no new model inference."
    ),indent=2)+"\n")
    print(f"Verified {len(index)} original rows; {len(final)} final, {len(ablations)} ablation; {points} points; 12/12 reproduction.")


def tables(get):
    folder=ROOT/"tables"
    folder.mkdir(exist_ok=True)
    def write(name, columns, header, rows, caption, label):
        lines=[r"\begin{table}[htbp]",r"\centering",
               r"\caption{"+caption+"}",r"\label{"+label+"}",
               r"\begin{tabular}{"+columns+"}",r"\toprule",
               " & ".join(header)+r" \\",r"\midrule"]
        lines += [" & ".join(row)+r" \\" for row in rows]
        lines += [r"\bottomrule",r"\end{tabular}",r"\end{table}"]
        (folder/name).write_text("\n".join(lines)+"\n")
    fmt=lambda v: f"{100*v:.3f}"
    rows=[]
    for m in METHODS:
        rows.append([m.title()]+[fmt(get(s,"kiss_icp",m)[k])
                    for s in FINAL for k in ("miou","ece15")])
    write("fusion_comparison.tex","lrrrrrr",
          ["Method","08 mIoU","08 ECE","09 mIoU","09 ECE","10 mIoU","10 ECE"],rows,
          "Global mIoU and ECE (\\%) for KISS-ICP on the first 200 scans of each sequence. Source is shared across poses.",
          "tab:fusion-global")
    rows=[]
    for s in ("09","10"):
        for m in METHODS[1:]:
            a,b=[get(s,p,m) for p in ("kitti","kiss_icp")]
            rows.append([s,m.title(),fmt(a["miou"]),fmt(b["miou"]),
                         f'{100*(b["miou"]-a["miou"]):+.3f}',fmt(a["ece15"]),fmt(b["ece15"])])
    write("pose_comparison.tex","llrrrrr",
          ["Seq.","Method","KITTI mIoU","KISS mIoU","$\\Delta$ (pp)","KITTI ECE","KISS ECE"],rows,
          "Global pose comparison on sequences 09 and 10 (\\%); $\\Delta$ is KISS-ICP minus KITTI in percentage points. Frame pairs are fixed using KITTI poses.",
          "tab:pose-comparison")
    rows=[]
    for s in FINAL:
        for m in METHODS:
            a=get(s,"kiss_icp",m,"transferred")
            rows.append([s,m.title(),fmt(a["accuracy"]),fmt(a["ece15"]),
                         fmt(a["coverage"]),fmt(a["pseudo_accuracy"])])
    write("transferred_comparison.tex","llrrrr",
          ["Seq.","Method","Accuracy","ECE","Coverage","Pseudo acc."],rows,
          "Metrics (\\%) on the identical KISS-ICP transfer mask for each sequence. Coverage and pseudo-label accuracy use the fixed confidence threshold 0.60.",
          "tab:transferred")

def figures(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    folder=ROOT/"figures"
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
                         "axes.spines.top":False,"axes.spines.right":False,
                         "axes.labelsize":10,"pdf.fonttype":42,"svg.fonttype":"none",
                         "svg.hashsalt":"gcra-thesis-v1"})
    colors=dict(source="#777777", fixed="#33689A",ratio="#D18B25",geometry="#24836C")
    lookup={(d["sequence"],d["method"]):d for d in data}
    def save(fig,name):
        fig.savefig(folder/(name+".pdf"),bbox_inches="tight",
                    metadata={"CreationDate":None,"ModDate":None,"Creator":"GCRA thesis_results"})
        fig.savefig(folder/(name+".svg"),bbox_inches="tight",metadata={"Date":None})
        plt.close(fig)
    def bars(metric,methods,ylabel,title,name):
        fig,ax=plt.subplots(figsize=(7.1,3.8),layout="constrained")
        x=np.arange(3)
        w=.76/len(methods)
        for i,m in enumerate(methods):
            values=[lookup[(s,m)][metric] for s in FINAL]
            bars_=ax.bar(x+(i-(len(methods)-1)/2)*w,values,w*.92,label=m.title(),
                         color=colors[m])
            ax.bar_label(bars_,labels=[f"{v:.2f}" for v in values],padding=3,fontsize=8)
        ax.set_xticks(x,list(FINAL)); ax.set_xlabel("SemanticKITTI sequence (200 scans each)")
        ax.set_ylabel(ylabel); ax.set_title(title,loc="left",weight="bold",pad=12)
        ax.set_ylim(0,ax.get_ylim()[1]*1.18); ax.grid(axis="y",alpha=.22)
        ax.set_axisbelow(True); ax.legend(loc="upper right",frameon=False,ncols=2)
        save(fig,name)
    bars("delta_miou_pp",METHODS[1:],"mIoU gain (percentage points)",
         "Global improvement over Source · KISS-ICP","delta_miou")
    bars("ece_transferred_pct",METHODS,"ECE (%) · lower is better",
         "Calibration on transferred points · KISS-ICP","transferred_ece")
    fig,axes=plt.subplots(1,3,figsize=(9,3.5),sharex=True,sharey=True,layout="constrained")
    for s,ax in zip(FINAL,axes):
        for m in METHODS:
            d=lookup[(s,m)]
            ax.scatter(d["coverage_transferred_pct"],d["pseudo_accuracy_transferred_pct"],
                       c=colors[m],s=46,marker={"source":"s","fixed":"o","ratio":"^","geometry":"D"}[m],
                       label=m.title())
        ax.set_title("Sequence "+s,weight="bold")
        ax.set_xlabel("Coverage (%)")
        ax.grid(alpha=.22); ax.set_xlim(30,103); ax.set_ylim(35,72)
    axes[0].set_ylabel("Pseudo-label accuracy (%)")
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncols=4,frameon=False)
    save(fig,"precision_coverage")

if __name__=="__main__":
    main()
