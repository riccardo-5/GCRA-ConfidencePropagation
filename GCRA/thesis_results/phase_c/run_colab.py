"""Run in the Colab notebook kernel so Drive and userdata are available."""
import hashlib
import json
import subprocess
import sys
import datetime
from pathlib import Path
from google.colab import drive, userdata

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from common import SEQUENCES, read, write, select, verify_inputs

def publish(out,rev,summary):
    import requests
    payload=json.dumps(summary,sort_keys=True,separators=(",",":"),allow_nan=False)
    marker=out/("published-"+hashlib.sha256(payload.encode()).hexdigest()+".txt")
    if marker.is_file():
        print("Already published",marker.read_text())
        return
    body=f"### GCRA thesis Phase C · checkpoint audit, qualitative controls and timing\nCommit: {rev}\nAggregate only. Images and per-point data remain on Drive.\n```json\n{payload}\n```"
    for secret in ("GCRA_PR_TOKEN","GITHUB_TOKEN"):
        try:
            token=userdata.get(secret).strip()
        except Exception:
            continue
        if not token:
            continue
        try:
            r=requests.post("https://api.github.com/repos/riccardo-5/GCRA-ConfidencePropagation/issues/1/comments",
                        headers={"Authorization":"Bearer "+token},json={"body":body},timeout=30)
        except requests.RequestException as exc:
            print("Publication interrupted:",type(exc).__name__,". Results are saved; rerun the same cell.")
            return
        if r.status_code==201:
            marker.write_text(r.json()["html_url"])
            print("Published",r.json()["html_url"])
            return
        print("GitHub",r.status_code,"with",secret)
    print("Drive only. Rerun the same cell after enabling a token with PR write access; no completed GPU run is repeated.")

def main():
    drive.mount("/content/drive")
    root=Path("/content/drive/MyDrive/GCRA")
    rev=subprocess.check_output(["git","rev-parse","HEAD"],cwd=HERE,text=True).strip()
    out=root/"thesis_phase_c_v1"/rev
    out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(HERE.parent/"provenance"))
    from audit_checkpoint import audit
    # Must finish before loading checkpoint or allocating GPU.
    upstream=root/"reference_gipso"/"epoch=99-step=12499.ckpt"
    result=audit(root,upstream if upstream.is_file() else None)
    write(out/"checkpoint_audit.json",result)
    print("Checkpoint internal identity:",result["all_six_runs_match_current_cache"],flush=True)
    if not result["all_six_runs_match_current_cache"]:
        print(json.dumps(result,indent=2))
        raise RuntimeError("Checkpoint audit failed; no GPU run started. See "+str(out/"checkpoint_audit.json"))
    if result["upstream_matches_original"] is False:
        print("Upstream checkpoint differs; internal run identity is still verified.")
    done=all((out/f"sequence_{s}.json").is_file() and read(out/f"sequence_{s}.json").get("complete") is True
             and all((out/c["npz"]).is_file() for c in read(out/f"sequence_{s}.json")["cases"])
             for s in SEQUENCES) and (out/"kiss_cpu.json").is_file() and read(out/"kiss_cpu.json").get("complete") is True
    if not done:
        # Validate archived file paths and manifests before preparation.
        for seq in SEQUENCES:
            manifest,plan=select(root,seq)
            verify_inputs(root,seq,manifest)
            print("Sequence",seq,"selected cases",[(x["frame"],x["delta_geometry_fixed"]) for x in plan["cases"]],flush=True)
        if subprocess.run(["bash","-lc","command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name --format=csv,noheader | grep -q 'T4'"]).returncode:
            raise RuntimeError("Select a Colab T4 GPU runtime and rerun this cell.")
        log=out/(datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")+".log")
        print("Phase C log:",log,flush=True)
        with log.open("w") as stream:
            proc=subprocess.Popen([sys.executable,"-u",str(HERE/"prepare.py"),str(out)],
                        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace")
            try:
                for line in proc.stdout:
                    print(line,end="",flush=True);stream.write(line);stream.flush()
            finally:
                if proc.poll() is None and sys.exc_info()[0] is not None:
                    proc.terminate()
            if proc.wait():
                raise RuntimeError("Phase C stopped. Log: "+str(log))
    from render import aggregate
    summary=aggregate(out)
    print(json.dumps(summary,indent=2),flush=True)
    print("Phase C saved:",out)
    publish(out,rev,summary)

if __name__=="__main__":
    main()
