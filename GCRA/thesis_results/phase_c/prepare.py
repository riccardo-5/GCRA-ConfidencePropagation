"""Reuse frozen T4 bootstrap, but never execute its baseline experiment."""
import os
import subprocess
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"scripts"))
import prepare_t4 as prep
from common import sha, read

class Ready(Exception):
    pass

def main():
    out = Path(sys.argv[1])
    audit = read(out/"checkpoint_audit.json")
    weights = prep.cache/(audit["expected_original_sha256"]+"-weights-only.ckpt")
    if not audit["all_six_runs_match_current_cache"] or sha(weights)!=audit["observed_converted_sha256"]:
        raise ValueError("Checkpoint verification failed")
    # Phase C consumes audited cached inputs directly; no 08 staging or remote fetch.
    os.environ.update(GCRA_SEQ10="0",GCRA_COMPARE="",GCRA_FUSION08="0",GCRA_ABLATION08="0")
    original_run=prep.run
    prep.stage=lambda: print("Phase C: no baseline data staging",flush=True)
    def intercept(*args,**kwargs):
        if len(args)>=3 and str(args[2])==str(prep.scripts/"gpu08.py"):
            if Path(args[-2]) != weights:
                raise ValueError("Bootstrap selected another checkpoint")
            raise Ready()
        return original_run(*args,**kwargs)
    prep.run=intercept
    try:
        prep.prepare()
    except Ready:
        pass
    else:
        raise RuntimeError("Unexpected bootstrap control flow")
    original_run(prep.py,"-u",Path(__file__).with_name("gpu.py"),prep.drive,out,weights)
    # Isolated KISS dependencies exactly as in the original stage10 script.
    if not (out/"kiss_cpu.json").exists():
        deps=prep.work/"kiss10_deps_v1"
        if not (deps/".ready").exists():
            original_run(prep.py,"-m","pip","install","--target",deps,"--upgrade",
                         "numpy==1.26.4","kiss-icp==1.2.3","remotezip==0.12.3")
            (deps/".ready").touch()
        subprocess.run([str(prep.py),"-u",str(Path(__file__).with_name("kiss_cpu.py")),
                        str(prep.drive),str(out)],cwd=prep.work,
                        env=dict(os.environ,PYTHONPATH=str(deps)),check=True)

if __name__=="__main__":
    main()
