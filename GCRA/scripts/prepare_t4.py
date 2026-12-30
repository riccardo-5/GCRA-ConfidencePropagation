"""Colab T4 preparation in an isolated runtime directory. No driver installation."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,zipfile

scripts=Path(__file__).resolve().parent
drive=Path('/content/drive/MyDrive/GCRA')
work=Path('/content/gcra_t4_v1')
env=work/'env'
cuda=work/'cuda'
py=env/'bin/python'
cache=drive/'gpu_cache_v1'
data=work/'sequences/08'


def run(*cmd,cwd=work):
    subprocess.run(list(map(str,cmd)),check=True,cwd=cwd)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def persist(src,dst):
    temp=dst.with_name(dst.name+'.part')
    shutil.copyfile(src,temp)
    if sha(src)!=sha(temp):
        raise IOError(dst)
    temp.replace(dst)


def download(url,dest,digest):
    if not dest.exists() or sha(dest)!=digest:
        print('Downloading',dest.name,flush=True)
        run('curl','-fLsS','--retry','4',url,'-o',dest)
        if sha(dest)!=digest:
            raise ValueError(f'Checksum failed: {dest}')


def stage():
    raw=drive/'verified_dataset/sequences/08'
    hashes=json.loads((scripts.parent/'reports/kiss08/sha256.json').read_text())
    for name,digest in hashes.items():
        dest=data/name
        if name=='times.txt' and not (raw/name).exists():
            continue
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists() or sha(dest)!=digest:
            shutil.copyfile(raw/name,dest)
        if sha(dest)!=digest:
            raise ValueError(name)
    labels=cache/'labels.zip'
    download('https://www.semantic-kitti.org/assets/data_odometry_labels.zip',labels,
             '408ec524636a393bae0288a0b2f48bf5418a1af988e82dee8496f89ddb7e6dda')
    shutil.copyfile(labels,work/'labels.zip')
    (data/'labels').mkdir(exist_ok=True)
    with zipfile.ZipFile(work/'labels.zip') as z:
        for name in ['poses.txt']+[f'labels/{i:06d}.label' for i in range(200)]:
            dest=work/'suma.txt' if name=='poses.txt' else data/name
            dest.write_bytes(z.read('dataset/sequences/08/'+name))
    print('200 scans verified. SuMa staged separately.',flush=True)


def prepare():
    if os.environ.get('GCRA_ABLATION08') == '1':
        raise ValueError('Historical TTA ablations require their original pinned commit')
    work.mkdir(exist_ok=True)
    cache.mkdir(exist_ok=True)
    run('nvidia-smi','--query-gpu=name,memory.free','--format=csv')
    for key in ['PYTHONHOME','PYTHONPATH','PYTHONSTARTUP']:
        os.environ.pop(key,None)
    os.environ.update(PYTHONNOUSERSITE='1',OMP_NUM_THREADS='2',MAX_JOBS='1',
        TORCH_CUDA_ARCH_LIST='7.5',CUDA_HOME=str(cuda),CC='gcc-11',CXX='g++-11',
        PATH=f'{env}/bin:{cuda}/bin:'+os.environ['PATH'],
        LD_LIBRARY_PATH=f'{cuda}/lib:'+os.environ.get('LD_LIBRARY_PATH',''))
    if not (env/'.ready').exists():
        print('Restoring gcra-base',flush=True)
        env.mkdir(exist_ok=True)
        run('tar','-xzf',drive/'gcra-base.tar.gz','-C',env)
        run(py,env/'bin/conda-unpack')
        (env/'.ready').touch()
    run(py,'-c',"""import torch
print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name())
assert torch.version.cuda=='11.7' and torch.cuda.get_device_capability()==(7,5)
""")
    independent = os.environ.get('GCRA_SEQ10') == '1'
    compare = os.environ.get('GCRA_COMPARE','')
    sequence = compare or '10'
    if sequence not in ('09','10'):
        raise ValueError(sequence)
    if independent:
        if sha(drive/'epoch=99-step=12499.ckpt') != '752ed814827ad1a80370a0904d80e24f935721f85fe8843501db569b08219910':
            raise ValueError('Different source checkpoint')
        labels=cache/'labels.zip'
        download('https://www.semantic-kitti.org/assets/data_odometry_labels.zip',labels,
                 '408ec524636a393bae0288a0b2f48bf5418a1af988e82dee8496f89ddb7e6dda')
        deps=work/'kiss10_deps_v1'
        if not (deps/'.ready').exists():
            run(py,'-m','pip','install','--target',deps,'--upgrade','numpy==1.26.4',
                'kiss-icp==1.2.3','remotezip==0.12.3')
            (deps/'.ready').touch()
        subprocess.run([py,'-u',scripts/'stage10.py',work/'sequences'/sequence,
                        drive/'verified_dataset/sequences'/sequence,labels],cwd=work,
                       env=dict(os.environ,PYTHONPATH=str(deps)),check=True)
    else:
        stage()
    if not (cuda/'.ready').exists():
        cuda.mkdir(exist_ok=True)
        for obj in json.loads((scripts/'cuda117.json').read_text()):
            name=obj['relative_path']
            file=work/Path(name).name
            download('https://developer.download.nvidia.com/compute/cuda/redist/'+name,file,obj['sha256'])
            run('tar','-xf',file,'--strip-components=1','-C',cuda)
        if not (cuda/'lib64').exists():
            (cuda/'lib64').symlink_to('lib')
        run(cuda/'bin/nvcc','--version')
        (cuda/'.ready').touch()
    # Older bootstrap revisions marked CUDA ready before installing NVTX and
    # sometimes wrote a placeholder header. Repair that cached state as well.
    nvtx3=cuda/'include/nvtx3/nvToolsExt.h'
    legacy_nvtx=cuda/'include/nvToolsExt.h'
    if (not nvtx3.exists() or not legacy_nvtx.exists()
            or nvtx3.read_bytes().startswith(b'#include <nvToolsExt.h>')):
        obj=next(x for x in json.loads((scripts/'cuda117.json').read_text())
                 if x['relative_path'].startswith('cuda_nvtx/'))
        file=work/Path(obj['relative_path']).name
        download('https://developer.download.nvidia.com/compute/cuda/redist/'+obj['relative_path'],file,obj['sha256'])
        run('tar','-xf',file,'--strip-components=1','-C',cuda)
    if (not nvtx3.exists() or not legacy_nvtx.exists()
            or nvtx3.read_bytes().startswith(b'#include <nvToolsExt.h>')):
        raise RuntimeError('Incomplete CUDA NVTX headers')
    run('apt-get','update','-qq')
    run('apt-get','install','-y','-qq','g++-11','libopenblas-dev','ninja-build')
    wheels=cache/'sm75_torch113_cu117'
    wheels.mkdir(exist_ok=True)
    wheel=next(wheels.glob('*.whl'),None)
    if not wheel:
        file=work/'me.tar.gz'
        download('https://files.pythonhosted.org/packages/source/M/MinkowskiEngine/MinkowskiEngine-0.5.4.tar.gz',
                 file,'b1879c00d0b0b1d30ba622cce239886a7e3c78ee9da1064cdfe2f64c2ab15f94')
        src=work/'MinkowskiEngine-0.5.4'
        if not (src/'setup.py').is_file():
            run('tar','-xf',file)
        # Keep timestamps of unchanged sources so Ninja can reuse object files.
        def update_source(path, new_code, old_code):
            if new_code != old_code:
                path.write_text(new_code)

        headers='#include <limits>\n#include <thrust/execution_policy.h>\n#include <thrust/remove.h>\n'
        for source in (src/'src').glob('*.cu'):
            code=source.read_text()
            if not code.startswith(headers):
                source.write_text(headers+code)
        # PyTorch 1.13 needs the complete Tensor type before CUDAUtils.
        for name in ('spmm.cu', 'spmm.cuh'):
            source=src/'src'/name
            code=source.read_text()
            include='#include <ATen/cuda/CUDAUtils.h>'
            tensor_include='#include <ATen/core/Tensor.h>\n'+include
            if tensor_include not in code:
                update_source(source, code.replace(include, tensor_include, 1), code)
        # Upstream NVIDIA/MinkowskiEngine#414: bind equality explicitly.
        source=src/'pybind/extern.hpp'
        code=source.read_text()
        equality=('      .def("__eq__", [](const minkowski::CoordinateMapKey &left,\n'
                  '                        const minkowski::CoordinateMapKey &right) {\n'
                  '        return left == right;\n'
                  '      }, py::is_operator());')
        if equality not in code:
            original='      .def(py::self == py::self);'
            if code.count(original) != 1:
                raise RuntimeError('Unexpected CoordinateMapKey equality binding')
            source.write_text(code.replace(original, equality, 1))
        setup=src/'setup.py'
        code=setup.read_text()
        # The upstream setup otherwise deletes Ninja's incremental build state.
        updated=code.replace('"-O3"', '"-O1"').replace('run_command("rm", "-rf", "build")\n', '', 1)
        update_source(setup, updated, code)
        # Python 3.10 removed the collections alias for Sequence.
        for source in (src/'MinkowskiEngine').rglob('*.py'):
            code=source.read_text()
            updated=code.replace('from collections import Sequence, namedtuple\n',
                                 'from collections import namedtuple\nfrom collections.abc import Sequence\n')
            updated=updated.replace('from collections import Sequence\n',
                                    'from collections.abc import Sequence\n')
            update_source(source, updated, code)
        run(py,'setup.py','bdist_wheel','--blas=openblas','--force_cuda',cwd=src)
        wheel=next((src/'dist').glob('*.whl'))
    run(py,'-m','pip','install','--no-deps','--force-reinstall',wheel)
    run(py,'-c',"""import torch, MinkowskiEngine as M
x=M.SparseTensor(features=torch.ones(2,1),coordinates=torch.IntTensor([[0,0,0,0],[0,1,1,1]]),device='cuda')
y=M.MinkowskiConvolution(1,2,kernel_size=3,dimension=3).cuda()(x)
torch.cuda.synchronize()
assert y.F.is_cuda and torch.isfinite(y.F).all()
print('Sparse CUDA convolution OK')
""")
    if wheel.parent!=wheels:
        persist(wheel,wheels/wheel.name)
    run(py,'-m','unittest','test_reliability_fixes','test_single_view',cwd=scripts.parent)
    run(py,'test_pipeline_sanity.py',cwd=scripts.parent)
    run(py,'-m','unittest','test_metrics08',cwd=scripts)
    original=drive/'epoch=99-step=12499.ckpt'
    weights=cache/(sha(original)+'-weights-only.ckpt')
    if not weights.exists():
        run(py,'-c',"""import pickle
import sys
import types

import torch


class IgnoredMetadata:
    # Historical training objects may be pickled as classes, mappings or lists.
    def __new__(cls, *args, **kwargs):
        return object.__new__(cls)

    def discard(self, *args, **kwargs):
        pass

    __init__ = __setstate__ = __setitem__ = append = extend = discard


class CheckpointUnpickler(pickle.Unpickler):
    # PyTorch's ZIP wrapper resolves storage types and persistent storage IDs.
    # Only reconstruct dense weights and their standard containers here.
    required = {
        ('collections', 'OrderedDict'),
        ('torch._utils', '_rebuild_tensor'),
        ('torch._utils', '_rebuild_tensor_v2'),
        ('torch._utils', '_rebuild_parameter'),
        ('torch._utils', '_rebuild_parameter_with_state'),
    }
    ignored = set()

    def find_class(self, module, name):
        if (module, name) in self.required:
            return super().find_class(module, name)
        self.ignored.add(f'{module}.{name}')
        return IgnoredMetadata


checkpoint_pickle=types.ModuleType('gcra_checkpoint_pickle')
checkpoint_pickle.Unpickler=CheckpointUnpickler
checkpoint_pickle.load=pickle.load
# PyTorch 1.13.1 replaces a supplied pickle_module with the default
# in torch.load. Its ZIP loader accepts the resolver directly.
if torch.__version__.split('+', 1)[0] != '1.13.1':
    raise RuntimeError(f'Legacy checkpoint converter expects PyTorch 1.13.1, got {torch.__version__}')
with torch.serialization._open_zipfile_reader(sys.argv[1]) as archive:
    obj=torch.serialization._load(archive, 'cpu', checkpoint_pickle, encoding='utf-8')
print('Skipped checkpoint globals:', sorted(CheckpointUnpickler.ignored), flush=True)
state=obj.get('state_dict', obj) if isinstance(obj, dict) else None
if not isinstance(state, dict) or not state or not all(
    isinstance(key, str) and torch.is_tensor(value) for key, value in state.items()
):
    raise ValueError('Expected a nonempty checkpoint state_dict of named tensors')
state = dict(state)
torch.save(state, sys.argv[2])
restored = torch.load(sys.argv[2], map_location='cpu')
if restored.keys() != state.keys():
    raise ValueError('Checkpoint keys changed during conversion')
for key, value in state.items():
    copy = restored[key]
    if copy.dtype != value.dtype or not torch.equal(copy, value):
        raise ValueError(f'Checkpoint tensor changed or contains NaN: {key}')
print(f'Converted checkpoint: {len(state)} named tensors', flush=True)
""",original,work/'converted.ckpt',cwd=scripts.parent)
        persist(work/'converted.ckpt',weights)
    rev=subprocess.check_output(['git','rev-parse','HEAD'],cwd=scripts,text=True).strip()
    out=drive/'gpu_runs'/rev
    out = out / 'fusion_v1'
    if independent:
        out=out/('compare'+compare if compare else 'seq10')
    run(py,'-u',scripts/'gpu08.py',work/'sequences'/sequence if independent else data,work/'suma.txt',weights,out)
    result=json.loads((out/'results.json').read_text())
    if not result['complete']:
        raise RuntimeError('Partial run')
    for key,row in result['metrics'].items():
        if key.endswith('/all'):
            print(key,row['miou'],row['coverage'],row['ece15'])
    print('Saved',out,flush=True)


if __name__=='__main__':
    prepare()
