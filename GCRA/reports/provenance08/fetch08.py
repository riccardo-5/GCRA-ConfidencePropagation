"""Run in an empty scratch folder on a filesystem supporting sparse files."""
from pathlib import Path
import subprocess,zipfile,struct,hashlib
from concurrent.futures import ThreadPoolExecutor

base='https://s3.eu-central-1.amazonaws.com/avg-kitti/'
drive='2011_09_30_drive_0028'
raw=base+'raw_data/'+drive+'/'+drive+'_sync.zip'
sem='https://www.semantic-kitti.org/assets/data_odometry_labels.zip'
prefix='2011_09_30/'+drive+'_sync/'
def get(url,span=None):
    cmd=['curl','-fsSL','--retry','3','--max-time','120','--max-filesize','16000000']
    if span: cmd+=['-r',span]
    return subprocess.check_output(cmd+[url])
def fill(file,url,start,length):
    data=get(url,f'{start}-{start+length-1}')
    if len(data)!=length: raise ValueError(url)
    with open(file,'r+b') as f:
        f.seek(start)
        f.write(data)
def directory(file,url,large):
    tail=get(url,'-65536')
    size,start=struct.unpack('<QQ',tail[-58:-42]) if large else struct.unpack('<II',tail[-10:-2])
    with open(file,'xb') as f:
        f.seek(start+size)
        f.write(tail[-98:] if large else tail[-22:])
    fill(file,url,start,size)
def member(file,url,name,dest):
    with zipfile.ZipFile(file) as z:
        info=z.getinfo(name)
    fill(file,url,info.header_offset,info.compress_size+256)
    with zipfile.ZipFile(file) as z:
        Path(dest).write_bytes(z.read(name))
directory('sem.zip',sem,False)
member('sem.zip',sem,'dataset/sequences/08/poses.txt','suma.txt')
Path('rawcal.zip').write_bytes(get(base+'raw_data/2011_09_30_calib.zip'))
with zipfile.ZipFile('rawcal.zip') as z:
    for key in ['imu_to_velo','velo_to_cam','cam_to_cam']:
        z.extract('2011_09_30/calib_'+key+'.txt')
directory('raw.zip',raw,True)
fill('raw.zip',raw,0,3000000)
with zipfile.ZipFile('raw.zip') as z:
    Path('oxts.txt').write_bytes(b'\n'.join(z.read(prefix+f'oxts/data/{i:010d}.txt').strip() for i in range(1100,1300)))
    Path('imu.txt').write_bytes(z.read(prefix+'oxts/timestamps.txt'))
todo=[(a+'/timestamps'+b+'.txt',c+'.txt') for a,b,c in [
    ('image_00','','cam'),('velodyne_points','','lidar'),
    ('velodyne_points','_start','start'),('velodyne_points','_end','end')]]
todo+=[(f'velodyne_points/data/{i:010d}.bin',f'{i}.bin') for i in [1100,1115,1130,1140,1199,1299]]
todo+=[(f'image_0{j}/data/{1100+i:010d}.png',f'{i}_{j}.png')
       for i in [0,15,20,30,40,50] for j in [0,1]]
def fetch(item):
    member('raw.zip',raw,prefix+item[0],item[1])
with ThreadPoolExecutor(5) as pool:
    list(pool.map(fetch,todo))
