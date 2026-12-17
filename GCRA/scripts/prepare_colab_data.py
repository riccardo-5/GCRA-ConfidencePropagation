"""Prepare persistent official scans and labels without GPU."""
from pathlib import Path
from remotezip import RemoteZip
import shutil
import zipfile
import urllib.request

base=Path("/content/drive/MyDrive/GCRA")
root=base/"verified_dataset/sequences/08"
for name in ("velodyne","labels"):
    (root/name).mkdir(parents=True,exist_ok=True)
for kind,member,dest in [
    ("poses","dataset/poses/08.txt","poses.txt"),
    ("calib","dataset/sequences/08/calib.txt","calib.txt")]:
    url="https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_"+kind+".zip"
    with RemoteZip(url) as z:
        data=z.read(member)
        (root/dest).write_bytes(data)
for folder,url,ext in [
    ("velodyne","https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_velodyne.zip",".bin"),
    ("labels","https://www.semantic-kitti.org/assets/data_odometry_labels.zip",".label")]:
    with RemoteZip(url) as z:
        members={Path(n).name:n for n in z.namelist() if "/sequences/08/"+folder+"/" in "/"+n}
        for i in range(200):
            name=f"{i:06d}"+ext
            info=z.getinfo(members[name])
            dest=root/folder/name
            import zlib
            if dest.exists() and dest.stat().st_size==info.file_size and zlib.crc32(dest.read_bytes())==info.CRC:
                continue
            data=z.read(info)
            assert len(data)==info.file_size and zlib.crc32(data)==info.CRC
            temp=dest.with_suffix(ext+".part")
            temp.write_bytes(data)
            temp.replace(dest)
            if i%20==0: print(folder,i,flush=True)
for i in range(200):
    assert (root/"velodyne"/f"{i:06d}.bin").stat().st_size==4*(root/"labels"/f"{i:06d}.label").stat().st_size
print("PERSISTENT DATASET READY",root)
