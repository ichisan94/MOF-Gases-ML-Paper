"""Verify the kit and restore the exact analysis input in a separate working directory."""
import hashlib,io,sys,shutil,tempfile
from pathlib import Path
root=Path(__file__).resolve().parent.parent
def checksum(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def restore(out):
 import zstandard as zstd
 with tempfile.TemporaryFile() as data:
  for i in range(1,6):
   with (root/'06_Data'/f'geometry_process.zst.{i:03}').open('rb') as part:shutil.copyfileobj(part,data)
  data.seek(0)
  with io.BufferedReader(zstd.ZstdDecompressor().stream_reader(data)) as src,out.open('xb') as dst:
   header=src.readline();dst.write(header)
   ncols=len(header.rstrip().split(b','));rows=0
   while line:=src.readline():
    n=int(line)
    if not 0<n<=50000:raise ValueError('Invalid block length')
    cols=[src.readline().rstrip(b'\n').split(b',') for _ in range(ncols)]
    if any(len(col)!=n for col in cols):raise ValueError('Truncated block')
    dst.writelines(b','.join(row)+b'\n' for row in zip(*cols));rows+=n
 if rows!=1392035 or checksum(out)!='a3929693a98cdd2b13c2c4a7061afdbb34e4c5b269f19d7eab63d1e4f74f62df':
  raise ValueError('Merged CSV verification failed')
 print('Verified',rows,'rows and',ncols,'columns.')
if __name__=='__main__':
 for row in (root/'04_Analysis_Files'/'SHA256SUMS').read_text().splitlines():
  digest,name=row.split('  ',1)
  if checksum(root/name)!=digest:raise ValueError('Checksum failed: '+name)
 print('Package checks passed.')
 if '--verify' in sys.argv:sys.exit(0)
 dest=Path(sys.argv[1] if len(sys.argv)>1 else 'work').resolve()
 if dest.exists():sys.exit('Select a destination directory that does not already exist.')
 shutil.copytree(root/'04_Analysis_Files'/'Code',dest)
 restore(dest/'MOF_process_geometry.csv')
 print('Ready:',dest)
