from scan import *
from inference import load_model
from pathlib import Path
import zipfile,shutil
def package(i):
 k=keys[i]
 for j in range(23):
  name=f'{k}_{j:02}_5'
  file=Path('scan',name+'.joblib')
  out=Path('models',file.name)
  if j==6:
   cols,m=joblib.load(file);del m[-1].L_
   joblib.dump((cols,m),out,compress=2)
  else:shutil.copyfile(file,out)
  cols,m=load_model(out);c=[np.where(names==v)[0][0] for v in cols]
  idx=np.linspace(0,len(te)-1,17,dtype=int)
  b=m.predict(x[np.ix_(te[idx],c)])
  assert np.allclose(b,np.load('scan/'+name+'.npy')[idx],rtol=1e-5,atol=1e-5),(i,j)
 print('verified',k,flush=True)
if __name__=='__main__':
 Path('models').mkdir(exist_ok=True)
 with Pool(2) as pool:pool.map(package,range(46),chunksize=1)
