"""Use only trusted model files. A model can execute code during joblib.load."""
import numpy as np,pandas as pd,joblib,sys
from pathlib import Path
def load_model(path):
 columns,m=joblib.load(path)
 if Path(path).name.endswith('_06_5.joblib') and not hasattr(m[-1],'L_'):
  from scipy.linalg import cholesky
  gp=m[-1];K=gp.kernel_(gp.X_train_);K[np.diag_indices_from(K)]+=gp.alpha
  gp.L_=cholesky(K,lower=True,check_finite=False)
 return columns,m
if __name__=='__main__':
 path,csv,out=sys.argv[1:]
 columns,m=load_model(path)
 first=True
 for df in pd.read_csv(csv,chunksize=1024):
  r=df[['filename']].copy()
  a=df[list(columns)].values
  assert np.isfinite(a).all(),'Missing or invalid geometry'
  r['prediction']=m.predict(a);r.to_csv(out,mode='w' if first else 'a',index=False,header=first);first=False
