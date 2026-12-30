from base import *
from pathlib import Path
D=pd.read_csv('results/benchmark.csv',dtype={'key':str})
assert len(D)==1058 and not D.duplicated(['key','index']).any()
assert len(pd.read_csv('results/scan_folds.csv'))==5290
s=pd.read_csv('results/mlp_stopping.csv',dtype={'key':str})
assert len(s)==276
def check(i):
 k=keys[i];v=np.argsort(np.argsort(-y[i,te],kind='stable'))
 for j in range(23):
  r=D[(D.key==k)&(D['index']==j)].iloc[0]
  z=np.zeros(len(x))
  for f,(_,b) in enumerate(folds):
   z[b]=np.load(f'scan/{k}_{j:02}_{f}.npy')
  for a,h in [(tr,'CV_'),(te,'')]:
   y0=y[i,a];e=y0-z[a]
   assert np.allclose([np.sqrt(np.mean(e**2)),np.mean(np.abs(e)),1-(e@e)/((y0-y0.mean())@(y0-y0.mean()))],[r[h+m] for m in ['RMSE','MAE','R2']],rtol=1e-9,atol=1e-11)
  hits=v[np.argsort(-z[te],kind='stable')]
  for n in [10,100,557]:assert sum(hits[:n]<n)==r['hits'+str(n)]
 return k
if __name__=='__main__':
 with Pool(3) as p:assert p.map(check,range(46))==list(keys)
 print('Verified all 1,058 pooled and development error triplets and top 10, 100 and 557 counts.')
