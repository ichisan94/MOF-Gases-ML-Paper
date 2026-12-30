import os
for n in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[n]='1'
from base import *
def run(k):
 u=np.random.default_rng(42).permutation(tr)[:75378]
 a=y[k,te];b=xgb().fit(x[u],y[k,u]).predict(x[te])
 return [k,1-np.sum((a-b)**2)/np.sum((a-a.mean())**2),len(set(top(a,100))&set(top(b,100))),len(set(top(a,557))&set(top(b,557)))]
if __name__=='__main__':
 with Pool(4) as pool:
  pd.DataFrame(pool.map(run,[10*i+j for i in range(5) for j in [1,3]]),columns=['key','R2','hits100','hits557']).to_csv('matched_control.csv',index=False)
