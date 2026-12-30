import os
for s in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[s]='1'
from base import *
from sklearn.ensemble import HistGradientBoostingRegressor
from catboost import CatBoostRegressor
from scipy.stats import spearmanr
import resource
os.makedirs('analysis',exist_ok=True)
def mod(j):
 return [lambda:xgb(),lambda:CatBoostRegressor(iterations=200,depth=9,learning_rate=.1,random_seed=42,thread_count=1,verbose=False,allow_writing_files=False),lambda:HistGradientBoostingRegressor(max_iter=200,early_stopping=False,learning_rate=.05,max_leaf_nodes=21,random_state=42),lambda:xgb(7).set_params(booster='dart',rate_drop=.05,skip_drop=.9)][j]()
def metrics(a,b):
 u=top(a,100);v=top(b,100);rel=np.isin(v,u);w=1/np.log2(np.arange(2,102))
 return [np.mean((a-b)**2)**.5,spearmanr(a,b).statistic,rel.sum(),w@rel/w.sum(),max(a)-max(a[v])]
def task(t):
 k,j,n,rep=t
 path=f'analysis/m{k}_{j}_{n}_{rep}'
 if os.path.isfile(path+'.csv'):return
 a=y[k];r=np.random.default_rng(100+rep).permutation(tr)
 h=te
 if k%10 in [6,7]:
  ok=(y[k//10*10+1]>=0)&(y[k//10*10+7]>=0)&(y[k//10*10+7]<=1)
  r=r[ok[r]];h=h[ok[h]]
 u=r[:n] if n<len(tr) else tr;v=r[-50000:]
 m=mod(j);start=time.perf_counter();m.fit(x[u],a[u]);sec=time.perf_counter()-start
 b=m.predict(x[h]);c=metrics(a[h],b)
 d=metrics(a[v],m.predict(x[v])) if n<100000 else [np.nan]*5
 np.save(path,b)
 pd.DataFrame([[k,j,n,rep,sec,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,*c,*d]],columns='k j n rep sec rss err rho hits gain loss ve vr vh vg vl'.split()).to_csv(path+'.csv',index=False)
def trans(k):
 a=y[k];u=np.flatnonzero(db!='DB0');v=np.flatnonzero(db=='DB0');b=xgb().fit(x[u],a[u]).predict(x[v]);np.save(f'analysis/db{k}',b)
 g=np.random.default_rng(42);out=[]
 for i in range(100):
  l=g.choice(len(v),len(te),replace=False);out.append(len(np.intersect1d(top(a[v[l]],100),top(b[l],100))))
 pd.DataFrame([[k,*np.percentile(out,[2.5,50,97.5]),len(np.intersect1d(top(a[v],100),top(b,100)))]],columns='k low med high hits'.split()).to_csv(f'analysis/h{k}.csv',index=False)
def recon(p):
 q,w,_,V=y[p*10:p*10+4];r=q-w
 def fit(t,v):
  f=np.median(V[t]/(w[t]*x[t,1]));d=f*x[v,1]
  b=np.array([xgb().fit(x[t],a[t]).predict(x[v]) for a in (q,r,w,V)],float).T;b[:,3]/=d
  return b,d
 b,d=fit(tr,te);e=[]
 for t,v in folds[:5]:
  z,dd=fit(t,v);e.append(z-np.array([q[v],r[v],w[v],V[v]/dd]).T)
 S=np.cov(np.vstack(e).T);A=np.array([[1,1],[1,0],[0,1],[0,1]])
 np.savez(f'analysis/weights{p}',S=S,b=b,d=d)
 out=[]
 for j,C in enumerate([np.eye(4),np.diag(S.diagonal()),S]):
  P=np.linalg.pinv(C);B=A.T@P@A;L=b@P@A
  z=L@np.linalg.inv(B);z1=np.maximum(L/B.diagonal(),0)
  h=(z1[:,0]*L[:,0]>z1[:,1]*L[:,1]);z1[h,1]=0;z1[~h,0]=0
  bad=z.min(1)<0;z[bad]=z1[bad]
  for a,c in [(w,z[:,1]),(V,z[:,1]*d)]:out.append([p,j,int(a is V),bad.sum(),*metrics(a[te],c)])
 pd.DataFrame(out,columns='p j vol bound err rho hits gain loss'.split()).to_csv(f'analysis/r{p}.csv',index=False)
if __name__=='__main__':
 K=[p*10+t for p in range(5) for t in [1,3]]
 with Pool(6) as pool:
  pool.map(trans,K,1)
  pool.map(task,[(k,j,n,0) for n in (4000,20000) for k in K for j in range(4)],1)
  pool.map(task,[(k,j,4000,0) for k in range(40) if k%10 in (6,7) for j in range(4)],1)
  pool.map(recon,range(5),1)
  pool.map(task,[(k,j,4000,r) for r in range(1,5) for k in K for j in range(4)],1)
  pool.map(task,[(k,j,len(tr),0) for j in [0,1,2,3] for k in K],1)
