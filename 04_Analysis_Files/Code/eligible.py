import os
for n in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[n]='1'
from scan import *
from pathlib import Path
Path('scan').mkdir(exist_ok=True);Path('eligible').mkdir(exist_ok=True)
def subset(k):
 ok=(y[k//10*10+1]>=0)&(y[k//10*10+7]>=0)&(y[k//10*10+7]<=1)
 a=tr[ok[tr]];b=te[ok[te]]
 X=x[a];Y=y[k,a]
 order=np.argsort(-abs(np.corrcoef(rankdata(np.c_[X,Y],axis=0).T)[:23,23]))
 Z=np.c_[X,np.ones(len(X)),Y];G=Z.T@Z;err=np.zeros(23)
 for _,v in KFold(5,shuffle=True,random_state=49).split(X):
  V=Z[v].T@Z[v];T=G-V
  for j in range(1,24):
   q=[23,*order[:j]];u=q+[24]
   w=np.linalg.solve(T[np.ix_(q,q)]+np.diag([0]+[.001*(len(X)-len(v))]*j),T[q,24])
   r=np.r_[w,-1];err[j-1]+=r@V[np.ix_(u,u)]@r
 np.savez('eligible/f%d'%k,a=a,b=b,c=order[:1+err.argmin()])
def one(arg):
 k,j=arg
 f=f'eligible/e{k}_{j}'
 if os.path.exists(f+'.csv'):return
 z=np.load('eligible/f%d.npz'%k);a,b,c=z['a'],z['b'],z['c']
 r=np.random.RandomState(42).permutation(a)[:1500 if j==6 else 4000]
 A=x[np.ix_(r,c)];B=y[k,r];V=x[np.ix_(b,c)]
 start=time.perf_counter()
 m=fit_mlp(A,B,keys[k],'eligible') if j==9 else model(j,A,B)
 if j not in (4,9):m.fit(A,B)
 secs=time.perf_counter()-start
 pred=predict(m,j,V);actual=y[k,b];np.save(f,pred)
 assert np.isfinite(pred).all()
 pd.DataFrame([[k,j,labels[j],len(a),len(b),len(c),np.mean((pred-actual)**2)**.5,len(set(top(actual,100))&set(top(pred,100))),secs]],columns='k j model train dev columns rmse hits seconds'.split()).to_csv(f+'.csv',index=False)
if __name__=='__main__':
 K=[6,7,16,17,26,27,36,37]
 with Pool(3) as pool:
  pool.map(subset,K,1)
  pool.map(one,[(k,j) for j in [22,9,21,6,8,7,18,12,13,11,14,15,16,17,19,20,0,1,2,3,4,5,10] for k in K],1)
