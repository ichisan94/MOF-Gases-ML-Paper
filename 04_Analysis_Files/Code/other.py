from base import *
from sklearn.tree import DecisionTreeRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.model_selection import ParameterSampler
from sklearn.ensemble import ExtraTreesRegressor
import sys
def group(f):
 a,b=folds[f];r=np.random.RandomState(42).permutation(a);s=np.load('fit/s%d.npz'%f)
 groups={}
 for i,o in enumerate(s['order']):
  c=tuple(sorted(o[:s['n'][i]]));groups.setdefault(c,[]).append(i)
 for c,idx in groups.items():
  U=x[np.ix_(a,c)];V=x[np.ix_(b,c)];Y=y[np.ix_(idx,a)].T
  def save(m,p):
   for i,h in zip(idx,p.T):np.save(f'fit/{m}{keys[i]}{f}',h)
  if 'O' in sys.argv[1]:
   mu=U.mean(0);ym=Y.mean(0)
   save('O',(V-mu)@np.linalg.lstsq(U-mu,Y-ym,rcond=None)[0]+ym)
  if 'G' in sys.argv[1]:
   sc=StandardScaler().fit(x[np.ix_(r[:1500],c)])
   model=GaussianProcessRegressor(kernel=Matern(length_scale=np.sqrt(len(c)),nu=2.5),alpha=.001,optimizer=None,normalize_y=True)
   model.fit(sc.transform(x[np.ix_(r[:1500],c)]),y[np.ix_(idx,r[:1500])].T)
   save('G',np.concatenate([model.predict(sc.transform(v)).reshape(len(v),-1) for v in np.array_split(V,20)]))
  for i in idx:
   q=s['order'][i,:len(c)]
   if 'T' in sys.argv[1]:
    model=DecisionTreeRegressor(min_samples_leaf=10094,max_features='sqrt',random_state=42)
    model.fit(x[np.ix_(a,q)],y[i,a]);np.save(f'fit/T{keys[i]}{f}',model.predict(x[np.ix_(b,q)]))
   if 'E' in sys.argv[1]:
    best=np.inf
    def et(n,w):return ExtraTreesRegressor(n_estimators=n,random_state=42,bootstrap=True,n_jobs=1,**w)
    A=x[np.ix_(r[:20000],q)];B=y[i,r[:20000]]
    for w in ParameterSampler(dict(max_features=[.05,.1,.2,.35],min_samples_leaf=[1,2,5,10],max_depth=[8,14,22]),n_iter=30,random_state=42):
     err=np.mean((et(8,w).fit(A[:2500],B[:2500]).predict(A[2500:2850])-B[2500:2850])**2)
     if err<best:best=err;opt=w
    np.save(f'fit/E{keys[i]}{f}',et(40,opt).fit(A,B).predict(x[np.ix_(b,q)]))
    print(f,keys[i],opt,flush=True)
 print('done',f)
if __name__=='__main__':
 with Pool(2) as pool:pool.map(group,[5,0,1,2,3,4])
