from base import *
from sklearn import linear_model as lm,ensemble as en
from sklearn.tree import DecisionTreeRegressor as Tree
from sklearn.model_selection import ParameterSampler
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.kernel_approximation import RBFSampler
from sklearn.neural_network import MLPRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.svm import SVR
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
import sys,joblib
labels=['OLS','Ridge','Lasso','Huber','Median','Gaussian KRR','Gaussian process','SVR','Tuned SVR','MLP','Tree','Extra Trees','Tuned Extra Trees','LSBoost','Boosted63','PairBoost','Stochastic GB','XGBoost','DART','LightGBM','GOSS','CatBoost','NGBoost']
def fit_mlp(A,B,k,f):
 from sklearn.model_selection import train_test_split
 from itertools import count
 from copy import deepcopy
 from sklearn.metrics import r2_score
 a,b=train_test_split(np.arange(len(A)),test_size=.10,random_state=42)
 sx=StandardScaler().fit(A[a]);U=sx.transform(A[a]);V=sx.transform(A[b])
 sy=StandardScaler().fit(B[a,None]);t=sy.transform(B[a,None]).ravel();v=sy.transform(B[b,None]).ravel()
 net=MLPRegressor(hidden_layer_sizes=(25,10),batch_size=1024,solver='adam',random_state=np.random.RandomState(42),early_stopping=False)
 best=-np.inf;stale=0;trace=[]
 for epoch in count(1):
  net.partial_fit(U,t)
  score=r2_score(v,net.predict(V))
  if not np.isfinite(score):raise ValueError((k,f,epoch,score))
  trace.append((epoch,net.loss_,score))
  stale=0 if score>=best+1e-4 else stale+1
  if score>best:
   best=score;chosen=epoch;checkpoint=deepcopy(net)
  if stale>=11:break
 # Incorporate the inverse affine target scale into the identity output layer.
 checkpoint.coefs_[-1]*=sy.scale_[0]
 checkpoint.intercepts_[-1]=checkpoint.intercepts_[-1]*sy.scale_[0]+sy.mean_[0]
 checkpoint.epochs_run_=epoch;checkpoint.best_epoch_=chosen;checkpoint.best_validation_score_=best
 checkpoint.validation_scores_=[s for _,_,s in trace]
 assert np.isclose(r2_score(B[b],checkpoint.predict(V)),best)
 np.savetxt(f'scan/{k}_09_{f}.csv',trace,delimiter=',',header='epoch,training_loss,validation_R2',comments='',fmt=['%d','%.15g','%.15g'])
 return make_pipeline(sx,checkpoint)

def model(j,A,B):
 n,p=A.shape
 def scaled(m):return make_pipeline(StandardScaler(),m)
 if j==0:return lm.LinearRegression()
 if j==1:return lm.Ridge(alpha=.001*n,solver='svd')
 if j==2:return scaled(lm.Lasso(alpha=.001,tol=.0001,max_iter=200000))
 if j==3:return make_pipeline(StandardScaler(),PCA(n_components=.999999999,whiten=True,svd_solver='full'),lm.HuberRegressor(epsilon=1.345,alpha=0,max_iter=1000))
 if j==4:
  m=scaled(lm.Ridge(alpha=.001*n,solver='svd')).fit(A,B);Z=m[0].transform(A);r=m[-1]
  def fun(w):
   e=Z@w[:-1]+w[-1]-B;h=np.sqrt(e**2+1e-6);g=.5/n*e/h
   return .5*h.mean()+.0005*w[:-1]@w[:-1],np.r_[Z.T@g+.001*w[:-1],g.sum()]
  w=minimize(fun,np.r_[r.coef_,r.intercept_],jac=True,method='L-BFGS-B',options={'maxiter':2000}).x
  r.coef_=w[:-1];r.intercept_=w[-1];return m
 if j==5:return make_pipeline(StandardScaler(),RBFSampler(gamma=.5/p,n_components=384,random_state=42),lm.Ridge(alpha=1))
 if j==6:return scaled(GaussianProcessRegressor(kernel=Matern(length_scale=np.sqrt(p),nu=2.5),alpha=.001,optimizer=None,normalize_y=True))
 if j==7:return scaled(SVR())
 if j==9:raise ValueError("Use fit_mlp")
 if j==10:return Tree(min_samples_leaf=round(.04532*n),max_features='sqrt',random_state=42)
 def et(t,**kw):return en.ExtraTreesRegressor(n_estimators=t,bootstrap=True,n_jobs=1,random_state=42,**kw)
 if j==11:return et(200,min_samples_leaf=round(.04532*n),max_features='sqrt')
 if j in [8,12]:
  k=700 if j==8 else 2500
  pars=dict(C=[.1,1,10,100],epsilon=[.01,.05,.1,.25],gamma=[a/p for a in [.05,.25,1,3]]) if j==8 else dict(max_features=[.05,.1,.2,.35],min_samples_leaf=[1,2,5,10],max_depth=[8,14,22])
  def trial(w):
   m=scaled(SVR(**w)) if j==8 else et(8,**w)
   return np.mean((m.fit(A[:k],B[:k]).predict(A[k:k+350])-B[k:k+350])**2)
  w=min(ParameterSampler(pars,30,random_state=42),key=trial)
  return scaled(SVR(**w)) if j==8 else et(40,**w)
 if j<16:return en.HistGradientBoostingRegressor(max_iter=200,early_stopping=False,learning_rate=.05 if j==13 else .1,max_leaf_nodes=[21,63,4][j-13],max_depth=2 if j==15 else None,random_state=42)
 if j==16:return en.GradientBoostingRegressor(n_estimators=200,max_depth=5,subsample=.1,max_features=min(10,p),random_state=42)
 if j==17:return xgb()
 if j==18:return xgb(7).set_params(booster='dart',rate_drop=.05,skip_drop=.9)
 if j in [19,20]:
  from lightgbm import LGBMRegressor
  return LGBMRegressor(n_estimators=200,num_leaves=63,learning_rate=.1,n_jobs=1,random_state=42,verbosity=-1,data_sample_strategy='goss' if j==20 else 'bagging')
 if j==21:
  from catboost import CatBoostRegressor
  return CatBoostRegressor(iterations=200,depth=9,learning_rate=.1,random_seed=42,thread_count=1,verbose=False,allow_writing_files=False)
 if j==22:
  from ngboost import NGBRegressor
  return NGBRegressor(Base=Tree(max_depth=4,max_features=min(10,max(1,p//2)),random_state=42),n_estimators=200,learning_rate=.05,minibatch_frac=.05,col_sample=max(.5,1/p),random_state=42,verbose=False)
def predict(m,j,V):
 if j in (7,8):
  s=m[-1]
  return np.concatenate([np.exp(-s._gamma*cdist(a,s.support_vectors_,'sqeuclidean'))@s.dual_coef_[0]+s.intercept_[0] for a in np.array_split(m[0].transform(V),max(1,len(V)//400))])
 if j==6:return np.concatenate([m.predict(a) for a in np.array_split(V,1+len(V)//900)])
 return m.predict(V)
def task(arg):
 i,j,f=arg;t=time.time();k=keys[i];fn=f'scan/{k}_{j:02}_{f}'
 if os.path.exists(fn+'.npy'):return
 a,b=folds[f];s=np.load('fit/s%d.npz'%f);c=s['order'][i,:s['n'][i]]
 r=np.random.RandomState(42).permutation(a)[:1500 if j==6 else 4000]
 A=x[np.ix_(r,c)];B=y[i,r];V=x[np.ix_(b,c)]
 m=fit_mlp(A,B,k,f) if j==9 else model(j,A,B)
 if j not in (4,9):m.fit(A,B)
 pred=predict(m,j,V)
 assert np.isfinite(pred).all()
 if f==5:
  joblib.dump((names[c],m),fn+'.joblib',compress=2)
  assert np.allclose(m.predict(V[:8]),pred[:8],atol=1e-5,rtol=1e-5)
 np.save(fn,pred)
 print(fn,round(time.time()-t,2),flush=True)
if __name__=='__main__':
 os.makedirs('scan',exist_ok=True)
 with Pool(min(6,int(sys.argv[1]))) as pool:
  for _ in pool.imap_unordered(task,[(i,j,int(f)) for f in sys.argv[2] for i in range(int(sys.argv[3])) for j in range(23)]):pass
