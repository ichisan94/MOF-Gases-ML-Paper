from base import *
import sys
S=[dict(np.load('fit/s%d.npz'%f)) for f in range(6)]
def train(arg):
 f,i,m=arg;fn='fit/'+m+keys[i]+str(f)+'.npy'
 if os.path.exists(fn):return
 a,b=folds[f];s=S[f];c=s['order'][i,:s['n'][i]]
 if m=='X':model=xgb()
 elif m=='L':
  from lightgbm import LGBMRegressor
  model=LGBMRegressor(n_estimators=200,num_leaves=63,learning_rate=.1,n_jobs=1,random_state=42,verbosity=-1)
 elif m=='C':
  from catboost import CatBoostRegressor
  model=CatBoostRegressor(iterations=200,depth=9,learning_rate=.1,random_seed=42,thread_count=1,verbose=False,allow_writing_files=False)
 t=time.time();model.fit(x[np.ix_(a,c)],y[i,a]);p=model.predict(x[np.ix_(b,c)])
 np.save(fn,p);print(fn,round(time.time()-t,2))
if __name__=='__main__':
 with Pool(8) as pool:pool.map(train,[(f,i,m) for m in sys.argv[1] for f in reversed(range(6)) for i in range(len(keys))],chunksize=1)
