import numpy as np,pandas as pd,time,os
from scipy.stats import rankdata
from sklearn.model_selection import KFold
from multiprocessing import Pool
z=np.load('data.npz');globals().update({k:z[k] for k in z.files})
folds=[(tr[i],tr[j]) for i,j in KFold(5,shuffle=True,random_state=43).split(tr)]+[(tr,te)]
def top(y,n):return np.argsort(-y,kind='stable')[:n]
def xgb(depth=8):
 from xgboost import XGBRegressor
 return XGBRegressor(n_estimators=200,max_depth=depth,learning_rate=.1,colsample_bytree=.7,max_bin=128,tree_method='hist',n_jobs=1,random_state=42)
