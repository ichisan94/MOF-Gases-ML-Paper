import pandas as pd,numpy as np
from sklearn.model_selection import train_test_split
d=pd.read_csv('MOF_process_geometry.csv')
names=d.columns[2:25];targets=d.columns[-10:]
ps=d.process.unique()
a=d[d.process==ps[0]].set_index('filename').dropna(subset=names)
print(a.DB_num.value_counts(),a.duplicated(subset=names).sum())
X=a[names].values.copy(order='C')
tr,te=train_test_split(np.arange(len(a)),random_state=42,test_size=.2)
ys={}
for i,p in enumerate(ps):
 b=d[d.process==p].set_index('filename').loc[a.index]
 assert np.array_equal(X,b[names].values)
 for j,t in enumerate(targets):
  y=b[t].values
  if np.isnan(y).all():continue
  assert np.isfinite(y).all()
  ys[f'{i}{j}']=y
  print(i,j,*np.quantile(y,[0,.5,.99,1]))
pd.DataFrame(ys,index=a.index).to_pickle('y.pkl')
a.iloc[:,:28].drop(columns=targets,errors='ignore').to_pickle('x.pkl')
np.savez('data.npz',x=X,tr=tr,te=te,y=np.array(list(ys.values())),keys=list(ys),names=list(names),ps=list(ps),targets=list(targets),db=a.DB_num.values.astype(str))
