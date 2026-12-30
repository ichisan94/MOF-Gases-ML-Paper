import itertools
import numpy as np,pandas as pd
v=pd.read_csv('analysis/choices.csv')
u=v.groupby('rep')[['ve','vr','vh','vg','vl','best']].mean()
print(u);print(u.mean());st=u.values
draws=np.array(list(itertools.product(range(5),repeat=5)))
vals=st[draws].mean(axis=1)
print(np.percentile(vals-vals[:,:1],[2.5,97.5],axis=0))
print(np.percentile(vals,[2.5,97.5],axis=0))
print('within',[(v.best-v.ve<=k).sum() for k in (0,1,5,10)])
