from scan import *
from scipy.stats import spearmanr
from pathlib import Path
import zipfile
def compare(i):
 k=keys[i];a=y[i,te];v=top(a,len(a));rank=np.argsort(v);hi=v[:557];rows=[];leaders=[];budgets=[];p=[]
 for j,label in enumerate(labels):
  b=np.load(f'scan/{k}_{j:02}_5.npy');p.append(b)
  assert b.shape==a.shape and np.isfinite(b).all()
  e=b-a;u=top(b,len(b));h=rank[u]
  rows.append([k,j,label,1500 if j==6 else 4000,np.sqrt(np.mean(e**2)),np.abs(e).mean(),1-e@e/len(a)/a.var(),spearmanr(a,b).statistic,np.sqrt(np.mean(e[hi]**2)),np.mean(e[hi]),(b<0).sum(),*(sum(h[:n]<n) for n in [10,100,557])])
  for n in (10,50,100,500,557,1000):
   budgets.append([k,j,label,n,(h[:n]<10).sum(),(h[:n]<100).sum(),(h[:n]<557).sum(),a.max()-a[u[:n]].max()])
  for r,t in enumerate(u[:10]):
   leaders.append([k,j,label,r+1,ids[te[t]],b[t],a[t],rank[t]+1,(b==b[t]).sum()])
 return rows,leaders,budgets
def write():
 global ids
 ids=pd.read_pickle('x.pkl').index.to_numpy()
 split=np.full(len(x),-1)
 for f,(a,b) in enumerate(folds):split[b]=f
 r=np.random.RandomState(42).permutation(tr);place=np.zeros(len(x),int);place[r]=np.arange(1,len(r)+1)
 assert (split>=0).all()
 pd.DataFrame(dict(filename=ids,fold=split,training_order=place)).to_csv('results/partitions.csv',index=False)
 with Pool(3) as pool:out=pool.map(compare,range(len(keys)))
 for data,name,col in zip(zip(*out),['metrics','leaders','budgets'],['RMSE MAE R2 rho tail_RMSE tail_bias negative hits10 hits100 hits557','rank filename predicted source source_rank ties','n hits10 hits100 hits557 regret']):
  d=pd.DataFrame(sum(data,[]),columns=('key index model '+('n ' if name=='metrics' else '')+col).split())
  d.to_csv('results/scan_'+name+'.csv',index=False)
  if name=='metrics':
   assert d.shape[0]==1058 and not d.duplicated(['key','index']).any()
   d['rank']=d.groupby('key').RMSE.rank(method='min')
   d['best100']=d.groupby('key').hits100.transform('max')==d.hits100
   q=d.groupby('model',sort=False).agg(rank=('rank','median'),wins=('rank',lambda s:(s==1).sum()),R2=('R2','median'),rho=('rho','median'),hit=('hits100','median'),best100=('best100','sum'),hits557=('hits557','median'))
   q.to_csv('results/scan_summary.csv')
   d.loc[d['rank']==1].to_csv('results/scan_winners.csv',index=False)
   print(q)
if __name__=='__main__':write()
