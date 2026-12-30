from scan import *
from pathlib import Path
def evaluate(i):
 k=keys[i];a=y[i,tr];rows=[];scores=[];m=np.empty(len(x))
 for j,name in enumerate(labels):
  for f,(_,idx) in enumerate(folds[:5]):
   b=np.load(f'scan/{k}_{j:02}_{f}.npy')
   assert b.shape==idx.shape and np.isfinite(b).all()
   m[idx]=b
   err=b-y[i,idx]
   rows.append([k,j,name,f,len(b),np.sqrt(np.mean(err**2)),np.abs(err).mean(),1-np.mean(err**2)/np.var(y[i,idx])])
  b=m[tr];e=b-a
  scores.append([k,j,np.sqrt(np.mean(e**2)),np.abs(e).mean(),1-np.mean(e**2)/np.var(a)])
 return rows,scores
if __name__=='__main__':
 with Pool(3) as pool:r=pool.map(evaluate,range(len(keys)))
 v,s=zip(*r)
 pd.DataFrame(sum(v,[]),columns='key index model fold n RMSE MAE R2'.split()).to_csv('results/scan_folds.csv',index=False)
 t=pd.DataFrame(sum(s,[]),columns='key index CV_RMSE CV_MAE CV_R2'.split())
 d=pd.read_csv('results/scan_metrics.csv',dtype={'key':str}).merge(t,on=['key','index'],validate='1:1')
 assert len(d)==1058 and not d.isna().any().any()
 d['CV_rank']=d.groupby('key').CV_RMSE.rank(method='min');d['Dev_rank']=d.groupby('key').RMSE.rank(method='min');d['best_hits100']=d.groupby('key').hits100.transform('max')
 d['top']=d.best_hits100==d.hits100
 d['CV_win']=d.CV_rank==1;d['Dev_win']=d.Dev_rank==1
 d.to_csv('results/benchmark.csv',index=False)
 q=d.groupby('model',sort=False).agg(CV_rank=('CV_rank','median'),CV_wins=('CV_win','sum'),CV_R2=('CV_R2','median'),Dev_wins=('Dev_win','sum'),Dev_R2=('R2','median'),rho=('rho','median'),hits100=('hits100','median'),best100=('top','sum'),hits557=('hits557','median'))
 q.to_csv('results/benchmark_summary.csv')
 z=d[d.CV_win].copy();assert len(z)==46
 z.to_csv('results/best_by_cv.csv',index=False)
 print(q.to_string());print(z[['key','model','CV_R2','R2','hits100','best_hits100']].to_string(index=False))
