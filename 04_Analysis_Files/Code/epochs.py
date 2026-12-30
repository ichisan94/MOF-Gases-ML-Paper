import pandas as pd,numpy as np,glob
from pathlib import Path
import matplotlib.pyplot as plt
def run():
 rows=[];hist=[]
 for file in sorted(glob.glob('scan/*_09_?.csv')):
  k,_,f=Path(file).stem.split('_')
  q=pd.read_csv(file)
  a=q.validation_R2.to_numpy()
  assert np.isfinite(a).all()
  peak=-np.inf;wait=0
  for i,v in enumerate(a):
   wait=0 if v>=peak+1e-4 else wait+1
   peak=max(peak,v)
   if wait>=11:break
  assert wait==11 and i+1==len(a)
  rows.append([k,int(f),len(a),a.argmax()+1,a.max(),a[-1]])
  q['key']=k;q['fold']=int(f);hist.append(q)
 assert len(rows)==276
 d=pd.DataFrame(rows,columns='key fold epochs best_epoch best_validation_R2 last_validation_R2'.split())
 d.to_csv('results/mlp_stopping.csv',index=False)
 pd.concat(hist).to_csv('results/mlp_history.csv',index=False)
 print(d.epochs.describe(),(d.epochs>200).sum(),d[d.fold==5].epochs.describe())
 fig,ax=plt.subplots(2,1,figsize=(8,5.8),layout='constrained',gridspec_kw={'height_ratios':[1.45,1]})
 for f,x in d.groupby('fold'):
  ax[0].scatter(np.arange(46),x.epochs,c='#1a5572' if f==5 else '#b1c9ca',s=21 if f==5 else 12,label='Final training pool' if f==5 else ('Outer training folds' if f==0 else None))
 ax[0].set_xticks(range(46),d.key.unique(),rotation=90,fontsize=7)
 ax[0].set(ylabel='Epochs completed',xlabel='Task code');ax[0].legend(frameon=False,fontsize=9,ncol=2)
 ax[0].set_title('a   Stopping time by process and response',loc='left',fontsize=10)
 peak=d[d.fold==5].sort_values('epochs').iloc[-1]
 z=pd.read_csv(f'scan/{peak.key}_09_5.csv')
 ax[1].plot(z.epoch,z.validation_R2,color='#1a5572');ax[1].scatter([peak.best_epoch],[peak.best_validation_R2],color='#b94626',label='Retained checkpoint')
 ax[1].set(ylabel='Validation R²',xlabel='Epoch');ax[1].legend(frameon=False,fontsize=9)
 ax[1].set_title(f'b   Longest final fit, task {peak.key}',loc='left',fontsize=10)
 plt.savefig('stopping.png',dpi=300,bbox_inches='tight')
if __name__=='__main__':run()
