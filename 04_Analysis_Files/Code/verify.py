from evaluate import *
import shutil
def validate():
 ids=A.index.values
 assert len(set(ids))==278398
 assert len(set(tr)&set(te))==0
 assert np.array_equal(np.sort(np.concatenate([b for a,b in folds[:-1]])),np.sort(tr))
 for m in 'ORTGEXL':
  frame0=pd.read_csv('results/scores_'+m+'.csv',dtype={'key':str}).set_index('key')
  assert len(frame0)==46
  pred=np.load('fit/dev'+m+'.npy')
  for i,k in enumerate(keys):
   for part,idx in [('CV_',tr),('',te)]:
    if part:
     raw=np.empty(len(x))
     for f,(_,b) in enumerate(folds[:5]):
      raw[b]=S[f]['p'][i] if m=='R' else np.load('fit/'+m+k+str(f)+'.npy')
     h=raw[idx]
    else:h=pred[i]
    a=y[i,idx];r=frame0.loc[k];err=h-a
    assert np.allclose([np.sqrt(np.mean(err**2)),np.abs(err).mean(),1-np.sum(err**2)/np.sum((a-a.mean())**2)],[r[part+u] for u in ['RMSE','MAE','R2']],rtol=1e-8,atol=1e-10)
   assert hits(a,h,557)==r.hits557
  print('verified',m)
 print('verified 322 pooled outer and development predictions')
if __name__=='__main__':validate()
