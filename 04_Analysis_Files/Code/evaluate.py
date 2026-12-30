from base import *
import sys
A=pd.read_pickle('x.pkl');ids=A.index.values;shared=np.load('fit/match.npy')
S=[dict(np.load('fit/s%d.npz'%f)) for f in range(6)]
def metric(a,b):
 e=b.astype(float)-a
 return np.sqrt(e@e/len(a)),np.abs(e).mean(),1-np.mean(e**2)/a.var()
def hits(a,b,n):return np.sum(np.isin(top(b,n),top(a,n)))
def frame(n,cols,rows):pd.DataFrame(rows,columns=cols.split()).to_csv('results/'+n+'.csv',index=False)
def benchmark(m):
 score=[];budget=[];choice=[];P=[]
 for i,k in enumerate(keys):
  oof=np.empty(len(x))
  for f,(a,b) in enumerate(folds):
   r=S[f]['p'][i] if m=='R' else np.load(f'fit/{m}{k}{f}.npy')
   oof[b]=r
  assert np.isfinite(oof).all()
  a=y[i,te];b=oof[te];P.append(b)
  t=top(a,len(a));u=top(b,len(b));v=np.argsort(t);e=b-a
  hi=t[:557];lo=t[557:]
  score.append([k,m,S[5]['n'][i],*metric(y[i,tr],oof[tr]),*metric(a,b),np.corrcoef(rankdata(a),rankdata(b))[0,1],metric(a[hi],b[hi])[0],e[hi].mean(),e[hi].std(),metric(a[lo],b[lo])[0],sum(b<0),sum(v[u[:557]]<557),sum(v[u[:100]]<100),sum(v[u[:10]]<10),metric(a[~shared],b[~shared])[2],metric(a[shared],b[shared])[0],metric(a[~shared],b[~shared])[0]])
  for n in (10,50,100,500,557,1000):
   w=1/np.log2(np.arange(n)+2);rel=v[u[:n]]<100;h=rel.sum()
   budget.append([k,m,n,sum(v[u[:n]]<10),h,h/n,h/100,h*len(te)/100/n,w@rel/w[:100].sum(),a.max()-a[u[:n]].max()])
  for l,r in enumerate(u[:10]):choice.append([k,m,l+1,ids[te[r]],b[r],a[r],v[r]+1,sum(b==b[r])])
 frame('scores_'+m,'key model n_inputs CV_RMSE CV_MAE CV_R2 RMSE MAE R2 rho tail_RMSE tail_bias tail_SD rest_RMSE negative hits557 hits100 hits10 novel_R2 shared_RMSE novel_RMSE',score)
 frame('budget_'+m,'key model budget top10 top100 precision100 recall100 enrichment100 NDCG100 regret',budget)
 frame('selected_'+m,'key model rank id prediction reference reference_rank ties',choice)
 np.save('fit/dev'+m,P)
 print('scored',m)
if __name__=='__main__':
 frame('selection','key fold n names',[[k,f,s['n'][i],' '.join(names[s['order'][i,:s['n'][i]]])] for f,s in enumerate(S) for i,k in enumerate(keys)])
 for m in sys.argv[1]:benchmark(m)
