from evaluate import *
from scipy.stats import spearmanr
def corr(a,b):
 return np.corrcoef(rankdata(a),rankdata(b))[0,1]
def analyze(p):
 q,w,v,V=y[p*10:p*10+4];r=q-w;d=x[:,1]
 ranks=[np.argsort(top(a,len(x)))+1 for a in [q,w,v,V,r]]
 tab=[];lead=[];lists=[];partial=[];pro=[];sc=[];cond=[]
 for i,n in enumerate(['q','W','qv','V','R']):
  u=ranks[i]<=2784
  lead.append([p,n,*[np.median(a[u]) for a in [q,r,w,V,w/q,d,x[:,4],x[:,20],x[:,21]]],sum(db[u]=='DB0'),len(np.unique(db[u]))])
  for j in top([q,w,v,V,r][i],10):
   tab.append([p,n,ids[j],*[z[j] for z in ranks],q[j],r[j],w[j],V[j],w[j]/q[j],d[j],x[j,20],x[j,21],x[j,4]])
 rng=np.random.default_rng(42+p);t=top(w,2784);observed=sum(ranks[3][t]<=2784)
 trials=[]
 for l in range(500):
  a=rng.permutation(d)*w;cut=np.partition(a,-2784)[-2784]
  trials.append(sum(a[t]>=cut))
 partial.append([p,observed,*np.quantile(trials,[.025,.5,.975]),corr(d,w),corr(d,V),corr(q,r),corr(w,r)])
 if p<4:
  sel,P,ssp,afm=y[10*p+6:10*p+10]
  ok=(P>=0)&(P<=1)&(w>=0);u=np.flatnonzero(ok)
  for frac in [.50,.75,.90,.95,.99]:
   c=np.flatnonzero(ok&(P>=frac))
   if not len(c):continue
   j=c[w[c].argmax()]
   sc.append([p,frac,len(c),ids[j],q[j],w[j],V[j],P[j],sel[j],ranks[1][j],sum(P[t]>=frac)-sum(P[t]>1)])
  for a,label in [(sel,'selectivity'),(P,'purity'),(ssp,'SSP'),(afm,'AFM')]:
   c=u[top(a[u],2784)];cond.append([p,label,corr(a[u],w[u]),corr(a[u],V[u]),len(set(c)&set(u[top(w[u],2784)])),len(set(c)&set(u[top(V[u],2784)])),np.median(w[c]),np.median(V[c])])
 for j in range(6 if p==4 else 10):
  a=y[10*p+j,te];xt=np.load('fit/devX.npy',mmap_mode='r')[10*p+j];lt=np.load('fit/devL.npy',mmap_mode='r')[10*p+j]
  z=top(a,len(a));h=top(xt,len(a));l=top(lt,len(a))
  for n in [10,100,557,1000]:
   xset=set(h[:n]);lset=set(l[:n]);ref=set(z[:n]);both=xset&lset;either=xset|lset
   lists.append([p,j,n,len(both),len(ref&both),len(ref&xset),len(ref&lset),len(ref&either),len(either),max(a)-max(a[h[:n]]),np.median(a[h[:n]]),np.median(a[z[:n]])])
  for low,high in [(0,100),(100,557),(557,2784),(2784,13920),(13920,41760),(41760,55680)]:
   idx=z[low:high];e=xt[idx]-a[idx];pro.append([p,j,low+1,high,np.mean(e),np.abs(e).mean(),np.mean(e**2)**.5,np.median(a[idx]),np.median(xt[idx])])
 return tab,lead,partial,sc,cond,lists,pro
if __name__=='__main__':
 with Pool(3) as pool:rs=pool.map(analyze,range(5))
 for d,n,cols in zip(zip(*rs),['candidate','groups','permutation','purity_floor','conditional','consensus','error_bands'],['process objective id rank_q rank_W rank_qv rank_V rank_R q R W V released density Di Df gASA','process objective q R W V released density gASA Di Df DB0 collections','process observed low median high rhoDW rhoDV rhoQR rhoWR','process floor eligible id q W V purity selectivity W_rank leaders','process target rhoW rhoV W_hits V_hits median_W median_V','process target n common both_correct X_hits L_hits union_hits union_size regret selected_median reference_median','process target first last bias MAE RMSE source predicted']):
  frame(n,cols,sum(d,[]))
