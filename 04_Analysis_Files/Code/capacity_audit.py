from base import *
from scipy.stats import spearmanr
from glob import glob
import matplotlib.pyplot as plt
from plots import P,pal,save
def bench():
 b=pd.read_csv('results/benchmark.csv')
 t=pd.concat([pd.read_csv(i) for i in glob('results/scores_?.csv')],ignore_index=True)
 r=b[b.model.isin(['OLS','Ridge','Tree','XGBoost','LightGBM','Gaussian process','Tuned Extra Trees'])]
 for n,a in enumerate([b,r,t]):
  for m,sub in enumerate([range(10),[0,1,2,3,6,7,8,9],[1,3]]):
   u=a[(a.key%10).isin(sub)].copy();win=u.loc[u.groupby('key').CV_RMSE.idxmin()].set_index('key')
   gap=u.groupby('key').hits100.max()-win.hits100
   print(n,m,len(win),*[sum(gap<=j) for j in (0,1,5,10)],gap.median(),gap.max(),win.model.value_counts().head(2).to_dict())
bench()
ids=pd.read_pickle('x.pkl').index
assert np.all(ids[te]==pd.read_csv('results/development_ids.csv').filename)
d=x[:,1]; rows=[];pout=[];rr=[]
fig,ax=plt.subplots(figsize=(7,3.6),layout='constrained')
for p in range(5):
 q,w,_,V=y[10*p:10*p+4];r=q-w
 f=pd.read_csv('results/units.csv').query('process==@p and response==3').factor.iloc[0];rec=w*d*f
 def overlap(a,b,k):return len(np.intersect1d(top(a,k),top(b,k)))
 j=np.argmax(abs(rec-V))
 rr.append([p,*[overlap(V,rec,k) for k in [10,100,2784]],int(np.argmax(V)==np.argmax(rec)),abs(rec-V)[j],1+sum(V>V[j]),d[j],w[j],V[j]])
 for mask in [np.ones(len(x),bool),db!='DB0']:
  a=w[mask];b=V[mask];D=d[mask];k=int(np.ceil(len(D)*.01));u=top(b,len(b));m=np.maximum.accumulate(a[u]);front=(m>np.r_[-np.inf,m[:-1]])&np.r_[b[u][:-1]!=b[u][1:],True]
  loss=100*(1-a[b>=.9*b.max()].max()/a.max())
  rows.append([p,len(D),k,overlap(a,b,k),front.sum(),loss,spearmanr(a,D).statistic,spearmanr(b,D).statistic,*[D[np.argmax(c)] for c in [a,b]],*[ids[mask][np.argmax(c)] for c in [a,b]]])
  if len(D)==len(x):
   i=np.where(front&(b[u]>=.49*b.max()))[0]; xx=b[u][i]/b.max()*100;yy=100*(1-m[i]/a.max())
   ax.step(np.r_[45,xx[::-1]],np.r_[yy[-1],yy[::-1]],where='pre',label=P[p],color=pal[p],lw=1.8,ls=['-','--','-.',':','-'][p])
 for v,c in enumerate([w,w*d]):
  rng=np.random.default_rng(300+10*p+v);a=q*1.05-r*.95;b=q*.95-r*1.05
  if v:a*=1.05*d;b*=.95*d
  ix=np.flatnonzero(a>=np.partition(b,-100)[-100]);h=q[ix];l=r[ix];D=d[ix];base=top(c[ix],100)
  for mode in range(3):
   count=[]
   for z in range(500):
    U,T,J=rng.uniform(-.05,.05,(3,len(ix)))
    if mode==1:T=np.where(rng.random(len(ix))<.8,U,T)
    if mode==2:T=U
    val=(h*(1+U)-l*(1+T))*(D*(1+J) if v else 1)
    order=top(val,100);count.append([len(set(order[:k])&set(base[:k])) for k in [10,100]])
   pout.append([p,v,mode,*np.mean(count,axis=0)])
ax.set(xlim=(50,100),ylim=(-1,72),xlabel='Minimum volumetric capacity (% of process maximum)',ylabel='Gravimetric penalty (%)');ax.axvline(90,color='0.6',lw=.7);ax.legend(frameon=False,ncol=2,fontsize=8,loc='upper left');save('floor')
for file,rows1,col in [('dbtest',rows,'p n k common front loss rw rv dw dv idw idv'),('rebuild',rr,'p k10 k100 k2784 winner diff rank density w V'),('noise',pout,'p v mode k10 k100')]:
 pd.DataFrame(rows1,columns=col.split()).to_csv('analysis/'+file+'.csv',index=False)
