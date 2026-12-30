from plots import *
import glob
from pathlib import Path
out=Path('plots');out.mkdir(exist_ok=True)
def export(name):
 plt.savefig(out/(name+'.png'),dpi=300,bbox_inches='tight',pad_inches=.1);plt.close()
def csv(q):return pd.read_csv('analysis/'+q+'.csv')
def grid(n=2,w=7,h=3.7):
 return plt.subplots(1,n,figsize=(w,h),layout='constrained',squeeze=False)[1][0]
def pair(ax,y1,y2,tt,lim,ylabels=P,names=['Full library','Without DB0']):
 ys=np.arange(len(ylabels));ax.hlines(ys,y1,y2,color='#78969c',lw=1.5)
 for v,name,s,c in zip([y1,y2],names,['s','o'],[orange,teal]):
  ax.scatter(v,ys,label=name,marker=s,c=c,s=50 if s=='s' else 20,zorder=4)
 ax.set(yticks=ys,yticklabels=ylabels,xlim=lim,ylim=(len(ys)-.5,-.5));ax.set_title(tt,loc='left',fontsize=10);ax.grid(axis='x',alpha=.2)
def leg(ax,n=2):plt.gcf().legend(*ax.get_legend_handles_labels(),loc='outside lower center',frameon=False,ncols=n,fontsize=8.4)
K=[p*10+k for p in range(5) for k in (1,3)]
tasks=[n+' '+j for n in short for j in ['W','Wᵥ']]
d=csv('dbtest');a=d.iloc[::2];b=d.iloc[1::2]
ax=grid()
pair(ax[0],a.common/a.k*100,b.common/b.k*100,'a   Top 1% shared (%)',(-3,80))
pair(ax[1],a.loss,b.loss,'b   Gravimetric loss (%)',(-3,61),['']*5);leg(ax[0]);export('exclude')
e=pd.read_csv('results/overlap.csv');e=e[(e.a%10==1)&(e.b==e.a+2)]
print(e.to_string(index=False))
ax=grid(1,h=3.6)[0]
for j,o in enumerate(e.itertuples()):
 a=np.array(o[4:],float);ax.plot(np.arange(6),100*a/[10,100,1392,2784,5568,13920],label=P[j],lw=1.5,marker='o^svD'[j],ms=5,c=pal[j])
ax.set(xticks=range(6),xticklabels=['10','100','1,392','2,784','5,568','13,920'],ylim=(-3,103),ylabel='Shared frameworks (%)',xlabel='Candidates retained on each basis');ax.grid(axis='y',alpha=.2);leg(ax,3);export('overlaps')
b=read('benchmark');b.key=b.key.astype(int);u=b.loc[b.groupby('key').CV_RMSE.idxmin()].set_index('key');a=u.loc[K]
ax=grid(1,h=4.5)[0];pair(ax,a.hits100,a.best_hits100,'Recovery among 100 development candidates',(-2,84),tasks,['Lowest cross-validation RMSE','Highest observed recovery'])
for i,z in enumerate(a.itertuples()):ax.text(z.best_hits100+1.8,i,str(z.best_hits100-z.hits100),va='center',fontsize=8.5)
leg(ax);export('gaps')
fig,ax=plt.subplots(figsize=(7,3.65),layout='constrained')
for i,(name,n) in enumerate(zip(['23 restricted','7 restricted','7 mixed'],[[6,6,0],[22,18,6],[31,24,8]])):
 z=np.array(n)/[46,36,10]*100;v=np.arange(3)+(i-1)*.24;art=ax.bar(v,z,.22,color=pal[i],label=name);ax.bar_label(art,labels=[str(c)+'/'+str(l) for c,l in zip(n,[46,36,10])],padding=2,fontsize=8.5)
ax.set(xticks=range(3),xticklabels=['All responses','Excluding wt%','W and Wᵥ'],ylabel='Exact agreement (%)',ylim=(0,96));leg(ax,3);export('match')
C=csv('choices');z=C.groupby('rep')[['ve','vr','vh','vg','vl','best']].mean()
ax=grid(1,h=3.85)[0]
for i,row in z.iterrows():ax.plot(np.arange(6),row,marker='o',ms=4,c=pal[i],lw=.9,label='Draw '+str(i+1),alpha=.83)
ax.plot(np.arange(6),z.mean(),lw=2,c='#152f48',marker='s',label='Mean')
ax.set(xticks=range(6),xticklabels=['RMSE','Spearman','Recall','nDCG','Min. loss','Best seen'],ylabel='Mean top-100 hits per task',ylim=(14,26));ax.grid(axis='y',alpha=.25);leg(ax,6);export('criteria')
ss=pd.read_csv('results/sensitivity.csv');fa=ss[ss.model=='F'].set_index('key').loc[K];da=ss[ss.model=='H'].set_index('key').loc[K]
hold=pd.concat([csv('h'+str(k)) for k in K])
ax=grid(2,h=4.4)
for i in [0,1]:
 a=ax[i];ii=np.arange(5)*2+i;vs=np.arange(5)
 a.hlines(vs,hold.low.values[ii],hold.high.values[ii],color=orange,lw=2)
 a.scatter(hold.med.values[ii],vs,marker='o',s=33,c=orange,label='Median DB0 subset')
 a.scatter(fa.hits100.iloc[ii],vs-.14,marker='s',s=26,c=teal,label='Random split')
 a.scatter(da.hits100.iloc[ii],vs+.14,marker='^',s=34,c=pal[2],label='Complete DB0')
 a.set(yticks=vs,yticklabels=P if not i else ['']*5,ylim=(4.55,-.55),xlim=(-4,[90,65][i]),xlabel='Top-100 hits',title=['a   Mass basis','b   Volume basis'][i]);a.grid(axis='x',alpha=.2)
leg(ax[0],3);export('holdout')
r=pd.concat([csv('r'+str(k)) for k in range(5)])
ax=grid(2,h=4.4)
for i,j in enumerate(['err','hits']):
 a=ax[i]
 for k,method in enumerate(['Equal weights','Inverse variance','Covariance']):
  vals=r[r.j==k][j].values
  xp=(vals/fa.RMSE.values-1)*100 if i==0 else vals-fa.hits100.values
  a.scatter(xp,np.arange(10)+(k-1)*.2,c=pal[k],marker='so^'[k],s=23,label=method)
 a.set(yticks=range(10),yticklabels=tasks if not i else ['']*10,ylim=(9.5,-.5),xlabel=['Change in RMSE (%)','Change in hits'][i],title=['a   Prediction error','b   Candidate recovery'][i]);a.axvline(0,c='gray',ls=':',lw=.8)
leg(ax[0],3);export('weights')
if len(glob.glob('analysis/m*222718*csv'))==40:
 a=pd.concat([pd.read_csv(f) for f in glob.glob('analysis/m*_0.csv')]);a=a[a.k%10<5];ax=grid(2,h=3.65)
 for j,label in enumerate(['XGBoost','CatBoost','LSBoost','DART']):
  z=a[a.j==j].groupby('n')
  for h,key in enumerate(['err','hits']):
   y=z[key].mean() if h else (a[a.j==j].pivot(index='n',columns='k',values='err').div(a[(a.j==j)&(a.n==4000)].set_index('k').err,axis=1)).mean(axis=1)
   ax[h].plot(range(3),y,marker='os^D'[j],color=pal[j],label=label)
   ax[h].set(xticks=range(3),xticklabels=['4,000','20,000','222,718'],xlabel='Training rows',title=['a   Mean relative RMSE','b   Mean top-100 hits'][h]);ax[h].grid(axis='y',alpha=.25)
 leg(ax[0],4);export('scale')
