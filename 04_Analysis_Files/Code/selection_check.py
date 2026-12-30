import numpy as np,pandas as pd,glob,itertools
import matplotlib.pyplot as plt
from pathlib import Path
b=pd.read_csv('results/benchmark.csv')
r=b[b.model.isin(['OLS','Ridge','Tree','XGBoost','LightGBM','Gaussian process','Tuned Extra Trees'])]
t=pd.concat([pd.read_csv(i) for i in glob.glob('results/scores_?.csv')],ignore_index=True)
out=[]
for label,a in zip(['23 restricted','7 restricted','7 mixed'],[b,r,t]):
 for cols in [range(10),[0,1,2,3,6,7,8,9],[0,1,2,3,6,7],[1,3]]:
  u=a[(a.key%10).isin(cols)];win=u.loc[u.groupby('key').CV_RMSE.idxmin()].set_index('key')
  gap=u.groupby('key').hits100.max()-win.hits100
  out.append([label,len(gap),*[int((gap<=l).sum()) for l in (0,1,5,10)],gap.median(),gap.max()])
D=pd.DataFrame(out,columns='design tasks exact gap1 gap5 gap10 median maximum'.split());D.to_csv('agreement_check.csv',index=False);print(D[D.tasks==28])
d=pd.concat([pd.read_csv(f) for f in glob.glob('analysis/m*_4000_*.csv')]);d=d[d.k%10<5].sort_values(['k','rep','j'])
T=[];names=['RMSE','Spearman','Recall','nDCG','Minimum loss']
for f,name in zip(['ve','vr','vh','vg','vl'],names):
 z=[]
 for _,g in d.groupby(['k','rep']):
  v=g[f];a=g.loc[v==(v.min() if f in ['ve','vl'] else v.max()),'hits'];z.append([int(len(a)>1),a.iloc[0],a.mean(),a.iloc[-1]])
 z=np.array(z);T.append([name,int(z[:,0].sum()),*z[:,1:].mean(0)])
ties=pd.DataFrame(T,columns='criterion tied original equal reverse'.split());print(ties);ties.to_csv('tie_check.csv',index=False)
v=pd.read_csv('analysis/choices.csv').set_index(['k','rep'])
fixed=d.pivot(index=['k','rep'],columns='j',values='hits');fixed.columns=['XGBoost','CatBoost','LSBoost','DART']
v=v.join(fixed);v['delta']=v.vh-v.ve;v['vs_fixed']=v.vh-v.XGBoost;print(fixed.mean(),(v.delta>0).sum(),(v.delta==0).sum(),(v.delta<0).sum())
bs=np.array(list(itertools.product(range(5),repeat=5)));print(np.percentile(v.groupby('rep').vs_fixed.mean().values[bs].mean(1),[2.5,97.5]))
v.to_csv('paired_selection.csv')
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'text.color':'#163649','axes.labelcolor':'#163649','axes.titleweight':'bold'})
pal=['#006c74','#ca572e','#4268a5','#ab4675','#6640a3']
fig,ax=plt.subplots(figsize=(7,3.55),layout='constrained')
for j,(n,g) in enumerate(D.groupby('design',sort=False)):
 z=g.exact/g.tasks*100;art=ax.bar(np.arange(4)+(j-1)*.26,z,.25,color=pal[j],label=n);ax.bar_label(art,labels=[f'{i}/{k}' for i,k in zip(g.exact,g.tasks)],fontsize=8,padding=2)
ax.set(xticks=range(4),xticklabels=['All responses','No wt%','No wt%, SSP or AFM','W and Wᵥ'],ylim=(0,93),ylabel='Exact agreement (%)')
fig.legend(loc='outside lower center',ncols=3,frameon=False);fig.savefig('Figure_12.png',dpi=300);plt.close()
fig,(a,c)=plt.subplots(1,2,figsize=(9.3,4.7),layout='constrained',gridspec_kw={'width_ratios':[1.07,1]})
u=v.groupby('rep')[['ve','vr','vh','vg','vl','best']].mean()
for i,row in u.iterrows():a.plot(np.arange(6),row,marker='o',ms=4,c=pal[i],lw=.9,label='Draw '+str(i+1))
a.plot(np.arange(6),u.mean(),lw=2,c='#152f48',marker='s',label='Mean')
a.set(xticks=range(6),xticklabels=['RMSE','Spearman','Recall','nDCG','Min. loss','Best seen'],ylabel='Mean top-100 hits per task',ylim=(14,26));a.tick_params(axis='x',rotation=38);a.grid(axis='y',alpha=.25)
c.axvline(0,c='gray',lw=.9);c.grid(axis='x',alpha=.18)
for i,(k,g) in enumerate(v.groupby('k')):
 c.scatter(g.delta,i+np.linspace(-.22,.22,5),s=17,color=pal);c.scatter(g.delta.mean(),i,c='#152f48',marker='s',s=33)
c.set(yticks=range(10),yticklabels=[n+' '+k for n in ['Post','Pre','Natural','Landfill','CH₄'] for k in ['W','Wᵥ']],ylim=(9.55,-.55),xlabel='Hits with recall minus hits with RMSE')
for ax,tt in zip([a,c],['a   Selection criteria','b   Paired differences']):ax.set_title(tt,loc='left')
fig.legend(*a.get_legend_handles_labels(),loc='outside lower center',frameon=False,ncols=6);fig.savefig('Figure_16.png',dpi=310)
