import pandas as pd, numpy as np, glob
from pathlib import Path
K=[10*i+j for i in range(5) for j in (1,3)]
fits=pd.concat([pd.read_csv(f) for f in glob.glob('analysis/m*.csv')],ignore_index=True).sort_values(['k','n','rep','j'])
criteria=['ve','vr','vh','vg','vl']
c=[]
for (k,r),g in fits[(fits.k%10<5)&(fits.n==4000)].groupby(['k','rep']):
 if len(g)<4:continue
 win=[g.loc[g[f].idxmin() if f in ['ve','vl'] else g[f].idxmax()] for f in criteria]
 c.append([k,r,*[int(w.hits) for w in win],g.hits.max(),*[int(w.j) for w in win]])
choices=pd.DataFrame(c,columns=['k','rep']+criteria+['best']+['model_'+j for j in criteria])
choices=choices[choices.rep.isin(choices.groupby('rep').size().loc[lambda x:x==10].index)]
choices.to_csv('analysis/choices.csv',index=False)
stats=choices.groupby('rep')[criteria+['best']].mean();means=stats.mean()
intervaltext='Across the five draws, the ranges of mean hits over ten tasks were '+', '.join(f'{stats[i].min():.1f}–{stats[i].max():.1f}' for i in criteria)+' in column order. These are observed ranges, conditional on one development population.'
gaps=choices.best-choices.ve
seltext='Across ten capacity tasks and five training draws, choosing among four configurations by internal RMSE recovered a mean of %.2f leaders per 100. Spearman correlation, recall, nDCG and minimum capacity loss yielded %.2f, %.2f, %.2f and %.2f, respectively. The retrospective maximum averaged %.2f (Table S85). '%tuple(means)
seltext+='The median gap for RMSE selection was %.1f. Of 50 task–draw pairs, %d, %d and %d were within one, five and ten hits of the retrospective maximum. The overlapping samples and shared development set limit inference about new populations.'%(gaps.median(),*(sum(gaps<=v) for v in [1,5,10]))
comp=fits[(fits.k%10<5)&(fits.rep==0)]
levels=sorted(comp.groupby('n').size().loc[lambda z:z==40].index)
comp=comp[comp.n.isin(levels)]
print(len(choices),levels,seltext,intervaltext)
size='At matched training sizes, the mean number of hits across ten capacity tasks rose from 18.8 to 27.6 for XGBoost, 17.6 to 26.1 for CatBoost, 15.9 to 23.1 for LSBoost and 17.1 to 27.3 for DART when the sample grew from 4,000 to 20,000.'
if 222718 in levels:size+=' Full training yielded '+', '.join(f'{z:.1f}' for z in comp[comp.n==222718].groupby('j').hits.mean())+' hits, respectively.'
size+=' The gain from 4,000 to 20,000 rows exceeded the spread across the four configurations at either size. These descriptive means give each capacity task equal weight (Tables S86 and S87). Figure 8 shows how the error and retrieval curves differ for individual XGBoost tasks.'
recon='Using inverse variances estimated from training residuals gave 86 methane mass hits and 30 volume hits. Full covariance weighting gave the same counts while reducing methane RMSE to 0.6595 mmol g⁻¹ and 9.341 v/v (Table S89). Equal weights with joint constraints recovered 87 and 30. No methane prediction required a boundary adjustment with any of the three weight matrices. For pre-combustion, 260 equal-weight solutions required a boundary, so the order of imposing the constraints can matter. Better average agreement with the source does not guarantee better retrieval.'
