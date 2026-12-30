import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[name]='1'
from base import *
from plots import *
from matplotlib.patches import Rectangle
import glob
import json
a=read('benchmark')
exec(open('visuals.py').read().split('def book')[0].replace('ylim=(-3','ylim=(-.5').replace('5+(l%2)*3','5+(l%2)*3'))
draw(a)
for key,cmap,title in [('CV_rank','viridis_r','Pooled RMSE rank'),('hits100','magma','Top 100 recovered')]:
 fig,axes=plt.subplots(2,1,figsize=(8,9),layout='constrained',height_ratios=[1,1])
 for ax,(l,h) in zip(axes,[(0,20),(20,46)]):
  w=a.pivot(index='index',columns='key',values=key).iloc[:,l:h]
  im=ax.imshow(w,aspect='auto',vmin=int(key=='CV_rank'),vmax=23 if key=='CV_rank' else 100,cmap=cmap)
  ax.set_yticks(range(23),a.drop_duplicates('index').sort_values('index').model,fontsize=8)
  ax.set_xticks(range(h-l),[lab[int(k[1])] for k in w.columns],rotation=90,fontsize=8)
  for j in range(l,h,10):
   ax.text(j-l+(min(h-j,10)-1)/2,1.02,P[j//10],transform=ax.get_xaxis_transform(),ha='center')
   if j>l:ax.axvline(j-l-.5,color='white',lw=1.4)
  fig.colorbar(im,ax=ax,pad=.012,aspect=25,label=title)
 save(key)
exec('def detail():\n'+open('plots.py').read().split('def model():\n')[1].split(" z=np.load")[0].replace(" if v>-10 else f'{v:.0e}'",""))
detail()
t=read('transfer');fig,axes=plt.subplots(1,2,figsize=(7,3),layout='constrained',sharey=True)
for j,ax in enumerate(axes):
 for i,tag in enumerate(['pcu','pts','fsc','nbo']):
  z=t[(t.case==tag)&(t.response==1+j*2)].sort_values('process')
  ax.scatter(z.R2,np.arange(5)+(i-1.5)*.16,label=tag,marker='os^D'[i],color=pal[i])
 ax.set(yticks=range(5),yticklabels=P,xlim=(-.15,1.05),xlabel='Holdout R²',title=['a   Mass basis','b   Volume basis'][j]);ax.grid(axis='x',alpha=.2)
axes[0].invert_yaxis();fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncols=4,frameon=False);save('tags')
from base import x,y,names,keys,tr,te
b=np.zeros((46,len(te)))
sel=read('selection');scores=read('scores_X')
for k in range(46):
 if k%10 not in [1,3]:continue
 c=[list(names).index(i) for i in sel[(sel.key==keys[k])&(sel.fold==5)].names.iloc[0].split()]
 b[k]=xgb().fit(x[np.ix_(tr,c)],y[k,tr]).predict(x[np.ix_(te,c)])
 print(k,metrics if False else np.mean((b[k]-y[k,te])**2)**.5,scores.RMSE.iloc[k],flush=True)
np.save('analysis/parity.npy',b)
y=y[:,te]
exec('if True:\n'+open('plots.py').read().split("b=np.load('fit/devX.npy')\n")[1].split(" c=read('budget_X')")[0].replace('a.hexbin','im=a.hexbin').replace(" save('parity')"," fig.colorbar(im,ax=axes,location='bottom',shrink=.6,pad=.04,label='Structures per bin',ticks=[1,10,100,1000],extend='max');save('parity')"))

# Graphical abstract and collection transfer.
from graphical_abstract import colors, ink
K=[p*10+k for p in range(5) for k in (1,3)]
ss=pd.read_csv('results/sensitivity.csv')
hold=pd.concat([pd.read_csv('analysis/h%d.csv'%k) for k in K]).set_index('k').loc[K]
ma=pd.read_csv('matched_control.csv').set_index('key').loc[K]
fig,axes=plt.subplots(1,2,figsize=(8,5.05))
fig.subplots_adjust(left=.215,right=.975,top=.92,bottom=.265,wspace=.12)
for j,a in enumerate(axes):
 vs=np.arange(5);ii=np.arange(5)*2+j
 a.set(yticks=vs,yticklabels=['Post-combustion','Pre-combustion','Natural gas','Landfill gas','CH₄ storage'] if not j else ['']*5,ylim=(4.5,-.5),xlim=(-3,[90,65][j]),xlabel='Leaders recovered per 100',title=['a   Mass basis','b   Volume basis'][j])
 a.set_axisbelow(True);a.grid(axis='x',alpha=.2);a.spines[['top','right','left']].set_visible(False);a.tick_params(axis='y',length=0)
 for y in [.5,1.5,2.5,3.5]:a.axhline(y,color='#dee5e9',lw=.6)
 a.hlines(vs+.1,hold.low.values[ii],hold.high.values[ii],color=colors[1],lw=2)
 for off,d,mark,c,l in [(-.30,ss[ss.model=='F'].set_index('key').loc[K].hits100,'s','#768a99','Random, 222,718 training rows'),(-.1,ma.hits100,'D',colors[0],'Random, 75,378 training rows'),(.1,hold.med,'o',colors[1],'DB0 samples, median and 95% range'),(.30,hold.hits,'^',ink,'Complete DB0 holdout')]:
  a.scatter(d.values[ii],vs+off,s=27,marker=mark,c=c,label=l,zorder=5)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False,fontsize=10)
fig.savefig('plots/holdout.png',dpi=300)
