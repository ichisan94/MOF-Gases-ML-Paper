import matplotlib.pyplot as plt,matplotlib as mpl,numpy as np,pandas as pd
from matplotlib.colors import LinearSegmentedColormap,LogNorm
import os
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#18344b','text.color':'#18344b','axes.edgecolor':'#68808c','axes.titleweight':'bold','xtick.color':'#325164','ytick.color':'#325164'})
P=['Post-combustion','Pre-combustion','Natural gas','Landfill gas','CH₄ storage']
short=['Post','Pre','Natural','Landfill','CH₄']
lab=['q','W','qᵥ','Wᵥ','q (%)','W (%)','Sel.','Purity','SSP','AFM']
pal=['#006c74','#ca572e','#4268a5','#ab4675','#6640a3'];navy='#153b54';teal=pal[0];orange=pal[1]
cm=LinearSegmentedColormap.from_list('sea',['#f2f6f5','#93d8c4','#1b948e','#104567'])
def read(n):return pd.read_csv('results/'+n+'.csv',dtype={'key':str,'a':str,'b':str})
def save(n):
 plt.savefig(n+'.png',dpi=280,bbox_inches='tight',pad_inches=.08,facecolor='white');plt.close()
def raw():
 d=read('overlap').set_index(['a','b']);f=read('front')
 fig,ax=plt.subplots(1,2,figsize=(7.5,2.6),gridspec_kw={'width_ratios':[1,1.3]},layout='constrained')
 vals=[d.loc[(str(i)+'1',str(i)+'3'),'pct1'] for i in range(5)]
 a=ax[0];a.barh(P,vals,color=pal,height=.63);a.invert_yaxis();a.set_xlim(0,2390)
 for i,v in enumerate(vals):a.text(v+45,i,f'{v:,}',va='center',fontsize=9)
 a.set_title('a   Shared leaders',loc='left');a.set_xlabel('Overlap among 2,784 MOFs');a.set_xticks([0,1000,2000])
 a=ax[1]
 for p,z in f.groupby('process'):
  a.plot(100*z.W/z.W.max(),100*z.V/z.V.max(),'-o',color=pal[p],ms=3.6,label=short[p],lw=1.6)
 a.set(xlim=(0,105),ylim=(28,105),xlabel='Mass basis (% of best)',ylabel='Volume basis (% of best)');a.set_title('b   Nondominated choices',loc='left');a.legend(loc='lower left',fontsize=7.6,frameon=False)
 save('joint')
 fig,axes=plt.subplots(1,2,figsize=(7.5,3.3),layout='constrained')
 for h,a in enumerate(axes):
  m=np.eye(5)*2784
  for i in range(5):
   for j in range(i+1,5):
    r=d.loc[(str(i)+str(1+2*h),str(j)+str(1+2*h))]
    m[i,j]=r.pct1;m[j,i]=r.rho
  a.imshow(np.where(np.tri(5,k=-1),np.nan,m),cmap=cm,vmin=0,vmax=2200)
  for i in range(5):
   for j in range(5):
    a.text(j,i,('•' if i==j else f'{int(m[i,j]):,}' if j>i else f'{m[i,j]:.3f}'),color=('white' if m[i,j]>1300 else orange if m[i,j]<0 else navy),ha='center',va='center',fontsize=8.5)
  a.set_xticks(range(5),short,rotation=30,ha='right');a.set_yticks(range(5),short);a.tick_params(length=0);a.spines[:].set_visible(False);a.set_title(['a   Mass basis','b   Volume basis'][h],loc='left')
 save('transfer')
 f=read('curves');fig,axes=plt.subplots(2,2,figsize=(7.4,4.6),layout='constrained')
 for i,a in enumerate(axes.flat):
  h=['Density','Di'][i%2];j=[1,3][i//2]
  for p in range(5):
   z=f[(f.key==f'{p}{j}')&(f.descriptor==h)]
   a.plot(z.middle,z.q50/z.q50.max(),'-o',ms=2.5,color=pal[p],label=short[p])
  a.set_title('abcd'[i]+'   '+['Mass basis','Volume basis'][i//2],loc='left',fontsize=10)
  a.set_xlabel(['Density (g cm⁻³)','Largest cavity diameter (Å)'][i%2]);a.set_ylim(-.03,1.06)
  if i%2==0:a.set_ylabel('Relative median')
 fig.legend(*axes[0,0].get_legend_handles_labels(),ncols=5,loc='outside lower center',frameon=False)
 save('profiles')
def model():
 d=read('scores_X');fig,axes=plt.subplots(2,1,figsize=(7.6,4.7),layout='constrained')
 for j,a in enumerate(axes):
  m=np.full((5,10),np.nan)
  for _,r in d.iterrows():
   p,k=map(int,r.key);m[p,k]=r.R2 if j==0 else r.hits557
  a.imshow(m,aspect='auto',vmin=0,vmax=[1,557][j],cmap=cm)
  a.set_xticks(range(10),lab);a.set_yticks(range(5),P);a.tick_params(length=0);a.spines[:].set_visible(False)
  for (p,k),v in np.ndenumerate(m):
   s='·' if np.isnan(v) else (str(int(v)) if j else f'{v:.2f}' if v>-10 else f'{v:.0e}')
   a.text(k,p,s,ha='center',va='center',fontsize=8,color='white' if v>[.6,330][j] else (orange if v<0 else navy))
  a.set_title(['a   Development R²','b   Shared members of two 557-MOF lists'][j],loc='left',fontsize=10)
 save('heat')
 z=np.load('data.npz');y=z['y'][:,z['te']];b=np.load('fit/devX.npy')
 fig,axes=plt.subplots(2,5,figsize=(8,3.75),layout='constrained')
 for j,row in enumerate(axes):
  for p,a in enumerate(row):
   k=p*10+1+j*2;t=y[k];u=b[k];m=max(t.max(),u.max())*1.04;l=min(0,t.min(),u.min())
   a.hexbin(t,u,gridsize=(48,28),mincnt=1,cmap='viridis',norm=LogNorm(vmin=1,vmax=1000),linewidths=0)
   a.plot([l,m],[l,m],color=orange,lw=1,ls='--');a.set(xlim=(l,m),ylim=(l,m));a.tick_params(labelsize=7)
   if j==0:a.set_title(short[p],fontsize=10)
   if p==0:a.set_ylabel(['Predicted W','Predicted Wᵥ'][j])
   a.set_xlabel(['Source W','Source Wᵥ'][j],fontsize=8)
 save('parity')
 c=read('budget_X');fig,axes=plt.subplots(1,2,figsize=(7.6,2.9),layout='constrained')
 for j,a in enumerate(axes):
  for p in range(5):
   z=c[c.key==f'{p}{1+2*j}'];a.plot(z.budget,z.top100,'-o',ms=3.5,label=short[p],color=pal[p])
  a.set(xscale='log',ylim=(-2,104),xlabel='Predicted list size');a.set_xticks([10,50,100,500,1000],['10','50','100','500','1,000']);a.set_title(['a   Mass basis','b   Volume basis'][j],loc='left')
 axes[0].set_ylabel('Recovered from the top 100');fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncols=5,frameon=False)
 save('recovery')
if __name__=='__main__':
 raw()
 if os.path.exists('results/scores_X.csv'):model()
