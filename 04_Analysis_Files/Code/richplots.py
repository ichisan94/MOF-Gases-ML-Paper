from plots import *
from matplotlib.ticker import MaxNLocator
D=np.load('data.npz');X=D['x'];Y=D['y'];ix=D['te']
sel=np.array([1,3,11,13,21,23,31,33,41,43])
def profile(i):
 a,b,_,v=Y[i*10:i*10+4];d=X[:,1];r=a-b
 fig,axes=plt.subplots(2,2,figsize=(7,5.45),layout='constrained')
 for j,(x,y,h,t,c) in enumerate([(a,b,'Uptake (mmol g⁻¹)','Working capacity (mmol g⁻¹)','Uptake and release'),(X[:,20],r,'Cavity diameter (Å)','Residual (mmol g⁻¹)','Inferred retention'),(d,b,'Density (g cm⁻³)','Working capacity (mmol g⁻¹)','Mass basis'),(d,v,'Density (g cm⁻³)','Working capacity (v/v)','Volume basis')]):
  u=axes.flat[j];t1=np.quantile(x,.999);t2=np.quantile(y,.999)
  u.hexbin(x,y,extent=(0,t1,0,t2),gridsize=(55,34),cmap='viridis',norm=LogNorm(vmin=1,vmax=2000),mincnt=1,linewidths=0)
  u.set(xlabel=h,ylabel=t,xlim=(0,t1),ylim=(0,t2))
  z=np.array_split(np.argsort(x,kind='stable'),25)
  u.plot([np.median(x[m]) for m in z],[np.median(y[m]) for m in z],c='#e96422',lw=1.6,marker='o',ms=2.1)
  if j==0:u.plot([0,t1],[0,t1],ls='--',color='#9a9a9a',lw=.8)
  u.set_title('abcd'[j]+'   '+c,loc='left',fontsize=10)
 save('panel'+str(i))
def shap():
 g=read('shap');fig,axes=plt.subplots(1,2,figsize=(7.6,4.9),layout='constrained')
 kt=[f'{i:02d}' for i in sel]
 for a,j in zip(axes,['mean','tail']):
  m=g.pivot(index='key',columns='descriptor',values=j).loc[kt].to_numpy();m=m/m.sum(1)[:,None]*100
  names=g.pivot(index='key',columns='descriptor',values=j).columns
  sel2=np.argsort(-m.max(0))[:9];m=m[:,sel2]
  a.imshow(m,aspect='auto',vmin=0,vmax=50,cmap=cm)
  a.set_xticks(range(len(sel2)),names[sel2],rotation=55,ha='right',fontsize=8);a.set_yticks(range(10),[short[int(i[0])]+' '+lab[int(i[1])] for i in kt],fontsize=8);a.tick_params(length=0);a.spines[:].set_visible(False)
  for (i,l),v in np.ndenumerate(m):a.text(l,i,str(round(v)) if v>=.5 else '·',ha='center',va='center',fontsize=7,color='white' if v>30 else navy)
  a.set_title('a   Random development sample' if j=='mean' else 'b   Reference leaders',loc='left',fontsize=10)
 save('attr')
def other():
 fig,axes=plt.subplots(1,2,figsize=(7.6,3.3),layout='constrained')
 a=read('error_bands');z=read('transfer');s=read('sensitivity')
 for j,u in enumerate(axes):
  for i in range(5):
   k=1+j*2
   b=a[(a.process==i)&(a.target==k)];e=np.std(Y[i*10+k,ix])
   u.plot(np.arange(6),b.bias/e,'o-',color=pal[i],label=short[i],ms=4)
  u.set_xticks(range(6),['1–100','101–557','558–2,784','2,785–13,920','13,921–41,760','41,761–55,680'],rotation=35,ha='right',fontsize=7)
  u.axhline(0,ls='--',lw=.7,color='gray');u.set_title(['a   Mass basis','b   Volume basis'][j],loc='left')
 axes[0].set_ylabel('Bias / response SD');fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncols=5,frameon=False)
 save('bias')
 for typ in ['learning','topo']:
  fig,axes=plt.subplots(1,2,figsize=(7.6,3.3),layout='constrained')
  for j,u in enumerate(axes):
   for i in range(5):
    k=1+j*2;t=z[(z.process==i)&(z.response==k)].set_index('case')
    base=s[(s.key==str(i)+str(k))&(s.model=='F')].iloc[0]
    if typ=='learning':
     h=t.loc[['10000','50000','100000']].RMSE.to_list()+[base.RMSE]
     u.plot([10,50,100,222.718],np.array(h)/base.RMSE,'o-',color=pal[i],label=short[i],ms=4)
     u.set_xticks([10,50,100,222.718],['10','50','100','223']);u.set_xlabel('Training MOFs (thousands)')
    else:
     u.plot(np.arange(4),t.loc[['pcu','fsc','nbo','pts']].R2,'o-',color=pal[i],label=short[i],ms=4);u.set_xticks(range(4),['pcu','fsc','nbo','pts']);u.set_xlabel('Withheld tag')
   u.set_title(['a   Mass basis','b   Volume basis'][j],loc='left')
  axes[0].set_ylabel('RMSE / full-pool RMSE' if typ=='learning' else 'Withheld-group R²');fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncols=5,frameon=False)
  save(typ)
 fig,axes=plt.subplots(1,2,figsize=(7.5,3.25),layout='constrained')
 for i,a in enumerate(axes):
  for j in range(5):
   b=read('perturb');r=b[(b.process==j)&(b.basis==['W','V'][i])]
   a.plot(100*r.bound,r.retained/5,'o-',color=pal[j],label=short[j],ms=4)
  a.set_title(['a   Mass leader','b   Volume leader'][i],loc='left');a.set(ylim=(-2,104),xlabel='Perturbation bound (%)');a.set_xticks([1,3,5,10])
 axes[0].set_ylabel('Leader retained (% of draws)');fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncols=5,frameon=False)
 save('stability')
if __name__=='__main__':
 for i in range(5):profile(i)
 shap()
 if os.path.exists('results/transfer.csv'):other()
