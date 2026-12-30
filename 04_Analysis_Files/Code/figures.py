import numpy as np,matplotlib.pyplot as plt,pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import glob
import json
tables=json.load(open('figure_inputs.json'))
def arr(n):return np.array([[float(c.replace(',','').replace('−','-')) for c in r[1:]] for r in tables[str(n)][1:]])
navy='#17334a';teal='#006c73';rust='#b94820';blue='#4468a2'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#91a7b2','text.color':navy,'axes.labelcolor':navy,'xtick.color':navy,'ytick.color':navy,'axes.titleweight':'bold','axes.titlesize':11,'xtick.labelsize':9,'ytick.labelsize':9})
P=['Post-combustion','Pre-combustion','Natural gas','Landfill gas','CH₄ storage']
def save(n):
 plt.savefig(n+'.png',dpi=330,bbox_inches='tight',pad_inches=.09)
 plt.savefig(n+'_sm.png',dpi=91,bbox_inches='tight',pad_inches=.09)
 plt.close()
def dots(A,head,lim,lab,name,width=8.2):
 fig,axes=plt.subplots(1,len(head),figsize=(width,3.08),sharey=True,layout='constrained')
 y=np.arange(5)
 for j,a in enumerate(axes):
  a.set(ylim=(4.5,-.5),yticks=y,yticklabels=P,xlim=(0,lim[j]));a.tick_params(axis='y',length=0)
  a.set_title(head[j],loc='left');a.grid(axis='x',color='#e6edef');a.set_axisbelow(True)
  for i in y:a.plot(A[i,2*j:2*j+2],[i,i],color='#9eafb7',lw=2)
  for k,marker,c in [(0,'o',teal),(1,'s',rust)]:a.scatter(A[:,2*j+k],y,s=48,marker=marker,color=c,zorder=3,edgecolors='white',linewidth=.55)
 fig.legend(handles=[Line2D([],[],ls='',marker=mk,color=c,label=l) for mk,c,l in zip(['o','s'],[teal,rust],lab)],loc='outside lower center',ncol=2,frameon=False)
 save(name)
dots(arr(4),['a   Density (g cm⁻³)','b   Cavity size (Å)','c   Area (m² g⁻¹)'],[1.25,30,7000],['Ranked by mass capacity','Ranked by volume capacity'],'geometry')
A=arr(6);fig,axes=plt.subplots(1,2,figsize=(8.1,3.4),sharey=True,layout='constrained')
for j,a in enumerate(axes):
 H=A[:,1+4*j:4+4*j]/[10,100,2784]*100
 a.imshow(H,vmin=0,vmax=100,cmap=LinearSegmentedColormap.from_list('q',['#f1f6f7','#7fc7c1','#004a57']),aspect='auto')
 a.set(yticks=range(5),yticklabels=P,xticks=range(3),xticklabels=['10','100','2,784'],xlabel='Shortlist size');a.tick_params(length=0);a.spines[:].set_visible(False)
 a.set_title(['a   Mass basis','b   Volume basis'][j],loc='left')
 for (i,k),v in np.ndenumerate(H):a.text(k,i,f'{v:.1f}%',ha='center',va='center',color='white' if v>65 else navy)
save('uptake')
A=arr(27)
fig,axes=plt.subplots(1,2,figsize=(8.3,3.1),sharey=True,layout='constrained')
for j,a in enumerate(axes):
 v=A[:,3 if j==0 else 2];y=np.arange(5);base=0 if not j else 1
 a.barh(y,v-base,left=base,height=.45,color=[teal,rust][j]);a.set(yticks=y,yticklabels=P,ylim=(4.6,-.6),xlim=(base,[84,4][j]));a.tick_params(axis='y',length=0)
 a.set_title(['a   Crystal volume saved','b   Mass required'][j],loc='left')
 a.set_xlabel(['Reduction (%)','Multiple of initial mass'][j])
 for i,w in enumerate(v):a.text(w+[1.5,.06][j],i,(f'{w:.1f}%' if not j else f'{w:.2f}×'),va='center',fontsize=9)
save('frontier')
fig,axes=plt.subplots(2,2,figsize=(8.2,4.5),layout='constrained')
for j,a in enumerate(axes.flat):
 r=arr([10,14,18,22][j])[:,1];a.bar(range(5),r,color=[rust if v<2784*.1 else teal for v in r],width=.62)
 a.set_title('abcd'[j]+'   '+P[j],loc='left');a.set(xticks=range(5),xticklabels=['0.50','0.75','0.90','0.95','0.99'],ylim=(0,3500),yticks=[0,1400,2784])
 a.tick_params(length=0);a.axhline(2784,ls=':',color='#a0b2bd',lw=.9,zorder=-1)
 for i,v in enumerate(r):a.text(i,v+100,f'{v:,.0f}',ha='center',fontsize=9)
fig.supxlabel('Minimum reported purity',fontsize=10);fig.supylabel('Gravimetric leaders retained',fontsize=10)
save('purity')
fig,axes=plt.subplots(1,2,figsize=(8.3,3.7),layout='constrained',sharey=True)
for j,a in enumerate(axes):
 a.set_title(['a   Mass basis','b   Volume basis'][j],loc='left')
 for i,v in enumerate(arr(34)[j::2]):a.plot([10,50,100,222.718],v,marker='os^Dv'[i],ms=5,lw=1.7,color=[teal,rust,blue,'#9b5286','#6954a1'][i],label=P[i])
 a.set(ylim=(0,90),xticks=[10,50,100,222.718],xticklabels=['10','50','100','222.7'],xlabel='Training structures (thousands)');a.grid(axis='y',color='#e6edef');a.set_axisbelow(True)
axes[0].set_ylabel('Top 100 recovered');fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,loc='outside lower center',frameon=False,fontsize=9)
save('training')
A=arr(35)
fig,axes=plt.subplots(1,2,figsize=(8.15,3.45),sharey=True,layout='constrained')
for j,a in enumerate(axes):
 a.set_title(['a   Mass basis','b   Volume basis'][j],loc='left');a.set(yticks=range(5),yticklabels=P,ylim=(4.5,-.5),xlim=(.35,1.025),xticks=[.4,.5,.6,.7,.8,.9,1],xlabel='Development R²');a.tick_params(axis='y',length=0);a.grid(axis='x',color='#e6edef');a.set_axisbelow(True)
 for i,v in enumerate(A[j::2]):a.plot([v[0],v[-1]],[i,i],color='#a4b7be',lw=1.8)
 for k,mark,c,l in [(0,'o',rust,'Three diameters'),(1,'s',blue,'Six descriptors'),(4,'D',teal,'All 23 descriptors')]:a.scatter(A[j::2,k],np.arange(5)+(0 if not k else -.105 if k==1 else .105),color=c,marker=mark,s=38,label=l,zorder=3)
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False,fontsize=9);save('features')
