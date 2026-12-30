from pathlib import Path
Path("plots").mkdir(exist_ok=True)
import matplotlib.pyplot as plt, numpy as np,pandas as pd,json
from matplotlib.patches import Rectangle
tables=json.load(open('figure_inputs.json'))

colors=['#006B71','#B84A24'];ink='#153048'
fig=plt.figure(figsize=(11,5.75));ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,1100),ylim=(575,0));ax.axis('off')
def txt(x,y,t,size=14,c=ink,b=False,align='left'):
 ax.text(x,y,t,ha=align,va='center',color=c,fontsize=size,fontweight='bold' if b else 'normal')
txt(20,30,'How crystal volume changes the choice of adsorbent',23,ink,True)
txt(20,73,'278,398 metal–organic frameworks   •   Four CO₂ separations and CH₄ storage',15)
ax.plot([20,1080],[103]*2,color='#A3B4BC',lw=1)
txt(20,143,'Process',15,ink,True)
txt(295,137,'Shared candidates',15,colors[0],True)
txt(295,167,'Top 1% by mass and volume',12.5)
txt(693,137,'Loss in capacity per gram',15,colors[1],True)
txt(693,167,'At ≥90% of peak capacity by volume',12.5)
for i,name in enumerate(['Post-combustion','Pre-combustion','Natural gas','Landfill gas','CH₄ storage']):
 y=211+51*i;txt(20,y,name,14,ink,i==4)
 for j,(x,val) in enumerate([(295,float(tables['3'][i+1][6])),(693,float(tables['26'][i+1][6]))]):
  ax.add_patch(Rectangle((x,y-8),270,16,fc='#E8EEF0'))
  ax.add_patch(Rectangle((x,y-8),2.7*val,16,fc=colors[j]))
  txt(x+355,y,f'{val:.1f}%',14,colors[j],True,'right')
ax.add_patch(Rectangle((20,461),1060,103,fc='#EEF4F5'))
txt(38,515,'Mean leaders recovered per 100 across ten working-capacity tasks',14,ink,True)
txt(38,479,'Error and recovery agreed on 6/46 responses (23 regression configurations) and 31/46 (7 with mixed budgets).',12,ink)
for x,v,l,c in [(38,'19.80','Recall selection',colors[0]),(397,'17.80','RMSE selection',ink),(752,'19.14','Fixed XGBoost',ink)]:
 txt(x,548,v,19,c,True);txt(x+114,548,l,14,c)
fig.savefig('plots/abstract.png',dpi=300);plt.close()
