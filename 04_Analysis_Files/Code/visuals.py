from plots import *
from pathlib import Path
from openpyxl.styles import Font,Border,Side,Alignment
def draw(d):
 r=d.pivot(index='index',columns='key',values='CV_rank')
 h=d.pivot(index='index',columns='key',values='hits100')
 names=d.drop_duplicates('index').sort_values('index').model.tolist()
 fig,ax=plt.subplots(2,1,figsize=(9.1,10.9),layout='constrained')
 for a,m,heading,cmap,limits in zip(ax,[r,h],['a   Pooled RMSE rank (1 is best)','b   Reference leaders recovered in a list of 100'],['viridis_r','magma'],[(1,23),(0,100)]):
  artist=a.imshow(m,aspect='auto',cmap=cmap,vmin=limits[0],vmax=limits[1],interpolation='none')
  a.set_yticks(np.arange(23),names,fontsize=8.5);a.set_xticks(np.arange(46),[lab[int(k[1])] for k in r.columns],rotation=90,fontsize=8)
  for i,v in enumerate([4.5,14.5,24.5,34.5,42.5]):a.text(v,1.013,short[i],ha='center',transform=a.get_xaxis_transform(),fontsize=9)
  for v in [9.5,19.5,29.5,39.5]:a.axvline(v,color='white',lw=1.6)
  a.set_title(heading,loc='left',pad=22,fontsize=11)
  a.tick_params(length=0,pad=3);fig.colorbar(artist,ax=a,shrink=.78,aspect=34,pad=.015)
 save('benchmark')
 for i in range(5):
  fig,ax=plt.subplots(1,2,figsize=(8,5.6),layout='constrained')
  for a,j in zip(ax,[1,3]):
   z=d[d.key==str(i)+str(j)].sort_values('index')
   a.scatter(z.CV_rank,z.hits100,c=pal[i],s=23)
   for l,(_,row) in enumerate(z.iterrows()):
    a.annotate(str(l+1),(row.CV_rank,row.hits100),xytext=(0,5+(l%2)*3),textcoords='offset points',ha='center',fontsize=7)
   a.set(xlim=(0,24),ylim=(-3,max(12,z.hits100.max()*1.35)),xlabel='Rank by pooled RMSE',xticks=[1,5,10,15,20,23])
   a.set_title(('a   Mass basis' if j==1 else 'b   Volume basis'),loc='left')
   a.set_ylabel('Top 100 recovered');a.grid(axis='y',alpha=.2)
  save('service'+str(i))
def book():
 groups={'Performance':['benchmark','benchmark_summary','best_by_cv','scan_folds','mlp_stopping','scan_budgets','scan_leaders','selection','selector_checks','bootstrap'],'Materials':['summary','units','candidate','leaders','groups','conditional','front','overlap','purity_floor','transfer','paired','consensus','error_bands','permutation','shap','audit','sensitivity','perturb','limits']}
 for f,files in groups.items():
  with pd.ExcelWriter(f+'.xlsx',engine='openpyxl') as writer:
   for fn in files:
    d=read(fn);d.to_excel(writer,sheet_name=fn,index=False)
    ws=writer.sheets[fn];ws.freeze_panes='B2';ws.auto_filter.ref=ws.dimensions
    for cell in ws[1]:
     cell.font=Font(name='Calibri',size=11,bold=True);cell.border=Border(bottom=Side(style='thin',color='000000'))
     w=d[cell.value].astype(str).str.len().max()
     ws.column_dimensions[cell.column_letter].width=max(len(str(cell.value))+4,min(49,int(w)+2),12)
    ws.row_dimensions[1].height=20
if __name__=='__main__':
 draw(read('benchmark'));book()
