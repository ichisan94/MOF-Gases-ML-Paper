from evaluate import *
def analyze():
 rows=[];con=[];alts=[];audit=[];routes=[]
 units=pd.read_csv('results/units.csv')
 for i,k in enumerate(keys):
  p,j=map(int,k)
  a=y[i,te];b=np.load('fit/F'+k+'.npy')
  z=np.load('fit/contrib'+k+'.npz')
  for h,n in enumerate(names):con.append([k,n,z['global_mean'][h],z['tail_mean'][h],z['check']])
  if j in (1,3):
   for m in 'FBMIH':
    r=te if m!='H' else np.flatnonzero(db=='DB0')
    pred=np.load('fit/'+m+k+'.npy')
    rows.append([k,m,len(r),*metric(y[i,r],pred),hits(y[i,r],pred,100),hits(y[i,r],pred,int(np.ceil(.01*len(r))))])
  if j in [2,3,4,5]:
   f=units.query('process==@p and response==@j').factor.iloc[0]
   pred=np.load(f'fit/F{p}{j%2}.npy')*f*(x[te,1] if j<4 else 1)
   for m,e in [('direct',b),('converted',pred)]:
    routes.append([k,m,*metric(a,e),hits(a,e,100),hits(a,e,557)])
  if j>=6:
   r=y[10*p+7];ok=(r>=0)&(r<=1)&(y[10*p+1]>=0)
   l=ok[te];h=np.load('fit/Q'+k+'.npy')
   for m,idx,e in [('raw',np.ones(len(l),bool),b),('raw_on_valid',l,b),('filtered',l,h)]:
    a1=a[idx];e1=e[idx];se=(a1-e1)**2
    audit.append([k,m,ok.sum(),sum(idx),*metric(a1,e1),np.corrcoef(rankdata(a1),rankdata(e1))[0,1],hits(a1,e1,100),se.max()/se.sum(),ids[te[idx][se.argmax()]],sum(~ok[top(y[i],100)])])
 frame('sensitivity','key model n RMSE MAE R2 hits100 hits1pct',rows)
 frame('shap','key descriptor mean tail check',con)
 frame('audit','key model eligible n RMSE MAE R2 rho hits100 worst_share worst_id flagged_full_top100',audit)
 frame('routes','key route RMSE MAE R2 hits100 hits557',routes)
def boot():
 q=y[:,te].T;R=np.random.RandomState(42)
 Z=np.column_stack([(np.load('fit/dev'+m+'.npy').T-q)**2 for m in 'XL'])
 b=[]
 for l in range(50):
  w=np.array([np.bincount(R.randint(len(te),size=len(te)),minlength=len(te)) for _ in range(20)])
  b.extend(np.sqrt((w@Z)/len(te)))
 a,d=np.split(np.array(b),2,axis=1);l,h=np.percentile(d-a,[2.5,97.5],axis=0)
 frame('bootstrap','key L_minus_X low high',list(zip(keys,np.sqrt(Z.mean(0)[46:])-np.sqrt(Z.mean(0)[:46]),l,h)))
def uncertainty():
 rr=[];sol=[];pr=[];np.random.seed(42)
 for p in range(5):
  w,v=y[p*10+1],y[p*10+3];t=top(w,2784)
  base=y[p*10];res=base-w
  for z in [.01,.03,.05,.10]:
   hi=base*(1+z)-res*(1-z);lo=base*(1-z)-res*(1+z)
   ix=np.where(hi>=max(lo))[0];j=np.where(hi*x[:,1]*(1+z)>=max(lo*x[:,1]*(1-z)))[0]
   r=np.union1d(ix,j)
   M=base[r]*(1+np.random.uniform(-z,z,(500,len(r))))-res[r]*(1+np.random.uniform(-z,z,(500,len(r))))
   V=M*x[r,1]*(1+np.random.uniform(-z,z,M.shape))
   for mode,data,ref in [('W',M,w),('V',V,v)]:
    lead=r[data.argmax(1)]
    rr.append([p,mode,z,len(set(lead)),sum(lead==ref.argmax()),ids[ref.argmax()]])
  for frac in [.70,.80,.90,.95,.99,1.]:
   r=np.flatnonzero(v>=frac*v.max());j=r[w[r].argmax()]
   sol.append([p,frac,len(r),ids[j],w[j],v[j],100*(1-w[j]/w.max()),1000/w[j]])
  for j in [1,3]:
   a=y[p*10+j];o=top(a,len(a));c=A.copy()[list(names)];c['value']=a
   gg=c.groupby(list(names),sort=False).value.agg(['min','max','mean','size'])
   code=c.groupby(list(names),sort=False).ngroup().values
   pr.append([p,j,(gg['size']>1).sum(),(gg['max']-gg['min']).max(),len(set(code[o[:10]])&set(top(gg['mean'].values,10))),len(set(code[o[:2784]])&set(top(gg['mean'].values,2784)))])
 frame('perturb','process basis bound distinct retained id',rr)
 frame('limits','process fraction n id W V loss_pct grams_per_mol',sol)
 frame('duplicates','process response repeated_vectors max_range shared10 shared2784',pr)
if __name__=='__main__':
 for f in sys.argv[1:]:globals()[f]()
