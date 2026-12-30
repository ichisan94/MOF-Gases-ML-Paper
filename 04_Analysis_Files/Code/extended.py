from evaluate import *
tags=A.index.to_series().str.extract(r'_([a-z]{3})\.sym\.')[0].fillna('').to_numpy()
def test(u):
 p,case=u
 def pred(t,v,r,c=np.arange(23),seed=42):
  return xgb().set_params(random_state=seed).fit(x[np.ix_(t,c)],r[t]).predict(x[np.ix_(v,c)]).astype(float)
 q,w,_,V=y[10*p:10*p+4];R=q-w
 if case=='paired':
  h=np.load(f'fit/F{p}0.npy').astype(float);l=pred(tr,te,R)
  g=np.load(f'fit/F{p}1.npy').astype(float);v=np.load(f'fit/F{p}3.npy').astype(float)
  f=np.median(V[tr]/(w[tr]*x[tr,1]));d=f*x[te,1];raw=h-l
  balanced=np.maximum(0,(g+v/d+raw/2)/2.5);low=np.maximum(0,(h+l-balanced)/2)
  out=[]
  for lab,a,b in [('residual',R,l),('paired',w,raw),('paired_V',V,raw*d),('balanced',w,balanced),('balanced_V',V,balanced*d),('balanced_q',q,balanced+low)]:
   out.append([p,lab,*metric(a[te],b),hits(a[te],b,100),hits(a[te],b,557),sum(b<0),np.corrcoef(h-q[te],l-R[te])[0,1]])
  frame(f'part_{p}_{case}','process route RMSE MAE R2 hits100 hits557 negative error_corr',out)
 else:
  if case in ['pcu','fsc','nbo','pts']:
   t=np.flatnonzero((tags!='')&(tags!=case));b=np.flatnonzero(tags==case)
  elif case in ('10000','50000','100000'):t=np.random.RandomState(42).permutation(tr)[:int(case)];b=te
  else:t=tr;b=te
  c={'pore':[20,21,22],'nodensity':[j for j in range(23) if j!=1],'minimal':[1,4,9,16,20,21]}.get(case,np.arange(23))
  out=[]
  for j,a in [(1,w),(3,V)]:
   h=pred(t,b,a,c)
   out.append([p,j,case,len(t),len(b),*metric(a[b],h),hits(a[b],h,100),hits(a[b],h,int(np.ceil(len(b)*.01)))])
  frame(f'part_{p}_{case}','process response case n_fit n_eval RMSE MAE R2 hits100 hits1pct',out)
 print(u)
if __name__=='__main__':
 cases=['paired','pcu','fsc','nbo','pts','10000','50000','100000','minimal','pore','nodensity']
 with Pool(7) as pool:pool.map(test,[(p,c) for c in cases for p in range(5)],chunksize=1)
 for n,cases1 in [('paired',cases[:1]),('transfer',cases[1:])]:
  files=[f'results/part_{p}_{c}.csv' for c in cases1 for p in range(5)]
  pd.concat([pd.read_csv(f) for f in files]).to_csv('results/'+n+'.csv',index=False)
  for f in files:os.remove(f)
