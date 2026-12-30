from base import *
def check(f):
 a,b=folds[f];X=x[a];Y=y[:,a].T;s=np.load(f'fit/s{f}.npz')
 order=s['order']
 Z=np.c_[X,np.ones(len(X)),Y]
 G=Z.T@Z
 err=np.zeros((2,len(keys),23))
 def penalty(A,q,scale):
  if not scale:return np.diag([0]+[.001*A[23,23]]*(len(q)-1))
  v=A.diagonal()[q]-A[q,23]**2/A[23,23];v[v<=0]=A[23,23];v[0]=0;return np.diag(.001*v)
 for u,v in KFold(5,shuffle=True,random_state=44+f).split(X):
  V=Z[v].T@Z[v];T=G-V
  R=np.corrcoef(rankdata(np.c_[X[u],Y[u]],axis=0).T)[:23,23:]
  for m,oo in enumerate([order,np.argsort(-np.nan_to_num(abs(R)),axis=0).T]):
   for i,o in enumerate(oo):
    for j in range(1,24):
     q=[23,*o[:j]];h=q+[24+i]
     w=np.linalg.solve(T[np.ix_(q,q)]+penalty(T,q,m==0),T[q,24+i])
     r=np.r_[w,-1];err[m,i,j-1]+=r@V[np.ix_(h,h)]@r
 rows=[]
 for i,o in enumerate(order):
  for m in range(2):
   q=[23,*o[:err[m,i].argmin()+1]]
   w=np.linalg.solve(G[np.ix_(q,q)]+penalty(G,q,m==0),G[q,24+i])
   e=w[0]+x[b][:,q[1:]]@w[1:]-y[i,b]
   rows.append([keys[i],f,['scaled','nested'][m],len(q)-1,len(b),np.sum(e**2)])
 print(f)
 return rows
if __name__=='__main__':
 with Pool(2) as pool:rs=pool.map(check,range(6))
 pd.DataFrame(sum(rs,[]),columns=['key','fold','method','n_inputs','n','SSE']).to_csv('results/selector_checks.csv',index=False)
