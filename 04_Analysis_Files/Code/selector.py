from base import *
def select(f):
 a,b=folds[f];X=x[a];Y=y[:,a].T
 R=np.corrcoef(rankdata(np.c_[X,Y],axis=0).T)[:23,23:]
 order=np.argsort(-np.nan_to_num(abs(R)),axis=0).T
 Z=np.c_[X,np.ones(len(X)),Y]
 G=Z.T@Z
 err=np.zeros((len(keys),23))
 for _,v in KFold(5,shuffle=True,random_state=44+f).split(X):
  V=Z[v].T@Z[v];T=G-V
  for i,o in enumerate(order):
   for j in range(1,24):
    q=[23,*o[:j]];u=q+[24+i]
    w=np.linalg.solve(T[np.ix_(q,q)]+np.diag([0]+[.001*(len(X)-len(v))]*j),T[q,24+i])
    r=np.r_[w,-1];err[i,j-1]+=r@V[np.ix_(u,u)]@r
 P=[]
 for i,o in enumerate(order):
  q=[23,*o[:err[i].argmin()+1]]
  w=np.linalg.solve(G[np.ix_(q,q)]+np.diag([0]+[.001*len(X)]*(len(q)-1)),G[q,24+i])
  P.append(w[0]+x[b][:,q[1:]]@w[1:])
 np.savez('fit/s%d.npz'%f,order=order,n=err.argmin(1)+1,p=P,rho=R)
 print(f,err.argmin(1)+1)
if __name__=='__main__':
 with Pool(4) as pool:pool.map(select,range(6))
