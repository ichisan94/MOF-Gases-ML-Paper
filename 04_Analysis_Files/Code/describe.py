from base import *
A=pd.read_pickle('x.pkl');ids=A.index.values
N=len(A);K=int(np.ceil(.01*N));D=int(np.ceil(.01*len(te)))
g=pd.util.hash_pandas_object(A[names],index=False)
assert g.nunique()==len(A.drop_duplicates(subset=names))
match=g.iloc[te].isin(g.iloc[tr]).values
np.save('fit/match.npy',match)
def save(l,name):
 pd.DataFrame(l).to_csv('results/'+name+'.csv',index=False)
def nd(a,b):
 o=np.lexsort((-b,-a));z=b[o];best=np.maximum.accumulate(z)
 return o[np.r_[True,z[1:]>best[:-1]]]
if __name__=='__main__':
 dd=[];front=[];over=[];units=[];s=[];rr=[];leaders=[];curves=[];pairs=[]
 R={};F={};J={}
 ranks=rankdata(x[tr],axis=0);r2=rankdata(x[te],axis=0)
 def auc(r,o):
  return (r[o].sum(0)-len(o)*(len(o)+1)/2)/len(o)/(len(r)-len(o))
 for i,k in enumerate(keys):
  p,j=map(int,k);a=y[i];o=top(a,N);R[k]=o;F[k]=np.argsort(o);J[k]=rankdata(a)
  t=top(a[tr],int(np.ceil(.01*len(tr))));d=top(a[te],D)
  u=auc(ranks,t);v=auc(r2,d);m=np.argmax(abs(u-.5));sign=1 if u[m]>=.5 else -1
  for h,n in enumerate(names):
   s.append([k,n,max(u[h],1-u[h]),'high' if u[h]>=.5 else 'low',v[h] if u[h]>=.5 else 1-v[h]])
  h=1 if m!=1 else 20
  lo,hi=np.quantile(x[tr[t],h],[.25,.75]);cut=np.median(x[tr[t],m])
  b=(x[te,h]>=lo)&(x[te,h]<=hi);c=sign*(x[te,m]-cut)>=0
  pairs.append([k,names[h],lo,hi,names[m],sign,cut,(b&c).sum(),(b&c)[d].sum(),(b&~c).sum(),(b&~c)[d].sum()])
  dd.append([k,ps[p],targets[j],sum(a<0),sum(a>1) if j==7 else None,*np.quantile(a,[0,.01,.5,.99,1]),*np.median(x[o[:K]][:,[1,4,15,20,21]],axis=0),names[m],max(u[m],1-u[m]),v[m] if sign>0 else 1-v[m],len(set(d)&set(top(sign*x[te,m],D)))])
  for l,r in enumerate(o[:10]):leaders.append([k,l+1,ids[r],a[r],*x[r,[1,4,20,21]],y[p*10+1,r],y[p*10+3,r]])
  for h in [1,4,15,20,21]:
   for l,r in enumerate(np.array_split(np.argsort(x[:,h],kind='stable'),20)):
    curves.append([k,names[h],l+1,np.median(x[r,h]),*np.quantile(a[r],[.1,.5,.9])])
 for p in range(5):
  q,w,v,u,m,d=y[p*10:p*10+6]
  for j,(a,b) in enumerate([(q,v),(w,u),(q,m),(w,d)]):
   z=a*x[:,1] if j<2 else a
   f=np.median(b[tr][z[tr]!=0]/z[tr][z[tr]!=0]);err=abs(b-z*f)
   units.append([p,j+2,f,*np.quantile(err,[.5,.99,1]),ids[err.argmax()]])
  for r in nd(w,u):front.append([p,ids[r],w[r],u[r],x[r,1],x[r,20],x[r,21]])
 for i,k in enumerate(keys):
  for l in keys[i+1:]:
   if k[0]!=l[0] and k[1]!=l[1]: continue
   over.append([k,l,np.corrcoef(J[k],J[l])[0,1],*[np.sum(F[l][R[k][:n]]<n) for n in [10,100,1392,K,5568,13920]]])
 for z,n,h in [(over,'overlap','a b rho n10 n100 pct0.5 pct1 pct2 pct5'),(units,'units','process response factor median_abs p99_abs max_abs id_max'),(dd,'summary','key process response negatives above_one_purity min p01 median p99 max density gASA POAVAf Di Df best train_auc dev_auc hits557'),(front,'front','process id W V density Di Df'),(leaders,'leaders','key rank id value density gASA Di Df W V'),(s,'auc','key descriptor train_auc direction dev_auc'),(curves,'curves','key descriptor bin middle q10 q50 q90'),(pairs,'pairs','key band low high descriptor sign cut n hits n_other hits_other')]:
  pd.DataFrame(z,columns=h.split()).to_csv('results/'+n+'.csv',index=False)
