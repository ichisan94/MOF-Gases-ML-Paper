from base import *
import xgboost as xb
A=pd.read_pickle('x.pkl');g=pd.util.hash_pandas_object(A[names],index=False)
a=tr[~g.iloc[tr].isin(g.iloc[te]).values]
def run(k):
 i=int(k);p=i//10;j=i%10
 def predict(t,c,m):
  model=xgb().fit(x[np.ix_(t,c)],y[i,t])
  v=x[np.ix_(te,c)];pred=model.predict(v)
  np.save('fit/'+m+k,pred)
  return model,v
 c=np.arange(23)
 model,v=predict(tr,c,'F')
 ix=np.r_[np.random.default_rng(42).choice(len(te),2048,replace=False),top(y[i,te],557)]
 h=model.get_booster().predict(xb.DMatrix(v[ix]),pred_contribs=True)
 err=np.max(abs(h.sum(1)-model.predict(v[ix])))/max(1,abs(h).max())
 np.savez('fit/contrib'+k,global_mean=abs(h[:2048,:-1]).mean(0),tail_mean=abs(h[2048:,:-1]).mean(0),check=err)
 print(k,'shap',err)
 if j in (1,3):
  predict(a,c,'B');predict(np.random.RandomState(42).choice(tr,len(a),replace=False),c,'M')
  predict(tr,np.delete(c,[0,2,8,14]),'I')
  keep=db!='DB0'
  u=np.flatnonzero(keep);b=np.flatnonzero(~keep)
  model=xgb().fit(x[u],y[i,u]);np.save('fit/H'+k,model.predict(x[b]))
 if j>=6:
  r=y[10*p+7];ok=(r>=0)&(r<=1)&(y[10*p+1]>=0)
  predict(tr[ok[tr]],c,'Q')
print('exclusive',len(a))
if __name__=='__main__':
 with Pool(3) as pool:pool.map(run,keys,chunksize=1)
