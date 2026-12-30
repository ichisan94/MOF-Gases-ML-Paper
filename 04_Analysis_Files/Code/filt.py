import glob,pandas as pd
a=pd.concat([pd.read_csv(f) for f in glob.glob('eligible/e*.csv')],ignore_index=True).sort_values(['k','j'])
assert len(a)==184
a.to_csv('analysis/qualified.csv',index=False)
for k,g in a.groupby('k'):
 r=g.iloc[g.rmse.argmin()];h=g.iloc[g.hits.argmax()]
 print(k,r.model,r.rmse,r.hits,h.model,h.hits,r['columns'])
