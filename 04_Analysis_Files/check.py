"""Quick checks of the input, stored targets and optional refitted results."""
from pathlib import Path
import sys,numpy as np,pandas as pd
root=Path(__file__).resolve().parent.parent
work=Path(sys.argv[1] if len(sys.argv)>1 else 'work')
def check(ok,name):
 if not ok:raise ValueError('Check failed: '+name)
 print('OK',name)
with np.load(work/'data.npz') as d:
 check(d['x'].shape==(278398,23) and d['y'].shape==(46,278398),'geometry and response dimensions')
 tr,te=d['tr'],d['te']
 check((len(tr),len(te))==(222718,55680) and np.array_equal(np.sort(np.r_[tr,te]),np.arange(278398)),'development split')
 for k,n in [(1,1910),(41,0)]:
  top=lambda a:set(np.argsort(-a,kind='stable')[:2784])
  check(len(top(d['y'][k])&top(d['y'][k+2]))==n,'top 1% overlap for task '+str(k))
 w,v=d['y'][41],d['y'][43]
 check(round(100*(1-w[v>=.9*v.max()].max()/w.max()),1)==53.5,'methane capacity penalty')
for fn in ['benchmark.csv','paired_selection.csv','matched_control.csv']:
 path=work/('results' if fn=='benchmark.csv' else '.')/fn
 reference=pd.read_csv(root/('03_Benchmark' if fn=='benchmark.csv' else '07_Sensitivity/Statistical_Checks')/fn)
 if fn=='benchmark.csv':
  check(len(reference)==1058 and reference.key.nunique()==46 and reference.model.nunique()==23,'benchmark coverage')
 elif fn=='paired_selection.csv':
  check(np.allclose(reference[['vh','ve','XGBoost']].mean(),[19.80,17.80,19.14]),'selection means')
 if path.exists():
  keys=['key','index'] if fn=='benchmark.csv' else (['k','rep'] if fn=='paired_selection.csv' else ['key'])
  order=lambda t:t.sort_values(keys).reset_index(drop=True)
  pd.testing.assert_frame_equal(order(pd.read_csv(path)),order(reference),check_exact=False,rtol=1e-5,atol=1e-7)
  print('Matched refitted results:',fn)
 elif '--full' in sys.argv:raise FileNotFoundError(path)
