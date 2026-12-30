from collections import Counter
from math import isfinite
g={}
with open('upload/geometric_properties.csv') as f:
 h=next(f).strip().split(',')[2:]
 for line in f:
  _,key,geo=line.rstrip().split(',',2)
  assert key.endswith('.cif') and geo.count(',')==len(h)-1
  g[key[:-4]]=geo
assert len(g)==521316
seen={};counts=Counter();bad=Counter()
with open('upload/overall_process.csv') as f,open('MOF_process_geometry.csv','w') as out:
 t=next(f).strip().split(',')[3:]
 headers=['filename','process']+h+t
 out.write(','.join(headers)+'\n')
 for line in f:
  _,key,proc,y=line.rstrip().split(',',3)
  key=key[:-7]
  if key not in g:continue
  mask=seen.get(key,0)
  bit=1<<list(counts.keys()).index(proc) if proc in counts else 1<<len(counts)
  assert not mask&bit
  if not mask:
   for c,v in zip(h[:23],g[key].split(',')):
    if not v or not isfinite(float(v)):bad[c]+=1
  seen[key]=mask|bit
  counts[proc]+=1
  assert y.count(',')==9
  out.write(','.join([key,proc,g[key],y])+'\n')
assert set(seen.values())=={31}
print(counts,len(headers),bad)
with open('MOF_process_geometry.csv') as f:
 assert next(f).strip().split(',')==headers
 assert sum(1 for l in f if l.count(',')==len(headers)-1)==sum(counts.values())
