set -eu
mkdir -p fit results models scan plots
bash run.sh data.py
bash run.sh selector.py
bash run.sh nested.py
bash run.sh train.py XL
bash run.sh other.py OGTE > tree_search.log
bash run.sh describe.py
bash run.sh extra.py
bash run.sh evaluate.py ORTGEXL
bash run.sh sensitivity.py analyze boot uncertainty
bash run.sh verify.py
bash run.sh plots.py
bash run.sh -c "from base import *;df=pd.read_pickle('x.pkl');pd.DataFrame({'filename':df.index[te]}).to_csv('results/development_ids.csv',index=False)"
bash run.sh detail.py
bash run.sh extended.py
bash run.sh richplots.py
bash run.sh scan.py 6 501234 46
bash run.sh compare.py
bash run.sh crossval.py
bash run.sh epochs.py
bash run.sh audit23.py
bash run.sh visuals.py
bash run.sh pack_models.py

