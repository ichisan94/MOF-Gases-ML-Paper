set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p analysis
test -f data.npz || python data.py
python matched_fits.py
python eligible.py
python filt.py
python capacity_audit.py
python summarize.py
python stats.py
python charts.py
python figures.py
python control.py
python redraw.py
python selection_check.py
