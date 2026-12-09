#!/bin/sh
# Runs validations one after another in the local virtual env (no Docker).
# Data: $HEIMDALL_DATA (default /home/lucas/validation-data/data-real), rebuilt
# from the reference repositories as the heimdall READMEs describe.
# Usage (from the dalheimdall root): sh develop/validation/run_venv.sh [methods...]
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
methods=${*:-greedyks iks studd padd indid}
cores=${CORES:-10}
export PYTHONPATH="$root/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HEIMDALL_DATA=${HEIMDALL_DATA:-/home/lucas/validation-data/data-real}
export HEIMDALL_RESULTS=${HEIMDALL_RESULTS:-$root/../heimdall/development/validation/results}
py=${PYTHON:-$root/.venv-validation/bin/python}
for m in $methods; do
  mkdir -p develop/validation/results/$m
  echo "$(date) start $m" >> develop/validation/results/queue_venv.txt
  "$py" -u develop/validation/$m/validate_$m.py $cores > develop/validation/results/$m/run.txt 2>&1
  echo "$(date) end $m exit=$?" >> develop/validation/results/queue_venv.txt
done
"$py" -u develop/validation/percentage_error.py > develop/validation/results/percentage_error.txt 2>&1
echo "$(date) all done" >> develop/validation/results/queue_venv.txt
