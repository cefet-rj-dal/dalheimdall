#!/bin/sh
# Runs the given validations one after another, each with all cores, in ONE
# detached container (survives the terminal / session ending), then summarize.py.
# Logs: results/<method>/run.txt; queue log: results/queue.txt.
# Usage (from the dalheimdall root): sh develop/validation/run_all.sh [methods...]
methods=${*:-eikmeans mcd padd iks greedyks mmqt indid studd}
cores=${CORES:-8}
root=$(cd "$(dirname "$0")/../.." && (pwd -W 2>/dev/null || pwd))
heimdall=${HEIMDALL_ROOT:-$root/../heimdall}
script='
for m in '"$methods"'; do
  mkdir -p develop/validation/results/$m
  echo "$(date) start $m" >> develop/validation/results/queue.txt
  python -u develop/validation/$m/validate_$m.py '"$cores"' > develop/validation/results/$m/run.txt 2>&1
  echo "$(date) end $m exit=$?" >> develop/validation/results/queue.txt
done
python -u develop/validation/summarize.py > develop/validation/results/summary.txt 2>&1
echo "$(date) all done" >> develop/validation/results/queue.txt
'
MSYS_NO_PATHCONV=1 docker run -d --name dalheimdall-validation \
  -v "$root:/work" -v "$heimdall/data-real:/data:ro" \
  -v "$heimdall/development/validation/results:/heimdall_results:ro" \
  -w /work -e PYTHONPATH=/work/src -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
  dalheimdall-examples sh -c "$script"
