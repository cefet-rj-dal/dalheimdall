#!/bin/sh
# Runs one validation script inside the dalheimdall-examples container and keeps
# its output in results/<method>/run.txt.
# Usage (Git Bash, from the dalheimdall root): sh develop/validation/run.sh <method> [args...]
# HEIMDALL_ROOT defaults to ../heimdall; its data-real/ is mounted read-only at /data.
method=$1; shift
root=$(cd "$(dirname "$0")/../.." && (pwd -W 2>/dev/null || pwd))
heimdall=${HEIMDALL_ROOT:-$root/../heimdall}
mkdir -p "$root/develop/validation/results/$method"
MSYS_NO_PATHCONV=1 docker run --rm \
  -v "$root:/work" -v "$heimdall/data-real:/data:ro" \
  -v "$heimdall/development/validation/results:/heimdall_results:ro" \
  -w /work -e PYTHONPATH=/work/src -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
  ${DOCKER_EXTRA:-} dalheimdall-examples python -u "develop/validation/$method/validate_$method.py" "$@" \
  2>&1 | tee "$root/develop/validation/results/$method/run.txt"
