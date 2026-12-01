#!/bin/bash
# Execute every figure notebook in this folder (main figures, supplementary figures, Data files), one after another.
# usage: bash figures/notebooks/run_all.sh [Figure_3 Data_S2 ...]      (default: all 26)
# Output: figures/final/ and figures/final/supp/; the executed notebooks keep their output (figures shown inline).
here=$(cd "$(dirname "$0")" && pwd)
bin=/public/slst/home/wangwl1/MouseModels/.software/miniforge3/envs/mousemodels/bin
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=2
names=("$@")
[ ${#names[@]} -eq 0 ] && names=(Figure_{1..7} Figure_S{1..12} Data_S{1..7})
mkdir -p "$here/logs"
for nb in "${names[@]}"; do
    start=$(date +%s)
    (cd "$here" && timeout 1500 $bin/jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.kernel_name=mousemodels --ExecutePreprocessor.timeout=1500 "$nb.ipynb") \
        > "$here/logs/$nb.log" 2>&1
    echo "$nb exit $? in $(( $(date +%s) - start )) s"
done
