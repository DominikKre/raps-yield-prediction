#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 4 ]; then
    echo "Usage: raps_slurm_task.sh PROJECT DATASET RUN_DIR STAGE" >&2
    exit 2
fi

project=$1
dataset=$2
run_dir=$3
stage=$4

cd "$project"
if [ "$stage" = prepare ]; then
    python="$project/data-venv/bin/python"
else
    python="$project/ml-venv/bin/python"
fi
if [ ! -x "$python" ]; then
    echo "Missing project Python interpreter: $python" >&2
    exit 1
fi
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export TF_NUM_INTRAOP_THREADS="$OMP_NUM_THREADS"
export TF_NUM_INTEROP_THREADS=1

case "$stage" in
    prepare)
        "$python" -m src.raps_pipeline.data --dataset-dir "$dataset" --output-dir "$run_dir"
        ;;
    linear|random_forest|mlp)
        "$python" -m src.raps_pipeline.train_tabular \
            --dataset "$run_dir/dataset.npz" --output-dir "$run_dir/models" --model "$stage"
        ;;
    cnn_simple|lstm)
        "$python" -m src.raps_pipeline.train_cnn \
            --dataset "$run_dir/dataset.npz" --output-dir "$run_dir/models" --model "$stage"
        ;;
    compare)
        "$python" -m src.raps_pipeline.compare \
            --dataset "$run_dir/dataset.npz" --model-dir "$run_dir/models" --output-dir "$run_dir"
        ;;
    *)
        echo "Unsupported stage: $stage" >&2
        exit 2
        ;;
esac
