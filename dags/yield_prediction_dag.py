"""Run the yield-prediction pipeline locally, one model at a time."""

import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from airflow import DAG
from airflow.operators.python import PythonOperator

from raps_slurm import run_id_path


PROJECT = Path("/opt/airflow/project")
DATASET = Path("/opt/airflow/data")
RUNS = Path("/opt/airflow/runs")
DATA_PYTHON = "/opt/raps/data-venv/bin/python"
ML_PYTHON = "/opt/raps/ml-venv/bin/python"
MODELS = ("linear", "random_forest", "mlp", "cnn_simple", "lstm")


def run_stage(stage, **context):
    run_dir = RUNS / run_id_path(context["dag_run"].run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    dataset = str(run_dir / "dataset.npz")
    models = str(run_dir / "models")
    if stage == "prepare":
        command = [DATA_PYTHON, "-m", "src.raps_pipeline.data",
                   "--dataset-dir", str(DATASET), "--output-dir", str(run_dir)]
    elif stage in MODELS:
        module = "train_cnn" if stage in ("cnn_simple", "lstm") else "train_tabular"
        command = [ML_PYTHON, "-m", f"src.raps_pipeline.{module}",
                   "--dataset", dataset, "--output-dir", models, "--model", stage]
        if stage == "cnn_simple":
            command.extend(["--epochs", os.environ.get("RAPS_CNN_EPOCHS", "100")])
        elif stage == "lstm":
            command.extend(["--epochs", os.environ.get("RAPS_LSTM_EPOCHS", "100")])
        elif stage == "mlp":
            command.extend(["--mlp-epochs", os.environ.get("RAPS_MLP_EPOCHS", "500")])
    elif stage == "compare":
        command = [ML_PYTHON, "-m", "src.raps_pipeline.compare",
                   "--dataset", dataset, "--model-dir", models, "--output-dir", str(run_dir)]
    else:
        raise ValueError(f"Unknown pipeline stage: {stage}")
    print(f"Running {stage}; output: {run_dir}", flush=True)
    subprocess.run(command, cwd=PROJECT, check=True)


with DAG(
    dag_id="raps_yield_prediction",
    description="Local data preparation and grouped model training",
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    default_args={"owner": "raps", "retries": 0},
    tags=["local", "yield-prediction"],
) as dag:
    previous = None
    for stage in ("prepare", *MODELS, "compare"):
        task = PythonOperator(
            task_id=stage, python_callable=run_stage, op_kwargs={"stage": stage},
        )
        if previous is not None:
            previous >> task
        previous = task
