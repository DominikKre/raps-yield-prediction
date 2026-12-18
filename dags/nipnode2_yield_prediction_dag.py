"""Run the yield-prediction pipeline on a remote Slurm node."""

from datetime import datetime, timedelta, timezone

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.sensors.python import PythonSensor

from raps_slurm import job_complete, submit_job


MODELS = ("linear", "random_forest", "mlp", "cnn_simple", "lstm")
STAGES = ("prepare", *MODELS, "compare")


def submit_stage(stage, **context):
    return submit_job(stage, context["dag_run"].run_id)


def wait_for_stage(stage, **context):
    job_id = context["ti"].xcom_pull(task_ids=f"submit_{stage}")
    if job_id is None:
        raise ValueError(f"No Slurm job ID found for {stage}")
    return job_complete(job_id)


with DAG(
    dag_id="nipnode2_yield_prediction",
    description="Submit and monitor yield-prediction jobs on nipnode2 Slurm",
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    default_args={"owner": "raps", "retries": 0},
    tags=["slurm", "yield-prediction"],
) as dag:
    tasks = {}
    for stage in STAGES:
        submit = PythonOperator(
            task_id=f"submit_{stage}", python_callable=submit_stage,
            op_kwargs={"stage": stage},
        )
        wait = PythonSensor(
            task_id=f"wait_{stage}", python_callable=wait_for_stage,
            op_kwargs={"stage": stage}, mode="reschedule", poke_interval=30,
            timeout=timedelta(days=7).total_seconds(),
        )
        submit >> wait
        tasks[stage] = (submit, wait)

    for model in MODELS:
        tasks["prepare"][1] >> tasks[model][0]
        tasks[model][1] >> tasks["compare"][0]
