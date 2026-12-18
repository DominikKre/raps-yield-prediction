import unittest
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

try:
    from dags import nipnode2_yield_prediction_dag as remote_dag
    from dags import yield_prediction_dag as local_dag
except ModuleNotFoundError as error:
    if error.name not in {"airflow", "raps_slurm"}:
        raise
    remote_dag = None
    local_dag = None


@unittest.skipIf(remote_dag is None, "Requires Airflow and the DAGs directory on PYTHONPATH")
class RemoteDagTests(unittest.TestCase):
    def test_wait_uses_the_matching_submitted_job(self):
        task_instance = Mock()
        task_instance.xcom_pull.return_value = "123"
        with patch.object(remote_dag, "job_complete", return_value=True) as check:
            self.assertTrue(remote_dag.wait_for_stage("linear", ti=task_instance))
        task_instance.xcom_pull.assert_called_once_with(task_ids="submit_linear")
        check.assert_called_once_with("123")

    def test_wait_requires_a_job_id(self):
        task_instance = Mock()
        task_instance.xcom_pull.return_value = None
        with self.assertRaisesRegex(ValueError, "No Slurm job ID"):
            remote_dag.wait_for_stage("prepare", ti=task_instance)

    def test_models_run_after_preparation_and_comparison_waits_for_all(self):
        dag = remote_dag.dag
        self.assertIn("lstm", remote_dag.STAGES)
        self.assertNotIn("cnn_deep", remote_dag.STAGES)
        for stage in remote_dag.STAGES:
            submit = dag.get_task(f"submit_{stage}")
            wait = dag.get_task(f"wait_{stage}")
            self.assertEqual(submit.downstream_task_ids, {wait.task_id})
            self.assertEqual(wait.upstream_task_ids, {submit.task_id})

        model_submits = {f"submit_{model}" for model in remote_dag.MODELS}
        model_waits = {f"wait_{model}" for model in remote_dag.MODELS}
        self.assertEqual(dag.get_task("wait_prepare").downstream_task_ids, model_submits)
        self.assertEqual(dag.get_task("submit_compare").upstream_task_ids, model_waits)
        self.assertEqual(dag.get_task("submit_compare").trigger_rule, "all_success")
        for model in remote_dag.MODELS:
            self.assertEqual(dag.get_task(f"submit_{model}").upstream_task_ids, {"wait_prepare"})
            self.assertEqual(dag.get_task(f"wait_{model}").downstream_task_ids, {"submit_compare"})

    def test_local_lstm_stage_dispatches_sequence_trainer(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(local_dag, "RUNS", Path(directory)), patch.object(
                local_dag.subprocess, "run"
            ) as run, patch.dict("os.environ", {"RAPS_LSTM_EPOCHS": "7"}):
                local_dag.run_stage("lstm", dag_run=Mock(run_id="manual__lstm"))
            command = run.call_args.args[0]
            self.assertIn("src.raps_pipeline.train_cnn", command)
            self.assertEqual(command[command.index("--model") + 1], "lstm")
            self.assertEqual(command[command.index("--epochs") + 1], "7")
            self.assertNotIn("cnn_deep", local_dag.MODELS)
