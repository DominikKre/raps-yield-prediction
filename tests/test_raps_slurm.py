import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dags.raps_slurm import job_complete, run_id_path, ssh_command, submit_job


ENV = {
    "RAPS_PROJECT_DIR": "/project dir",
    "RAPS_DATASET_DIR": "/project dir/dataset",
    "RAPS_RUNS_DIR": "/project dir/runs",
}


class SlurmTests(unittest.TestCase):
    def test_ssh_uses_public_identity_with_agent(self):
        with patch.dict(os.environ, {"RAPS_SSH_HOST": "raps.example", "RAPS_SSH_USER": "user", "RAPS_SSH_PORT": "22"}):
            command = ssh_command(["squeue"])
        self.assertIn("/opt/airflow/ssh/id_key.pub", command)
        self.assertIn("IdentitiesOnly=yes", command)

    def test_wrapper_selects_data_and_ml_interpreters(self):
        wrapper = Path(__file__).resolve().parents[1] / "scripts" / "raps_slurm_task.sh"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("data-venv", "ml-venv"):
                interpreter = root / name / "bin" / "python"
                interpreter.parent.mkdir(parents=True)
                interpreter.write_text(f"#!/bin/sh\nprintf '%s\\n' {name}\n")
                interpreter.chmod(0o755)
            for stage, expected in (("prepare", "data-venv"), ("linear", "ml-venv"), ("lstm", "ml-venv")):
                result = subprocess.run(
                    ["bash", str(wrapper), str(root), str(root), str(root), stage],
                    check=True, capture_output=True, text=True,
                )
                self.assertEqual(result.stdout.strip(), expected)

    def test_lstm_requests_gpu_when_configured(self):
        with patch.dict(os.environ, {**ENV, "RAPS_SLURM_GPU_GRES": "gpu:1"}), patch(
            "dags.raps_slurm.remote", side_effect=["", "123"]
        ) as remote:
            self.assertEqual(submit_job("lstm", "manual__1"), "123")
            self.assertIn("--gres=gpu:1", remote.call_args_list[1].args[0])

    def test_submit_keeps_paths_as_arguments_and_returns_job_id(self):
        with patch.dict(os.environ, ENV), patch("dags.raps_slurm.remote", side_effect=["", "123;cluster"]) as remote:
            self.assertEqual(submit_job("prepare", "manual__1"), "123")
            self.assertEqual(remote.call_count, 2)
            args = remote.call_args_list[1].args[0]
            self.assertEqual(args[-4:], ["/project dir", "/project dir/dataset",
                                         "/project dir/runs/" + run_id_path("manual__1"), "prepare"])

    def test_uncertain_submission_is_not_retried(self):
        with patch.dict(os.environ, ENV), patch(
            "dags.raps_slurm.remote",
            side_effect=["", subprocess.TimeoutExpired("ssh", 60)],
        ) as remote:
            with self.assertRaises(subprocess.TimeoutExpired):
                submit_job("prepare", "manual__1")
            self.assertEqual(remote.call_count, 2)

    def test_pending_completed_and_failed_jobs(self):
        with patch("dags.raps_slurm.remote", side_effect=["RUNNING"]):
            self.assertFalse(job_complete("123"))
        with patch("dags.raps_slurm.remote", side_effect=["", "123|COMPLETED|0:0\n123.batch|COMPLETED|0:0"]):
            self.assertTrue(job_complete("123"))
        with patch("dags.raps_slurm.remote", side_effect=["", "123|COMPLETED|1:0"]):
            with self.assertRaisesRegex(RuntimeError, "exit_code=1:0"):
                job_complete("123")
        with patch("dags.raps_slurm.remote", side_effect=["", ""]):
            self.assertFalse(job_complete("123"))

    def test_expired_squeue_job_uses_accounting_but_ssh_errors_fail(self):
        error = subprocess.CalledProcessError(1, "ssh", stderr="slurm_load_jobs error: Invalid job id specified")
        with patch("dags.raps_slurm.remote", side_effect=[error, "123|COMPLETED|0:0"]):
            self.assertTrue(job_complete("123"))
        with patch("dags.raps_slurm.remote", side_effect=subprocess.CalledProcessError(255, "ssh", stderr="connection failed")):
            with self.assertRaises(subprocess.CalledProcessError):
                job_complete("123")


if __name__ == "__main__":
    unittest.main()
