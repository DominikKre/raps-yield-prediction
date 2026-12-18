"""SSH submission and status checks for RAPS Slurm jobs."""

import hashlib
import os
import re
import shlex
import subprocess


PENDING_STATES = {
    "PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED",
    "RESIZING", "REQUEUED", "REQUEUE_FED", "REQUEUE_HOLD", "SIGNALING",
    "STAGE_OUT",
}
FAILURE_STATES = {
    "BOOT_FAIL", "CANCELLED", "DEADLINE", "FAILED", "NODE_FAIL",
    "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "TIMEOUT",
}
STAGES = {"prepare", "linear", "random_forest", "mlp", "cnn_simple", "lstm", "compare"}


def _required_env(name):
    value = os.environ.get(name)
    if not value:
        raise ValueError(f"{name} must be configured")
    return value


def run_id_path(run_id):
    return "run-" + hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:20]


def ssh_command(arguments):
    host = _required_env("RAPS_SSH_HOST")
    user = _required_env("RAPS_SSH_USER")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", host):
        raise ValueError("Invalid RAPS_SSH_HOST")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", user):
        raise ValueError("Invalid RAPS_SSH_USER")
    port = _required_env("RAPS_SSH_PORT")
    if not port.isdecimal() or not 1 <= int(port) <= 65535:
        raise ValueError("Invalid RAPS_SSH_PORT")
    return [
        "ssh", "-F", "/dev/null", "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=15",
        "-o", "IdentitiesOnly=yes", "-o",
        "UserKnownHostsFile=/opt/airflow/ssh/known_hosts",
        "-i", "/opt/airflow/ssh/id_key.pub", "-p", port,
        f"{user}@{host}", shlex.join(arguments),
    ]


def remote(arguments):
    result = subprocess.run(
        ssh_command(arguments), check=True, capture_output=True, text=True, timeout=60,
    )
    return result.stdout.strip()


def submit_job(stage, run_id):
    if stage not in STAGES:
        raise ValueError(f"Unsupported stage: {stage}")
    project = _required_env("RAPS_PROJECT_DIR")
    dataset = _required_env("RAPS_DATASET_DIR")
    runs = _required_env("RAPS_RUNS_DIR")
    for path in (project, dataset, runs):
        if not path.startswith("/"):
            raise ValueError("RAPS paths must be absolute")
    run_dir = f"{runs.rstrip('/')}/{run_id_path(run_id)}"
    remote(["mkdir", "-p", f"{run_dir}/logs"])
    job_name = f"raps-{stage}-{run_id_path(run_id)[4:16]}"
    args = [
        "sbatch", "--parsable", f"--job-name={job_name}",
        f"--output={run_dir}/logs/{stage}-%j.out",
        f"--error={run_dir}/logs/{stage}-%j.err",
    ]
    cpus = os.environ.get("RAPS_SLURM_CPUS", "1")
    memory = os.environ.get("RAPS_SLURM_MEMORY", "4G")
    time_limit = os.environ.get("RAPS_SLURM_TIME", "04:00:00")
    if not cpus.isdecimal() or int(cpus) < 1:
        raise ValueError("Invalid RAPS_SLURM_CPUS")
    if not re.fullmatch(r"[1-9][0-9]*[KMGTP]?", memory):
        raise ValueError("Invalid RAPS_SLURM_MEMORY")
    if not re.fullmatch(r"[0-9]+:[0-5][0-9]:[0-5][0-9]", time_limit):
        raise ValueError("Invalid RAPS_SLURM_TIME (expected HH:MM:SS)")
    args.extend([f"--cpus-per-task={cpus}", f"--mem={memory}", f"--time={time_limit}"])
    gpu = os.environ.get("RAPS_SLURM_GPU_GRES", "")
    if stage in {"cnn_simple", "lstm"} and gpu:
        if not re.fullmatch(r"gpu(?::[A-Za-z0-9_.-]+)*:[1-9][0-9]*", gpu):
            raise ValueError("Invalid RAPS_SLURM_GPU_GRES")
        args.append(f"--gres={gpu}")
    partition = os.environ.get("RAPS_SLURM_PARTITION")
    if partition:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", partition):
            raise ValueError("Invalid RAPS_SLURM_PARTITION")
        args.append(f"--partition={partition}")
    args.extend([f"{project.rstrip('/')}/scripts/raps_slurm_task.sh", project, dataset, run_dir, stage])
    output = remote(args)
    job_id = output.split(";", 1)[0].strip()
    if not re.fullmatch(r"[0-9]+", job_id):
        raise RuntimeError(f"Unexpected sbatch response: {output!r}; check Slurm before retrying")
    print(f"Submitted {job_name}: Slurm job {job_id}, logs {run_dir}/logs/")
    return job_id


def job_complete(job_id):
    if not re.fullmatch(r"[0-9]+", str(job_id)):
        raise ValueError("Invalid Slurm job ID")
    job_id = str(job_id)
    try:
        queued = remote(["squeue", "--noheader", "--jobs", job_id, "--format=%T"])
    except subprocess.CalledProcessError as error:
        if "invalid job id specified" not in (error.stderr or "").lower():
            raise
        queued = ""
    if queued:
        state = queued.splitlines()[0].strip().split()[0].rstrip("+")
        if state in PENDING_STATES:
            return False
        if state in FAILURE_STATES:
            raise RuntimeError(f"Slurm job {job_id} failed with state {state}")
        if state != "COMPLETED":
            raise RuntimeError(f"Slurm job {job_id} returned unknown queue state {state}")
    accounting = remote([
        "sacct", "--noheader", "--parsable2", "--jobs", job_id,
        "--format=JobIDRaw,State,ExitCode",
    ])
    for line in accounting.splitlines():
        fields = line.strip().split("|")
        if len(fields) >= 3 and fields[0] == job_id:
            state_parts = fields[1].strip().split()
            if not state_parts:
                raise RuntimeError(f"Slurm job {job_id} returned an empty accounting state")
            state = state_parts[0].rstrip("+")
            exit_code = fields[2].strip()
            if state in PENDING_STATES:
                return False
            if state == "COMPLETED" and exit_code == "0:0":
                print(f"Slurm job {job_id} completed successfully")
                return True
            raise RuntimeError(f"Slurm job {job_id}: state={state}, exit_code={exit_code}")
    print(f"Slurm job {job_id} not yet available in accounting")
    return False
