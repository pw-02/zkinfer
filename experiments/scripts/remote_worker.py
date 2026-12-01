"""SSH-owned remote process and diagnostic collection for existing hosts."""
from __future__ import annotations

import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

# Remote helper owns the worker process group, not arbitrary processes on the host.
# stdin EOF (including SSH disconnect) requests shutdown.
REMOTE_OWNER = r"""
import os, signal, subprocess, sys, threading, time
from pathlib import Path
root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
pidfile = root / ".worker.pid"
fd = os.open(pidfile, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
child = None
stop = threading.Event()
def request_stop(*args):
    stop.set()
def read_stop():
    sys.stdin.buffer.read(1)
    stop.set()
signal.signal(signal.SIGTERM, request_stop)
signal.signal(signal.SIGINT, request_stop)
try:
    child = subprocess.Popen(sys.argv[2:], stdin=subprocess.DEVNULL, start_new_session=True)
    with os.fdopen(fd, "w") as stream:
        stream.write(str(child.pid))
    threading.Thread(target=read_stop, daemon=True).start()
    while child.poll() is None and not stop.wait(.2):
        pass
    if child.poll() is None:
        os.kill(child.pid, signal.SIGINT)
        try:
            child.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
    sys.exit(child.returncode)
finally:
    pidfile.unlink(missing_ok=True)
"""


class RemoteWorker:
    def __init__(self, name, host, ssh, local_root, run_id, config, topology, workload, logger, active_log):
        self.name = name
        self.host = host
        self.logger = logger
        self.active_log = active_log
        self.local_root = Path(local_root)
        self.repo = str(ssh.get("repo_dir") or Path.cwd())
        self.python = str(ssh.get("python") or sys.executable)
        self.user = ssh.get("user")
        self.sync_repo = ssh.get("sync_repo", True)
        if type(self.sync_repo) is not bool:
            raise ValueError("ssh.sync_repo must be a boolean")
        if not self.user or not str(self.user).replace("-", "").replace("_", "").isalnum():
            raise ValueError("Set ssh.user to your EC2 login user")
        if not Path(self.repo).is_absolute() or not Path(self.python).is_absolute():
            raise ValueError("ssh.repo_dir and ssh.python must be absolute paths")
        self.target = f"{self.user}@{host}"
        self.options = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                        "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3"]
        if ssh.get("identity_file"):
            self.options += ["-i", os.path.expanduser(str(ssh.identity_file))]
        self.remote_root = f"{self.repo}/experiments/runs/{run_id}"
        self.run_id = run_id
        self.workload = workload
        self.config = config
        self.topology = topology
        self.proc = None
        self.thread = None

    def ssh_command(self, command):
        return ["ssh", *self.options, self.target, command]

    def check(self, commit):
        if self.sync_repo:
            self.logger.info("Synchronizing %s to commit %s", self.name, commit[:12])
            # Force checkout discards tracked changes and removes untracked files
            # only where they obstruct checkout. Never run a repository-wide clean.
            command = " && ".join([
                f"cd {shlex.quote(self.repo)}",
                "GIT_TERMINAL_PROMPT=0 git fetch origin",
                f"git cat-file -e {shlex.quote(commit + '^{commit}')}",
                f"git checkout --detach --force {shlex.quote(commit)}",
                f'test "$(git rev-parse HEAD)" = {shlex.quote(commit)}',
            ])
            subprocess.run(self.ssh_command(command), check=True, timeout=600)
        command = f"cd {shlex.quote(self.repo)} && test \"$(git rev-parse HEAD)\" = {shlex.quote(commit)} && {shlex.quote(self.python)} -c 'import ezkl, grpc, omegaconf, boto3'"
        subprocess.run(self.ssh_command(command), check=True, timeout=45)

    def stage(self):
        # Transfer the exact selected config files, not the worker's stale copies.
        command = f"mkdir -p {shlex.quote(self.remote_root)}"
        subprocess.run(self.ssh_command(command), check=True, timeout=30)
        for source, name in ((self.config, "experiment.yaml"), (self.topology, "distributed.yaml")):
            # Stream into a quoted path, exclusive creation prevents overwriting a prior run.
            dest = f"{self.remote_root}/{name}"
            with open(source, "rb") as stream:
                subprocess.run(self.ssh_command(f"set -C; cat > {shlex.quote(dest)}"),
                               stdin=stream, check=True, timeout=30)

    def start(self):
        import threading
        args = [self.python, "-u", "-m", "experiments.run_distributed_exp", "worker",
                "--run-id", self.run_id, "--node", self.name,
                "--config", f"{self.remote_root}/experiment.yaml",
                "--topology", f"{self.remote_root}/distributed.yaml"]
        if self.workload:
            args += ["--workload", self.workload]
        command = f"cd {shlex.quote(self.repo)} && " + shlex.join(
            [self.python, "-u", "-c", REMOTE_OWNER, self.remote_root, *args])
        self.proc = subprocess.Popen(self.ssh_command(command), stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, bufsize=1)
        def tee():
            for line in self.proc.stdout:
                output = f"[{self.name}] {line}"
                print(output, end="", flush=True)
                self.active_log.write(output)
        self.thread = threading.Thread(target=tee, daemon=True)
        self.thread.start()

    def returncode(self):
        return None if self.proc is None else self.proc.poll()

    def stop(self):
        if self.proc is None:
            return True
        if self.proc.poll() is None:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
            try:
                self.proc.wait(timeout=75)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
                self.logger.error("Worker %s shutdown unconfirmed; inspect remote host", self.name)
                return False
        if self.thread:
            self.thread.join(timeout=5)
        return self.proc.returncode == 0

    def collect(self):
        # Copy only run-owned logs, diagnostics and config, never the reusable cache.
        # Keep original worker trees separate to preserve retry provenance.
        target = self.local_root / "workers" / self.name
        target.mkdir(parents=True, exist_ok=False)
        command = f"cd {shlex.quote(self.remote_root)} && tar -cf - --exclude='*/tmp' --exclude='.worker.pid' --exclude='.runtime' ."
        # Remote tar contains only files from the run directory. Use Python's safe
        # extraction filter where available; reject links and traversal otherwise.
        import tarfile
        proc = subprocess.Popen(self.ssh_command(command), stdout=subprocess.PIPE)
        try:
            with tarfile.open(fileobj=proc.stdout, mode="r|") as archive:
                for member in archive:
                    destination = (target / member.name).resolve()
                    if not destination.is_relative_to(target.resolve()) or not (member.isfile() or member.isdir()):
                        raise ValueError(f"Unsafe worker archive member: {member.name}")
                    archive.extract(member, target)
            if proc.wait(timeout=30):
                raise RuntimeError(f"Report retrieval failed for {self.name}")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        return target
