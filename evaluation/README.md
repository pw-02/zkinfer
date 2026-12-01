# Paper evaluation

Separate from development experiments and characterization. Run from repository root
with the existing runtime environment and evaluation/requirements.txt installed.

## Implemented
System profiles, independent defaults, serving/scalability campaign expansion, dry-run
JSON snapshots, EC2 lifecycle and SSM primitives. No existing runtime or experiment
files are changed.

```bash
python -m evaluation.run --campaign serving --system ezkl_parallel --workload nano_gpt_2_layers_32_embd --nodes 2 --bursts 1 2 --repeats 1 --dry-run --output evaluation/runs/pilot.json
```

Concurrency=1 and 16 threads are provisional defaults for a 16-vCPU node, not tuned
baseline settings. Campaign tuning maps system -> workload -> runtime overrides.
Do not interpret blocked configurations as runnable or provisional settings as final.
Full keys for baselines, compact keys for ZkServe. Verification policy is not yet
independently selectable. The block profile is explicitly blocked, not a substitute
operator partition.

## Next steps (before paid execution)
1. Test planner in the project environment. Confirm cache identity distinguishes PK representations.
2. Validate remote storage: canonical runtime defaults currently specify local request paths,
   while coordinator validation references storage.backend and storage.s3_bucket. Reconcile
   configuration and confirm cross-host request transport, artifact cache reuse, and report collection.
3. Add server-side proof-completion timestamp independent of verification; existing submit_batch.py
   polls terminal request state and is not a proving-only latency measurement.
4. Create AMI with the pinned EZKL wheel, Python environment, SSM agent and AWS CLI. Fill
   aws.local.yaml (copy aws.yaml), validate IAM, private networking and S3 permissions.
5. Wire the lifecycle helpers to a one-coordinator/one-worker smoke test. Add SSM readiness,
   deployment of pinned source, per-trial state reset, artifact pre-generation, report uploads,
   timeout and cleanup. Install an independent tag-based expiry reaper before campaigns;
   ExpiresAt tags alone do not terminate instances. Ledger records IDs for manual recovery.
6. Run EZKL and EZKL (Parallel) on one workload, tune concurrency and threads independently,
   then expand to four nodes and four workloads. Explicitly report infeasible monolithic runs.
7. Implement block partitioning and offline selection, then ZkServe admission and verification
   pipeline validation. Add remaining campaigns and analysis/plotting based on measured reports.

The CLI refuses paid execution until integration is complete. AWS helpers are untested
against live AWS. Do not launch a campaign with them yet. No AWS resources are created
by dry-run. Keep reusable artifact storage independent of campaign IDs. Save per-trial
resolved config, commit, AMI, instance metadata, logs, request/job reports and metrics.

## S3 runtime smoke test

Use identical SRS files on both hosts, the same checkout and EZKL build. Set
storage.backend=s3 storage.s3_bucket=YOUR_BUCKET storage.s3_prefix='' and
proving.key_representation=compact on both processes. Use the coordinator's
private address for coordinator.host. Each machine uses cache.path=storage/cache, with the same relative layout in S3. Run a small workload first.
Bundles use canonical filenames; a temporary S3 publication lock serializes writers and metadata is committed last. Old object references are still readable. A stale publication lock requires manual recovery after confirming the publisher has stopped. Do not manually
sync over a live remote cache. Collect worker profiling directories separately
before running collect_reports. The campaign runner remains gated pending
end-to-end validation. SRS files must be provisioned separately.

`cache.persist_downloads: false` is the default for S3-backed experiments. Existing local cache hits are still used; remote hits and newly generated artifacts are temporary. Set `true` to retain downloads and new artifacts in the mirrored local cache.

## Manual distributed experiment launcher

Run on already-provisioned hosts from the repository root with the same checkout,
EZKL build, SRS and Conda environment. Edit `experiments/config/distributed.yaml`
with the private coordinator/worker addresses and S3 bucket. Use the same
`experiments/config/config.yaml` (or --config path) and topology on all hosts.
Choose a fresh common run ID for every experiment.

```bash
# Coordinator terminal
python -m experiments.run_distributed_exp coordinator --run-id pilot-01

# Worker terminal (on the corresponding EC2 instance)
python -m experiments.run_distributed_exp worker --run-id pilot-01 --node prover-1

# Separate coordinator terminal, after worker startup
python -m experiments.run_distributed_exp submit --run-id pilot-01
```

Add --dry-run to inspect resolved runtime settings without starting anything.
Use Ctrl-C on workers after completion, then stop the coordinator. Each host
writes under experiments/runs/pilot-01 in its own checkout. Copy worker logs
and request artifact directories to the coordinator before running the collect
role there. For retries across workers, use the coordinator's job_report.csv
node_id to identify the accepted job directory; preserve other attempts separately.
Do not overwrite accepted job artifacts with a stale attempt. The manual launcher
does not provision instances, start remote processes, synchronize reports, or
delete S3 request artifacts. Those steps are deliberately separate for the first
cross-host smoke test. gRPC is unauthenticated: allow port 50051 only from trusted
private hosts. No worker inbound gRPC port is needed.

## Single-command distributed execution

From the coordinator, configure `ssh.user` and optional `ssh.repo_dir`,
`ssh.python`, `ssh.identity_file` in distributed.yaml. Defaults for repo and
Python are the coordinator's current checkout and active environment paths.
SSH must be non-interactive with verified host keys (test ssh manually first).
Workers must already be running with the same Git commit, EZKL and SRS. Allow
SSH from the coordinator to workers and gRPC from workers to coordinator.

```bash
conda activate zk
python -m experiments.run_distributed_exp --config experiments/config/config.yaml --topology experiments/config/distributed.yaml --dry-run
python -m experiments.run_distributed_exp --config experiments/config/config.yaml --topology experiments/config/distributed.yaml
```

The default role is now run; manual roles remain available. The coordinator
starts local runtime and SSH-owned workers, stages exact configs, submits one
workload, waits for reports, stops processes, retrieves worker logs/artifacts,
merges canonical job directories and runs phase collection. Raw worker copies
are retained in workers/<node_id>. Successful runs honor output.keep_proofs
for S3 request cleanup. Failed runs retain diagnostics. No EC2 lifecycle calls
are made. SSH disconnection requests worker shutdown; if shutdown is unconfirmed,
inspect the worker manually. The launcher checks TCP reachability, not a distinct
worker registration RPC. Live cross-host execution has not yet been validated.

### Worker repository synchronization

`ssh.sync_repo: true` (default) fetches origin and force-checks out the exact
coordinator commit on each worker in detached HEAD before runtime startup.
This intentionally discards worker tracked modifications and untracked/ignored
files or directories obstructing checkout. It does not run git clean, delete
unrelated caches or reinstall dependencies. Tracked cache or report files are
subject to normal checkout changes. Keep important worker data outside paths
tracked by Git. Workers need noninteractive GitHub access and the coordinator
commit must be available from origin. Set false for check-only behavior.
Run this only on dedicated, idle workers; do not share a checkout with another
active experiment. Git fetch or checkout failures not resolved by force
checkout abort the launch rather than deleting arbitrary files.

Automatic distributed runs now wait for every configured worker's first successful scheduler poll (recorded in the fresh coordinator state database). TCP connectivity alone is no longer sufficient. A worker heartbeat timeout invalidates its readiness; early process exit or missing workers abort before submission. Default startup wait is 120 seconds, adjustable with `--worker-ready-timeout`. This excludes runtime startup from measured request latency without changing request timing definitions.

### Concurrent distributed requests and admission ablation

Set `requests.concurrency` in `experiments/config/config.yaml` (default 1). The automatic distributed launcher submits one finite burst of that many independent requests using the configured model and input, waits for all accepted requests to finish, and collects per-request reports. Keep the preparation queue large enough for the burst (workers + max_pending >= concurrency). This is not a sustained arrival-rate benchmark. Failed bursts retain S3 artifacts and report the failure; successful throughput is intentionally blank for incomplete bursts. `burst_report.csv` uses coordinator timestamps, with proof delivery defined as the last successful proof job completion and verification-inclusive latency reported separately. P95 uses nearest rank and needs repeated observations.

For admission ablation, keep model, partitioning, key representation, cache state, scheduler and thread budget fixed. Existing scheduling.max_jobs_per_prover and scheduling.memory_admission support Static-1/2/4 (disabled) and Dynamic (4, whole_job or stage). Use whole_job for a peak-memory admission comparison and ensure compatible resource history is populated and enabled if required. The baseline still has the supervisor's common free-memory safety guard. Do not equate a configured cap with observed simultaneous jobs. Do not change config on a running experiment.

### Profile-derived static admission

The experiment-facing cap is now `scheduling.max_jobs_per_prover`; older experiment files using `max_concurrent_jobs` remain accepted. The internal runtime and resolved run snapshots retain the old name. Conflicting values are rejected.

After a successful isolated profiling run, use:

```bash
python -m experiments.scripts.estimate_concurrency --run experiments/runs/<run-id> --memory-gib 64
````

Use actual reported RAM (not nominal EC2 capacity), and optionally supply several matching cold/warm runs to capture key generation and cache-hit paths. The estimate is floor((RAM - reserve)/(maximum sampled process-tree RSS * (1 + margin))). The reserve defaults to the saved run setting; margin defaults to 0.1. Missing job measurements and incomplete/failed profiles are rejected. No config is changed automatically. Sampled RSS is not a hard peak bound and does not include all supervisor/transfer overhead; validate under load and control CPU threads. Keep the resulting cap fixed when varying request concurrency. A zero cap means the workload does not fit the chosen budget.

### Verification-free benchmarking

Verification remains enabled by default. Set `verification.enabled: false` in the experiment YAML to skip coordinator-side proof and split-chain verification. Successful proof jobs still complete normally; the request is explicitly unverified (`verification_status=skipped`, `valid=null`, zero verification time). Failed preparation or proof jobs still fail the request. Do not treat these results as cryptographically validated. Keep verification settings identical across performance comparisons. If later verification is needed, retain proof artifacts with `output.keep_proofs: true`.

### Shared SRS parameters

Provision identical SRS files on the coordinator and all provers before distributed experiments. Independently generated local SRS files are not interchangeable, even for the same logrows. S3 key cache entries retain their SRS SHA-256 binding: a compatible existing representation slot is reused; if its SRS differs, a separate `srs-<sha256>` slot under that representation is used. Existing objects are not overwritten or deleted. The first run with a different canonical SRS may regenerate keys; subsequent compatible runs should reuse them. Do not change SRS files while experiments are active. Locally generated SRS is for benchmarking, not a production trusted setup.
