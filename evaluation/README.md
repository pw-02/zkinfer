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
