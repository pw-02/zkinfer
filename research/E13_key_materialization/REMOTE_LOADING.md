# Remote proving-key loading

Run one partitioned workload at a time:
```bash
python -u -m experiments.run_model_key_materialization --workload nano_gpt_2_layers_32_embd
```

The dedicated benchmark workspace and S3 prefix are unchanged. Completed
published keys and prepared circuits are reused. Do not run two instances
for the same workload concurrently. The model benchmark uses unrestricted
S3 downloads only; the lower-level single-circuit worker still supports
bandwidth limits for other experiments.

Each repetition downloads and materializes every unique compiled/settings
identity once, serially, in fresh subprocesses. No proof is generated.
Storage is the sum of unique serialized PK object sizes, excluding VKs,
circuits and SRS. Partition multiplicity is recorded separately.

- storage.csv: exact unique-key storage totals.
- key_measurements.csv: individual key observations.
- summary.csv: one cumulative total per model, representation and repetition.
- model_statistics.csv: mean and sample standard deviation of complete
  repetition totals; missing/failed repetitions suppress the statistics.
  For one repetition the standard deviation is blank.

loading_s = transfer_s + materialize_s. Materialize time includes
deserialization, reconstruction and other materialization overhead.
materialization_other_s is the measured residual, not an independently
timed phase. A negative residual should be investigated rather than
silently clipped. Instrumentation and page-cache probes are excluded
from loading_s. The acquisition_s column is retained as a legacy alias.

Cumulative loading times are not request latency, nor distributed elapsed
time. Do not add these totals to a parallel request's latency. Match
circuit identities, representation, cache conditions and hardware when
comparing with existing proving results.
