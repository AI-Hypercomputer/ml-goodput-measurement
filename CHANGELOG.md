# Changelog

<!--

Changelog follow the https://keepachangelog.com/ standard (at least the headers)

This allows:

* auto-parsing release notes during the automated releases from github-action:
  https://github.com/marketplace/actions/pypi-github-auto-release
* Have clickable headers in the rendered markdown

To release a new version (e.g. from `1.0.0` -> `2.0.0`):

* Create a new `# [0.0.1] - YYYY-MM-DD` header and add the current
  `[Unreleased]` notes.
* At the end of the file:
  * Define the new link url:
  `[0.0.1]: https://github.com/AI-Hypercomputer/ml-goodput-measurement/compare/v1.0.0...v2.0.0`
  * Update the `[Unreleased]` url: `v1.0.0...HEAD` -> `v2.0.0...HEAD`

-->

## [Unreleased]

### Fixed

* `stop_goodput_uploader()`, `stop_step_deviation_uploader()` and
  `stop_rolling_window_goodput_uploader()` no longer hang when the uploader
  process survives SIGTERM. The uploader is forked from the workload and
  inherits its SIGTERM handler, such as the one JAX's preemption service
  installs, so `terminate()` could leave it running and the unbounded `join()`
  after it blocked shutdown. The uploaders now restore SIGTERM's default action,
  and a stop that still finds the process alive after a bounded wait sends
  SIGKILL.

## [0.3.0] - 2026-12-03

### Added

* Goodput timeline and cross-run comparison tool,
  `python -m ml_goodput_measurement.timeline`: renders a workload's goodput
  logs as an HTML timeline with its recovery breakdown, and compares workloads
  side by side. Install it with `pip install "ml-goodput-measurement[timeline]"`
  and see `ml_goodput_measurement/timeline/README.md`.
* `GoodputRecorder.record_checkpoint_save_stats(...)` and
  `record_checkpoint_restore_stats(...)`: public methods that write the same
  checkpoint entries Orbax writes, so non-Orbax checkpointers (for example
  PyTorch Distributed Checkpoint) can report
  `UNPRODUCTIVE_CHECKPOINT_SAVE_TIME` / `UNPRODUCTIVE_CHECKPOINT_RESTORE_TIME`.
  They replace the no-op `record_checkpoint_progress` stub.
* Accelerator type labels for A4, A4X, A4X Max, and A5X GPU machine types.

### Changed

* Requires Python 3.10 or newer (`requires-python = ">=3.10"`); the Python 3.8
  and 3.9 classifiers are removed. The library already uses `X | None`
  (PEP 604) annotations in function signatures, so it could not be imported on
  Python 3.8 or 3.9.

### Deprecated

* `GoodputMonitor.start_step_deviation_uploader()`: `start_goodput_uploader()`
  already uploads the step time deviation and the ideal step time to Google
  Cloud Monitoring, and running both writes two different values to
  `workload/performance`. Calling it now emits a `DeprecationWarning` and logs
  a warning.

### Removed

* `GoodputRecorder.record_checkpoint_progress()`, a no-op stub. Calls to it now
  raise `AttributeError`; record checkpoints with `record_checkpoint_save_stats`
  instead.

### Fixed

* The step deviation uploader keeps its own cache in
  `{cache_dir}/step_deviation`. It shared the goodput uploader's cache, which
  then held every entry twice, and the calculator counted the repeated steps as
  disruptions.
* The final flush's wait for the job end entry passes
  `configured_ideal_step_time` to its queries.
* Interval (rolling-window) queries read late-visible entries with the same
  overlap window and `insertId` de-duplication as cumulative queries, and keep
  the window's entries in chronological order however the window was read.

## [0.2.5] - 2026-11-12

### Fixed

* The monitor no longer freezes after a job restarts on the same host: a cache
  left by an earlier process is resumed from its local cursor, and a cached
  timeline without a usable cursor is read again instead of never fetching new
  entries. This was the remaining cause of the Goodput drop after a JobSet
  restart that 0.2.4 claimed to fix.
* Cloud Logging entries that become visible after the read cursor passed their
  timestamp are read now (overlap window with `insertId` de-duplication; see
  `read_overlap_seconds` and `read_lag_seconds`), so live Goodput is no longer
  inflated by skipped checkpoint or badput entries.
* A checkpoint restore that runs inside a training-preparation interval is
  counted once; repeated restores of the same step are separate intervals.
* `PROGRAM_STARTUP` charges every anomalous step in the startup window, not
  only the slowest one.
* Custom badput events (such as evaluation) inside a step no longer inflate
  that step's time in the step deviation and ideal step time.

### Added

* `StepClock`: training-step boundaries from accelerator completion events for
  asynchronous backends (PyTorch on TPU or GPU), with host-time fallback.
* `GoodputRecorder.flush(timeout_s=...)` and
  `GoodputMonitor(wait_for_job_end_seconds=...)`, so the final flush can wait,
  bounded, for the `job_end_time` entry and credit the last step.
* `GoodputCalculator(min_step_time=...)`, forwarded by `GoodputMonitor`, so
  workloads with sub-second steps get an ideal step time and step deviation;
  `configured_ideal_step_time` is forwarded to the calculator.
* Goodput computation is linear in the number of steps (custom badput lookup
  indexed by start time).

## [0.2.4] - 2026-11-09

### Fixed

* Elastic and checkpoint calculation edge cases: in-process elastic restarts
  are detected without `job_start_time`; checkpoint restore time inside
  `ELASTIC_REINITIALIZATION` is not double counted; synchronous checkpoint save
  time is deducted per step before `PROGRAM_STARTUP`; a post-restart segment
  with a single completed step falls back to historical step times; `None`
  checkpoint durations no longer fail the query. Fixes the
  "Productive training time is invalid" error after a JobSet restart (the
  Goodput drop after the restart is fixed in 0.2.5).
* Elastic restart detection during jump-forward rollbacks and sequential
  restarts.

### Changed

* `PROGRAM_STARTUP` detection covers the first steps of a segment, so
  compilation that lands on a later step (asynchronous dispatch) is attributed
  to startup instead of inflating the baseline step time.
* Custom badput events inside the last step window are deducted from Goodput
  and reported in the `CUSTOM_BADPUT_EVENTS` breakdown.

## [0.2.3] - 2026-08-14

### Added

* Performance, quota, and timeout improvements for Cloud Logging queries.
* Configurable log retention query window.

## [0.2.2] - 2026-08-06

### Added

* Enable GCM upload for slice efficiency metrics.
* Optimize final Goodput flush during shutdown (`skip_final_flush` enhancements).
* Support for PW elasticity badput tracking.

## [0.2.0] - 2026-06-12

### Changed

* `_CloudLogger.write_cloud_logging_entry` is now asynchronous. Writes
  are dispatched through `google.cloud.logging.handlers.CloudLoggingHandler`
  (default transport `BackgroundThreadTransport`) instead of calling
  `Logger.log_struct` synchronously, eliminating the ~50–150 ms gRPC
  RTT per call on the per-step critical path. Multiple entries are
  batched into a single `write_entries` RPC.

  Reads following a write may see up to `background_max_latency_s`
  (2 s default) of staleness — negligible for goodput aggregates over
  minutes of training, and `GoodputMonitor`'s subprocess pattern is
  unaffected. Call `GoodputRecorder.flush()` for a strict fence.

  Commit errors are now logged by `google.cloud.logging`'s logger
  instead of raised inline.

### Added

* **Elastic Goodput Monitoring**: Support for elastic training jobs (autoscaling).
  * `ElasticGoodputRecorder` to record slice counts and wait/reinit events.
  * `ElasticGoodputCalculator` to compute elastic badput buckets (`ELASTIC_SLICE_DOWN`, `ELASTIC_SCALE_UP`, `ELASTIC_REINITIALIZATION`) and slice efficiency.
  * `ElasticGoodputMonitor` (as subprocess) to upload these metrics.
* `GoodputMonitor` and `stop_goodput_uploader` now support `skip_final_flush` to avoid blocking job exit.
* `GCPOptions` now supports `cluster_name` to attach to GCM metrics.
* `GoodputRecorder.flush()`: block until pending async writes have
  committed. For strict read-after-write fencing.
* `GoodputRecorder(..., background_grace_period_s=, background_batch_size=,
  background_max_latency_s=)`: tuning knobs forwarded to
  `BackgroundThreadTransport`. Defaults: 5 s / 100 entries / 2 s.

## [0.0.16] - 2026-01-10

* Add Exclusion API post-processing support & example offline scripts.
* Speed up Cloud Logging read latencies.

## [0.0.15] - 2025-09-09

* Refactor the GoodputMonitor to use multiprocessing instead of multithreading.
* Add more context with structured logging for metric uploads to GCM Monitoring.

## [0.0.14] - 2025-07-29

* Handle non-fatal internal errors, log warnings & continue.

## [0.0.13] - 2025-07-25

* Fix occasional gaps in cumulative Goodput Monitor dashboard.

## [0.0.12] - 2025-06-25

* Support monitoring disruption badput due to infrastructure recovery.
* Support monitoring ideal step time.
* Code clean up and bug fixes.

## [0.0.11] - 2025-06-06

* Support for monitoring performance degradations.
* Support for monitoring rolling window Goodput.
* Force upload of final metrics and safe exit.

## [0.0.10] - 2025-04-28

* Support for custom badput events which are synchronous and training-overlapped.
* Handling of edge case caching scenario.

## [0.0.9] - SKIPPED

* Used for external testing. Please upgrade to 0.0.10.

## [0.0.8] - 2025-04-03

* Fix computation of ideal step time when step_times is empty.

## [0.0.7] - 2025-03-24

* Cache updates to Other/Unknown Badput.
* Exclude monitoring asynchronous Badput types in GCM.
* Total and last step updates with hidden events.
* Interval Query Monitoring in GCM.

## [0.0.6] - 2025-03-17

* Updates to data loading Badput buckets (Separated into Async & Sync).
* Short term fix to Pathways SuspendResume anomalous step time detection.
* Updates to account for Pathways Elastic Training.
* Automatic asynchronous upload of goodput, badput and step time deviation metrics to GCM.

## [0.0.5] - 2025-02-03

* Goodput Cache and library improvements.
* Query and Monitor API support for checkpoint save and restore.
* Interval Query API support.
* Query and Monitor API support for step time deviation.

## [0.0.4] - 2024-09-13

* Add Badput breakdown to GoodputMonitor.
* Add Checkpoint Badput Calculator backend.
* Return last recorded step from Goodput query API.
* Bug Fixes
  * Fix a potential race-condition with Tensorboard write to GCS.
  * Fix zero job time issue on long running jobs

## [0.0.3] - 2024-05-28

* Compute and discount Badput from first step after start or restart.
* Compute and discount Badput due to anomalous step times (Pathways only).
* Badput recording APIs
* Some Badput computation APIs (TPU initialization , training preparation, data loading, program startup)
* Goodput monitoring API to asynchronously query and upload Goodput to Tensorboard.
* Bug Fixes
  * Fix Goodput calculation with disruptions
  * Fix some Cloud Logging latency and batching issues.

## [0.0.2] - 2024-02-29

* Bug Fixes
  * Fixes a typing mismatch in total step time calculation.
* Code and documentation cleanup

## [0.0.1] - 2024-02-26

* Initial release of ML Goodput Measurement PyPi package
* Feature: Contains the Goodput module which allows logging and retrieval of training job's overall productive Goodput

[Unreleased]: https://github.com/AI-Hypercomputer/ml-goodput-measurement/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/AI-Hypercomputer/ml-goodput-measurement/compare/v0.2.5...v0.3.0
[0.2.5]: https://github.com/AI-Hypercomputer/ml-goodput-measurement/compare/v0.2.4...v0.2.5
[0.2.4]: https://github.com/AI-Hypercomputer/ml-goodput-measurement/compare/v0.2.3...v0.2.4
[0.2.3]: https://github.com/AI-Hypercomputer/ml-goodput-measurement/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/AI-Hypercomputer/ml-goodput-measurement/compare/v0.2.0...v0.2.2
[0.2.0]: https://github.com/AI-Hypercomputer/ml-goodput-measurement/compare/v0.0.16...v0.2.0
[0.0.16]: https://github.com/AI-Hypercomputer/ml-goodput-measurement/compare/v0.0.15...v0.0.16
[0.0.15]: https://github.com/AI-Hypercomputer/ml-goodput-measurement/compare/v0.0.14...v0.0.15
[0.0.14]: https://github.com/AI-Hypercomputer/ml-goodput-measurement/compare/v0.0.13...v0.0.14
[0.0.13]: https://github.com/AI-Hypercomputer/ml-goodput-measurement/compare/v0.0.12...v0.0.13
[0.0.12]: https://github.com/AI-Hypercomputer/ml-goodput-measurement/compare/v0.0.11...v0.0.12
[0.0.11]: https://github.com/AI-Hypercomputer/ml-goodput-measurement/compare/v0.0.10...v0.0.11
[0.0.10]: https://github.com/AI-Hypercomputer/ml-goodput-measurement/compare/v0.0.8...v0.0.10
[0.0.8]: https://github.com/AI-Hypercomputer/ml-goodput-measurement/compare/v0.0.7...v0.0.8
[0.0.7]: https://github.com/AI-Hypercomputer/ml-goodput-measurement/compare/v0.0.6...v0.0.7
[0.0.6]: https://github.com/AI-Hypercomputer/ml-goodput-measurement/compare/v0.0.5...v0.0.6
[0.0.5]: https://github.com/AI-Hypercomputer/ml-goodput-measurement/compare/v0.0.4...v0.0.5
[0.0.4]: https://github.com/AI-Hypercomputer/ml-goodput-measurement/compare/v0.0.3...v0.0.4
[0.0.3]: https://github.com/AI-Hypercomputer/ml-goodput-measurement/compare/v0.0.2...v0.0.3
[0.0.2]: https://github.com/AI-Hypercomputer/ml-goodput-measurement/compare/v0.0.1...v0.0.2
[0.0.1]: https://github.com/AI-Hypercomputer/ml-goodput-measurement/releases/tag/v0.0.1