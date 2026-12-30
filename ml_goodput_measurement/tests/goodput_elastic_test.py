"""Unit tests for ElasticGoodputRecorder."""

import datetime
from typing import Optional
from unittest import mock

from cloud_goodput.ml_goodput_measurement.src import goodput_elastic
from cloud_goodput.ml_goodput_measurement.src import goodput_utils

from google3.testing.pybase import googletest

get_timestamp_from_log_entry = goodput_utils.get_timestamp_from_log_entry


def _to_aware(dt):
  return (
      dt.replace(tzinfo=datetime.timezone.utc)
      if dt is not None and dt.tzinfo is None
      else dt
  )


class MockCloudLogger:

  def __init__(self, job_name, logger_name):
    self.job_name = job_name
    self.logger_name = logger_name
    self.entries = []
    self.insert_ids = []
    self.last_entry_info = None

  def write_cloud_logging_entry(self, entry):
    timestamp = get_timestamp_from_log_entry(entry)
    if timestamp is not None:
      self.entries.append((timestamp, entry))
      self.insert_ids.append(f'insert-id-{len(self.entries)}')
      self.last_entry_info = (timestamp, timestamp)

  def read_cloud_logging_entries(
      self, start_time=None, end_time=None, last_entry_info=None
  ):
    start_time = _to_aware(start_time)
    end_time = _to_aware(end_time)
    return [
        entry
        for timestamp, entry in self.entries
        if (start_time is None or _to_aware(timestamp) > start_time)
        and (end_time is None or _to_aware(timestamp) <= end_time)
    ], self.last_entry_info

  def read_new_entries(
      self,
      last_entry_info,
      end_time,
      overlap_seconds,
      known_entry_ids,
      start_time=None,
  ):
    """Mirrors `_CloudLogger.read_new_entries` over the in-memory entries."""
    cursor_ts, cursor_id = last_entry_info or (None, None)
    window_start = _to_aware(start_time)
    if cursor_ts is not None:
      window_start = _to_aware(cursor_ts) - datetime.timedelta(
          seconds=overlap_seconds
      )
    end_time = _to_aware(end_time)
    payloads = []
    entry_ids = []
    for (timestamp, entry), insert_id in sorted(
        zip(self.entries, self.insert_ids), key=lambda item: item[0][0]
    ):
      timestamp = _to_aware(timestamp)
      if window_start is not None and timestamp <= window_start:
        continue
      if end_time is not None and timestamp > end_time:
        continue
      if insert_id in known_entry_ids:
        continue
      payloads.append(entry)
      entry_ids.append((insert_id, timestamp))
      if cursor_ts is None or timestamp > cursor_ts:
        cursor_ts, cursor_id = timestamp, insert_id
    return payloads, (cursor_ts, cursor_id), entry_ids


class ElasticGoodputTest(googletest.TestCase):

  def setUp(self):
    super().setUp()
    self.job_name = f'test-run-{self.id().split(".")[-1]}'
    self.logger_name = 'test-log'
    self.mock_cloud_logger = MockCloudLogger(self.job_name, self.logger_name)
    self.goodput_recorder = goodput_elastic.ElasticGoodputRecorder(
        self.job_name,
        self.logger_name,
        True,
        self.mock_cloud_logger,
    )

  def test_record_elastic_slice_counts(self):
    active_slices = 2
    total_slices = 4
    available_slices = 2
    timestamp = datetime.datetime(
        year=2026,
        month=5,
        day=28,
        hour=0,
        minute=0,
        second=0,
        microsecond=0,
        tzinfo=datetime.timezone.utc,
    )

    self.goodput_recorder.record_elastic_slice_counts(
        active_slices,
        total_slices,
        available_slices,
        timestamp,
    )

    entries, _ = self.mock_cloud_logger.read_cloud_logging_entries()
    self.assertEqual(len(entries), 1)

    entry = entries[0]
    self.assertEqual(entry[goodput_elastic._JOB_NAME], self.job_name)
    self.assertEqual(entry[goodput_elastic._ACTIVE_SLICES], active_slices)
    self.assertEqual(
        entry[goodput_elastic._TOTAL_SLICES], total_slices
    )
    self.assertEqual(
        entry[goodput_elastic._AVAILABLE_SLICES], available_slices
    )
    self.assertEqual(
        entry[goodput_elastic._ELASTIC_SLICE_COUNTS_TIMESTAMP],
        timestamp.timestamp(),
    )

  def test_record_elastic_slice_counts_no_timestamp(self):
    active_slices = 2
    total_slices = 4
    available_slices = 2

    start_time = datetime.datetime.now(datetime.timezone.utc)
    self.goodput_recorder.record_elastic_slice_counts(
        active_slices,
        total_slices,
        available_slices,
    )
    end_time = datetime.datetime.now(datetime.timezone.utc)

    entries, _ = self.mock_cloud_logger.read_cloud_logging_entries()
    self.assertEqual(len(entries), 1)

    entry = entries[0]
    self.assertEqual(entry[goodput_elastic._JOB_NAME], self.job_name)
    self.assertEqual(entry[goodput_elastic._ACTIVE_SLICES], active_slices)
    self.assertEqual(
        entry[goodput_elastic._TOTAL_SLICES], total_slices
    )
    self.assertEqual(
        entry[goodput_elastic._AVAILABLE_SLICES], available_slices
    )
    entry_timestamp = entry[goodput_elastic._ELASTIC_SLICE_COUNTS_TIMESTAMP]
    self.assertTrue(
        start_time.timestamp() <= entry_timestamp <= end_time.timestamp()
    )

  def test_record_elastic_slice_counts_logging_disabled(self):
    active_slices = 2
    total_slices = 4
    available_slices = 2
    timestamp = datetime.datetime(
        year=2026,
        month=5,
        day=28,
        hour=0,
        minute=0,
        second=0,
        microsecond=0,
        tzinfo=datetime.timezone.utc,
    )

    recorder = goodput_elastic.ElasticGoodputRecorder(
        self.job_name,
        self.logger_name,
        False,
        self.mock_cloud_logger,
    )

    recorder.record_elastic_slice_counts(
        active_slices,
        total_slices,
        available_slices,
        timestamp,
    )

    entries, _ = self.mock_cloud_logger.read_cloud_logging_entries()
    self.assertEqual(len(entries), 0)


class ElasticGoodputCalculatorTest(googletest.TestCase):

  def setUp(self):
    super().setUp()
    self.job_name = f'test-run-{self.id().split(".")[-1]}'
    self.logger_name = 'test-log'
    self.mock_cloud_logger = MockCloudLogger(self.job_name, self.logger_name)
    self.goodput_recorder = goodput_elastic.ElasticGoodputRecorder(
        self.job_name,
        self.logger_name,
        True,
        self.mock_cloud_logger,
    )
    self.goodput_calculator = goodput_elastic.ElasticGoodputCalculator(
        self.job_name, self.logger_name, self.mock_cloud_logger
    )
    self.goodput_calculator._goodput_cache.clear_cache()

  def test_compute_time_weighted_efficiency(self):

    start_time = datetime.datetime(
        2026, 5, 28, 0, 0, 0, tzinfo=datetime.timezone.utc
    )

    self.goodput_recorder.record_elastic_slice_counts(2, 4, 2, start_time)

    change_time = start_time + datetime.timedelta(hours=8)
    self.goodput_recorder.record_elastic_slice_counts(2, 4, 4, change_time)

    end_time = start_time + datetime.timedelta(hours=9)

    entries, _ = self.mock_cloud_logger.read_cloud_logging_entries()
    slice_records = self.goodput_calculator._extract_slice_count_entries(
        entries
    )

    stepping_eff, available_eff = (
        self.goodput_calculator._compute_time_weighted_efficiency(
            slice_records,
            start_time.timestamp(),
            end_time.timestamp(),
        )
    )

    self.assertAlmostEqual(stepping_eff, 0.50)
    self.assertAlmostEqual(
        available_eff, 5.0 / 9.0
    )  # (2/4*8 + 4/4*1)/9 = 5/9 = 0.5555...

  def test_get_current_productive_and_unproductive_time_elastic(self):
    job_start = datetime.datetime(
        2026, 5, 28, 0, 0, 0, tzinfo=datetime.timezone.utc
    )
    self.goodput_recorder.record_job_start_time(job_start)

    t1 = job_start + datetime.timedelta(seconds=10)
    self.goodput_recorder.record_elastic_wait_start_time('slice_down', t1)
    t2 = t1 + datetime.timedelta(seconds=10)
    self.goodput_recorder.record_elastic_wait_end_time('slice_down', t2)

    t3 = t2 + datetime.timedelta(seconds=10)
    self.goodput_recorder.record_elastic_wait_start_time('scale_up', t3)
    t4 = t3 + datetime.timedelta(seconds=15)
    self.goodput_recorder.record_elastic_wait_end_time('scale_up', t4)

    t5 = t4 + datetime.timedelta(seconds=10)
    self.goodput_recorder.record_elastic_reinit_start_time(t5)
    t6 = t5 + datetime.timedelta(seconds=20)
    self.goodput_recorder.record_elastic_reinit_end_time(t6)

    self.goodput_recorder.record_tpu_init_start_time(
        t5 + datetime.timedelta(seconds=2)
    )
    self.goodput_recorder.record_tpu_init_end_time(
        t5 + datetime.timedelta(seconds=7)
    )

    self.goodput_recorder.record_training_preparation_start_time(
        t5 + datetime.timedelta(seconds=10)
    )
    self.goodput_recorder.record_training_preparation_end_time(
        t5 + datetime.timedelta(seconds=15)
    )

    self.goodput_recorder.record_step_start_time(0, t6)
    self.goodput_recorder.record_step_start_time(
        1, t6 + datetime.timedelta(seconds=10)
    )

    self.goodput_calculator._fetch_new_entries(
        t6 + datetime.timedelta(seconds=10)
    )

    prod, unprod, _, _ = (
        self.goodput_calculator._get_current_productive_and_unproductive_time()
    )

    self.assertEqual(
        unprod.get(goodput_utils.BadputType.ELASTIC_SLICE_DOWN), 10.0
    )
    self.assertEqual(
        unprod.get(goodput_utils.BadputType.ELASTIC_SCALE_UP), 15.0
    )
    self.assertEqual(
        unprod.get(goodput_utils.BadputType.ELASTIC_REINITIALIZATION), 20.0
    )

    self.assertEqual(
        unprod.get(goodput_utils.BadputType.TPU_INITIALIZATION, 0.0), 0.0
    )
    self.assertEqual(
        unprod.get(goodput_utils.BadputType.TRAINING_PREP, 0.0), 0.0
    )

  def test_get_job_goodput_details_elastic(self):
    job_start = datetime.datetime(
        2026, 5, 28, 0, 0, 0, tzinfo=datetime.timezone.utc
    )
    self.goodput_recorder.record_job_start_time(job_start)
    self.goodput_recorder.record_elastic_slice_counts(2, 4, 2, job_start)

    t1 = job_start + datetime.timedelta(hours=8)
    self.goodput_recorder.record_elastic_slice_counts(2, 4, 4, t1)

    t2 = t1 + datetime.timedelta(hours=1)
    self.goodput_recorder.record_step_start_time(0, t2)

    t3 = t2 + datetime.timedelta(seconds=10)
    self.goodput_recorder.record_step_start_time(1, t3)

    job_end = t3 + datetime.timedelta(seconds=10)
    self.goodput_recorder.record_job_end_time(job_end)

    # Populate cache by calling get_job_goodput.
    self.goodput_calculator.get_job_goodput(
        include_badput_breakdown=True,
        configured_ideal_step_time=10.0,
    )

    details = self.goodput_calculator.get_job_goodput_details()

    self.assertIn('stepping_slice_efficiency', details)
    self.assertIn('available_slice_efficiency', details)

    self.assertAlmostEqual(details['stepping_slice_efficiency'], 0.5)

    # 8h * 0.5 + 1h20s * 1.0 / (9h20s)
    expected_avail_eff = (28800.0 * 0.5 + 3620.0 * 1.0) / 32420.0
    self.assertAlmostEqual(
        details['available_slice_efficiency'], expected_avail_eff
    )

  def test_elastic_sequential_restart_without_job_start_time(self):
    """Validates in-process elastic restart splits segment, credits step, and discounts restore overlap."""
    job_start = datetime.datetime(
        2026, 8, 27, 16, 0, 0, tzinfo=datetime.timezone.utc
    )
    self.goodput_recorder.record_job_start_time(job_start)

    # Segment 1: Steps 0, 1, 2 (each 2s steady-state; Step 0 has +5s startup)
    s0 = job_start
    self.goodput_recorder.record_step_start_time(0, s0)
    s1 = s0 + datetime.timedelta(seconds=7)  # 2s + 5s compilation
    self.goodput_recorder.record_step_start_time(1, s1)
    s2 = s1 + datetime.timedelta(seconds=2)
    self.goodput_recorder.record_step_start_time(2, s2)

    # Step 2 executes for 2s (finishes at s2 + 2s), then 10s uninstrumented gap
    # before elastic_wait_start_time (no job_start_time logged!).
    wait_start = s2 + datetime.timedelta(seconds=12)
    self.goodput_recorder.record_elastic_wait_start_time(
        'slice_down', wait_start
    )
    wait_end = wait_start + datetime.timedelta(seconds=3)
    self.goodput_recorder.record_elastic_wait_end_time('slice_down', wait_end)

    # Elastic reinit: 20s total, containing 12s checkpoint restore
    reinit_start = wait_end
    reinit_end = reinit_start + datetime.timedelta(seconds=20)
    self.goodput_recorder.record_elastic_reinit_start_time(reinit_start)
    self.mock_cloud_logger.write_cloud_logging_entry({
        'event_type': 'restore',
        'step': 2,
        'directory': 'gs://bucket/path',
        'checkpoint_manager_start_time': reinit_start.timestamp() + 2.0,
        'checkpoint_manager_duration_secs': 12.0,
        'checkpointer_duration_secs': 12.0,
    })
    self.goodput_recorder.record_elastic_reinit_end_time(reinit_end)

    # Synchronous data loading after elastic reinit: 4s
    dl_start = reinit_end
    dl_end = dl_start + datetime.timedelta(seconds=4)
    self.goodput_recorder.record_data_loading_start_time(dl_start)
    self.goodput_recorder.record_data_loading_end_time(dl_end)

    # Segment 2 resumes sequentially at Step 3 (+6s recompilation on Step 3)
    s3 = dl_end
    self.goodput_recorder.record_step_start_time(3, s3)
    s4 = s3 + datetime.timedelta(seconds=8)  # 2s + 6s compilation
    self.goodput_recorder.record_step_start_time(4, s4)
    job_end = s4 + datetime.timedelta(seconds=2)
    self.goodput_recorder.record_job_end_time(job_end)

    self.goodput_calculator._fetch_new_entries(job_end)
    prod, unprod, max_step, _ = (
        self.goodput_calculator._get_current_productive_and_unproductive_time()
    )

    # 5 steps (0, 1, 2, 3, 4) * 2s = 10s productive time
    self.assertAlmostEqual(prod, 10.0, delta=0.1)
    self.assertEqual(max_step, 4)
    # Startup compilation = 5s (Segment 1) + 6s (Segment 2) = 11s
    self.assertAlmostEqual(
        unprod[goodput_utils.BadputType.PROGRAM_STARTUP], 11.0, delta=0.1
    )
    # Infra recovery gap before elastic_wait = (12s - 2s credited Step 2) = 10s
    self.assertAlmostEqual(
        unprod[
            goodput_utils.BadputType.INFRASTRUCTURE_RECOVERY_FROM_DISRUPTION
        ],
        10.0,
        delta=0.1,
    )
    # Elastic slice down = 3s, Elastic reinit = 20s, Restore discounted to 0s
    self.assertAlmostEqual(
        unprod[goodput_utils.BadputType.ELASTIC_SLICE_DOWN], 3.0, delta=0.1
    )
    self.assertAlmostEqual(
        unprod[goodput_utils.BadputType.ELASTIC_REINITIALIZATION],
        20.0,
        delta=0.1,
    )
    self.assertAlmostEqual(
        unprod[goodput_utils.BadputType.UNPRODUCTIVE_CHECKPOINT_RESTORE_TIME],
        0.0,
        delta=0.1,
    )
    # Post-reinit data loading classified as DATA_LOADING_SYNC (4s)
    self.assertAlmostEqual(
        unprod[goodput_utils.BadputType.DATA_LOADING_SYNC], 4.0, delta=0.1
    )

  def test_multi_worker_restore_inside_elastic_reinit(self):
    """Validates multi-worker restore logs inside elastic_reinit are averaged."""
    t0 = datetime.datetime(2026, 8, 27, 16, 0, 0, tzinfo=datetime.timezone.utc)
    self.goodput_recorder.record_job_start_time(t0)

    # Initial job restore at Step 0 outside elastic_reinit: 5s
    self.mock_cloud_logger.write_cloud_logging_entry({
        'event_type': 'restore',
        'step': 0,
        'directory': 'gs://bucket/path',
        'checkpoint_manager_start_time': t0.timestamp() + 1.0,
        'checkpoint_manager_duration_secs': 5.0,
        'checkpointer_duration_secs': 5.0,
    })

    s0 = t0 + datetime.timedelta(seconds=6)
    self.goodput_recorder.record_step_start_time(0, s0)
    s1 = s0 + datetime.timedelta(seconds=2)
    self.goodput_recorder.record_step_start_time(1, s1)

    # Elastic reinit at Step 1: 15s total, with 2 workers logging a 6s restore.
    reinit_start = s1 + datetime.timedelta(seconds=2)
    reinit_end = reinit_start + datetime.timedelta(seconds=15)
    self.goodput_recorder.record_elastic_reinit_start_time(reinit_start)
    for _ in range(2):
      self.mock_cloud_logger.write_cloud_logging_entry({
          'event_type': 'restore',
          'step': 1,
          'directory': 'gs://bucket/path',
          'checkpoint_manager_start_time': reinit_start.timestamp() + 2.0,
          'checkpoint_manager_duration_secs': 6.0,
          'checkpointer_duration_secs': 6.0,
      })
    self.goodput_recorder.record_elastic_reinit_end_time(reinit_end)

    s2 = reinit_end
    self.goodput_recorder.record_step_start_time(2, s2)
    job_end = s2 + datetime.timedelta(seconds=2)
    self.goodput_recorder.record_job_end_time(job_end)

    self.goodput_calculator._fetch_new_entries(job_end)
    _, unprod, _, _ = (
        self.goodput_calculator._get_current_productive_and_unproductive_time()
    )
    # Initial 5s restore outside reinit is preserved; the 6s restore inside
    # reinit (logged by 2 workers) is averaged to 6s and discounted once.
    self.assertAlmostEqual(
        unprod[goodput_utils.BadputType.UNPRODUCTIVE_CHECKPOINT_RESTORE_TIME],
        5.0,
        delta=0.1,
    )

  def test_restore_inside_training_prep_inside_elastic_reinit(self):
    """Training prep is discounted once when prep, restore and reinit nest."""
    t0 = datetime.datetime(2026, 8, 27, 16, 0, 0, tzinfo=datetime.timezone.utc)
    self.goodput_recorder.record_job_start_time(t0)

    # Initial 4s training preparation, outside any reinit window.
    prep_start = t0 + datetime.timedelta(seconds=1)
    prep_end = prep_start + datetime.timedelta(seconds=4)
    self.goodput_recorder.record_training_preparation_start_time(prep_start)
    self.goodput_recorder.record_training_preparation_end_time(prep_end)

    s0 = prep_end + datetime.timedelta(seconds=1)
    self.goodput_recorder.record_step_start_time(0, s0)
    s1 = s0 + datetime.timedelta(seconds=2)
    self.goodput_recorder.record_step_start_time(1, s1)

    # Elastic reinit at Step 1 (15s) that re-runs an 8s training preparation,
    # which itself contains a 6s restore.
    reinit_start = s1 + datetime.timedelta(seconds=2)
    reinit_end = reinit_start + datetime.timedelta(seconds=15)
    self.goodput_recorder.record_elastic_reinit_start_time(reinit_start)
    reinit_prep_start = reinit_start + datetime.timedelta(seconds=1)
    reinit_prep_end = reinit_prep_start + datetime.timedelta(seconds=8)
    self.goodput_recorder.record_training_preparation_start_time(
        reinit_prep_start
    )
    self.mock_cloud_logger.write_cloud_logging_entry({
        'event_type': 'restore',
        'step': 1,
        'directory': 'gs://bucket/path',
        'checkpoint_manager_start_time': reinit_start.timestamp() + 2.0,
        'checkpoint_manager_duration_secs': 6.0,
        'checkpointer_duration_secs': 6.0,
    })
    self.goodput_recorder.record_training_preparation_end_time(reinit_prep_end)
    self.goodput_recorder.record_elastic_reinit_end_time(reinit_end)

    s2 = reinit_end
    self.goodput_recorder.record_step_start_time(2, s2)
    job_end = s2 + datetime.timedelta(seconds=2)
    self.goodput_recorder.record_job_end_time(job_end)

    self.goodput_calculator._fetch_new_entries(job_end)
    _, unprod, _, _ = (
        self.goodput_calculator._get_current_productive_and_unproductive_time()
    )
    # Only the initial preparation remains: the reinit one is inside
    # ELASTIC_REINITIALIZATION, and its restore part is not removed twice.
    self.assertAlmostEqual(
        unprod[goodput_utils.BadputType.TRAINING_PREP], 4.0, delta=0.1
    )
    self.assertAlmostEqual(
        unprod[goodput_utils.BadputType.UNPRODUCTIVE_CHECKPOINT_RESTORE_TIME],
        0.0,
        delta=0.1,
    )
    self.assertAlmostEqual(
        unprod[goodput_utils.BadputType.ELASTIC_REINITIALIZATION],
        15.0,
        delta=0.1,
    )

  def test_single_cached_entries_read_per_monitoring_cycle(self):
    """Elastic goodput + details cycle reads once and invalidates on updates."""
    t0 = datetime.datetime(2026, 5, 28, 0, 0, 0, tzinfo=datetime.timezone.utc)
    self.goodput_recorder.record_job_start_time(t0)
    self.goodput_recorder.record_elastic_slice_counts(2, 4, 4, t0)
    self.goodput_recorder.record_step_start_time(
        0, t0 + datetime.timedelta(seconds=2)
    )
    self.goodput_recorder.record_step_start_time(
        1, t0 + datetime.timedelta(seconds=4)
    )
    self.goodput_recorder.record_step_start_time(
        2, t0 + datetime.timedelta(seconds=6)
    )

    cache = self.goodput_calculator._goodput_cache
    with mock.patch.object(
        cache, 'get_cached_entries', wraps=cache.get_cached_entries
    ) as spy_get:
      # Cycle 1: reads timeline file once across goodput + details.
      self.goodput_calculator.get_job_goodput(include_badput_breakdown=True)
      details = self.goodput_calculator.get_job_goodput_details()
      self.assertEqual(spy_get.call_count, 1)
      self.assertAlmostEqual(details['stepping_slice_efficiency'], 0.50)
      self.assertAlmostEqual(details['available_slice_efficiency'], 1.00)

      # Cycle 2 (no new entries): reuses cached slice records with zero reads.
      self.goodput_calculator.get_job_goodput(include_badput_breakdown=True)
      details_quiet = self.goodput_calculator.get_job_goodput_details()
      self.assertEqual(spy_get.call_count, 1)
      self.assertAlmostEqual(details_quiet['stepping_slice_efficiency'], 0.50)

      # Cycle 3 (new slice counts + job end): invalidates and recomputes.
      self.goodput_recorder.record_elastic_slice_counts(
          4, 4, 4, t0 + datetime.timedelta(seconds=4)
      )
      self.goodput_recorder.record_job_end_time(
          t0 + datetime.timedelta(seconds=8)
      )
      self.goodput_calculator.get_job_goodput(include_badput_breakdown=True)
      details_updated = self.goodput_calculator.get_job_goodput_details()
      self.assertEqual(spy_get.call_count, 2)
      self.assertAlmostEqual(details_updated['stepping_slice_efficiency'], 0.75)
      self.assertAlmostEqual(
          details_updated['available_slice_efficiency'], 1.00
      )

      # Clearing cache must invalidate cached slice records.
      cache.clear_cache()
      details_cleared = self.goodput_calculator.get_job_goodput_details()
      self.assertNotIn('stepping_slice_efficiency', details_cleared)

  def test_stale_cycle_snapshot_does_not_overwrite_newer_generation(self):
    """A concurrent cache mutation prevents caching a stale slice snapshot."""
    t0 = datetime.datetime(2026, 5, 28, 0, 0, 0, tzinfo=datetime.timezone.utc)
    self.goodput_recorder.record_job_start_time(t0)
    self.goodput_recorder.record_elastic_slice_counts(2, 4, 4, t0)
    self.goodput_recorder.record_step_start_time(
        0, t0 + datetime.timedelta(seconds=2)
    )
    self.goodput_recorder.record_step_start_time(
        1, t0 + datetime.timedelta(seconds=4)
    )
    self.goodput_recorder.record_job_end_time(
        t0 + datetime.timedelta(seconds=4)
    )

    calc = self.goodput_calculator
    cache = calc._goodput_cache
    orig_extract = calc._extract_slice_count_entries
    bumped = False

    def extract_with_concurrent_write(entries):
      nonlocal bumped
      result = orig_extract(entries)
      if not bumped:
        bumped = True
        cache.update_cached_entries(
            [
                {
                    'job_name': self.job_name,
                    'active_slices': 4,
                    'total_slices': 4,
                    'available_slices': 4,
                    'elastic_slice_counts_timestamp': (
                        t0 + datetime.timedelta(seconds=2)
                    ).timestamp(),
                },
            ],
            (t0 + datetime.timedelta(seconds=4), 'concurrent-id'),
        )
      return result

    with mock.patch.object(
        calc,
        '_extract_slice_count_entries',
        side_effect=extract_with_concurrent_write,
    ):
      calc.get_job_goodput(include_badput_breakdown=True)

    # Stale snapshot must not have been tagged with the newer write_generation.
    self.assertNotEqual(calc._cached_slice_records_gen, cache.write_generation)
    details = calc.get_job_goodput_details()
    self.assertAlmostEqual(details['stepping_slice_efficiency'], 0.75)

  def test_transient_empty_read_does_not_poison_slice_cache(self):
    """A transient empty read must not cache [] for the current generation."""
    t0 = datetime.datetime(2026, 5, 28, 0, 0, 0, tzinfo=datetime.timezone.utc)
    self.goodput_recorder.record_job_start_time(t0)
    self.goodput_recorder.record_elastic_slice_counts(2, 4, 4, t0)
    self.goodput_recorder.record_step_start_time(
        0, t0 + datetime.timedelta(seconds=2)
    )
    self.goodput_recorder.record_step_start_time(
        1, t0 + datetime.timedelta(seconds=4)
    )
    self.goodput_recorder.record_job_end_time(
        t0 + datetime.timedelta(seconds=4)
    )

    calc = self.goodput_calculator
    cache = calc._goodput_cache
    calc._fetch_new_entries(t0 + datetime.timedelta(seconds=4))
    calc._goodput_cache.update_goodput_info(
        goodput_utils.GoodputInfo(
            total_productive_time=2.0,
            total_elapsed_time=4.0,
            total_unproductive_time={},
            max_productive_step=1,
            last_recorded_step=1,
            last_updated_timestamp=t0 + datetime.timedelta(seconds=4),
            number_of_disruptions=0,
        )
    )

    # Simulate a transient read failure where get_cached_entries() returns [].
    with mock.patch.object(cache, 'get_cached_entries', return_value=[]):
      details_failed = calc.get_job_goodput_details()
    self.assertNotIn('stepping_slice_efficiency', details_failed)
    self.assertNotEqual(calc._cached_slice_records_gen, cache.write_generation)

    # Once the transient error clears, the next details call recovers.
    details_recovered = calc.get_job_goodput_details()
    self.assertAlmostEqual(details_recovered['stepping_slice_efficiency'], 0.50)
    self.assertAlmostEqual(details_recovered['available_slice_efficiency'], 1.00)


if __name__ == '__main__':
  googletest.main()
