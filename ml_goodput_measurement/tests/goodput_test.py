"""Goodput tests to validate Recorder, Calculator and Logger classes."""

import dataclasses
from dataclasses import asdict
import datetime
import os
import random
import threading
import time
from typing import Optional
from unittest import mock

from cloud_goodput.ml_goodput_measurement.src import goodput
from cloud_goodput.ml_goodput_measurement.src import goodput_utils

from google3.testing.pybase import googletest

get_timestamp_from_log_entry = goodput_utils.get_timestamp_from_log_entry
compute_ideal_step_time = goodput_utils.compute_ideal_step_time
BadputType = goodput_utils.BadputType
GoodputType = goodput_utils.GoodputType
IntervalMetricType = goodput_utils.IntervalMetricType


# Fake job timeline information for test purposes.
_TEST_JOB_START_TIME = datetime.datetime(
    year=2024,
    month=1,
    day=1,
    hour=1,
    minute=0,
    second=0,
    microsecond=0,
    tzinfo=datetime.timezone.utc,
)
_TEST_PROGRAM_STARTUP_TIME = datetime.timedelta(seconds=5)
_TEST_TPU_INIT_TIME = datetime.timedelta(seconds=1)
_TEST_TRAINING_PREPARATION_TIME = datetime.timedelta(seconds=2)
_TEST_DATA_LOADING_TIME = datetime.timedelta(seconds=2)
_TEST_STEP_START_TIME = _TEST_JOB_START_TIME + _TEST_PROGRAM_STARTUP_TIME
_TEST_TOTAL_STEPS = 5
_TEST_STEP_TIME = datetime.timedelta(seconds=3)
_TEST_JOB_END_TIME = _TEST_STEP_START_TIME + _TEST_STEP_TIME * _TEST_TOTAL_STEPS
# Badput time included in the first step time after start and restart.
_TEST_FIRST_STEP_EXTRA_TIME = datetime.timedelta(seconds=5)
# Anomalous large step times
_TEST_ANOMALOUS_STEP_TIME = datetime.timedelta(seconds=30)
# Custom badput event (overlapped with training) time
_TEST_CUSTOM_BADPUT_TIME = datetime.timedelta(seconds=10)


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

  def write_cloud_logging_entry(self, entry, log_time=None):
    """Stores the entry; `log_time` defaults to the entry's own timestamp."""
    timestamp = get_timestamp_from_log_entry(entry)
    if timestamp is not None:
      if log_time is not None:
        timestamp = log_time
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


@dataclasses.dataclass
class MockSaveStepStatistics:
  """Attributes for save step statistics.

  Attributes:
    step: The step number.
    event_type: The event type.
    checkpoint_manager_blocking_start_time: The start time of checkpoint manager
      blocking section.
    directory: The directory of the checkpoint.
    reached_preemption: Whether the event reached preemption.
    preemption_received_at: The time when preemption was received.
    wait_for_prev_start_time: The start time of waiting for previous checkpoint.
    checkpointer_blocking_start_time: The start time of blocking time introduced
      by checkpointer.
    get_old_steps_start_time: The start time of getting old steps.
    synchronous: Whether the event is synchronous.
    wait_for_prev_duration_secs: The duration of waiting for previous
      checkpoint.
    checkpointer_blocking_duration_secs: The duration of blocking time
      introduced by checkpointer.
    get_old_steps_duration_secs: The duration of getting old steps.
    checkpoint_manager_blocking_duration_secs: The duration of checkpoint
      manager blocking section.
  """

  step: Optional[int] = None
  event_type: Optional[str] = 'save'
  directory: Optional[str] = None
  reached_preemption: Optional[bool] = False
  preemption_received_at: Optional[float] = None
  synchronous: Optional[bool] = False
  wait_for_prev_start_time: Optional[float] = None
  wait_for_prev_duration_secs: Optional[float] = None
  checkpointer_blocking_start_time: Optional[float] = None
  checkpointer_blocking_duration_secs: Optional[float] = None
  get_old_steps_start_time: Optional[float] = None
  get_old_steps_duration_secs: Optional[float] = None
  checkpoint_manager_blocking_start_time: Optional[float] = None
  checkpoint_manager_blocking_duration_secs: Optional[float] = None


@dataclasses.dataclass
class MockRestoreStepStatistics:
  """Attributes for restore step statistics.

  Attributes:
    step: The step number.
    event_type: The event type.
    directory: The directory of the checkpoint.
    checkpointer_start_time: The start time of restoring the checkpoint, while
      using the checkpointer.
    checkpointer_duration_secs: The total duration for restoring the checkpoint,
      while using the checkpointer.
    checkpoint_manager_start_time: The start time for restoring the checkpoint,
      while using the checkpoint manager.
    checkpoint_manager_duration_secs: The total duration for restoring the
      checkpoint, while using the checkpoint manager.
  """

  step: Optional[int] = None
  event_type: Optional[str] = 'restore'
  directory: Optional[str] = None
  checkpointer_start_time: Optional[float] = None
  checkpointer_duration_secs: Optional[float] = None
  checkpoint_manager_start_time: Optional[float] = None
  checkpoint_manager_duration_secs: Optional[float] = None


class GoodputTest(googletest.TestCase):

  def setUp(self):
    super().setUp()
    self.job_name = f'test-run-{self.id().split(".")[-1]}'
    self.logger_name = 'test-log'
    self.temp_dir = self.create_tempdir().full_path
    self.mock_cloud_logger = MockCloudLogger(self.job_name, self.logger_name)
    self.goodput_recorder = goodput.GoodputRecorder(
        self.job_name,
        self.logger_name,
        True,
        self.mock_cloud_logger,
    )
    self.goodput_calculator = goodput.GoodputCalculator(
        self.job_name,
        self.logger_name,
        self.mock_cloud_logger,
        cache_dir=self.temp_dir,
    )

  def _mock_sample_program(self):
    # Record job start time of the job: use a fake timestamp
    self.goodput_recorder.record_job_start_time(_TEST_JOB_START_TIME)

    # Mock _TEST_TOTAL_STEPS steps of training
    step_start_time = _TEST_STEP_START_TIME
    for step in range(_TEST_TOTAL_STEPS):
      # Record step time
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME

    # Record job end time
    self.goodput_recorder.record_job_end_time(_TEST_JOB_END_TIME)

  def _mock_sample_program_with_badput(self):
    mock_current_time = _TEST_JOB_START_TIME
    delay = datetime.timedelta(seconds=1)

    # Record job start time of the job: use a fake timestamp
    self.goodput_recorder.record_job_start_time(mock_current_time)

    # Mock TPU initialization time
    mock_current_time += delay
    self.goodput_recorder.record_tpu_init_start_time(mock_current_time)
    mock_current_time += _TEST_TPU_INIT_TIME
    self.goodput_recorder.record_tpu_init_end_time(mock_current_time)

    # Mock training preparation time
    mock_current_time += delay
    self.goodput_recorder.record_training_preparation_start_time(
        mock_current_time
    )
    mock_current_time += _TEST_TRAINING_PREPARATION_TIME
    self.goodput_recorder.record_training_preparation_end_time(
        mock_current_time
    )

    # Mock data loading time
    mock_current_time += delay
    self.goodput_recorder.record_data_loading_start_time(mock_current_time)
    mock_current_time += _TEST_DATA_LOADING_TIME
    self.goodput_recorder.record_data_loading_end_time(mock_current_time)

    # Mock _TEST_TOTAL_STEPS steps of training
    mock_current_time += delay
    custom_badput_event_frequency = 3
    for step in range(_TEST_TOTAL_STEPS):
      step_start_time = mock_current_time
      # Record step time
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      # Record synchronous data loading time
      self.goodput_recorder.record_data_loading_start_time(mock_current_time)
      mock_current_time += _TEST_DATA_LOADING_TIME
      self.goodput_recorder.record_data_loading_end_time(mock_current_time)
      # Record custom badput event time
      if step % custom_badput_event_frequency == 0:
        self.goodput_recorder.record_custom_badput_event_start_time(
            mock_current_time, 'test_sync'
        )
        mock_current_time += _TEST_CUSTOM_BADPUT_TIME
        self.goodput_recorder.record_custom_badput_event_end_time(
            mock_current_time, 'test_sync'
        )
      mock_current_time += _TEST_STEP_TIME
    # Record job end time
    self.goodput_recorder.record_job_end_time(mock_current_time)

  def test_goodput_recorder(self):
    """Test function to validate goodput recorder and logger."""
    # Emulate job run timeline.
    self._mock_sample_program()

    # Ensure read returns the right number of entries.
    validate_entries, _ = self.mock_cloud_logger.read_cloud_logging_entries()
    # There should be one entry for each of the 5 steps, one job start
    # and one job end entry.
    self.assertLen(validate_entries, _TEST_TOTAL_STEPS + 2)
    # Ensure payload contains the expected information.
    for entry_payload in validate_entries:
      self.assertIn(goodput._JOB_NAME, entry_payload)
      self.assertEqual(entry_payload[goodput._JOB_NAME], self.job_name)
      if goodput._JOB_START_TIME in entry_payload:
        self.assertEqual(
            entry_payload[goodput._JOB_START_TIME],
            _TEST_JOB_START_TIME.timestamp(),
        )
      if goodput._JOB_END_TIME in entry_payload:
        self.assertEqual(
            entry_payload[goodput._JOB_END_TIME],
            _TEST_JOB_END_TIME.timestamp(),
        )
      if goodput._STEP_START_TIME in entry_payload:
        step_count = entry_payload[goodput._STEP_COUNT]
        expected_start_start_time = (
            _TEST_STEP_START_TIME + _TEST_STEP_TIME * step_count
        )
        self.assertEqual(
            entry_payload[goodput._STEP_START_TIME],
            expected_start_start_time.timestamp(),
        )

  def test_goodput_recorder_badput(self):
    """Test function to validate goodput recorder and logger."""
    # Emulate job run timeline.
    self._mock_sample_program_with_badput()

    validate_entries, _ = self.mock_cloud_logger.read_cloud_logging_entries()

    # Ensure payload contains the required information.
    expected_keys = {
        goodput._JOB_NAME,
        goodput._STEP_COUNT,
        goodput._STEP_START_TIME,
        goodput._JOB_START_TIME,
        goodput._JOB_END_TIME,
        goodput._TPU_INIT_START_TIME,
        goodput._TPU_INIT_END_TIME,
        goodput._TRAINING_PREPARATION_START_TIME,
        goodput._TRAINING_PREPARATION_END_TIME,
        goodput._DATA_LOADING_START_TIME,
        goodput._DATA_LOADING_END_TIME,
        goodput._CUSTOM_BADPUT_EVENT_TYPE,
        goodput._CUSTOM_BADPUT_EVENT_START_TIME,
        goodput._CUSTOM_BADPUT_EVENT_END_TIME,
    }
    # Ensure right number of entries are written.
    found_keys = set()
    for entry_payload in validate_entries:
      self.assertIn(goodput._JOB_NAME, entry_payload)
      self.assertEqual(entry_payload[goodput._JOB_NAME], self.job_name)
      found_keys.update(entry_payload.keys() & expected_keys)

    self.assertEqual(found_keys, expected_keys)

  def test_goodput_calculator(self):
    """Test function to validate goodput calculator."""
    # Emulate job run timeline.
    self._mock_sample_program()
    # Get the computed Goodput from the library and compare with expected
    # result.
    computed_goodput, _, total_steps = self.goodput_calculator.get_job_goodput()
    expected_goodput = (
        (_TEST_STEP_TIME * _TEST_TOTAL_STEPS)
        / (_TEST_JOB_END_TIME - _TEST_JOB_START_TIME)
        * 100
    )
    self.assertEqual(computed_goodput, expected_goodput)
    self.assertEqual(total_steps, _TEST_TOTAL_STEPS - 1)

  def test_has_job_end_entry(self):
    """Test that has_job_end_entry reflects only entries fetched into the cache."""
    self.goodput_recorder.record_job_start_time(_TEST_JOB_START_TIME)
    self.goodput_recorder.record_step_start_time(0, _TEST_STEP_START_TIME)
    self.goodput_calculator.get_job_goodput()
    self.assertFalse(self.goodput_calculator.has_job_end_entry())

    self.goodput_recorder.record_job_end_time(_TEST_JOB_END_TIME)
    # Written but not fetched yet: the check must not query Cloud Logging.
    self.assertFalse(self.goodput_calculator.has_job_end_entry())
    self.goodput_calculator.get_job_goodput()
    self.assertTrue(self.goodput_calculator.has_job_end_entry())

  def test_goodput_with_startup_badput(self):
    """Test function to validate goodput with startup badput."""

    job_start_time = datetime.datetime.now(datetime.timezone.utc)
    self.goodput_recorder.record_job_start_time(job_start_time)

    # Mock _TEST_TOTAL_STEPS steps of training
    step_start_time = job_start_time + _TEST_PROGRAM_STARTUP_TIME

    # All steps but first progress with average step time.
    for step in range(_TEST_TOTAL_STEPS):
      # Record step time
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME
      # Introduce startup badput during the first step
      if step == 0:
        step_start_time += _TEST_FIRST_STEP_EXTRA_TIME

    total_time = (
        _TEST_PROGRAM_STARTUP_TIME
        + _TEST_STEP_TIME * _TEST_TOTAL_STEPS
        + _TEST_FIRST_STEP_EXTRA_TIME
    )
    job_end_time = job_start_time + total_time
    self.goodput_recorder.record_job_end_time(job_end_time)

    # Get the computed Goodput from the library and compare with expected
    # result.

    computed_goodput, _, _ = self.goodput_calculator.get_job_goodput()
    expected_goodput = (
        (_TEST_TOTAL_STEPS * _TEST_STEP_TIME.total_seconds())
        / total_time.total_seconds()
        * 100
    )

    self.assertAlmostEqual(computed_goodput, expected_goodput, delta=0.1)


class GoodputDisruptionCompleteRestartTest(googletest.TestCase):

  def setUp(self):
    super().setUp()
    self.job_name = f'test-run-{self.id().split(".")[-1]}'
    self.logger_name = 'test-log'
    self.temp_dir = self.create_tempdir().full_path
    self.mock_cloud_logger = MockCloudLogger(self.job_name, self.logger_name)
    self.goodput_recorder = goodput.GoodputRecorder(
        self.job_name,
        self.logger_name,
        True,
        self.mock_cloud_logger,
    )
    self.goodput_calculator = goodput.GoodputCalculator(
        self.job_name,
        self.logger_name,
        self.mock_cloud_logger,
        cache_dir=self.temp_dir,
    )

  def test_goodput_calculator(self):
    """Test function to validate goodput calculator."""
    # It is not ideal to use non-deterministic timestamps in unit tests, but
    # testing this complex scenario using deterministic timestamps is not
    # straightforward.
    # TODO(xfgu): Refactor this test.
    job_start_time = datetime.datetime.now(datetime.timezone.utc)
    self.goodput_recorder.record_job_start_time(job_start_time)

    # Mock _TEST_TOTAL_STEPS steps of training
    step_start_time = job_start_time + _TEST_PROGRAM_STARTUP_TIME
    for step in range(_TEST_TOTAL_STEPS):
      # Record step time
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME

    # Simulate a disruption.
    disruption_time = datetime.timedelta(seconds=5)
    job_start_time = step_start_time + disruption_time
    self.goodput_recorder.record_job_start_time(job_start_time)
    step_start_time = job_start_time + _TEST_PROGRAM_STARTUP_TIME

    steps_before_query = _TEST_TOTAL_STEPS - 2
    for step in range(steps_before_query):
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME

    # Get the computed Goodput from the library and compare with expected
    # result.

    # The time from when the job first started to when the last step start was
    # logged.
    total_time = (
        _TEST_PROGRAM_STARTUP_TIME
        + _TEST_STEP_TIME * _TEST_TOTAL_STEPS
        + disruption_time
        + _TEST_PROGRAM_STARTUP_TIME
        + (steps_before_query - 1) * _TEST_STEP_TIME
    )
    seconds_before_query = 2
    query_time = total_time.total_seconds() + seconds_before_query

    time.sleep(query_time)
    computed_goodput, _, _ = self.goodput_calculator.get_job_goodput()
    expected_goodput = (
        (
            (steps_before_query - 1) * _TEST_STEP_TIME.total_seconds()
        )
        / query_time
        * 100
    )

    self.assertAlmostEqual(computed_goodput, expected_goodput, delta=0.1)


class GoodputDisruptionPartialRestartTest(googletest.TestCase):

  def setUp(self):
    super().setUp()
    self.job_name = f'test-run-{self.id().split(".")[-1]}'
    self.logger_name = 'test-log'
    self.temp_dir = self.create_tempdir().full_path
    self.mock_cloud_logger = MockCloudLogger(self.job_name, self.logger_name)
    self.goodput_recorder = goodput.GoodputRecorder(
        self.job_name,
        self.logger_name,
        True,
        self.mock_cloud_logger,
    )
    self.goodput_calculator = goodput.GoodputCalculator(
        self.job_name,
        self.logger_name,
        self.mock_cloud_logger,
        cache_dir=self.temp_dir,
    )

  def test_goodput_calculator(self):
    """Test function to validate goodput calculator."""
    # It is not ideal to use non-deterministic timestamps in unit tests, but
    # testing this complex scenario using deterministic timestamps is not
    # straightforward.
    # TODO(xfgu): Refactor this test.
    job_start_time = datetime.datetime.now(datetime.timezone.utc)
    self.goodput_recorder.record_job_start_time(job_start_time)

    # Mock _TEST_TOTAL_STEPS steps of training
    step_start_time = job_start_time + _TEST_PROGRAM_STARTUP_TIME
    for step in range(_TEST_TOTAL_STEPS):
      # Record step time
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME

    # Simulate a disruption.
    disruption_time = datetime.timedelta(seconds=5)
    job_start_time = step_start_time + disruption_time
    self.goodput_recorder.record_job_start_time(job_start_time)
    step_start_time = job_start_time + _TEST_PROGRAM_STARTUP_TIME

    restart_from_step = 2
    for step in range(restart_from_step, _TEST_TOTAL_STEPS):
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME

    # Get the computed Goodput from the library and compare with expected
    # result.

    # The time from when the job first started to when the last step start was
    # logged.
    total_time = (
        _TEST_PROGRAM_STARTUP_TIME
        + _TEST_STEP_TIME * _TEST_TOTAL_STEPS
        + disruption_time
        + _TEST_PROGRAM_STARTUP_TIME
        + (_TEST_TOTAL_STEPS - restart_from_step) * _TEST_STEP_TIME
    )
    seconds_before_query = 2
    query_time = total_time.total_seconds() + seconds_before_query

    time.sleep(query_time)
    computed_goodput, _, _ = self.goodput_calculator.get_job_goodput()
    expected_goodput = (
        ((_TEST_TOTAL_STEPS - 1) * _TEST_STEP_TIME.total_seconds())
        / query_time
        * 100
    )
    # Validate that the cache is updated correctly.
    cached_goodput_info = (
        self.goodput_calculator._goodput_cache.get_goodput_info()
    )
    expected_productive_time = (
        _TEST_TOTAL_STEPS - 1
    ) * _TEST_STEP_TIME.total_seconds()
    self.assertAlmostEqual(
        cached_goodput_info.total_productive_time,
        expected_productive_time,
        delta=0.1,
    )

    self.assertAlmostEqual(computed_goodput, expected_goodput, delta=0.1)

  def test_goodput_with_startup_badput(self):
    """Test function to validate goodput with startup badput."""

    job_start_time = datetime.datetime.now(datetime.timezone.utc)
    self.goodput_recorder.record_job_start_time(job_start_time)

    # Mock _TEST_TOTAL_STEPS steps of training
    step_start_time = job_start_time + _TEST_PROGRAM_STARTUP_TIME

    # All steps but first progress with average step time.
    for step in range(0, _TEST_TOTAL_STEPS):
      # Record step time
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME
      # Introduce startup badput during the first step
      if step == 0:
        step_start_time += _TEST_FIRST_STEP_EXTRA_TIME

    # Simulate a disruption.
    disruption_time = datetime.timedelta(seconds=5)
    job_start_time = step_start_time + disruption_time
    self.goodput_recorder.record_job_start_time(job_start_time)
    step_start_time = job_start_time + _TEST_PROGRAM_STARTUP_TIME

    restart_from_step = 2
    # All steps but first progress with average step time.
    for step in range(restart_from_step, _TEST_TOTAL_STEPS):
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME
      # Introduce badput during the first step after restart
      if step == restart_from_step:
        step_start_time += _TEST_FIRST_STEP_EXTRA_TIME

    # Get the computed Goodput from the library and compare with expected
    # result.

    # The time from when the job first started to when the last step start was
    # logged.
    total_time = (
        _TEST_PROGRAM_STARTUP_TIME
        + _TEST_STEP_TIME * _TEST_TOTAL_STEPS
        + _TEST_FIRST_STEP_EXTRA_TIME
        + disruption_time
        + _TEST_PROGRAM_STARTUP_TIME
        + (_TEST_TOTAL_STEPS - restart_from_step) * _TEST_STEP_TIME
        + _TEST_FIRST_STEP_EXTRA_TIME
    )
    seconds_before_query = 2
    query_time = total_time.total_seconds() + seconds_before_query

    time.sleep(query_time)
    computed_goodput, _, _ = self.goodput_calculator.get_job_goodput()
    expected_goodput = (
        ((_TEST_TOTAL_STEPS - 1) * _TEST_STEP_TIME.total_seconds())
        / query_time
        * 100
    )

    self.assertAlmostEqual(computed_goodput, expected_goodput, delta=0.1)


class GoodputPathwaysTest(googletest.TestCase):

  def setUp(self):
    super().setUp()
    self.job_name = f'test-run-{self.id().split(".")[-1]}'
    self.logger_name = 'test-log'
    self.temp_dir = self.create_tempdir().full_path
    self.mock_cloud_logger = MockCloudLogger(self.job_name, self.logger_name)
    self.goodput_recorder = goodput.GoodputRecorder(
        self.job_name,
        self.logger_name,
        True,
        self.mock_cloud_logger,
    )
    self.goodput_calculator = goodput.GoodputCalculator(
        self.job_name,
        self.logger_name,
        self.mock_cloud_logger,
        True,
        cache_dir=self.temp_dir,
    )

  def test_goodput_with_anomalous_steps_single_disruption(self):
    """Test function to validate goodput with anomalous step times due to a single disruption."""
    # This test simulates _TEST_TOTAL_STEPS training steps and a single
    # disruption during the job's run time as follows:
    # [0, 1, 2, Handled Disruption, 3, 4]
    # The handled disruption will manifest as anomalously large step times.

    job_start_time = datetime.datetime.now(datetime.timezone.utc)
    self.goodput_recorder.record_job_start_time(job_start_time)

    # Mock some program startup time before the training steps
    step_start_time = job_start_time + _TEST_PROGRAM_STARTUP_TIME

    # First few steps progress with normal step time.
    for step in range(_TEST_TOTAL_STEPS - 3):
      # Record step time
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME

    # Introduce an anomalously large step time due to a disruption.
    self.goodput_recorder.record_step_start_time(
        _TEST_TOTAL_STEPS - 3, step_start_time
    )
    step_start_time += _TEST_ANOMALOUS_STEP_TIME + _TEST_STEP_TIME

    # Remaining steps progress with normal step time.
    for step in range(_TEST_TOTAL_STEPS - 2, _TEST_TOTAL_STEPS):
      # Record step time
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME

    job_end_time = (
        job_start_time
        + _TEST_PROGRAM_STARTUP_TIME
        + _TEST_ANOMALOUS_STEP_TIME
        + _TEST_STEP_TIME * _TEST_TOTAL_STEPS
    )
    self.goodput_recorder.record_job_end_time(job_end_time)

    # The time from when the job first started to when the last step start was
    # logged.
    total_time = (
        _TEST_PROGRAM_STARTUP_TIME
        + _TEST_STEP_TIME * _TEST_TOTAL_STEPS
        + _TEST_ANOMALOUS_STEP_TIME
    )

    computed_goodput, _, _ = self.goodput_calculator.get_job_goodput()
    expected_goodput = (
        (_TEST_TOTAL_STEPS * _TEST_STEP_TIME.total_seconds())
        / total_time.total_seconds()
        * 100
    )
    # TODO(b/400837154): Add this back once the bug is fixed.
    # self.assertAlmostEqual(computed_goodput, expected_goodput, delta=0.1)

  def test_goodput_with_anomalous_steps_multiple_disruptions(self):
    """Test function to validate goodput with anomalous step times due to multiple disruptions."""

    # This test simulates _TEST_TOTAL_STEPS * 2 training steps and multiple
    # disruptions during the job's run time as follows:
    # [0, 1, 2, Handled Disruption, 3, 4, 5, 6, 7 Handled Disruption, 8, 9]
    # The handled disruptions will manifest as anomalously large step times.

    job_start_time = datetime.datetime.now(datetime.timezone.utc)
    self.goodput_recorder.record_job_start_time(job_start_time)

    # Mock some program startup time before the training steps
    step_start_time = job_start_time + _TEST_PROGRAM_STARTUP_TIME

    # First few steps progress with normal step time.
    for step in range(_TEST_TOTAL_STEPS - 3):
      # Record step time
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME

    # Introduce an anomalously large step time due to a disruption.
    self.goodput_recorder.record_step_start_time(
        _TEST_TOTAL_STEPS - 3, step_start_time
    )
    step_start_time += _TEST_ANOMALOUS_STEP_TIME + _TEST_STEP_TIME

    # A few more steps progress with normal step time.
    for step in range(_TEST_TOTAL_STEPS - 2, _TEST_TOTAL_STEPS + 2):
      # Record step time
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME

    # Introduce an anomalously large step time due to a second disruption.
    self.goodput_recorder.record_step_start_time(
        _TEST_TOTAL_STEPS + 2, step_start_time
    )
    step_start_time += _TEST_ANOMALOUS_STEP_TIME + _TEST_STEP_TIME

    # Remaining steps progress with normal step time.
    for step in range(_TEST_TOTAL_STEPS + 3, _TEST_TOTAL_STEPS * 2):
      # Record step time
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME

    job_end_time = (
        job_start_time
        + _TEST_PROGRAM_STARTUP_TIME
        + _TEST_ANOMALOUS_STEP_TIME * 2
        + _TEST_STEP_TIME * _TEST_TOTAL_STEPS * 2
    )
    self.goodput_recorder.record_job_end_time(job_end_time)

    # The time from when the job first started to when the last step start was
    # logged.
    total_time = (
        _TEST_PROGRAM_STARTUP_TIME
        + _TEST_STEP_TIME * _TEST_TOTAL_STEPS * 2
        + _TEST_ANOMALOUS_STEP_TIME * 2
    )

    computed_goodput, _, _ = self.goodput_calculator.get_job_goodput()
    expected_goodput = (
        (2 * _TEST_TOTAL_STEPS * _TEST_STEP_TIME.total_seconds())
        / total_time.total_seconds()
        * 100
    )
    # TODO(b/400837154): Add this back once the bug is fixed.
    # self.assertAlmostEqual(computed_goodput, expected_goodput, delta=0.1)


class BadputTest(googletest.TestCase):

  def setUp(self):
    super().setUp()
    self.job_name = f'test-run-{self.id().split(".")[-1]}'
    self.logger_name = 'test-log'
    self.temp_dir = self.create_tempdir().full_path
    self.mock_cloud_logger = MockCloudLogger(self.job_name, self.logger_name)
    self.goodput_recorder = goodput.GoodputRecorder(
        self.job_name,
        self.logger_name,
        True,
        self.mock_cloud_logger,
    )
    self.goodput_calculator = goodput.GoodputCalculator(
        self.job_name,
        self.logger_name,
        self.mock_cloud_logger,
        cache_dir=self.temp_dir,
    )

  def test_tpu_init_recorder(self):
    """Test function to validate goodput recorder for TPU init."""
    # Record TPU init
    self.goodput_recorder.record_tpu_init_start_time(_TEST_JOB_START_TIME)
    self.goodput_recorder.record_tpu_init_end_time(
        _TEST_JOB_START_TIME + _TEST_TPU_INIT_TIME
    )

    # Ensure read returns the right number of entries.
    validate_entries, _ = self.mock_cloud_logger.read_cloud_logging_entries()
    self.assertLen(validate_entries, 2)
    # Ensure payload contains the expected information.
    for entry_payload in validate_entries:
      self.assertIn(goodput._JOB_NAME, entry_payload)
      self.assertEqual(entry_payload[goodput._JOB_NAME], self.job_name)
      if goodput._TPU_INIT_START_TIME in entry_payload:
        self.assertEqual(
            entry_payload[goodput._TPU_INIT_START_TIME],
            _TEST_JOB_START_TIME.timestamp(),
        )
      if goodput._TPU_INIT_END_TIME in entry_payload:
        self.assertEqual(
            entry_payload[goodput._TPU_INIT_END_TIME],
            (_TEST_JOB_START_TIME + _TEST_TPU_INIT_TIME).timestamp(),
        )

  def test_training_prep_recorder(self):
    """Test function to validate goodput recorder for training preparation."""
    # Record training preparation time.
    training_prep_start_time = _TEST_JOB_START_TIME + _TEST_TPU_INIT_TIME
    training_prep_end_time = (
        _TEST_JOB_START_TIME
        + _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
    )
    self.goodput_recorder.record_training_preparation_start_time(
        training_prep_start_time
    )
    self.goodput_recorder.record_training_preparation_end_time(
        training_prep_end_time
    )

    # Ensure read returns the right number of entries.
    validate_entries, _ = self.mock_cloud_logger.read_cloud_logging_entries()
    self.assertLen(validate_entries, 2)
    # Ensure payload contains the expected information.
    for entry_payload in validate_entries:
      self.assertIn(goodput._JOB_NAME, entry_payload)
      self.assertEqual(entry_payload[goodput._JOB_NAME], self.job_name)
      if goodput._TRAINING_PREPARATION_START_TIME in entry_payload:
        self.assertEqual(
            entry_payload[goodput._TRAINING_PREPARATION_START_TIME],
            training_prep_start_time.timestamp(),
        )
      if goodput._TRAINING_PREPARATION_END_TIME in entry_payload:
        self.assertEqual(
            entry_payload[goodput._TRAINING_PREPARATION_END_TIME],
            training_prep_end_time.timestamp(),
        )

  def test_training_prep_recorder_no_timestamps(self):
    """Test function to validate goodput recorder for training preparation with no timestamps."""
    # Record training preparation time.
    expected_start_time = datetime.datetime.now(datetime.timezone.utc)
    self.goodput_recorder.record_training_preparation_start_time(None)
    time.sleep(_TEST_TRAINING_PREPARATION_TIME.total_seconds())
    expected_end_time = datetime.datetime.now(datetime.timezone.utc)
    self.goodput_recorder.record_training_preparation_end_time(None)

    # Ensure read returns the right number of entries.
    validate_entries, _ = self.mock_cloud_logger.read_cloud_logging_entries()
    self.assertLen(validate_entries, 2)
    # Ensure payload contains the expected information.
    for entry_payload in validate_entries:
      self.assertIn(goodput._JOB_NAME, entry_payload)
      self.assertEqual(entry_payload[goodput._JOB_NAME], self.job_name)
      if goodput._TRAINING_PREPARATION_START_TIME in entry_payload:
        self.assertAlmostEqual(
            entry_payload[goodput._TRAINING_PREPARATION_START_TIME],
            expected_start_time.timestamp(),
            delta=0.1,
        )

      if goodput._TRAINING_PREPARATION_END_TIME in entry_payload:
        self.assertAlmostEqual(
            entry_payload[goodput._TRAINING_PREPARATION_END_TIME],
            expected_end_time.timestamp(),
            delta=0.1,
        )

  def test_data_loading_recorder(self):
    """Test function to validate goodput recorder for data loading."""
    # Record data loading time.
    data_loading_start_time = (
        _TEST_JOB_START_TIME
        + _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
    )
    data_loading_end_time = (
        _TEST_JOB_START_TIME
        + _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
    )
    self.goodput_recorder.record_data_loading_start_time(
        data_loading_start_time
    )
    self.goodput_recorder.record_data_loading_end_time(data_loading_end_time)

    # Ensure read returns the right number of entries.
    validate_entries, _ = self.mock_cloud_logger.read_cloud_logging_entries()
    self.assertLen(validate_entries, 2)
    # Ensure payload contains the expected information.
    for entry_payload in validate_entries:
      self.assertIn(goodput._JOB_NAME, entry_payload)
      self.assertEqual(entry_payload[goodput._JOB_NAME], self.job_name)
      if goodput._DATA_LOADING_START_TIME in entry_payload:
        self.assertEqual(
            entry_payload[goodput._DATA_LOADING_START_TIME],
            data_loading_start_time.timestamp(),
        )
      if goodput._DATA_LOADING_END_TIME in entry_payload:
        self.assertEqual(
            entry_payload[goodput._DATA_LOADING_END_TIME],
            data_loading_end_time.timestamp(),
        )

  def test_data_loading_recorder_no_timestamps(self):
    """Test function to validate goodput recorder for data loading."""
    # Record data loading time.
    expected_start_time = datetime.datetime.now(datetime.timezone.utc)
    self.goodput_recorder.record_data_loading_start_time(None)
    time.sleep(_TEST_DATA_LOADING_TIME.total_seconds())
    expected_end_time = datetime.datetime.now(datetime.timezone.utc)
    self.goodput_recorder.record_data_loading_end_time(None)

    # Ensure read returns the right number of entries.
    validate_entries, _ = self.mock_cloud_logger.read_cloud_logging_entries()
    self.assertLen(validate_entries, 2)
    # Ensure payload contains the expected information.
    for entry_payload in validate_entries:
      self.assertIn(goodput._JOB_NAME, entry_payload)
      self.assertEqual(entry_payload[goodput._JOB_NAME], self.job_name)
      if goodput._DATA_LOADING_START_TIME in entry_payload:
        self.assertAlmostEqual(
            entry_payload[goodput._DATA_LOADING_START_TIME],
            expected_start_time.timestamp(),
            delta=0.1,
        )
      if goodput._DATA_LOADING_END_TIME in entry_payload:
        self.assertAlmostEqual(
            entry_payload[goodput._DATA_LOADING_END_TIME],
            expected_end_time.timestamp(),
            delta=0.1,
        )

  def test_badput_calculator_tpu_initialization(self):
    """Test function to validate computation of badput due to TPU initialization."""

    job_start_time = datetime.datetime.now(datetime.timezone.utc)
    self.goodput_recorder.record_job_start_time(job_start_time)

    # Mock TPU initialization.
    self.goodput_recorder.record_tpu_init_start_time(job_start_time)
    self.goodput_recorder.record_tpu_init_end_time(
        job_start_time + _TEST_TPU_INIT_TIME
    )

    # Mock _TEST_TOTAL_STEPS steps of training with built-in badput
    # due to program startup.
    step_start_time = (
        job_start_time + _TEST_TPU_INIT_TIME + _TEST_PROGRAM_STARTUP_TIME
    )
    for step in range(_TEST_TOTAL_STEPS):
      # Record step time.
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME

    total_time = (
        _TEST_TPU_INIT_TIME
        + _TEST_PROGRAM_STARTUP_TIME
        + _TEST_STEP_TIME * _TEST_TOTAL_STEPS
    )
    job_end_time = job_start_time + total_time
    self.goodput_recorder.record_job_end_time(job_end_time)

    expected_badput_due_to_tpu_initialization = (
        (_TEST_TPU_INIT_TIME.total_seconds()) / total_time.total_seconds() * 100
    )
    _, computed_badput_breakdown, _ = self.goodput_calculator.get_job_goodput(
        include_badput_breakdown=True
    )
    self.assertNotEmpty(computed_badput_breakdown)
    self.assertIn(BadputType.TPU_INITIALIZATION, computed_badput_breakdown)
    self.assertAlmostEqual(
        computed_badput_breakdown[BadputType.TPU_INITIALIZATION],
        expected_badput_due_to_tpu_initialization,
        delta=0.1,
    )

  def test_badput_calculator_training_preparation(self):
    """Test function to validate computation of badput due to training preparation."""

    job_start_time = datetime.datetime.now(datetime.timezone.utc)
    self.goodput_recorder.record_job_start_time(job_start_time)

    # Mock TPU initialization.
    self.goodput_recorder.record_tpu_init_start_time(job_start_time)
    self.goodput_recorder.record_tpu_init_end_time(
        job_start_time + _TEST_TPU_INIT_TIME
    )
    # Mock training preparation.
    self.goodput_recorder.record_training_preparation_start_time(
        job_start_time + _TEST_TPU_INIT_TIME
    )
    self.goodput_recorder.record_training_preparation_end_time(
        job_start_time + _TEST_TPU_INIT_TIME + _TEST_TRAINING_PREPARATION_TIME
    )

    # Mock training.
    step_start_time = (
        job_start_time + _TEST_TPU_INIT_TIME + _TEST_TRAINING_PREPARATION_TIME
    )
    for step in range(_TEST_TOTAL_STEPS):
      # Record step time.
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME

    total_time = (
        _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_STEP_TIME * _TEST_TOTAL_STEPS
    )
    job_end_time = job_start_time + total_time
    self.goodput_recorder.record_job_end_time(job_end_time)

    # Compute Badput with selection.
    _, computed_badput_breakdown, _ = self.goodput_calculator.get_job_goodput(
        include_badput_breakdown=True
    )
    expected_badput_due_to_training_preparation = (
        (_TEST_TRAINING_PREPARATION_TIME.total_seconds())
        / total_time.total_seconds()
        * 100
    )

    self.assertNotEmpty(computed_badput_breakdown)
    self.assertIn(BadputType.TRAINING_PREP, computed_badput_breakdown)
    self.assertAlmostEqual(
        computed_badput_breakdown[BadputType.TRAINING_PREP],
        expected_badput_due_to_training_preparation,
        delta=0.1,
    )

  def test_badput_calculator_sync_data_loading(self):
    """Test function to validate computation of badput due to data loading."""

    job_start_time = datetime.datetime.now(datetime.timezone.utc)
    self.goodput_recorder.record_job_start_time(job_start_time)

    # Mock TPU initialization.
    self.goodput_recorder.record_tpu_init_start_time(job_start_time)
    self.goodput_recorder.record_tpu_init_end_time(
        job_start_time + _TEST_TPU_INIT_TIME
    )
    # Mock training preparation.
    self.goodput_recorder.record_training_preparation_start_time(
        job_start_time + _TEST_TPU_INIT_TIME
    )
    self.goodput_recorder.record_training_preparation_end_time(
        job_start_time + _TEST_TPU_INIT_TIME + _TEST_TRAINING_PREPARATION_TIME
    )
    # Mock data loading.
    self.goodput_recorder.record_data_loading_start_time(
        job_start_time + _TEST_TPU_INIT_TIME + _TEST_TRAINING_PREPARATION_TIME
    )
    self.goodput_recorder.record_data_loading_end_time(
        job_start_time
        + _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
    )

    # Mock training.
    step_start_time = (
        job_start_time
        + _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
    )
    for step in range(_TEST_TOTAL_STEPS):
      # Record step time.
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME

    total_time = (
        _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
        + _TEST_STEP_TIME * _TEST_TOTAL_STEPS
    )
    job_end_time = job_start_time + total_time
    self.goodput_recorder.record_job_end_time(job_end_time)

    # Compute Badput with selection.
    _, computed_badput_breakdown, _ = self.goodput_calculator.get_job_goodput(
        include_badput_breakdown=True
    )
    expected_badput_due_to_sync_data_loading = (
        (_TEST_DATA_LOADING_TIME.total_seconds())
        / total_time.total_seconds()
        * 100
    )

    self.assertNotEmpty(computed_badput_breakdown)
    self.assertIn(BadputType.DATA_LOADING_SYNC, computed_badput_breakdown)
    self.assertIn(BadputType.DATA_LOADING_ASYNC, computed_badput_breakdown)
    self.assertAlmostEqual(
        computed_badput_breakdown[BadputType.DATA_LOADING_SYNC],
        expected_badput_due_to_sync_data_loading,
        delta=0.1,
    )

  def test_badput_calculator_async_data_loading(self):
    """Test function to validate computation of badput due to data loading."""

    job_start_time = datetime.datetime.now(datetime.timezone.utc)
    self.goodput_recorder.record_job_start_time(job_start_time)

    # Mock TPU initialization.
    self.goodput_recorder.record_tpu_init_start_time(job_start_time)
    self.goodput_recorder.record_tpu_init_end_time(
        job_start_time + _TEST_TPU_INIT_TIME
    )
    # Mock training preparation.
    self.goodput_recorder.record_training_preparation_start_time(
        job_start_time + _TEST_TPU_INIT_TIME
    )
    self.goodput_recorder.record_training_preparation_end_time(
        job_start_time + _TEST_TPU_INIT_TIME + _TEST_TRAINING_PREPARATION_TIME
    )
    # Mock syncdata loading.
    self.goodput_recorder.record_data_loading_start_time(
        job_start_time + _TEST_TPU_INIT_TIME + _TEST_TRAINING_PREPARATION_TIME
    )
    self.goodput_recorder.record_data_loading_end_time(
        job_start_time
        + _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
    )

    # Mock training.
    step_start_time = (
        job_start_time
        + _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
    )

    for step in range(_TEST_TOTAL_STEPS):
      # Record step time.
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      # Record async (overlapped) data loading.
      self.goodput_recorder.record_data_loading_start_time(
          step_start_time + _TEST_STEP_TIME
      )
      self.goodput_recorder.record_data_loading_end_time(
          step_start_time + _TEST_STEP_TIME + _TEST_DATA_LOADING_TIME
      )
      step_start_time += _TEST_STEP_TIME + _TEST_DATA_LOADING_TIME

    total_time = (
        _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
        + (_TEST_STEP_TIME + _TEST_DATA_LOADING_TIME) * _TEST_TOTAL_STEPS
    )
    job_end_time = job_start_time + total_time
    self.goodput_recorder.record_job_end_time(job_end_time)

    # Compute Badput with selection.
    _, computed_badput_breakdown, _ = self.goodput_calculator.get_job_goodput(
        include_badput_breakdown=True
    )

    # Every step has overloaded (async) data loading.
    expected_badput_due_to_async_data_loading = (
        ((_TEST_DATA_LOADING_TIME * _TEST_TOTAL_STEPS).total_seconds())
        / total_time.total_seconds()
        * 100
    )

    self.assertNotEmpty(computed_badput_breakdown)
    self.assertIn(BadputType.DATA_LOADING_ASYNC, computed_badput_breakdown)
    self.assertAlmostEqual(
        computed_badput_breakdown[BadputType.DATA_LOADING_ASYNC],
        expected_badput_due_to_async_data_loading,
        delta=0.1,
    )

  def test_badput_calculator_program_startup(self):
    """Test function to validate computation of badput due to program startup."""

    job_start_time = datetime.datetime.now(datetime.timezone.utc)
    self.goodput_recorder.record_job_start_time(job_start_time)

    # Mock TPU initialization.
    self.goodput_recorder.record_tpu_init_start_time(job_start_time)
    self.goodput_recorder.record_tpu_init_end_time(
        job_start_time + _TEST_TPU_INIT_TIME
    )
    # Mock training preparation.
    self.goodput_recorder.record_training_preparation_start_time(
        job_start_time + _TEST_TPU_INIT_TIME
    )
    self.goodput_recorder.record_training_preparation_end_time(
        job_start_time + _TEST_TPU_INIT_TIME + _TEST_TRAINING_PREPARATION_TIME
    )
    # Mock data loading.
    self.goodput_recorder.record_data_loading_start_time(
        job_start_time + _TEST_TPU_INIT_TIME + _TEST_TRAINING_PREPARATION_TIME
    )
    self.goodput_recorder.record_data_loading_end_time(
        job_start_time
        + _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
    )

    # Mock training.
    step_start_time = (
        job_start_time
        + _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
    )
    # All steps but first progress with average step time.
    for step in range(_TEST_TOTAL_STEPS):
      # Record step time
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME
      # Add startup badput during the first step
      if step == 0:
        step_start_time += _TEST_FIRST_STEP_EXTRA_TIME

    total_time = (
        _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
        + _TEST_FIRST_STEP_EXTRA_TIME
        + _TEST_STEP_TIME * _TEST_TOTAL_STEPS
    )
    job_end_time = job_start_time + total_time
    self.goodput_recorder.record_job_end_time(job_end_time)

    # Compute Badput.
    _, computed_badput_breakdown, _ = self.goodput_calculator.get_job_goodput(
        include_badput_breakdown=True
    )
    expected_badput_due_to_program_startup = (
        (_TEST_FIRST_STEP_EXTRA_TIME.total_seconds())
        / total_time.total_seconds()
        * 100
    )

    self.assertNotEmpty(computed_badput_breakdown)
    self.assertIn(BadputType.PROGRAM_STARTUP, computed_badput_breakdown)
    self.assertAlmostEqual(
        computed_badput_breakdown[BadputType.PROGRAM_STARTUP],
        expected_badput_due_to_program_startup,
        delta=0.1,
    )

  def test_badput_calculator_program_startup_with_disruptions(self):
    """Validate computation of badput due to program startup after a disruption."""

    job_start_time = datetime.datetime.now(datetime.timezone.utc)
    self.goodput_recorder.record_job_start_time(job_start_time)

    # Mock TPU initialization.
    self.goodput_recorder.record_tpu_init_start_time(job_start_time)
    self.goodput_recorder.record_tpu_init_end_time(
        job_start_time + _TEST_TPU_INIT_TIME
    )
    # Mock training preparation.
    self.goodput_recorder.record_training_preparation_start_time(
        job_start_time + _TEST_TPU_INIT_TIME
    )
    self.goodput_recorder.record_training_preparation_end_time(
        job_start_time + _TEST_TPU_INIT_TIME + _TEST_TRAINING_PREPARATION_TIME
    )
    # Mock data loading.
    self.goodput_recorder.record_data_loading_start_time(
        job_start_time + _TEST_TPU_INIT_TIME + _TEST_TRAINING_PREPARATION_TIME
    )
    self.goodput_recorder.record_data_loading_end_time(
        job_start_time
        + _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
    )

    # Mock training.
    step_start_time = (
        job_start_time
        + _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
    )
    # All steps but first progress with average step time.
    for step in range(_TEST_TOTAL_STEPS):
      # Record step time
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME
      # Add startup badput during the first step
      if step == 0:
        step_start_time += _TEST_FIRST_STEP_EXTRA_TIME

    # Simulate a disruption.
    disruption_time = datetime.timedelta(seconds=5)
    job_restart_time = step_start_time + disruption_time
    self.goodput_recorder.record_job_start_time(job_restart_time)
    step_start_time = (
        job_restart_time
        + _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
    )

    restart_from_step = 2
    # All steps but first progress with average step time.
    for step in range(restart_from_step, _TEST_TOTAL_STEPS):
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME
      if step == restart_from_step:
        step_start_time += _TEST_FIRST_STEP_EXTRA_TIME

    total_time = (
        _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
        + _TEST_FIRST_STEP_EXTRA_TIME
        + _TEST_STEP_TIME * _TEST_TOTAL_STEPS
        + disruption_time
        + _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
        + _TEST_FIRST_STEP_EXTRA_TIME
        + (_TEST_TOTAL_STEPS - restart_from_step) * _TEST_STEP_TIME
    )

    job_end_time = job_start_time + total_time
    self.goodput_recorder.record_job_end_time(job_end_time)

    # Compute Badput.
    _, computed_badput_breakdown, _ = self.goodput_calculator.get_job_goodput(
        include_badput_breakdown=True
    )
    expected_badput_due_to_program_startup = (
        ((_TEST_FIRST_STEP_EXTRA_TIME * 2).total_seconds())
        / total_time.total_seconds()
        * 100
    )

    self.assertNotEmpty(computed_badput_breakdown)
    self.assertIn(BadputType.PROGRAM_STARTUP, computed_badput_breakdown)
    self.assertAlmostEqual(
        computed_badput_breakdown[BadputType.PROGRAM_STARTUP],
        expected_badput_due_to_program_startup,
        delta=0.1,
    )

  def test_badput_calculator_program_startup_delayed_compilation(self):
    """Validate startup badput when compilation occurs on step N+1 after a fast warmup step N."""
    job_start_time = datetime.datetime.now(datetime.timezone.utc)
    self.goodput_recorder.record_job_start_time(job_start_time)

    warmup_step_time = datetime.timedelta(seconds=1)
    step_start_time = job_start_time
    total_steps = 6

    for step in range(total_steps):
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      if step == 0:
        # Lightweight warmup step (shorter than steady-state step time).
        step_start_time += warmup_step_time
      elif step == 1:
        # JAX/XLA compilation occurs on step 1.
        step_start_time += _TEST_STEP_TIME + _TEST_FIRST_STEP_EXTRA_TIME
      else:
        step_start_time += _TEST_STEP_TIME

    job_end_time = step_start_time
    self.goodput_recorder.record_job_end_time(job_end_time)
    total_time = job_end_time - job_start_time

    computed_goodput, computed_badput_breakdown, _ = (
        self.goodput_calculator.get_job_goodput(include_badput_breakdown=True)
    )

    expected_startup_badput = (
        _TEST_FIRST_STEP_EXTRA_TIME.total_seconds()
        / total_time.total_seconds()
        * 100
    )
    expected_productive_secs = (
        warmup_step_time + _TEST_STEP_TIME * (total_steps - 1)
    ).total_seconds()
    expected_goodput = (
        expected_productive_secs / total_time.total_seconds() * 100
    )

    self.assertIn(BadputType.PROGRAM_STARTUP, computed_badput_breakdown)
    self.assertAlmostEqual(
        computed_badput_breakdown[BadputType.PROGRAM_STARTUP],
        expected_startup_badput,
        delta=0.1,
    )
    self.assertAlmostEqual(computed_goodput, expected_goodput, delta=0.1)

    # Verify _historical_step_times clamps step 1 without making step 0 negative.
    self.assertAlmostEqual(
        self.goodput_calculator._historical_step_times[0],
        warmup_step_time.total_seconds(),
        delta=0.01,
    )
    self.assertAlmostEqual(
        self.goodput_calculator._historical_step_times[1],
        _TEST_STEP_TIME.total_seconds(),
        delta=0.01,
    )

    # Also verify interval goodput breakdown over the window.
    interval_goodput, interval_badput, _, _, _ = (
        self.goodput_calculator.get_job_goodput_interval(
            job_start_time - datetime.timedelta(seconds=1),
            job_end_time + datetime.timedelta(seconds=1),
        )
    )
    self.assertAlmostEqual(
        interval_badput[BadputType.PROGRAM_STARTUP],
        expected_startup_badput,
        delta=0.1,
    )
    self.assertAlmostEqual(interval_goodput, expected_goodput, delta=0.1)

  def test_badput_calculator_program_startup_multiple_slow_steps(self):
    """Validates startup badput when several leading steps are slow."""
    job_start_time = datetime.datetime(
        2026, 8, 27, 19, 0, 0, tzinfo=datetime.timezone.utc
    )
    self.goodput_recorder.record_job_start_time(job_start_time)

    # Steps 0 and 1 both carry compilation/warm-up overhead, as on asynchronous
    # backends such as PyTorch/XLA.
    step_extra_times = {
        0: datetime.timedelta(seconds=20),
        1: datetime.timedelta(seconds=8),
    }
    total_steps = 10
    step_start_time = job_start_time
    for step in range(total_steps):
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME + step_extra_times.get(
          step, datetime.timedelta()
      )
    job_end_time = step_start_time
    self.goodput_recorder.record_job_end_time(job_end_time)
    total_time = (job_end_time - job_start_time).total_seconds()

    computed_goodput, computed_badput_breakdown, _ = (
        self.goodput_calculator.get_job_goodput(include_badput_breakdown=True)
    )

    expected_startup_secs = sum(
        extra.total_seconds() for extra in step_extra_times.values()
    )
    expected_productive_secs = (_TEST_STEP_TIME * total_steps).total_seconds()
    self.assertAlmostEqual(
        computed_badput_breakdown[BadputType.PROGRAM_STARTUP],
        expected_startup_secs / total_time * 100,
        delta=0.1,
    )
    self.assertAlmostEqual(
        computed_goodput, expected_productive_secs / total_time * 100, delta=0.1
    )
    total_badput = sum(
        sum(value.values()) if isinstance(value, dict) else value
        for badput_type, value in computed_badput_breakdown.items()
        if badput_type != BadputType.DATA_LOADING_ASYNC
    )
    self.assertAlmostEqual(computed_goodput + total_badput, 100.0, delta=0.1)
    for step in step_extra_times:
      self.assertAlmostEqual(
          self.goodput_calculator._historical_step_times[step],
          _TEST_STEP_TIME.total_seconds(),
          delta=0.01,
      )

  def _compute_startup_overhead(
      self,
      step_times: list[float],
      min_step: int = 0,
      prior_step_times: Optional[dict[int, float]] = None,
  ) -> float:
    """Seeds `_historical_step_times` like the caller and computes overhead."""
    historical_step_times = dict(prior_step_times or {})
    historical_step_times.update(
        {min_step + i: step_time for i, step_time in enumerate(step_times)}
    )
    self.goodput_calculator._historical_step_times = historical_step_times
    return self.goodput_calculator._compute_segment_startup_overhead(
        step_times, min_step
    )

  def test_compute_segment_startup_overhead_charges_all_anomalous_steps(self):
    """Validates every anomalous step in the startup window is charged."""
    step_times = [30.0, 12.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    startup_extra_time = self._compute_startup_overhead(step_times, min_step=10)
    self.assertAlmostEqual(startup_extra_time, 40.0)
    historical_step_times = self.goodput_calculator._historical_step_times
    self.assertAlmostEqual(historical_step_times[10], 1.0)
    self.assertAlmostEqual(historical_step_times[11], 1.0)
    self.assertAlmostEqual(historical_step_times[12], 1.0)

  def test_compute_segment_startup_overhead_skips_non_anomalous_steps(self):
    """Validates steps above the baseline but within 3 MADs are not charged."""
    # Baseline (lower median) is 4.0 and MAD is 1.0, so only 30.0 is anomalous.
    step_times = [30.0, 4.0, 3.0, 5.0, 3.0, 4.0, 3.0, 5.0, 3.0]
    startup_extra_time = self._compute_startup_overhead(step_times)
    self.assertAlmostEqual(startup_extra_time, 26.0)
    historical_step_times = self.goodput_calculator._historical_step_times
    self.assertAlmostEqual(historical_step_times[0], 4.0)
    self.assertAlmostEqual(historical_step_times[3], 5.0)

  def test_compute_segment_startup_overhead_always_charges_slowest_step(self):
    """Validates the slowest step in the window is always charged."""
    self.assertAlmostEqual(
        self._compute_startup_overhead([20.0, 1.0, 1.0, 1.0, 1.0, 1.0]), 19.0
    )
    self.assertAlmostEqual(
        self.goodput_calculator._historical_step_times[0], 1.0
    )
    # Baseline is 3.0 and MAD is 1.0, so 5.0 is within 3 MADs but still charged.
    self.assertAlmostEqual(self._compute_startup_overhead([5.0, 3.0]), 2.0)
    self.assertAlmostEqual(
        self.goodput_calculator._historical_step_times[0], 3.0
    )

  def test_compute_segment_startup_overhead_ignores_steps_after_window(self):
    """Validates slow steps beyond the startup window are not charged."""
    step_times = [1.0] * 5 + [30.0] + [1.0] * 4
    self.assertAlmostEqual(self._compute_startup_overhead(step_times), 0.0)
    self.assertAlmostEqual(
        self.goodput_calculator._historical_step_times[5], 30.0
    )

  def test_compute_segment_startup_overhead_single_step_segment(self):
    """Validates a 1-step segment is charged against prior history only."""
    prior_step_times = {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0}
    startup_extra_time = self._compute_startup_overhead(
        [25.0], min_step=10, prior_step_times=prior_step_times
    )
    self.assertAlmostEqual(startup_extra_time, 24.0)
    self.assertAlmostEqual(
        self.goodput_calculator._historical_step_times[10], 1.0
    )
    # Without prior history there is no reference baseline.
    self.assertAlmostEqual(
        self._compute_startup_overhead([25.0], min_step=10), 0.0
    )
    self.assertAlmostEqual(
        self.goodput_calculator._historical_step_times[10], 25.0
    )

  def test_badput_calculator_wasted_progress_and_disruptions(self):
    """Validate computation of badput due to wasted progress and disruptions."""

    job_start_time = datetime.datetime.now(datetime.timezone.utc)
    self.goodput_recorder.record_job_start_time(job_start_time)

    # Mock TPU initialization.
    self.goodput_recorder.record_tpu_init_start_time(job_start_time)
    self.goodput_recorder.record_tpu_init_end_time(
        job_start_time + _TEST_TPU_INIT_TIME
    )
    # Mock training preparation.
    self.goodput_recorder.record_training_preparation_start_time(
        job_start_time + _TEST_TPU_INIT_TIME
    )
    self.goodput_recorder.record_training_preparation_end_time(
        job_start_time + _TEST_TPU_INIT_TIME + _TEST_TRAINING_PREPARATION_TIME
    )
    # Mock data loading.
    self.goodput_recorder.record_data_loading_start_time(
        job_start_time + _TEST_TPU_INIT_TIME + _TEST_TRAINING_PREPARATION_TIME
    )
    self.goodput_recorder.record_data_loading_end_time(
        job_start_time
        + _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
    )

    # Mock training.
    step_start_time = (
        job_start_time
        + _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
    )
    # All steps but first progress with average step time.
    for step in range(_TEST_TOTAL_STEPS):
      # Record step time
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME
      # Add startup badput during the first step
      if step == 0:
        step_start_time += _TEST_FIRST_STEP_EXTRA_TIME

    # Simulate a disruption.
    disruption_time = datetime.timedelta(seconds=5)
    job_restart_time = step_start_time + disruption_time
    self.goodput_recorder.record_job_start_time(job_restart_time)
    step_start_time = (
        job_restart_time
        + _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
    )

    restart_from_step = 2
    # All steps but first progress with average step time.
    for step in range(restart_from_step, _TEST_TOTAL_STEPS):
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME
      if step == restart_from_step:
        step_start_time += _TEST_FIRST_STEP_EXTRA_TIME

    total_time = (
        _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
        + _TEST_FIRST_STEP_EXTRA_TIME
        + _TEST_STEP_TIME * _TEST_TOTAL_STEPS
        + disruption_time
        + _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
        + _TEST_FIRST_STEP_EXTRA_TIME
        + (_TEST_TOTAL_STEPS - restart_from_step) * _TEST_STEP_TIME
    )

    job_end_time = job_start_time + total_time
    self.goodput_recorder.record_job_end_time(job_end_time)

    # Compute Badput.
    _, computed_badput_breakdown, _ = self.goodput_calculator.get_job_goodput(
        include_badput_breakdown=True
    )
    wasted_progress_time = (restart_from_step * _TEST_STEP_TIME)
    expected_badput_due_to_wasted_progress = (
        (wasted_progress_time.total_seconds())
        / total_time.total_seconds()
        * 100
    )

    self.assertNotEmpty(computed_badput_breakdown)
    self.assertIn(
        BadputType.WASTED_PROGRESS_FROM_DISRUPTION,
        computed_badput_breakdown,
    )
    self.assertAlmostEqual(
        computed_badput_breakdown[BadputType.WASTED_PROGRESS_FROM_DISRUPTION],
        expected_badput_due_to_wasted_progress,
        delta=0.1,
    )

  def test_badput_calculator_jump_forward_rollback(self):
    """Validate computation of badput when there is a jump-forward rollback."""

    step_time = _TEST_STEP_TIME
    startup_overhead = (
        _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
    )
    first_step_extra = _TEST_FIRST_STEP_EXTRA_TIME
    disruption_time = datetime.timedelta(seconds=5)

    job_start_time = datetime.datetime.now(datetime.timezone.utc)

    # Helper to mock startup
    def mock_startup(t):
      self.goodput_recorder.record_tpu_init_start_time(t)
      self.goodput_recorder.record_tpu_init_end_time(t + _TEST_TPU_INIT_TIME)
      self.goodput_recorder.record_training_preparation_start_time(
          t + _TEST_TPU_INIT_TIME
      )
      self.goodput_recorder.record_training_preparation_end_time(
          t + _TEST_TPU_INIT_TIME + _TEST_TRAINING_PREPARATION_TIME
      )
      self.goodput_recorder.record_data_loading_start_time(
          t + _TEST_TPU_INIT_TIME + _TEST_TRAINING_PREPARATION_TIME
      )
      self.goodput_recorder.record_data_loading_end_time(
          t
          + _TEST_TPU_INIT_TIME
          + _TEST_TRAINING_PREPARATION_TIME
          + _TEST_DATA_LOADING_TIME
      )

    # --- RUN 1 ---
    self.goodput_recorder.record_job_start_time(job_start_time)
    mock_startup(job_start_time)

    t = job_start_time + startup_overhead
    for step in range(10):  # 0 to 9
      self.goodput_recorder.record_step_start_time(step, t)
      t += step_time
      if step == 0:
        t += first_step_extra

    # --- DISRUPTION 1 ---
    t += disruption_time
    run_2_start = t

    # --- RUN 2 (Rollback to 5) ---
    self.goodput_recorder.record_job_start_time(run_2_start)
    mock_startup(run_2_start)

    t = run_2_start + startup_overhead
    for step in range(5, 8):  # 5, 6, 7
      self.goodput_recorder.record_step_start_time(step, t)
      t += step_time
      if step == 5:
        t += first_step_extra

    # --- DISRUPTION 2 ---
    t += disruption_time
    run_3_start = t

    # --- RUN 3 (Jump-forward to 9) ---
    self.goodput_recorder.record_job_start_time(run_3_start)
    mock_startup(run_3_start)

    t = run_3_start + startup_overhead
    for step in range(9, 11):  # 9, 10
      self.goodput_recorder.record_step_start_time(step, t)
      t += step_time
      if step == 9:
        t += first_step_extra

    job_end_time = t
    self.goodput_recorder.record_job_end_time(job_end_time)

    # Compute Badput.
    _, computed_badput_breakdown, _ = self.goodput_calculator.get_job_goodput(
        include_badput_breakdown=True
    )

    # Expected values
    # Total job time = 85.0s
    # Wasted progress time = 6.0s
    total_time_secs = 85.0
    expected_badput_due_to_wasted_progress = (6.0 / total_time_secs) * 100

    self.assertNotEmpty(computed_badput_breakdown)
    self.assertIn(
        BadputType.WASTED_PROGRESS_FROM_DISRUPTION,
        computed_badput_breakdown,
    )
    self.assertAlmostEqual(
        computed_badput_breakdown[BadputType.WASTED_PROGRESS_FROM_DISRUPTION],
        expected_badput_due_to_wasted_progress,
        delta=0.1,
    )

  def test_badput_calculator_sequential_restart_deferred_credit(self):
    """Validate deferred credit and downtime computation on sequential restarts."""

    step_time = _TEST_STEP_TIME
    startup_overhead = (
        _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
    )
    first_step_extra = _TEST_FIRST_STEP_EXTRA_TIME
    disruption_time = datetime.timedelta(seconds=10)

    job_start_time = datetime.datetime.now(datetime.timezone.utc)

    # Helper to mock startup
    def mock_startup(t):
      self.goodput_recorder.record_tpu_init_start_time(t)
      self.goodput_recorder.record_tpu_init_end_time(t + _TEST_TPU_INIT_TIME)
      self.goodput_recorder.record_training_preparation_start_time(
          t + _TEST_TPU_INIT_TIME
      )
      self.goodput_recorder.record_training_preparation_end_time(
          t + _TEST_TPU_INIT_TIME + _TEST_TRAINING_PREPARATION_TIME
      )
      self.goodput_recorder.record_data_loading_start_time(
          t + _TEST_TPU_INIT_TIME + _TEST_TRAINING_PREPARATION_TIME
      )
      self.goodput_recorder.record_data_loading_end_time(
          t
          + _TEST_TPU_INIT_TIME
          + _TEST_TRAINING_PREPARATION_TIME
          + _TEST_DATA_LOADING_TIME
      )

    # --- RUN 1 (Steps 0 to 4) ---
    self.goodput_recorder.record_job_start_time(job_start_time)
    mock_startup(job_start_time)

    t = job_start_time + startup_overhead
    for step in range(5):  # 0, 1, 2, 3, 4
      self.goodput_recorder.record_step_start_time(step, t)
      t += step_time
      if step == 0:
        t += first_step_extra

    # --- DISRUPTION (Downtime: 10s) ---
    t += disruption_time
    run_2_start = t

    # --- RUN 2 (Sequential resume at Step 5) ---
    self.goodput_recorder.record_job_start_time(run_2_start)
    mock_startup(run_2_start)

    t = run_2_start + startup_overhead
    for step in range(5, 8):  # 5, 6, 7
      self.goodput_recorder.record_step_start_time(step, t)
      t += step_time
      if step == 5:
        t += first_step_extra

    job_end_time = t
    self.goodput_recorder.record_job_end_time(job_end_time)

    # Compute Goodput and Badput breakdown.
    computed_goodput, computed_badput_breakdown, _ = (
        self.goodput_calculator.get_job_goodput(include_badput_breakdown=True)
    )

    # Expected values
    # Total job time = 54.0s
    # Total productive time = 8 steps * 3.0s = 24.0s
    # Total downtime = 10.0s
    total_time_secs = 54.0
    expected_goodput = (24.0 / total_time_secs) * 100
    expected_infra_badput = (10.0 / total_time_secs) * 100

    self.assertAlmostEqual(computed_goodput, expected_goodput, delta=0.1)
    self.assertIn(
        BadputType.INFRASTRUCTURE_RECOVERY_FROM_DISRUPTION,
        computed_badput_breakdown,
    )
    self.assertAlmostEqual(
        computed_badput_breakdown[
            BadputType.INFRASTRUCTURE_RECOVERY_FROM_DISRUPTION
        ],
        expected_infra_badput,
        delta=0.1,
    )

  def test_badput_calculator_unknown_badput(self):
    """Test function to validate unknown badput bucket."""

    job_start_time = datetime.datetime.now(datetime.timezone.utc)
    self.goodput_recorder.record_job_start_time(job_start_time)

    # Mock TPU initialization.
    self.goodput_recorder.record_tpu_init_start_time(job_start_time)
    self.goodput_recorder.record_tpu_init_end_time(
        job_start_time + _TEST_TPU_INIT_TIME
    )

    # Mock _TEST_TOTAL_STEPS steps of training with built-in badput
    # due to program startup.
    step_start_time = (
        job_start_time + _TEST_TPU_INIT_TIME + _TEST_PROGRAM_STARTUP_TIME
    )
    for step in range(_TEST_TOTAL_STEPS):
      # Record step time.
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME

    unknown_badput_time = datetime.timedelta(seconds=5)
    total_time = (
        _TEST_TPU_INIT_TIME
        + _TEST_PROGRAM_STARTUP_TIME
        + _TEST_STEP_TIME * _TEST_TOTAL_STEPS
        + unknown_badput_time
    )
    job_end_time = job_start_time + total_time
    self.goodput_recorder.record_job_end_time(job_end_time)

    _, computed_badput_breakdown, _ = self.goodput_calculator.get_job_goodput(
        include_badput_breakdown=True
    )
    self.assertNotEmpty(computed_badput_breakdown)
    self.assertIn(BadputType.OTHER, computed_badput_breakdown)

    expected_badput_due_to_unknown = (
        (unknown_badput_time.total_seconds()) / total_time.total_seconds() * 100
    )
    self.assertAlmostEqual(
        computed_badput_breakdown[BadputType.OTHER],
        expected_badput_due_to_unknown,
        delta=0.1,
    )
    # Make sure this data is cached correctly.
    cached_goodput_info = (
        self.goodput_calculator._goodput_cache.get_goodput_info()
    )
    self.assertNotEmpty(cached_goodput_info.total_unproductive_time)
    self.assertIn(BadputType.OTHER, cached_goodput_info.total_unproductive_time)
    self.assertAlmostEqual(
        cached_goodput_info.total_unproductive_time[BadputType.OTHER],
        unknown_badput_time.total_seconds(),
        delta=0.1,
    )

  def test_badput_calculator_checkpoint_badput(self):
    """Validate computation of badput due to checkpoint manager time."""

    job_start_time = datetime.datetime.now(datetime.timezone.utc)
    self.goodput_recorder.record_job_start_time(job_start_time)

    # Mock TPU initialization.
    self.goodput_recorder.record_tpu_init_start_time(job_start_time)
    self.goodput_recorder.record_tpu_init_end_time(
        job_start_time + _TEST_TPU_INIT_TIME
    )
    # Mock training preparation.
    self.goodput_recorder.record_training_preparation_start_time(
        job_start_time + _TEST_TPU_INIT_TIME
    )
    self.goodput_recorder.record_training_preparation_end_time(
        job_start_time + _TEST_TPU_INIT_TIME + _TEST_TRAINING_PREPARATION_TIME
    )
    # Mock data loading.
    self.goodput_recorder.record_data_loading_start_time(
        job_start_time + _TEST_TPU_INIT_TIME + _TEST_TRAINING_PREPARATION_TIME
    )
    self.goodput_recorder.record_data_loading_end_time(
        job_start_time
        + _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
    )

    # Mock training.
    step_start_time = (
        job_start_time
        + _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
    )
    # All steps but first progress with average step time.
    for step in range(_TEST_TOTAL_STEPS):
      # Record step time
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME
      # Add startup badput during the first step
      if step == 0:
        step_start_time += _TEST_FIRST_STEP_EXTRA_TIME

    # Mock a save operation.
    save_stats = MockSaveStepStatistics(
        step=1,
        event_type='save',
        directory='gs://bucket/path',
        wait_for_prev_start_time=10.0,
        wait_for_prev_duration_secs=1.0,
        checkpointer_blocking_start_time=12.0,
        checkpointer_blocking_duration_secs=2.0,
        get_old_steps_start_time=13.0,
        get_old_steps_duration_secs=3.0,
        checkpoint_manager_blocking_start_time=10.0,
        checkpoint_manager_blocking_duration_secs=6.0,
        reached_preemption=True,
        preemption_received_at=10.0,
        synchronous=True,
    )
    self.mock_cloud_logger.write_cloud_logging_entry(asdict(save_stats))

    # Simulate a disruption.
    disruption_time = datetime.timedelta(seconds=5)
    job_restart_time = step_start_time + disruption_time
    self.goodput_recorder.record_job_start_time(job_restart_time)
    step_start_time = (
        job_restart_time
        + _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
    )

    restart_from_step = 2
    # All steps but first progress with average step time.
    for step in range(restart_from_step, _TEST_TOTAL_STEPS):
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME
      if step == restart_from_step:
        step_start_time += _TEST_FIRST_STEP_EXTRA_TIME

    total_time = (
        _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
        + _TEST_FIRST_STEP_EXTRA_TIME
        + _TEST_STEP_TIME * _TEST_TOTAL_STEPS
        + disruption_time
        + _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
        + _TEST_FIRST_STEP_EXTRA_TIME
        + (_TEST_TOTAL_STEPS - restart_from_step) * _TEST_STEP_TIME
    )
    restore_stats = MockRestoreStepStatistics(
        step=1,
        event_type='restore',
        directory='gs://bucket/path',
        checkpointer_start_time=10.0,
        checkpointer_duration_secs=2.0,
        checkpoint_manager_start_time=10.0,
        checkpoint_manager_duration_secs=2.0,
    )
    self.mock_cloud_logger.write_cloud_logging_entry(asdict(restore_stats))

    job_end_time = job_start_time + total_time
    self.goodput_recorder.record_job_end_time(job_end_time)

    # Compute Badput.
    _, computed_badput_breakdown, _ = self.goodput_calculator.get_job_goodput(
        include_badput_breakdown=True
    )
    wasted_progress_time = ((restart_from_step) * _TEST_STEP_TIME)
    expected_badput_due_to_wasted_progress = (
        (wasted_progress_time.total_seconds())
        / total_time.total_seconds()
        * 100
    )

    self.assertNotEmpty(computed_badput_breakdown)
    self.assertIn(
        BadputType.WASTED_PROGRESS_FROM_DISRUPTION,
        computed_badput_breakdown,
    )
    self.assertAlmostEqual(
        computed_badput_breakdown[BadputType.WASTED_PROGRESS_FROM_DISRUPTION],
        expected_badput_due_to_wasted_progress,
        delta=0.1,
    )
    self.assertIn(
        BadputType.UNPRODUCTIVE_CHECKPOINT_SAVE_TIME, computed_badput_breakdown
    )

    self.assertIn(
        BadputType.UNPRODUCTIVE_CHECKPOINT_RESTORE_TIME,
        computed_badput_breakdown,
    )

    expect_badput_due_to_checkpointing_save = (
        (save_stats.checkpoint_manager_blocking_duration_secs)
        / total_time.total_seconds()
        * 100
    )

    expect_badput_due_to_checkpointing_restore = (
        (restore_stats.checkpoint_manager_duration_secs)
        / total_time.total_seconds()
        * 100
    )

    self.assertEqual(
        computed_badput_breakdown[BadputType.UNPRODUCTIVE_CHECKPOINT_SAVE_TIME],
        expect_badput_due_to_checkpointing_save,
    )

    self.assertEqual(
        computed_badput_breakdown[
            BadputType.UNPRODUCTIVE_CHECKPOINT_RESTORE_TIME
        ],
        expect_badput_due_to_checkpointing_restore,
    )

  def _record_training_prep_and_steps(self, job_start_time):
    """Records a 20s training preparation, a 2s gap and five 3s steps (37s)."""
    self.goodput_recorder.record_job_start_time(job_start_time)
    self.goodput_recorder.record_training_preparation_start_time(job_start_time)
    self.goodput_recorder.record_training_preparation_end_time(
        job_start_time + datetime.timedelta(seconds=20)
    )
    step_start_time = job_start_time + datetime.timedelta(seconds=22)
    for step in range(_TEST_TOTAL_STEPS):
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME
    self.goodput_recorder.record_job_end_time(step_start_time)
    return (step_start_time - job_start_time).total_seconds()

  def _write_restore_entry(
      self, start_time, duration_secs, include_manager_start_time=True
  ):
    """Writes a persistent checkpoint restore entry for step 0."""
    restore_stats = MockRestoreStepStatistics(
        step=0,
        event_type='restore',
        directory='gs://bucket/path',
        checkpointer_start_time=start_time.timestamp(),
        checkpointer_duration_secs=duration_secs,
        checkpoint_manager_start_time=(
            start_time.timestamp() if include_manager_start_time else None
        ),
        checkpoint_manager_duration_secs=duration_secs,
    )
    self.mock_cloud_logger.write_cloud_logging_entry(asdict(restore_stats))

  def _get_badput_breakdown_total(self, goodput_pct, breakdown):
    """Sums Goodput and all blocking badput buckets (as percentages)."""
    total = goodput_pct
    for badput_type, value in breakdown.items():
      if badput_type == BadputType.DATA_LOADING_ASYNC:
        continue
      total += sum(value.values()) if isinstance(value, dict) else value
    return total

  def test_checkpoint_restore_inside_training_prep_not_double_counted(self):
    """Validates restore time inside training preparation is counted once."""
    job_start_time = datetime.datetime(
        2026, 8, 27, 19, 0, 0, tzinfo=datetime.timezone.utc
    )
    total_time = self._record_training_prep_and_steps(job_start_time)
    # 8s restore fully inside the 20s training preparation interval.
    self._write_restore_entry(
        job_start_time + datetime.timedelta(seconds=5), 8.0
    )

    goodput_pct, breakdown, _ = self.goodput_calculator.get_job_goodput(
        include_badput_breakdown=True
    )
    self.assertAlmostEqual(
        breakdown[BadputType.TRAINING_PREP],
        (12.0 / total_time) * 100,
        delta=0.1,
    )
    self.assertAlmostEqual(
        breakdown[BadputType.UNPRODUCTIVE_CHECKPOINT_RESTORE_TIME],
        (8.0 / total_time) * 100,
        delta=0.1,
    )
    self.assertAlmostEqual(
        self._get_badput_breakdown_total(goodput_pct, breakdown),
        100.0,
        delta=0.1,
    )

  def test_checkpoint_restore_outside_training_prep_unchanged(self):
    """Validates a restore after training preparation leaves both buckets."""
    job_start_time = datetime.datetime(
        2026, 8, 27, 19, 0, 0, tzinfo=datetime.timezone.utc
    )
    total_time = self._record_training_prep_and_steps(job_start_time)
    # 2s restore in the gap between training preparation and Step 0.
    self._write_restore_entry(
        job_start_time + datetime.timedelta(seconds=20), 2.0
    )

    goodput_pct, breakdown, _ = self.goodput_calculator.get_job_goodput(
        include_badput_breakdown=True
    )
    self.assertAlmostEqual(
        breakdown[BadputType.TRAINING_PREP],
        (20.0 / total_time) * 100,
        delta=0.1,
    )
    self.assertAlmostEqual(
        breakdown[BadputType.UNPRODUCTIVE_CHECKPOINT_RESTORE_TIME],
        (2.0 / total_time) * 100,
        delta=0.1,
    )
    self.assertAlmostEqual(
        self._get_badput_breakdown_total(goodput_pct, breakdown),
        100.0,
        delta=0.1,
    )

  def test_checkpoint_restore_partially_inside_training_prep(self):
    """Validates only the overlapping restore time leaves training prep."""
    job_start_time = datetime.datetime(
        2026, 8, 27, 19, 0, 0, tzinfo=datetime.timezone.utc
    )
    total_time = self._record_training_prep_and_steps(job_start_time)
    # 6s restore: 4s inside training preparation, 2s in the gap after it.
    self._write_restore_entry(
        job_start_time + datetime.timedelta(seconds=16), 6.0
    )

    goodput_pct, breakdown, _ = self.goodput_calculator.get_job_goodput(
        include_badput_breakdown=True
    )
    self.assertAlmostEqual(
        breakdown[BadputType.TRAINING_PREP],
        (16.0 / total_time) * 100,
        delta=0.1,
    )
    self.assertAlmostEqual(
        breakdown[BadputType.UNPRODUCTIVE_CHECKPOINT_RESTORE_TIME],
        (6.0 / total_time) * 100,
        delta=0.1,
    )
    self.assertAlmostEqual(
        self._get_badput_breakdown_total(goodput_pct, breakdown),
        100.0,
        delta=0.1,
    )

  def test_checkpoint_restore_without_start_time_keeps_training_prep(self):
    """Validates a restore with no start time is not subtracted from prep."""
    job_start_time = datetime.datetime(
        2026, 8, 27, 19, 0, 0, tzinfo=datetime.timezone.utc
    )
    total_time = self._record_training_prep_and_steps(job_start_time)
    self._write_restore_entry(
        job_start_time + datetime.timedelta(seconds=5),
        8.0,
        include_manager_start_time=False,
    )

    _, breakdown, _ = self.goodput_calculator.get_job_goodput(
        include_badput_breakdown=True
    )
    self.assertAlmostEqual(
        breakdown[BadputType.TRAINING_PREP],
        (20.0 / total_time) * 100,
        delta=0.1,
    )
    self.assertAlmostEqual(
        breakdown[BadputType.UNPRODUCTIVE_CHECKPOINT_RESTORE_TIME],
        (8.0 / total_time) * 100,
        delta=0.1,
    )

  def test_checkpoint_restore_multi_worker_inside_training_prep(self):
    """Validates a restore logged by two workers is subtracted from prep once."""
    job_start_time = datetime.datetime(
        2026, 8, 27, 19, 0, 0, tzinfo=datetime.timezone.utc
    )
    total_time = self._record_training_prep_and_steps(job_start_time)
    # Two workers log the same Step 0 restore (6s and 10s, averaged to 8s).
    for worker_restore_duration in (6.0, 10.0):
      self._write_restore_entry(
          job_start_time + datetime.timedelta(seconds=5),
          worker_restore_duration,
      )

    goodput_pct, breakdown, _ = self.goodput_calculator.get_job_goodput(
        include_badput_breakdown=True
    )
    self.assertAlmostEqual(
        breakdown[BadputType.UNPRODUCTIVE_CHECKPOINT_RESTORE_TIME],
        (8.0 / total_time) * 100,
        delta=0.1,
    )
    self.assertAlmostEqual(
        breakdown[BadputType.TRAINING_PREP],
        (12.0 / total_time) * 100,
        delta=0.1,
    )
    self.assertAlmostEqual(
        self._get_badput_breakdown_total(goodput_pct, breakdown),
        100.0,
        delta=0.1,
    )

  def test_extract_restore_intervals_separates_repeated_restores(self):
    """Validates the same step restored on two restarts gives two intervals."""
    base = 1_000_000.0
    entries = [
        # One restore logged by two workers: averaged to (5, 13).
        {
            'event_type': 'restore',
            'step': 10,
            'directory': 'gs://bucket/path',
            'checkpoint_manager_start_time': base + 5.0,
            'checkpoint_manager_duration_secs': duration,
        }
        for duration in (6.0, 10.0)
    ] + [
        # The same step restored again after a later restart.
        {
            'event_type': 'restore',
            'step': 10,
            'directory': 'gs://bucket/path',
            'checkpoint_manager_start_time': base + 100.0,
            'checkpoint_manager_duration_secs': 4.0,
        }
    ]
    intervals = sorted(
        self.goodput_calculator._extract_restore_intervals(entries)
    )
    self.assertLen(intervals, 2)
    self.assertAlmostEqual(intervals[0][0], base + 5.0)
    self.assertAlmostEqual(intervals[0][1], base + 13.0)
    self.assertAlmostEqual(intervals[1][0], base + 100.0)
    self.assertAlmostEqual(intervals[1][1], base + 104.0)

  def test_goodput_badput_with_interval_query(self):
    """Validate computation of goodput and badput with interval query."""

    job_start_time = datetime.datetime.now(datetime.timezone.utc)
    self.goodput_recorder.record_job_start_time(job_start_time)

    # Mock TPU initialization.
    self.goodput_recorder.record_tpu_init_start_time(job_start_time)
    self.goodput_recorder.record_tpu_init_end_time(
        job_start_time + _TEST_TPU_INIT_TIME
    )
    # Mock training preparation.
    self.goodput_recorder.record_training_preparation_start_time(
        job_start_time + _TEST_TPU_INIT_TIME
    )
    self.goodput_recorder.record_training_preparation_end_time(
        job_start_time + _TEST_TPU_INIT_TIME + _TEST_TRAINING_PREPARATION_TIME
    )
    # Mock data loading.
    self.goodput_recorder.record_data_loading_start_time(
        job_start_time + _TEST_TPU_INIT_TIME + _TEST_TRAINING_PREPARATION_TIME
    )
    self.goodput_recorder.record_data_loading_end_time(
        job_start_time
        + _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
    )

    # Mock training.
    step_start_time = (
        job_start_time
        + _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
    )
    # All steps but first progress with average step time.
    for step in range(_TEST_TOTAL_STEPS):
      # Record step time
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME
      # Add startup badput during the first step
      if step == 0:
        step_start_time += _TEST_FIRST_STEP_EXTRA_TIME

    intermediate_job_end_time = step_start_time

    # Simulate a disruption.
    disruption_time = datetime.timedelta(seconds=5)
    job_restart_time = step_start_time + disruption_time
    self.goodput_recorder.record_job_start_time(job_restart_time)
    step_start_time = (
        job_restart_time
        + _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
    )

    restart_from_step = 2
    # All steps but first progress with average step time.
    for step in range(restart_from_step, _TEST_TOTAL_STEPS):
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME
      if step == restart_from_step:
        step_start_time += _TEST_FIRST_STEP_EXTRA_TIME

    total_time = (
        _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
        + _TEST_FIRST_STEP_EXTRA_TIME
        + _TEST_STEP_TIME * _TEST_TOTAL_STEPS
        + disruption_time
        + _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
        + _TEST_FIRST_STEP_EXTRA_TIME
        + (_TEST_TOTAL_STEPS - restart_from_step) * _TEST_STEP_TIME
    )

    job_end_time = job_start_time + total_time
    self.goodput_recorder.record_job_end_time(job_end_time)

    # Timeline: [Job Start, TPU Init, Training Prep, Data Load, S0, S1, S2, S3, S4, Disruption, Job Restart, TPU Init, Training Prep, Data Load, S2, S3, S4, Job End]

    # Compute Goodput and Badput with the interval query API.
    (
        computed_goodput,
        computed_badput_breakdown,
        last_step,
        total_job_time,
        number_of_disruptions,
    ) = self.goodput_calculator.get_job_goodput_interval(
        job_start_time - datetime.timedelta(microseconds=1), job_end_time
    )

    productive_time = _TEST_STEP_TIME * _TEST_TOTAL_STEPS
    expected_goodput = (
        (productive_time.total_seconds()) / total_time.total_seconds() * 100
    )
    wasted_progress_time = ((restart_from_step) * _TEST_STEP_TIME)
    expected_badput_due_to_wasted_progress = (
        (wasted_progress_time.total_seconds())
        / total_time.total_seconds()
        * 100
    )

    # Validate last productive step (S4).
    self.assertEqual(last_step, _TEST_TOTAL_STEPS - 1)
    # Validate total job time
    self.assertEqual(total_job_time, total_time.total_seconds())
    # Validate number of disruptions
    self.assertEqual(number_of_disruptions, 1)
    # Validate Goodput
    self.assertAlmostEqual(computed_goodput, expected_goodput, delta=0.1)
    # Validate Badput
    self.assertNotEmpty(computed_badput_breakdown)
    self.assertIn(
        BadputType.WASTED_PROGRESS_FROM_DISRUPTION,
        computed_badput_breakdown,
    )
    self.assertAlmostEqual(
        computed_badput_breakdown[BadputType.WASTED_PROGRESS_FROM_DISRUPTION],
        expected_badput_due_to_wasted_progress,
        delta=0.1,
    )

    # Update the interval to exclude the disruption and validate new values.
    (
        computed_goodput,
        computed_badput_breakdown,
        last_step,
        total_job_time,
        number_of_disruptions,
    ) = self.goodput_calculator.get_job_goodput_interval(
        job_start_time - datetime.timedelta(microseconds=1), intermediate_job_end_time
    )

    productive_time = _TEST_STEP_TIME * (_TEST_TOTAL_STEPS - 1)
    expected_intermediate_total_time = (
        _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
        + _TEST_FIRST_STEP_EXTRA_TIME
        + _TEST_STEP_TIME * (_TEST_TOTAL_STEPS - 1)
    )
    expected_goodput = (
        (productive_time.total_seconds())
        / expected_intermediate_total_time.total_seconds()
        * 100
    )

    # Validate last productive step (S3).
    self.assertEqual(last_step, _TEST_TOTAL_STEPS - 2)
    # Validate total job time
    self.assertEqual(
        total_job_time, expected_intermediate_total_time.total_seconds()
    )
    # There should be no disruptions in the interval.
    self.assertEqual(number_of_disruptions, 0)
    # Validate Goodput
    self.assertAlmostEqual(computed_goodput, expected_goodput, delta=0.1)
    # Validate Badput
    self.assertNotEmpty(computed_badput_breakdown)
    self.assertIn(
        BadputType.WASTED_PROGRESS_FROM_DISRUPTION,
        computed_badput_breakdown,
    )
    self.assertEqual(
        computed_badput_breakdown[BadputType.WASTED_PROGRESS_FROM_DISRUPTION], 0
    )

  def _generate_step_start_times(self, number_of_steps: int, start_time):
    """Generate a list of n non-decreasing datetime objects."""
    max_step_seconds = 600
    step_start_times = [start_time]
    for _ in range(1, number_of_steps):
      increment = random.randint(1, max_step_seconds)
      new_time = step_start_times[-1] + datetime.timedelta(seconds=increment)
      step_start_times.append(new_time)
    return step_start_times

  def test_get_step_deviation(self):
    """Test function to validate step deviation computation."""
    job_start_time = datetime.datetime.now(datetime.timezone.utc)
    self.goodput_recorder.record_job_start_time(job_start_time)
    # Generate a list of 100 step start times with random step times.
    step_count = 0
    max_steps = 100
    test_step_start_times = self._generate_step_start_times(
        number_of_steps=max_steps, start_time=job_start_time
    )

    # Record step start times.
    for step_start_time in test_step_start_times:
      self.goodput_recorder.record_step_start_time(step_count, step_start_time)
      step_count += 1

    job_end_time = test_step_start_times[-1] + datetime.timedelta(seconds=10)
    self.goodput_recorder.record_job_end_time(job_end_time)

    step_times = self.goodput_calculator._get_step_times(self.mock_cloud_logger.entries)
    ideal_step_time = compute_ideal_step_time(
        step_times=list(step_times.values())
    )
    computed_step_deviations = self.goodput_calculator.get_step_deviation()
    expected_step_deviations = {
        step_count: abs(step_time - ideal_step_time)
        for step_count, step_time in step_times.items()
    }
    for step_count, expected_deviation in expected_step_deviations.items():
      computed_deviation = computed_step_deviations[step_count]
      self.assertAlmostEqual(
          expected_deviation,
          computed_deviation,
          delta=0.1,
      )

  def _record_steps_at(self, t0, step_offsets):
    """Records step start times at `t0 + seconds` for `(step, seconds)` pairs."""
    for step, seconds in step_offsets:
      self.goodput_recorder.record_step_start_time(
          step, t0 + datetime.timedelta(seconds=seconds)
      )

  def _record_custom_badput_event(self, t0, start_seconds, end_seconds):
    """Records an `eval` custom badput event at offsets (seconds) from `t0`."""
    self.goodput_recorder.record_custom_badput_event_start_time(
        t0 + datetime.timedelta(seconds=start_seconds), 'eval'
    )
    self.goodput_recorder.record_custom_badput_event_end_time(
        t0 + datetime.timedelta(seconds=end_seconds), 'eval'
    )

  def test_get_step_times_excludes_custom_badput_event(self):
    """Validates a custom badput event inside a step is excluded from its time."""
    t0 = _TEST_JOB_START_TIME
    self._record_steps_at(t0, [(0, 0), (1, 10), (2, 20)])
    # A 25s eval inside step 2 (t=20s to t=55s) makes its raw delta 35s.
    self._record_custom_badput_event(t0, 25, 50)
    self._record_steps_at(t0, [(3, 55), (4, 65)])

    step_times = self.goodput_calculator._get_step_times(
        self.mock_cloud_logger.entries
    )
    self.assertEqual(step_times, {0: 10.0, 1: 10.0, 2: 10.0, 3: 10.0})

  def test_get_step_times_ignores_partially_overlapping_custom_badput_event(
      self,
  ):
    """Validates only custom badput events fully inside a step are excluded."""
    t0 = _TEST_JOB_START_TIME
    self._record_steps_at(t0, [(0, 0), (1, 10)])
    # Fully inside step 1 (t=10s to t=20s): excluded.
    self._record_custom_badput_event(t0, 12, 15)
    self._record_steps_at(t0, [(2, 20)])
    # Starts inside step 2 (t=20s to t=30s) and ends inside step 3 (t=30s to
    # t=40s): not fully inside either window, so excluded from neither.
    self._record_custom_badput_event(t0, 25, 35)
    self._record_steps_at(t0, [(3, 30), (4, 40), (5, 50)])

    step_times = self.goodput_calculator._get_step_times(
        self.mock_cloud_logger.entries
    )
    self.assertEqual(
        step_times, {0: 10.0, 1: 7.0, 2: 10.0, 3: 10.0, 4: 10.0}
    )

  def test_get_step_times_excludes_custom_badput_event_and_checkpoint_save(
      self,
  ):
    """Validates both a custom badput event and a checkpoint save are excluded."""
    t0 = _TEST_JOB_START_TIME
    self._record_steps_at(t0, [(0, 0), (1, 10)])
    # Step 1 (t=10s to t=28s): 10s compute + 5s eval + 3s blocking save.
    self._record_custom_badput_event(t0, 12, 17)
    self.mock_cloud_logger.write_cloud_logging_entry(
        asdict(
            MockSaveStepStatistics(
                step=1,
                event_type='save',
                directory='gs://bucket/path',
                checkpoint_manager_blocking_start_time=(
                    t0 + datetime.timedelta(seconds=18)
                ).timestamp(),
                checkpoint_manager_blocking_duration_secs=3.0,
                synchronous=True,
            )
        )
    )
    self._record_steps_at(t0, [(2, 28), (3, 38)])

    step_times = self.goodput_calculator._get_step_times(
        self.mock_cloud_logger.entries
    )
    self.assertEqual(step_times, {0: 10.0, 1: 10.0, 2: 10.0})

  def test_get_step_deviation_excludes_custom_badput_event(self):
    """Validates a custom badput event does not inflate the step deviation."""
    t0 = _TEST_JOB_START_TIME
    self.goodput_recorder.record_job_start_time(t0)
    self._record_steps_at(
        t0, [(0, 0), (1, 10), (2, 20), (3, 30), (4, 40), (5, 50)]
    )
    # A 25s eval inside step 5 (t=50s to t=85s).
    self._record_custom_badput_event(t0, 52, 77)
    self._record_steps_at(t0, [(6, 85), (7, 95), (8, 105), (9, 115)])
    self.goodput_recorder.record_job_end_time(
        t0 + datetime.timedelta(seconds=125)
    )

    step_deviations = self.goodput_calculator.get_step_deviation()

    self.assertEqual(sorted(step_deviations), list(range(9)))
    for step, deviation in step_deviations.items():
      self.assertAlmostEqual(deviation, 0.0, msg=f'step {step}')
    self.assertAlmostEqual(
        self.goodput_calculator._goodput_cache.get_step_info().ideal_step_time,
        10.0,
    )

  def test_get_step_deviation_sub_second_steps(self):
    """Sub-second steps only yield step deviations with a lower min_step_time."""
    self.goodput_recorder.record_job_start_time(_TEST_JOB_START_TIME)
    step_start_time = _TEST_STEP_START_TIME
    for step in range(_TEST_TOTAL_STEPS):
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += datetime.timedelta(milliseconds=100)
    self.goodput_recorder.record_job_end_time(step_start_time)

    # The default 1 s floor drops every step, so no ideal step time exists.
    with self.assertRaisesRegex(ValueError, 'No ideal step time available'):
      self.goodput_calculator.get_step_deviation()

    goodput_calculator = goodput.GoodputCalculator(
        self.job_name,
        self.logger_name,
        self.mock_cloud_logger,
        cache_dir=self.create_tempdir().full_path,
        min_step_time=0.0,
    )
    step_deviations = goodput_calculator.get_step_deviation()
    self.assertLen(step_deviations, _TEST_TOTAL_STEPS - 1)
    for deviation in step_deviations.values():
      self.assertAlmostEqual(deviation, 0.0, places=3)
    step_info = goodput_calculator._goodput_cache.get_step_info()
    self.assertAlmostEqual(step_info.ideal_step_time, 0.1, places=3)

  def test_badput_calculator_custom_sync_badput(self):
    """Test function to validate unknown badput bucket."""

    job_start_time = _TEST_JOB_START_TIME
    self.goodput_recorder.record_job_start_time(job_start_time)

    # Mock TPU initialization.
    self.goodput_recorder.record_tpu_init_start_time(job_start_time)
    self.goodput_recorder.record_tpu_init_end_time(
        job_start_time + _TEST_TPU_INIT_TIME
    )

    # Mock _TEST_TOTAL_STEPS steps of training with built-in badput
    # due to program startup.
    step_start_time = (
        job_start_time + _TEST_TPU_INIT_TIME + _TEST_PROGRAM_STARTUP_TIME
    )
    for step in range(_TEST_TOTAL_STEPS):
      # Record step time.
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME

    eval_sync_badput_time = datetime.timedelta(seconds=5)
    self.goodput_recorder.record_custom_badput_event_start_time(
        step_start_time, 'eval_step'
    )
    self.goodput_recorder.record_custom_badput_event_end_time(
        step_start_time + eval_sync_badput_time, 'eval_step'
    )
    step_start_time += eval_sync_badput_time

    # Continue training for _TEST_TOTAL_STEPS more steps.
    for step in range(_TEST_TOTAL_STEPS, _TEST_TOTAL_STEPS * 2):
      # Record step time.
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME
    total_time = (
        _TEST_TPU_INIT_TIME
        + _TEST_PROGRAM_STARTUP_TIME
        + _TEST_STEP_TIME * _TEST_TOTAL_STEPS * 2
        + eval_sync_badput_time
    )
    job_end_time = job_start_time + total_time
    self.goodput_recorder.record_job_end_time(job_end_time)

    computed_goodput, computed_badput_breakdown, _ = (
        self.goodput_calculator.get_job_goodput(include_badput_breakdown=True)
    )
    # Validate Badput breakdown.
    self.assertNotEmpty(computed_badput_breakdown)
    self.assertIn(
        BadputType.CUSTOM_BADPUT_EVENTS, computed_badput_breakdown
    )
    self.assertIn(
        'EVAL_STEP',
        computed_badput_breakdown[BadputType.CUSTOM_BADPUT_EVENTS],
    )
    computed_badput_due_to_custom_sync = computed_badput_breakdown[
        BadputType.CUSTOM_BADPUT_EVENTS
    ]['EVAL_STEP']

    expected_badput_due_to_custom_sync = (
        (eval_sync_badput_time.total_seconds())
        / total_time.total_seconds()
        * 100
    )
    self.assertAlmostEqual(
        computed_badput_due_to_custom_sync,
        expected_badput_due_to_custom_sync,
        delta=0.1,
    )
    # Validate Goodput.
    expected_goodput = (
        (_TEST_STEP_TIME * (_TEST_TOTAL_STEPS * 2)).total_seconds()
        / total_time.total_seconds()
        * 100
    )
    self.assertAlmostEqual(computed_goodput, expected_goodput, delta=0.1)
    # Make sure this data is cached correctly.
    cached_goodput_info = (
        self.goodput_calculator._goodput_cache.get_goodput_info()
    )
    self.assertNotEmpty(cached_goodput_info.total_unproductive_time)
    self.assertIn(
        BadputType.CUSTOM_BADPUT_EVENTS,
        cached_goodput_info.total_unproductive_time,
    )
    self.assertAlmostEqual(
        cached_goodput_info.total_unproductive_time[
            BadputType.CUSTOM_BADPUT_EVENTS
        ]['EVAL_STEP'],
        eval_sync_badput_time.total_seconds(),
        delta=0.1,
    )

  def test_badput_calculator_custom_sync_badput_in_last_step(self):
    """Validates a custom badput event after the last step start is Badput."""

    job_start_time = _TEST_JOB_START_TIME
    self.goodput_recorder.record_job_start_time(job_start_time)

    # Mock TPU initialization.
    self.goodput_recorder.record_tpu_init_start_time(job_start_time)
    self.goodput_recorder.record_tpu_init_end_time(
        job_start_time + _TEST_TPU_INIT_TIME
    )

    # Mock _TEST_TOTAL_STEPS steps of training with built-in badput
    # due to program startup.
    step_start_time = (
        job_start_time + _TEST_TPU_INIT_TIME + _TEST_PROGRAM_STARTUP_TIME
    )
    for step in range(_TEST_TOTAL_STEPS):
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME

    # A final evaluation runs after the last step, then the job ends.
    eval_sync_badput_time = datetime.timedelta(seconds=30)
    self.goodput_recorder.record_custom_badput_event_start_time(
        step_start_time, 'eval_step'
    )
    self.goodput_recorder.record_custom_badput_event_end_time(
        step_start_time + eval_sync_badput_time, 'eval_step'
    )
    total_time = (
        _TEST_TPU_INIT_TIME
        + _TEST_PROGRAM_STARTUP_TIME
        + _TEST_STEP_TIME * _TEST_TOTAL_STEPS
        + eval_sync_badput_time
    )
    self.goodput_recorder.record_job_end_time(job_start_time + total_time)

    computed_goodput, computed_badput_breakdown, _ = (
        self.goodput_calculator.get_job_goodput(include_badput_breakdown=True)
    )
    # The evaluation is Badput, not part of the last step.
    expected_badput_due_to_custom_sync = (
        eval_sync_badput_time.total_seconds()
        / total_time.total_seconds()
        * 100
    )
    self.assertAlmostEqual(
        computed_badput_breakdown[BadputType.CUSTOM_BADPUT_EVENTS][
            'EVAL_STEP'
        ],
        expected_badput_due_to_custom_sync,
        delta=0.1,
    )
    expected_goodput = (
        (_TEST_STEP_TIME * _TEST_TOTAL_STEPS).total_seconds()
        / total_time.total_seconds()
        * 100
    )
    self.assertAlmostEqual(computed_goodput, expected_goodput, delta=0.1)

  def test_goodput_with_disruption_and_caching(self):
    """Test function to validate goodput with disruption and caching.

    Verifies that productive time is correctly computed when a disruption is
    detected after the last cache update, and previous cached data is stale.

    Scenario:
    - Initial productive steps (0-4) are cached before disruption.
    - A disruption occurs and the job restarts from step 3.
    - Delta between cached and new logs show steps 3-4 (latent disruption).
    - Final computed and cached productive time should be correct at each query.
    """
    job_start_time = _TEST_JOB_START_TIME
    self.goodput_recorder.record_job_start_time(job_start_time)

    step_start_time = job_start_time
    for step in range(_TEST_TOTAL_STEPS):
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME

    disruption_time = datetime.timedelta(seconds=5)
    job_start_time = step_start_time + disruption_time
    self.goodput_recorder.record_job_start_time(job_start_time)

    # Query after restart but before any steps (emulate above scenario).
    _, _, _ = self.goodput_calculator.get_job_goodput()
    # Validate productive in the cache.
    cached_goodput_info = (
        self.goodput_calculator._goodput_cache.get_goodput_info()
    )
    self.assertAlmostEqual(
        cached_goodput_info.total_productive_time,
        (_TEST_STEP_TIME * (_TEST_TOTAL_STEPS - 1)).total_seconds(),
        delta=0.1,
    )

    step_start_time = job_start_time
    repeat_steps = 2
    restart_step = _TEST_TOTAL_STEPS - repeat_steps
    for step in range(restart_step, _TEST_TOTAL_STEPS):
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME

    total_time = (
        +_TEST_STEP_TIME * _TEST_TOTAL_STEPS
        + disruption_time
        + (restart_step - 1) * _TEST_STEP_TIME
    )
    self.goodput_recorder.record_job_end_time(_TEST_JOB_START_TIME + total_time)
    # Compute Goodput and Badput.
    _, _, _ = self.goodput_calculator.get_job_goodput()

    # Validate that the cache is updated correctly.
    cached_goodput_info = (
        self.goodput_calculator._goodput_cache.get_goodput_info()
    )
    # Validate productive time,
    expected_productive_time = _TEST_STEP_TIME * _TEST_TOTAL_STEPS
    self.assertAlmostEqual(
        cached_goodput_info.total_productive_time,
        expected_productive_time.total_seconds(),
    )
    # Validate that previous progress is now unproductive and marked as
    # wasted progress).
    self.assertNotEmpty(cached_goodput_info.total_unproductive_time)
    self.assertIn(
        BadputType.WASTED_PROGRESS_FROM_DISRUPTION,
        cached_goodput_info.total_unproductive_time,
    )
    expected_unproductive_time = (
        total_time.total_seconds() - expected_productive_time.total_seconds()
    )
    cached_unproductive_time = sum(
      value if isinstance(value, float) else sum(value.values())
      for badput_type, value in cached_goodput_info.total_unproductive_time.items()
      if badput_type != BadputType.DATA_LOADING_ASYNC
    )

    self.assertAlmostEqual(
        cached_unproductive_time,
        expected_unproductive_time,
        delta=0.1,
    )
    expected_infrastructure_recovery_from_disruption = (
        disruption_time + (restart_step - 2) * _TEST_STEP_TIME
    )
    self.assertAlmostEqual(
        cached_goodput_info.total_unproductive_time[
            BadputType.INFRASTRUCTURE_RECOVERY_FROM_DISRUPTION
        ],
        expected_infrastructure_recovery_from_disruption.total_seconds(),
        delta=0.1,
    )

  def test_badput_calculator_infrastructure_badput_from_disruption(self):
    """Validate computation of badput due to infrastructure recovery from disruptions."""

    job_start_time = datetime.datetime.now(datetime.timezone.utc)
    self.goodput_recorder.record_job_start_time(job_start_time)

    # Mock TPU initialization.
    self.goodput_recorder.record_tpu_init_start_time(job_start_time)
    self.goodput_recorder.record_tpu_init_end_time(
        job_start_time + _TEST_TPU_INIT_TIME
    )
    # Mock training preparation.
    self.goodput_recorder.record_training_preparation_start_time(
        job_start_time + _TEST_TPU_INIT_TIME
    )
    self.goodput_recorder.record_training_preparation_end_time(
        job_start_time + _TEST_TPU_INIT_TIME + _TEST_TRAINING_PREPARATION_TIME
    )
    # Mock data loading.
    self.goodput_recorder.record_data_loading_start_time(
        job_start_time + _TEST_TPU_INIT_TIME + _TEST_TRAINING_PREPARATION_TIME
    )
    self.goodput_recorder.record_data_loading_end_time(
        job_start_time
        + _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
    )

    # Mock training.
    step_start_time = (
        job_start_time
        + _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
    )
    # Keep track of the last disrupted step.
    restart_from_step = 2
    last_disrupted_step = _TEST_TOTAL_STEPS - restart_from_step
    last_disrupted_step_start_time = step_start_time

    # All steps but first progress with average step time.
    for step in range(_TEST_TOTAL_STEPS):
      # Record step time
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME
      # Add startup badput during the first step
      if step == 0:
        step_start_time += _TEST_FIRST_STEP_EXTRA_TIME
      if step == last_disrupted_step:
        last_disrupted_step_start_time = step_start_time

    # Simulate a disruption.
    disruption_time = datetime.timedelta(seconds=5)

    job_restart_time = step_start_time + disruption_time
    self.goodput_recorder.record_job_start_time(job_restart_time)
    step_start_time = (
        job_restart_time
        + _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
    )

    # All steps but first progress with average step time.
    for step in range(restart_from_step, _TEST_TOTAL_STEPS):
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME
      if step == restart_from_step:
        step_start_time += _TEST_FIRST_STEP_EXTRA_TIME

    total_time = (
        _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
        + _TEST_FIRST_STEP_EXTRA_TIME
        + _TEST_STEP_TIME * _TEST_TOTAL_STEPS
        + disruption_time
        + _TEST_TPU_INIT_TIME
        + _TEST_TRAINING_PREPARATION_TIME
        + _TEST_DATA_LOADING_TIME
        + _TEST_FIRST_STEP_EXTRA_TIME
        + (_TEST_TOTAL_STEPS - restart_from_step) * _TEST_STEP_TIME
    )

    job_end_time = job_start_time + total_time
    self.goodput_recorder.record_job_end_time(job_end_time)

    # Compute Badput.
    _, computed_badput_breakdown, _ = self.goodput_calculator.get_job_goodput(
        include_badput_breakdown=True
    )

    expected_badput_due_to_infrastructure_recovery = (
        ((job_restart_time - last_disrupted_step_start_time).total_seconds())
        / total_time.total_seconds()
        * 100
    )

    self.assertNotEmpty(computed_badput_breakdown)
    self.assertIn(
        BadputType.INFRASTRUCTURE_RECOVERY_FROM_DISRUPTION,
        computed_badput_breakdown,
    )
    self.assertAlmostEqual(
        computed_badput_breakdown[
            BadputType.INFRASTRUCTURE_RECOVERY_FROM_DISRUPTION
        ],
        expected_badput_due_to_infrastructure_recovery,
        delta=0.1,
    )


class GoodputStepDeviationConcurrencyTest(googletest.TestCase):

  def setUp(self):
    super().setUp()
    self.job_name = f'test-concurrent-run-{self.id().split(".")[-1]}'
    self.logger_name = 'test-concurrent-log'
    self.temp_dir = self.create_tempdir().full_path
    self.mock_cloud_logger = MockCloudLogger(self.job_name, self.logger_name)
    self.goodput_recorder = goodput.GoodputRecorder(
        self.job_name,
        self.logger_name,
        True,
        self.mock_cloud_logger,
    )
    self.goodput_calculator = goodput.GoodputCalculator(
        self.job_name,
        self.logger_name,
        self.mock_cloud_logger,
        cache_dir=self.temp_dir,
    )
    self._mock_sample_program()

  def _mock_sample_program(self):
    self.goodput_recorder.record_job_start_time(_TEST_JOB_START_TIME)
    step_time = _TEST_STEP_START_TIME
    for step in range(_TEST_TOTAL_STEPS):
      self.goodput_recorder.record_step_start_time(step, step_time)
      step_time += _TEST_STEP_TIME
    self.goodput_recorder.record_job_end_time(_TEST_JOB_END_TIME)

  def test_concurrent_goodput_and_step_deviation(self):
    """Test concurrent access to Goodput and Step Deviation calculations."""
    errors = []

    def compute_goodput():
      try:
        for _ in range(10):
          self.goodput_calculator.get_job_goodput()
      except (
          ValueError,
          TypeError,
          KeyError,
      ) as e:
        errors.append(f'Goodput thread error: {e}')

    def compute_step_deviation():
      try:
        for _ in range(10):
          self.goodput_calculator.get_step_deviation()
      except (
          ValueError,
          TypeError,
      ) as e:
        errors.append(f'Step deviation thread error: {e}')

    threads = []
    thread_count = 5
    for _ in range(thread_count):
      threads.append(threading.Thread(target=compute_goodput))
      threads.append(threading.Thread(target=compute_step_deviation))

    for t in threads:
      t.start()
    for t in threads:
      t.join()
    self.assertEmpty(errors, msg=f'Errors occurred in concurrent threads: {errors}')


class GoodputExclusionIntegrationTest(googletest.TestCase):
  """Integration tests for the Goodput Exclusion API."""

  def setUp(self):
    super().setUp()
    self.job_name = f'test-exclusion-run-{self.id().split(".")[-1]}'
    self.logger_name = 'test-exclusion-log'
    self.temp_dir = self.create_tempdir().full_path
    self.mock_cloud_logger = MockCloudLogger(self.job_name, self.logger_name)
    self.goodput_recorder = goodput.GoodputRecorder(
        self.job_name,
        self.logger_name,
        True,
        self.mock_cloud_logger,
    )
    self.goodput_calculator = goodput.GoodputCalculator(
        self.job_name,
        self.logger_name,
        self.mock_cloud_logger,
        cache_dir=self.temp_dir,
    )

  def _mock_sample_program_with_badput(self, start_time):
    """Mocks a standard program with TPU Init, Data Loading, and Badput events."""
    mock_current_time = start_time
    delay = datetime.timedelta(seconds=1)

    self.goodput_recorder.record_job_start_time(mock_current_time)

    # TPU Init
    mock_current_time += delay
    self.goodput_recorder.record_tpu_init_start_time(mock_current_time)
    mock_current_time += _TEST_TPU_INIT_TIME
    self.goodput_recorder.record_tpu_init_end_time(mock_current_time)

    # Training Prep
    mock_current_time += delay
    self.goodput_recorder.record_training_preparation_start_time(
        mock_current_time
    )
    mock_current_time += _TEST_TRAINING_PREPARATION_TIME
    self.goodput_recorder.record_training_preparation_end_time(
        mock_current_time
    )

    # Data Loading
    mock_current_time += delay
    self.goodput_recorder.record_data_loading_start_time(mock_current_time)
    mock_current_time += _TEST_DATA_LOADING_TIME
    self.goodput_recorder.record_data_loading_end_time(mock_current_time)

    # 5 Steps of Training
    mock_current_time += delay
    custom_badput_event_frequency = 3
    for step in range(_TEST_TOTAL_STEPS):
      step_start_time = mock_current_time
      self.goodput_recorder.record_step_start_time(step, step_start_time)

      # Data Loading
      self.goodput_recorder.record_data_loading_start_time(mock_current_time)
      mock_current_time += _TEST_DATA_LOADING_TIME
      self.goodput_recorder.record_data_loading_end_time(mock_current_time)

      # Custom Badput
      if step % custom_badput_event_frequency == 0:
        self.goodput_recorder.record_custom_badput_event_start_time(
            mock_current_time, 'test_sync'
        )
        mock_current_time += _TEST_CUSTOM_BADPUT_TIME
        self.goodput_recorder.record_custom_badput_event_end_time(
            mock_current_time, 'test_sync'
        )

      mock_current_time += _TEST_STEP_TIME

    self.goodput_recorder.record_job_end_time(mock_current_time)

  def test_basic_exclusion_reduces_productive_time(self):
    """Verifies that excluding a productive interval reduces Goodput."""
    job_start_time = datetime.datetime(
        2025, 1, 1, 10, 0, 0, tzinfo=datetime.timezone.utc
    )
    self.goodput_recorder.record_job_start_time(job_start_time)

    step_start = job_start_time + datetime.timedelta(seconds=10)
    self.goodput_recorder.record_step_start_time(0, step_start)
    exclusion_start = step_start

    step_start += datetime.timedelta(seconds=10)
    self.goodput_recorder.record_step_start_time(1, step_start)

    job_end = step_start + datetime.timedelta(seconds=10)
    self.goodput_recorder.record_job_end_time(job_end)

    exclusion_end = exclusion_start + datetime.timedelta(seconds=5)
    exclusions = [(exclusion_start, exclusion_end)]

    goodput_pct, breakdown, _, excluded_time = (
        self.goodput_calculator.get_job_goodput_with_exclusions(
            exclusions, include_badput_breakdown=True
        )
    )

    self.assertEqual(excluded_time, 5.0)
    self.assertAlmostEqual(goodput_pct, 60.0)

    self.assertAlmostEqual(breakdown[BadputType.OTHER], 40.0)

  def test_exclusion_masking_badput_event(self):
    """Verifies that excluding a Badput event (TPU Init) removes it from breakdown."""
    job_start_time = datetime.datetime(
        2025, 1, 1, 12, 0, 0, tzinfo=datetime.timezone.utc
    )
    self.goodput_recorder.record_job_start_time(job_start_time)
    # TPU Init: 10s
    self.goodput_recorder.record_tpu_init_start_time(job_start_time)
    tpu_end = job_start_time + datetime.timedelta(seconds=10)
    self.goodput_recorder.record_tpu_init_end_time(tpu_end)

    # Gap (Other Badput): 10s -> 20s
    step_start = tpu_end + datetime.timedelta(seconds=10)

    self.goodput_recorder.record_step_start_time(0, step_start)
    # Job End: 25s after job start.
    job_end = step_start + datetime.timedelta(seconds=5)
    self.goodput_recorder.record_job_end_time(job_end)

    exclusions = [(job_start_time, tpu_end)]

    _, breakdown, _, excluded_time = (
        self.goodput_calculator.get_job_goodput_with_exclusions(
            exclusions, include_badput_breakdown=True
        )
    )

    self.assertEqual(excluded_time, 10.0)

    # TPU Init Badput should now be 0.0 because it was fully excluded
    self.assertEqual(breakdown[BadputType.TPU_INITIALIZATION], 0.0)

    # Adjusted Total Time = 15s (Total Time - Excluded Time = 25s - 10s)
    # Productive Time = 5s (Step Start 20s -> Job End 25s)
    # Unexcluded Gap: "Other" Badput = Step Start (20s) - TPU End (10s) = 10s.
    # Expected Other Badput = Other Badput / Adjusted Total Time * 100 = 66.66%
    self.assertAlmostEqual(breakdown[BadputType.OTHER], 66.66, delta=0.1)

  def test_exclusion_with_multiple_steps_and_badput(self):
    """Verifies exclusion works correctly with multiple steps and custom badput."""
    job_start_time = datetime.datetime(
        2025, 1, 1, 14, 0, 0, tzinfo=datetime.timezone.utc
    )
    self._mock_sample_program_with_badput(job_start_time)

    entries, _ = self.mock_cloud_logger.read_cloud_logging_entries()

    custom_start = None
    custom_end = None

    for entry in entries:
      if entry.get(goodput._CUSTOM_BADPUT_EVENT_TYPE) == 'test_sync':
        if goodput._CUSTOM_BADPUT_EVENT_START_TIME in entry:
          custom_start = datetime.datetime.fromtimestamp(
              entry[goodput._CUSTOM_BADPUT_EVENT_START_TIME],
              tz=datetime.timezone.utc,
          )
        elif goodput._CUSTOM_BADPUT_EVENT_END_TIME in entry:
          custom_end = datetime.datetime.fromtimestamp(
              entry[goodput._CUSTOM_BADPUT_EVENT_END_TIME],
              tz=datetime.timezone.utc,
          )
          break

    self.assertIsNotNone(custom_start)
    self.assertIsNotNone(custom_end)

    # Exclude this custom badput event
    exclusions = [(custom_start, custom_end)]

    _, _, _, excluded_time = (
        self.goodput_calculator.get_job_goodput_with_exclusions(
            exclusions, include_badput_breakdown=True
        )
    )

    # Verify exclusion matches the custom badput time (10s)
    self.assertEqual(excluded_time, _TEST_CUSTOM_BADPUT_TIME.total_seconds())

  def test_exclusion_during_disruption_recovery(self):
    """Verifies that excluding the disruption gap removes Infrastructure Recovery badput."""
    job_start_time = datetime.datetime(
        2025, 1, 1, 16, 0, 0, tzinfo=datetime.timezone.utc
    )
    self.goodput_recorder.record_job_start_time(job_start_time)
    self.goodput_recorder.record_step_start_time(0, job_start_time)

    restart_time = job_start_time + datetime.timedelta(seconds=20)
    self.goodput_recorder.record_job_start_time(restart_time)
    self.goodput_recorder.record_step_start_time(0, restart_time)
    self.goodput_recorder.record_job_end_time(
        job_start_time + datetime.timedelta(seconds=30)
    )

    _, badput_breakdown, _, _ = (
        self.goodput_calculator.get_job_goodput_with_exclusions(
            [], include_badput_breakdown=True
        )
    )
    self.assertGreater(
        badput_breakdown.get(
            BadputType.INFRASTRUCTURE_RECOVERY_FROM_DISRUPTION, 0.0
        ),
        0.0,
    )
    exclusions = [(job_start_time, restart_time)]

    _, breakdown, _, excluded_time = (
        self.goodput_calculator.get_job_goodput_with_exclusions(
            exclusions, include_badput_breakdown=True
        )
    )

    self.assertEqual(excluded_time, 20.0)

    # Infrastructure Recovery Badput should now be 0.0 since it was excluded.
    self.assertEqual(
        breakdown.get(BadputType.INFRASTRUCTURE_RECOVERY_FROM_DISRUPTION, 0.0),
        0.0,
    )

  def test_exclusion_masking_training_prep(self):
    """Verifies training prep badput is correctly adjusted when excluded."""
    job_start_time = datetime.datetime(
        2025, 1, 1, 12, 0, 0, tzinfo=datetime.timezone.utc
    )
    self.goodput_recorder.record_job_start_time(job_start_time)

    self.goodput_recorder.record_training_preparation_start_time(job_start_time)
    prep_end = job_start_time + datetime.timedelta(seconds=10)
    self.goodput_recorder.record_training_preparation_end_time(prep_end)

    step_start = job_start_time + datetime.timedelta(seconds=20)
    self.goodput_recorder.record_step_start_time(0, step_start)

    job_end = job_start_time + datetime.timedelta(seconds=25)
    self.goodput_recorder.record_job_end_time(job_end)

    # Exclusion: 5s -> 15s (Overlaps last 5s of Prep + first 5s of gap)
    exclusion_start = job_start_time + datetime.timedelta(seconds=5)
    exclusion_end = job_start_time + datetime.timedelta(seconds=15)
    exclusions = [(exclusion_start, exclusion_end)]

    _, breakdown, _, excluded_time = (
        self.goodput_calculator.get_job_goodput_with_exclusions(
            exclusions, include_badput_breakdown=True
        )
    )

    # Overlap of 5s with training prep.
    self.assertEqual(excluded_time, 5.0)

    # Adjusted training prep badput: 5s. (5s overlap / 10s original)
    # Adjusted Job Time: 15s (total_time - excluded_time) = 25s - 5s = 20s
    # Expected Training Prep Badput: 5s / 20s * 100 = 25%
    self.assertAlmostEqual(
        breakdown[BadputType.TRAINING_PREP], 25, delta=0.1
    )

  def test_checkpoint_badput_skipped_for_uncompleted_step(self):
    """Validates checkpoint save badput does not cause negative productive time if step did not complete."""
    job_start_time = datetime.datetime(
        2026, 8, 27, 15, 50, 0, tzinfo=datetime.timezone.utc
    )
    self.goodput_recorder.record_job_start_time(job_start_time)
    step_start = job_start_time + datetime.timedelta(seconds=10)
    self.goodput_recorder.record_step_start_time(0, step_start)

    save_stats = MockSaveStepStatistics(
        step=0,
        event_type='save',
        directory='gs://bucket/path',
        checkpoint_manager_blocking_start_time=step_start.timestamp() + 5.0,
        checkpoint_manager_blocking_duration_secs=3.0,
        synchronous=True,
    )
    self.mock_cloud_logger.write_cloud_logging_entry(asdict(save_stats))

    goodput_pct, breakdown, max_step = self.goodput_calculator.get_job_goodput(
        include_badput_breakdown=True
    )
    self.assertEqual(goodput_pct, 0.0)
    self.assertEqual(max_step, 0)
    self.assertGreater(
        breakdown.get(BadputType.UNPRODUCTIVE_CHECKPOINT_SAVE_TIME, 0.0), 0.0
    )

  def test_checkpoint_save_on_compilation_step_not_double_subtracted(self):
    """Validates checkpoint save on compilation step is deducted before startup_extra_time."""
    job_start_time = datetime.datetime(
        2026, 8, 27, 16, 0, 0, tzinfo=datetime.timezone.utc
    )
    self.goodput_recorder.record_job_start_time(job_start_time)

    # Step 0: 3s execution + 10s compilation + 4s save = 17s total delta
    s0 = job_start_time
    self.goodput_recorder.record_step_start_time(0, s0)
    save_stats = MockSaveStepStatistics(
        step=0,
        event_type='save',
        directory='gs://bucket/path',
        checkpoint_manager_blocking_start_time=s0.timestamp() + 13.0,
        checkpoint_manager_blocking_duration_secs=4.0,
        synchronous=True,
    )
    self.mock_cloud_logger.write_cloud_logging_entry(asdict(save_stats))

    # Step 1: 3s execution
    s1 = s0 + datetime.timedelta(seconds=17)
    self.goodput_recorder.record_step_start_time(1, s1)

    # Step 2: 3s execution
    s2 = s1 + datetime.timedelta(seconds=3)
    self.goodput_recorder.record_step_start_time(2, s2)
    job_end = s2 + datetime.timedelta(seconds=3)
    self.goodput_recorder.record_job_end_time(job_end)

    # Total time = 23s. Productive = 3 steps * 3s = 9s.
    # Startup = 10s. Checkpoint save = 4s.
    goodput_pct, breakdown, _ = self.goodput_calculator.get_job_goodput(
        include_badput_breakdown=True
    )
    self.assertAlmostEqual(goodput_pct, (9.0 / 23.0) * 100, delta=0.1)
    self.assertAlmostEqual(
        breakdown[BadputType.PROGRAM_STARTUP], (10.0 / 23.0) * 100, delta=0.1
    )
    self.assertAlmostEqual(
        breakdown[BadputType.UNPRODUCTIVE_CHECKPOINT_SAVE_TIME],
        (4.0 / 23.0) * 100,
        delta=0.1,
    )

  def test_get_timestamp_from_log_entry_ignores_durations_and_nones(self):
    """Validates get_timestamp_from_log_entry ignores duration fields and None values."""
    expected_ts = 1787865289.9484715
    entry = {
        'time_between_consecutive_saves_sec': 1008.38,
        'preemption_received_at': None,
        'checkpoint_manager_blocking_duration_secs': 2.86,
        'checkpoint_manager_blocking_start_time': expected_ts,
        'get_old_steps_start_time': expected_ts + 2.86,
        'synchronous': True,
    }
    ts = get_timestamp_from_log_entry(entry)
    self.assertIsNotNone(ts)
    self.assertAlmostEqual(ts.timestamp(), expected_ts, places=3)

  def test_checkpoint_save_multi_worker_averaging_and_local_plus_persistent(
      self,
  ):
    """Validates multi-worker save averaging and local+persistent saves."""
    job_start_time = datetime.datetime(
        2026, 8, 27, 17, 0, 0, tzinfo=datetime.timezone.utc
    )
    self.goodput_recorder.record_job_start_time(job_start_time)

    # Step 0: 4s compute + 4s avg persistent save (3s and 5s across 2 workers)
    # + 2s local save = 10s total delta.
    s0 = job_start_time
    self.goodput_recorder.record_step_start_time(0, s0)
    for worker_save_dur in (3.0, 5.0):
      self.mock_cloud_logger.write_cloud_logging_entry(
          asdict(
              MockSaveStepStatistics(
                  step=0,
                  event_type='save',
                  directory='gs://bucket/persistent',
                  checkpoint_manager_blocking_start_time=s0.timestamp() + 4.0,
                  checkpoint_manager_blocking_duration_secs=worker_save_dur,
                  synchronous=True,
              )
          )
      )
    self.mock_cloud_logger.write_cloud_logging_entry(
        asdict(
            MockSaveStepStatistics(
                step=0,
                event_type='save',
                directory='/local/ramdisk/ckpt',
                checkpoint_manager_blocking_start_time=s0.timestamp() + 8.0,
                checkpoint_manager_blocking_duration_secs=2.0,
                synchronous=True,
            )
        )
    )

    # Step 1: 4s compute + 1.5s local save + 2.5s persistent save (with
    # checkpoint_manager_blocking_start_time=None to exercise
    # _compute_remaining_checkpoint_save_badput).
    s1 = s0 + datetime.timedelta(seconds=10)
    self.goodput_recorder.record_step_start_time(1, s1)
    self.mock_cloud_logger.write_cloud_logging_entry(
        asdict(
            MockSaveStepStatistics(
                step=1,
                event_type='save',
                directory='/local/ramdisk/ckpt',
                checkpointer_blocking_start_time=s1.timestamp() + 1.0,
                checkpoint_manager_blocking_duration_secs=1.5,
                synchronous=True,
            )
        )
    )
    self.mock_cloud_logger.write_cloud_logging_entry(
        asdict(
            MockSaveStepStatistics(
                step=1,
                event_type='save',
                directory='gs://bucket/persistent',
                checkpointer_blocking_start_time=s1.timestamp() + 2.0,
                checkpoint_manager_blocking_duration_secs=2.5,
                synchronous=True,
            )
        )
    )

    # Step 2: 4s compute.
    s2 = s1 + datetime.timedelta(seconds=8)
    self.goodput_recorder.record_step_start_time(2, s2)
    job_end = s2 + datetime.timedelta(seconds=4)
    self.goodput_recorder.record_job_end_time(job_end)

    # Total job time = 22s. Productive time = 3 steps * 4s = 12s.
    # Checkpoint save badput = (4s + 2s on Step 0) + (1.5s + 2.5s on Step 1).
    goodput_pct, breakdown, _ = self.goodput_calculator.get_job_goodput(
        include_badput_breakdown=True
    )
    self.assertAlmostEqual(goodput_pct, (12.0 / 22.0) * 100, delta=0.1)
    self.assertAlmostEqual(
        breakdown[BadputType.UNPRODUCTIVE_CHECKPOINT_SAVE_TIME],
        (10.0 / 22.0) * 100,
        delta=0.1,
    )

  def test_multi_segment_rollback_to_earlier_step_than_previous_segment(self):
    """Validates rollback to a step earlier than the disrupted segment start."""
    t0 = datetime.datetime(2026, 8, 27, 18, 0, 0, tzinfo=datetime.timezone.utc)
    self.goodput_recorder.record_job_start_time(t0)

    # Run 1 executes steps 0, 1, 2 (5s each), disrupted at step 3 (t=15s).
    self.goodput_recorder.record_step_start_time(0, t0)
    self.goodput_recorder.record_step_start_time(
        1, t0 + datetime.timedelta(seconds=5)
    )
    self.goodput_recorder.record_step_start_time(
        2, t0 + datetime.timedelta(seconds=10)
    )
    self.goodput_recorder.record_step_start_time(
        3, t0 + datetime.timedelta(seconds=15)
    )

    # Run 2 restarts at t=20s from local checkpoint at step 2, runs 2->3 (5s).
    t_r2 = t0 + datetime.timedelta(seconds=20)
    self.goodput_recorder.record_job_start_time(t_r2)
    self.goodput_recorder.record_step_start_time(2, t_r2)
    self.goodput_recorder.record_step_start_time(
        3, t_r2 + datetime.timedelta(seconds=5)
    )

    # Run 3 restarts at t=30s from older persistent checkpoint at step 1
    # (curr_step=1 < Run 2 min_step=2) and runs steps 1, 2, 3 to completion.
    t_r3 = t0 + datetime.timedelta(seconds=30)
    self.goodput_recorder.record_job_start_time(t_r3)
    self.goodput_recorder.record_step_start_time(1, t_r3)
    self.goodput_recorder.record_step_start_time(
        2, t_r3 + datetime.timedelta(seconds=5)
    )
    self.goodput_recorder.record_step_start_time(
        3, t_r3 + datetime.timedelta(seconds=10)
    )
    job_end = t_r3 + datetime.timedelta(seconds=15)
    self.goodput_recorder.record_job_end_time(job_end)

    # Total time = 45s. Productive = 4 steps * 5s = 20s.
    # Wasted progress = Run 1 steps 1,2 (10s) + Run 2 step 2 (5s) = 15s.
    # Infra recovery = (20-15) + (30-25) = 10s.
    goodput_pct, breakdown, max_step = self.goodput_calculator.get_job_goodput(
        include_badput_breakdown=True
    )
    self.assertEqual(max_step, 3)
    self.assertAlmostEqual(goodput_pct, (20.0 / 45.0) * 100, delta=0.1)
    self.assertAlmostEqual(
        breakdown[BadputType.WASTED_PROGRESS_FROM_DISRUPTION],
        (15.0 / 45.0) * 100,
        delta=0.1,
    )
    self.assertAlmostEqual(
        breakdown[BadputType.INFRASTRUCTURE_RECOVERY_FROM_DISRUPTION],
        (10.0 / 45.0) * 100,
        delta=0.1,
    )


class LateEntriesTest(googletest.TestCase):
  """Incremental reads pick up entries that became visible late."""

  def setUp(self):
    super().setUp()
    self.job_name = f'test-run-{self.id().split(".")[-1]}'
    self.logger_name = 'test-log'
    self.temp_dir = self.create_tempdir().full_path
    self.mock_cloud_logger = MockCloudLogger(self.job_name, self.logger_name)
    self.goodput_recorder = goodput.GoodputRecorder(
        self.job_name,
        self.logger_name,
        True,
        self.mock_cloud_logger,
    )
    self.goodput_calculator = self._make_calculator()

  def _make_calculator(self, **kwargs):
    return goodput.GoodputCalculator(
        self.job_name,
        self.logger_name,
        self.mock_cloud_logger,
        cache_dir=self.temp_dir,
        **kwargs,
    )

  def _step_time(self, offset_seconds):
    return _TEST_STEP_START_TIME + datetime.timedelta(seconds=offset_seconds)

  def _record_steps(self, steps_and_offsets):
    for step, offset_seconds in steps_and_offsets:
      self.goodput_recorder.record_step_start_time(
          step, self._step_time(offset_seconds)
      )

  def _fetch(self, calculator=None, query_time=None):
    calculator = calculator or self.goodput_calculator
    query_time = query_time or datetime.datetime.now(datetime.timezone.utc)
    return calculator._fetch_new_entries(query_time)

  def test_defaults(self):
    self.assertEqual(self.goodput_calculator._read_overlap_seconds, 300.0)
    self.assertEqual(self.goodput_calculator._read_lag_seconds, 0.0)
    self.assertEqual(
        self.goodput_calculator._goodput_cache._read_overlap_seconds, 300.0
    )

  def test_late_entry_is_read_once_and_cursor_does_not_move_backward(self):
    self.goodput_recorder.record_job_start_time(_TEST_JOB_START_TIME)
    self._record_steps([(0, 0), (1, 3), (2, 6), (3, 9)])
    self.assertLen(self._fetch(), 5)
    cache = self.goodput_calculator._goodput_cache
    self.assertEqual(cache.get_last_entry_info()[0], self._step_time(9))

    # A data loading entry from step 1 becomes visible after the cursor passed
    # its timestamp.
    late_time = self._step_time(4)
    self.goodput_recorder.record_data_loading_start_time(late_time)

    late_entries = self._fetch()
    self.assertLen(late_entries, 1)
    self.assertEqual(
        late_entries[0][goodput._DATA_LOADING_START_TIME], late_time.timestamp()
    )
    self.assertEqual(cache.get_last_entry_info()[0], self._step_time(9))
    self.assertEmpty(self._fetch())
    self.assertLen(cache.get_cached_entries(), 6)

  def test_entries_inside_overlap_are_not_returned_twice(self):
    self.goodput_recorder.record_job_start_time(_TEST_JOB_START_TIME)
    self._record_steps([(0, 0), (1, 3), (2, 6)])
    self.assertLen(self._fetch(), 4)

    with mock.patch.object(
        self.mock_cloud_logger,
        'read_new_entries',
        wraps=self.mock_cloud_logger.read_new_entries,
    ) as read_new_entries:
      self.assertEmpty(self._fetch())
      self.assertEmpty(self._fetch())

    # Both reads re-checked the overlap window with the ids already cached.
    self.assertLen(read_new_entries.call_args_list, 2)
    for call in read_new_entries.call_args_list:
      _, _, overlap_seconds, known_entry_ids = call.args
      self.assertEqual(overlap_seconds, 300.0)
      self.assertLen(known_entry_ids, 4)
    cache = self.goodput_calculator._goodput_cache
    self.assertLen(cache.get_cached_entries(), 4)

  def test_cached_entries_are_chronological_after_late_entries(self):
    self.goodput_recorder.record_job_start_time(_TEST_JOB_START_TIME)
    self._record_steps([(0, 0), (1, 3), (3, 9)])
    self.assertLen(self._fetch(), 4)

    # Step 2 and a synchronous save during step 1 arrive after step 3.
    self._record_steps([(2, 6)])
    self.mock_cloud_logger.write_cloud_logging_entry(
        asdict(
            MockSaveStepStatistics(
                step=1,
                directory='gs://bucket/path',
                checkpoint_manager_blocking_start_time=self._step_time(
                    4
                ).timestamp(),
                checkpoint_manager_blocking_duration_secs=1.0,
                synchronous=True,
            )
        )
    )
    self.assertLen(self._fetch(), 2)

    cached_entries = self.goodput_calculator._goodput_cache.get_cached_entries()
    self.assertEqual(
        [entry.get(goodput._STEP_COUNT) for entry in cached_entries],
        [None, 0, 1, None, 2, 3],
    )
    self.assertEqual(cached_entries[3]['event_type'], 'save')
    step_times = self.goodput_calculator._get_step_times(cached_entries)
    self.assertEqual(step_times, {0: 3.0, 1: 2.0, 2: 3.0})

  def test_timeline_without_cursor_is_read_again(self):
    self.goodput_recorder.record_job_start_time(_TEST_JOB_START_TIME)
    self._record_steps([(0, 0), (1, 3)])
    self.assertLen(self._fetch(), 3)
    cache = self.goodput_calculator._goodput_cache

    # Metadata lost between processes: the new calculator starts over.
    os.remove(cache._local_metadata_path)
    with self.assertLogs(level='WARNING'):
      resumed_calculator = self._make_calculator()
    self.assertTrue(resumed_calculator._goodput_cache.is_cache_empty())
    self.assertLen(self._fetch(resumed_calculator), 3)
    self.assertLen(
        resumed_calculator._goodput_cache.get_cached_entries(), 3
    )

    # Cursor lost at runtime: the next fetch starts over as well.
    resumed_calculator._goodput_cache._last_entry_info = None
    with self.assertLogs(level='WARNING'):
      self.assertLen(self._fetch(resumed_calculator), 3)
    self.assertLen(
        resumed_calculator._goodput_cache.get_cached_entries(), 3
    )

  def test_read_lag_shifts_upper_bound(self):
    calculator = self._make_calculator(read_lag_seconds=10.0)
    self.goodput_recorder.record_job_start_time(_TEST_JOB_START_TIME)
    self._record_steps([(0, 0)])
    self.assertLen(self._fetch(calculator, self._step_time(20)), 2)

    self._record_steps([(1, 5), (2, 15)])
    # Reads stop 10 s before the query time, so step 2 is left for later.
    self.assertLen(self._fetch(calculator, self._step_time(20)), 1)
    self.assertEqual(
        calculator._goodput_cache.get_last_entry_info()[0], self._step_time(5)
    )
    self.assertEmpty(self._fetch(calculator, self._step_time(14)))
    self.assertLen(self._fetch(calculator, self._step_time(30)), 1)
    self.assertEmpty(self._fetch(calculator, self._step_time(30)))

  def test_read_knobs_from_environment(self):
    with mock.patch.dict(
        os.environ,
        {
            'ML_GOODPUT_READ_OVERLAP_SECONDS': '42.5',
            'ML_GOODPUT_READ_LAG_SECONDS': '7',
        },
    ):
      calculator = self._make_calculator(
          read_overlap_seconds=1.0, read_lag_seconds=2.0
      )
    self.assertEqual(calculator._read_overlap_seconds, 42.5)
    self.assertEqual(calculator._read_lag_seconds, 7.0)
    self.assertEqual(calculator._goodput_cache._read_overlap_seconds, 42.5)

    with mock.patch.dict(
        os.environ,
        {
            'ML_GOODPUT_READ_OVERLAP_SECONDS': 'soon',
            'ML_GOODPUT_READ_LAG_SECONDS': '-1',
        },
    ):
      with self.assertLogs(level='WARNING') as logs:
        calculator = self._make_calculator(
            read_overlap_seconds=1.0, read_lag_seconds=2.0
        )
    self.assertEqual(calculator._read_overlap_seconds, 1.0)
    self.assertEqual(calculator._read_lag_seconds, 2.0)
    self.assertLen(logs.output, 2)


class IntervalLateEntriesTest(googletest.TestCase):
  """Sliding interval queries pick up entries that became visible late."""

  def setUp(self):
    super().setUp()
    self.job_name = f'test-run-{self.id().split(".")[-1]}'
    self.logger_name = 'test-log'
    self.mock_cloud_logger = MockCloudLogger(self.job_name, self.logger_name)
    self.goodput_recorder = goodput.GoodputRecorder(
        self.job_name,
        self.logger_name,
        True,
        self.mock_cloud_logger,
    )
    self.goodput_calculator = self._make_calculator()
    self.goodput_recorder.record_job_start_time(_TEST_JOB_START_TIME)
    self._record_steps([(0, 0), (1, 3), (2, 6), (3, 9)])

  def _make_calculator(self, **kwargs):
    return goodput.GoodputCalculator(
        self.job_name,
        self.logger_name,
        self.mock_cloud_logger,
        cache_dir=self.create_tempdir().full_path,
        **kwargs,
    )

  def _step_time(self, offset_seconds):
    return _TEST_STEP_START_TIME + datetime.timedelta(seconds=offset_seconds)

  def _record_steps(self, steps_and_offsets):
    for step, offset_seconds in steps_and_offsets:
      self.goodput_recorder.record_step_start_time(
          step, self._step_time(offset_seconds)
      )

  def _record_synchronous_save(self, step, offset_seconds, duration):
    self.mock_cloud_logger.write_cloud_logging_entry(
        asdict(
            MockSaveStepStatistics(
                step=step,
                directory='gs://bucket/path',
                checkpoint_manager_blocking_start_time=self._step_time(
                    offset_seconds
                ).timestamp(),
                checkpoint_manager_blocking_duration_secs=duration,
                synchronous=True,
            )
        )
    )

  def _query(self, start_offset, end_offset, calculator=None):
    calculator = calculator or self.goodput_calculator
    return calculator.get_job_goodput_interval(
        self._step_time(start_offset), self._step_time(end_offset)
    )

  def _window_step_counts(self, calculator=None):
    calculator = calculator or self.goodput_calculator
    return [
        entry.get(goodput._STEP_COUNT) for entry in calculator._interval_entries
    ]

  def test_slide_reads_late_entry_once(self):
    # Steps 0-3 in the window: 9 s of training, all productive.
    computed_goodput, _, last_step, total_job_time, _ = self._query(-1, 10)
    self.assertAlmostEqual(computed_goodput, 100.0, delta=0.01)
    self.assertEqual((last_step, total_job_time), (2, 9.0))
    self.assertEqual(
        self.goodput_calculator._last_interval_entry_info[0],
        self._step_time(9),
    )

    # A 1 s synchronous save during step 1 becomes visible after the cursor
    # passed its timestamp, together with a new step 4.
    self._record_synchronous_save(step=1, offset_seconds=4, duration=1.0)
    self._record_steps([(4, 12)])

    with mock.patch.object(
        self.mock_cloud_logger,
        'read_new_entries',
        wraps=self.mock_cloud_logger.read_new_entries,
    ) as read_new_entries:
      computed_goodput, badput_breakdown, last_step, total_job_time, _ = (
          self._query(1, 13)
      )
    # The overlap reaches back to the first window's start, where ids are
    # known from.
    read_new_entries.assert_called_once_with(
        (self._step_time(9), 'insert-id-5'),
        self._step_time(13),
        10.0,
        mock.ANY,
    )
    self.assertEqual(self._window_step_counts(), [1, None, 2, 3, 4])
    self.assertEqual((last_step, total_job_time), (3, 9.0))
    self.assertAlmostEqual(computed_goodput, 8.0 / 9.0 * 100, delta=0.01)
    self.assertAlmostEqual(
        badput_breakdown[BadputType.UNPRODUCTIVE_CHECKPOINT_SAVE_TIME],
        1.0 / 9.0 * 100,
        delta=0.01,
    )
    self.assertEqual(
        self.goodput_calculator._last_interval_entry_info[0],
        self._step_time(12),
    )

    # The next slide re-checks the overlap with the ids already known and
    # does not add the late entry again.
    with mock.patch.object(
        self.mock_cloud_logger,
        'read_new_entries',
        wraps=self.mock_cloud_logger.read_new_entries,
    ) as read_new_entries:
      computed_goodput, _, last_step, total_job_time, _ = self._query(2, 14)
    _, _, overlap_seconds, known_entry_ids = read_new_entries.call_args.args
    self.assertEqual(overlap_seconds, 13.0)
    self.assertLen(known_entry_ids, 6)
    self.assertEqual(self._window_step_counts(), [1, None, 2, 3, 4])
    self.assertEqual((last_step, total_job_time), (3, 9.0))
    self.assertAlmostEqual(computed_goodput, 8.0 / 9.0 * 100, delta=0.01)

  def test_jump_resets_known_ids_and_reads_window_again(self):
    self._query(-1, 10)
    self.assertLen(self.goodput_calculator._interval_recent_entry_ids, 4)

    # A window that does not slide forward is read in full again.
    with mock.patch.object(
        self.mock_cloud_logger,
        'read_new_entries',
        wraps=self.mock_cloud_logger.read_new_entries,
    ) as read_new_entries:
      _, _, last_step, total_job_time, _ = self._query(-3, 4)
    read_new_entries.assert_called_once_with(
        None, self._step_time(4), 0.0, (), start_time=self._step_time(-3)
    )
    self.assertEqual(self._window_step_counts(), [0, 1])
    self.assertEqual((last_step, total_job_time), (0, 3.0))
    self.assertEqual(
        self.goodput_calculator._interval_recent_entry_ids,
        {'insert-id-2': self._step_time(0), 'insert-id-3': self._step_time(3)},
    )
    self.assertEqual(
        self.goodput_calculator._interval_ids_since, self._step_time(-3)
    )

    # Step 2 was read by the first window; had its id survived the jump, the
    # slide would drop it as already known.
    _, _, last_step, total_job_time, _ = self._query(-2, 8)
    self.assertEqual(self._window_step_counts(), [0, 1, 2])
    self.assertEqual((last_step, total_job_time), (1, 6.0))

  def test_read_lag_shifts_slide_upper_bound(self):
    calculator = self._make_calculator(read_lag_seconds=5.0)
    self._query(-1, 10, calculator)
    self._record_steps([(4, 12), (5, 15)])

    with mock.patch.object(
        self.mock_cloud_logger,
        'read_new_entries',
        wraps=self.mock_cloud_logger.read_new_entries,
    ) as read_new_entries:
      # Reads stop 5 s before the window's end, so step 4 is left for later.
      _, _, last_step, total_job_time, _ = self._query(1, 16, calculator)
      self.assertEqual(read_new_entries.call_args.args[1], self._step_time(11))
      self.assertEqual(self._window_step_counts(calculator), [1, 2, 3])
      self.assertEqual((last_step, total_job_time), (2, 6.0))

      _, _, last_step, total_job_time, _ = self._query(2, 18, calculator)
      self.assertEqual(read_new_entries.call_args.args[1], self._step_time(13))
      self.assertEqual(self._window_step_counts(calculator), [1, 2, 3, 4])
      self.assertEqual((last_step, total_job_time), (3, 9.0))

      # The upper bound never moves before the window's start.
      with self.assertRaisesRegex(ValueError, 'No log entries found'):
        self._query(15, 19, calculator)
      self.assertEqual(read_new_entries.call_args.args[1], self._step_time(15))

  def test_window_entries_are_chronological_after_late_entries(self):
    self.goodput_calculator._get_interval_log_entries(
        self._step_time(-1), self._step_time(10)
    )
    self.assertEqual(self._window_step_counts(), [0, 1, 2, 3])

    # A synchronous save during step 1 and step 4 arrive after step 5.
    self._record_steps([(5, 15)])
    self.goodput_calculator._get_interval_log_entries(
        self._step_time(-1), self._step_time(16)
    )
    self._record_synchronous_save(step=1, offset_seconds=4, duration=1.0)
    self._record_steps([(4, 12)])
    self.goodput_calculator._get_interval_log_entries(
        self._step_time(-1), self._step_time(17)
    )

    entries = self.goodput_calculator._interval_entries
    self.assertEqual(self._window_step_counts(), [0, 1, None, 2, 3, 4, 5])
    self.assertEqual(entries[2]['event_type'], 'save')
    self.assertEqual(
        self.goodput_calculator._get_step_times(entries),
        {0: 3.0, 1: 2.0, 2: 3.0, 3: 3.0, 4: 3.0},
    )

  def _record_step_written_at(self, step, offset_seconds, log_offset_seconds):
    """Records a step start whose entry is written later, as StepClock does."""
    write = self.mock_cloud_logger.write_cloud_logging_entry
    with mock.patch.object(
        self.mock_cloud_logger,
        'write_cloud_logging_entry',
        lambda entry: write(entry, log_time=self._step_time(log_offset_seconds)),
    ):
      self._record_steps([(step, offset_seconds)])

  def _read_window(self, start_offset, end_offset, calculator=None):
    calculator = calculator or self.goodput_calculator
    calculator._get_interval_log_entries(
        self._step_time(start_offset), self._step_time(end_offset)
    )
    return self._window_step_counts(calculator)

  def test_full_read_and_slide_give_the_same_order(self):
    # Step 4 starts at 12 s, but its entry is written at 14 s, after a save
    # that started at 13 s, so log order and entry order differ.
    self._record_synchronous_save(step=4, offset_seconds=13, duration=0.5)
    self._record_step_written_at(
        step=4, offset_seconds=12, log_offset_seconds=14
    )

    full = self._make_calculator()
    self.assertEqual(self._read_window(-1, 15, full), [0, 1, 2, 3, 4, None])
    # A slide that reads nothing new keeps that order.
    self.assertEqual(self._read_window(-1, 16, full), [0, 1, 2, 3, 4, None])

    sliding = self._make_calculator()
    self.assertEqual(self._read_window(-1, 10, sliding), [0, 1, 2, 3])
    self.assertEqual(self._read_window(-1, 15, sliding), [0, 1, 2, 3, 4, None])

  def test_read_overlap_is_zero_without_a_cursor(self):
    calculator = self._make_calculator()
    self.assertEqual(calculator._interval_read_overlap_seconds(), 0.0)
    self._read_window(-1, 10, calculator)
    self.assertEqual(calculator._interval_read_overlap_seconds(), 10.0)
    calculator._reset_interval_cache()
    self.assertEqual(calculator._interval_read_overlap_seconds(), 0.0)

  def test_alternating_window_sizes_read_late_entry_once(self):
    # The rolling-window worker queries every window size on one calculator:
    # each tick the small window slides off the large window's read, then the
    # large window is read in full.
    def tick(end_offset):
      return (
          self._read_window(end_offset - 5, end_offset),
          self._read_window(-1, end_offset),
      )

    self.assertEqual(tick(10), ([2, 3], [0, 1, 2, 3]))
    # A save during step 2 becomes visible after the cursor passed it.
    self._record_synchronous_save(step=2, offset_seconds=8.5, duration=0.4)
    self._record_steps([(4, 12)])
    self.assertEqual(tick(13), ([None, 3, 4], [0, 1, 2, None, 3, 4]))
    self.assertEqual(tick(16), ([4], [0, 1, 2, None, 3, 4]))


class CustomSyncLookupTest(googletest.TestCase):
  """Tests the per-window lookup of custom badput intervals."""

  def test_lookup_returns_intervals_inside_window_in_original_order(self):
    """Validates window bounds are inclusive and the original order is kept."""
    intervals = [
        (12.0, 15.0, 'EVAL'),  # Inside [10, 20].
        (10.0, 20.0, 'SYNC'),  # Exactly the window: inside.
        (18.0, 25.0, 'EVAL'),  # Ends after the window.
        (5.0, 12.0, 'EVAL'),  # Starts before the window.
    ]
    lookup = goodput._custom_sync_lookup(intervals)

    self.assertEqual(
        lookup(10.0, 20.0), [(12.0, 15.0, 'EVAL'), (10.0, 20.0, 'SYNC')]
    )
    self.assertEqual(lookup(20.0, 30.0), [])

  def test_lookup_matches_linear_scan(self):
    """Validates the lookup against a scan over every interval."""
    rng = random.Random(0)
    intervals = []
    for _ in range(500):
      start = rng.uniform(0.0, 1000.0)
      end = start + rng.uniform(0.01, 30.0)
      intervals.append((start, end, rng.choice(['EVAL', 'SYNC'])))
    lookup = goodput._custom_sync_lookup(intervals)

    for _ in range(200):
      window_start = rng.uniform(0.0, 1000.0)
      window_end = window_start + rng.uniform(0.0, 50.0)
      expected = [
          interval
          for interval in intervals
          if window_start <= interval[0] and interval[1] <= window_end
      ]
      self.assertEqual(lookup(window_start, window_end), expected)


class CheckpointRecorderTest(googletest.TestCase):
  """Tests the public checkpoint save/restore recorder methods."""

  def setUp(self):
    super().setUp()
    self.job_name = f'test-run-{self.id().split(".")[-1]}'
    self.logger_name = 'test-log'
    self.mock_cloud_logger = MockCloudLogger(self.job_name, self.logger_name)
    self.goodput_recorder = goodput.GoodputRecorder(
        self.job_name, self.logger_name, True, self.mock_cloud_logger
    )
    self.goodput_calculator = goodput.GoodputCalculator(
        self.job_name,
        self.logger_name,
        self.mock_cloud_logger,
        cache_dir=self.create_tempdir().full_path,
    )

  def _entries(self):
    entries, _ = self.mock_cloud_logger.read_cloud_logging_entries()
    return entries

  def test_save_entry_matches_the_orbax_shape(self):
    self.goodput_recorder.record_checkpoint_save_stats(
        step=1,
        directory='gs://bucket/path',
        checkpoint_manager_blocking_start_time=10.0,
        checkpoint_manager_blocking_duration_secs=6.0,
        synchronous=True,
        wait_for_prev_start_time=10.0,
        wait_for_prev_duration_secs=1.0,
        get_old_steps_start_time=13.0,
        get_old_steps_duration_secs=3.0,
        checkpointer_blocking_start_time=12.0,
        checkpointer_blocking_duration_secs=2.0,
    )
    expected = asdict(
        MockSaveStepStatistics(
            step=1,
            directory='gs://bucket/path',
            synchronous=True,
            wait_for_prev_start_time=10.0,
            wait_for_prev_duration_secs=1.0,
            checkpointer_blocking_start_time=12.0,
            checkpointer_blocking_duration_secs=2.0,
            get_old_steps_start_time=13.0,
            get_old_steps_duration_secs=3.0,
            checkpoint_manager_blocking_start_time=10.0,
            checkpoint_manager_blocking_duration_secs=6.0,
        )
    )
    # Orbax's preemption fields are not part of the public API.
    del expected['reached_preemption'], expected['preemption_received_at']
    self.assertEqual(
        self._entries(), [{goodput._JOB_NAME: self.job_name, **expected}]
    )

  def test_restore_entry_matches_the_orbax_shape(self):
    self.goodput_recorder.record_checkpoint_restore_stats(
        step=1,
        directory='gs://bucket/path',
        checkpoint_manager_start_time=10.0,
        checkpoint_manager_duration_secs=2.0,
    )
    expected = asdict(
        MockRestoreStepStatistics(
            step=1,
            directory='gs://bucket/path',
            checkpointer_start_time=10.0,
            checkpointer_duration_secs=2.0,
            checkpoint_manager_start_time=10.0,
            checkpoint_manager_duration_secs=2.0,
        )
    )
    self.assertEqual(
        self._entries(),
        [{
            goodput._JOB_NAME: self.job_name,
            **expected,
            'broadcast_duration_secs': None,
        }],
    )

  def test_non_positive_durations_are_dropped(self):
    with self.assertLogs(goodput.logger, level='WARNING') as logs:
      self.goodput_recorder.record_checkpoint_save_stats(
          step=1,
          directory='/tmp/ckpt',
          checkpoint_manager_blocking_start_time=10.0,
          checkpoint_manager_blocking_duration_secs=0.0,
      )
      self.goodput_recorder.record_checkpoint_restore_stats(
          step=1,
          directory='/tmp/ckpt',
          checkpoint_manager_start_time=10.0,
          checkpoint_manager_duration_secs=-1.0,
      )
    self.assertLen(logs.output, 2)
    self.assertEmpty(self._entries())

  def test_logging_disabled_writes_nothing(self):
    recorder = goodput.GoodputRecorder(
        self.job_name, self.logger_name, False, None
    )
    recorder.record_checkpoint_save_stats(
        step=1,
        directory='/tmp/ckpt',
        checkpoint_manager_blocking_start_time=10.0,
        checkpoint_manager_blocking_duration_secs=1.0,
    )
    recorder.record_checkpoint_restore_stats(
        step=1,
        directory='/tmp/ckpt',
        checkpoint_manager_start_time=10.0,
        checkpoint_manager_duration_secs=1.0,
    )
    self.assertEmpty(self._entries())

  def _run_job_with_saves(self, saves_by_step, restore_secs=2.0):
    """Records a job whose step N blocks on each save in `saves_by_step[N]`.

    Args:
      saves_by_step: Maps a step to the blocking durations of its saves.
      restore_secs: Duration of the restore recorded before the first step.

    Returns:
      `(goodput_pct, badput, total_secs)` from the real calculator.
    """
    job_start_time = datetime.datetime.now(datetime.timezone.utc)
    self.goodput_recorder.record_job_start_time(job_start_time)
    step_start_time = job_start_time + _TEST_PROGRAM_STARTUP_TIME
    self.goodput_recorder.record_checkpoint_restore_stats(
        step=0,
        directory='gs://bucket/path',
        checkpoint_manager_start_time=job_start_time.timestamp(),
        checkpoint_manager_duration_secs=restore_secs,
    )
    for step in range(_TEST_TOTAL_STEPS):
      self.goodput_recorder.record_step_start_time(step, step_start_time)
      step_start_time += _TEST_STEP_TIME
      for save_secs in saves_by_step.get(step, ()):
        self.goodput_recorder.record_checkpoint_save_stats(
            step=step,
            directory='/local/ckpt',
            checkpoint_manager_blocking_start_time=step_start_time.timestamp(),
            checkpoint_manager_blocking_duration_secs=save_secs,
        )
        step_start_time += datetime.timedelta(seconds=save_secs)
    self.goodput_recorder.record_job_end_time(step_start_time)
    total_secs = (step_start_time - job_start_time).total_seconds()
    goodput_pct, badput, _ = self.goodput_calculator.get_job_goodput(
        include_badput_breakdown=True
    )
    return goodput_pct, badput, total_secs

  def test_recorded_entries_land_in_the_checkpoint_badput_buckets(self):
    restore_secs = 2.0
    save_secs = 4.0
    goodput_pct, badput, total_secs = self._run_job_with_saves(
        {2: [save_secs]}, restore_secs=restore_secs
    )

    self.assertAlmostEqual(
        badput[BadputType.UNPRODUCTIVE_CHECKPOINT_SAVE_TIME],
        save_secs / total_secs * 100,
        delta=0.01,
    )
    self.assertAlmostEqual(
        badput[BadputType.UNPRODUCTIVE_CHECKPOINT_RESTORE_TIME],
        restore_secs / total_secs * 100,
        delta=0.01,
    )
    self.assertAlmostEqual(
        goodput_pct,
        _TEST_STEP_TIME.total_seconds() * _TEST_TOTAL_STEPS / total_secs * 100,
        delta=0.01,
    )

  def test_saves_on_different_steps_are_summed(self):
    # A pinned-memory staging wait blocks on step N+1; it must add to, not
    # average with, the save recorded on step N.
    save_secs, wait_secs = 4.0, 1.0
    goodput_pct, badput, total_secs = self._run_job_with_saves(
        {2: [save_secs], 3: [wait_secs]}
    )

    self.assertAlmostEqual(
        badput[BadputType.UNPRODUCTIVE_CHECKPOINT_SAVE_TIME],
        (save_secs + wait_secs) / total_secs * 100,
        delta=0.01,
    )
    self.assertAlmostEqual(
        goodput_pct,
        _TEST_STEP_TIME.total_seconds() * _TEST_TOTAL_STEPS / total_secs * 100,
        delta=0.01,
    )

  def test_saves_on_the_same_step_are_averaged(self):
    # Documents the one-entry-per-step rule: two entries for one step count as
    # one save of their mean duration.
    first_secs, second_secs = 4.0, 2.0
    _, badput, total_secs = self._run_job_with_saves(
        {2: [first_secs, second_secs]}
    )

    self.assertAlmostEqual(
        badput[BadputType.UNPRODUCTIVE_CHECKPOINT_SAVE_TIME],
        (first_secs + second_secs) / 2 / total_secs * 100,
        delta=0.01,
    )


class CheckpointSaveLookupTest(googletest.TestCase):
  """Tests the step-indexed checkpoint save lookup against linear scanning."""

  def test_indexed_lookup_matches_linear_scan(self):
    rng = random.Random(42)
    save_events = []
    for _ in range(500):
      step = rng.randint(0, 60)
      is_local = rng.choice([True, False])
      start_time = None if rng.random() < 0.1 else rng.uniform(0.0, 500.0)
      duration = rng.uniform(0.1, 5.0)
      save_events.append((step, is_local, start_time, duration))

    indexed = goodput._index_checkpoint_save_events(save_events)
    for step in range(0, 65):
      w_start = rng.uniform(0.0, 450.0)
      w_end = w_start + rng.uniform(5.0, 100.0)
      self.assertEqual(
          goodput.GoodputCalculator._get_checkpoint_save_by_type_in_window(
              indexed, step, w_start, w_end
          ),
          goodput.GoodputCalculator._get_checkpoint_save_by_type_in_window(
              save_events, step, w_start, w_end
          ),
      )
      self.assertEqual(
          goodput.GoodputCalculator._get_checkpoint_save_by_type_in_window(
              indexed, step, w_start, w_end, require_start_time=True
          ),
          goodput.GoodputCalculator._get_checkpoint_save_by_type_in_window(
              [e for e in save_events if e[2] is not None], step, w_start, w_end
          ),
      )


class GoodputCycleCacheTest(googletest.TestCase):
  """Tests per-cycle cached-entries reuse and cleanup in GoodputCalculator."""

  def test_get_job_goodput_reads_cached_entries_once_per_cycle(self):
    job_name = 'test-single-read-cycle'
    mock_logger = MockCloudLogger(job_name, 'test-log')
    recorder = goodput.GoodputRecorder(job_name, 'test-log', True, mock_logger)
    calc = goodput.GoodputCalculator(
        job_name,
        'test-log',
        mock_logger,
        cache_dir=self.create_tempdir().full_path,
    )
    t0 = datetime.datetime(2026, 5, 28, 0, 0, 0, tzinfo=datetime.timezone.utc)
    recorder.record_job_start_time(t0)
    for step in range(5):
      recorder.record_step_start_time(
          step, t0 + datetime.timedelta(seconds=2 * (step + 1))
      )
    recorder.record_job_end_time(t0 + datetime.timedelta(seconds=12))

    with mock.patch.object(
        calc._goodput_cache,
        'get_cached_entries',
        wraps=calc._goodput_cache.get_cached_entries,
    ) as spy_get:
      gp, _, max_step = calc.get_job_goodput(include_badput_breakdown=True)
      calc.get_job_goodput_details()

      self.assertEqual(spy_get.call_count, 1)
      self.assertEqual(max_step, 4)
      self.assertGreater(gp, 0.0)

  def test_cycle_cache_resets_after_error_and_across_cycles(self):
    job_name = 'test-cycle-cache-reset'
    mock_logger = MockCloudLogger(job_name, 'test-log')
    recorder = goodput.GoodputRecorder(job_name, 'test-log', True, mock_logger)
    calc = goodput.GoodputCalculator(
        job_name,
        'test-log',
        mock_logger,
        cache_dir=self.create_tempdir().full_path,
    )
    # Empty logs raise ValueError inside the cycle scope and must clean up.
    with self.assertRaises(ValueError):
      calc.get_job_goodput(include_badput_breakdown=True)
    self.assertFalse(getattr(calc._cycle_state, 'active', False))
    self.assertIsNone(getattr(calc._cycle_state, 'entries', None))

    t0 = datetime.datetime(2026, 5, 28, 0, 0, 0, tzinfo=datetime.timezone.utc)
    recorder.record_job_start_time(t0)
    for step in range(3):
      recorder.record_step_start_time(
          step, t0 + datetime.timedelta(seconds=2 * (step + 1))
      )
    _, _, max_step_1 = calc.get_job_goodput(include_badput_breakdown=True)
    self.assertEqual(max_step_1, 1)

    # New entries logged later must be observed on the next cycle.
    recorder.record_step_start_time(3, t0 + datetime.timedelta(seconds=8))
    recorder.record_job_end_time(t0 + datetime.timedelta(seconds=10))
    _, _, max_step_2 = calc.get_job_goodput(include_badput_breakdown=True)
    self.assertEqual(max_step_2, 3)


if __name__ == '__main__':
  googletest.main()
