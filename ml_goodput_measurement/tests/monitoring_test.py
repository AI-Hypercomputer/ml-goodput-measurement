"""Tests to validate the monitoring module.

This module tests the GoodputMonitor class and its functionality, specifically
the uploading of step deviation, goodput and badput data to Tensorboard.
"""

import json
import multiprocessing
import os
import signal
import subprocess
import sys
import threading
import time
from typing import Any
from unittest import mock

from absl.testing import absltest
from cloud_goodput.ml_goodput_measurement.src import gcp_metrics
from cloud_goodput.ml_goodput_measurement.src import goodput_elastic
from cloud_goodput.ml_goodput_measurement.src import goodput_utils
from cloud_goodput.ml_goodput_measurement.src import monitoring
from google.cloud import monitoring_v3

BadputType = goodput_utils.BadputType
GCPOptions = goodput_utils.GCPOptions
GoodputMonitor = monitoring.GoodputMonitor
GoodputType = goodput_utils.GoodputType
IntervalMetricType = goodput_utils.IntervalMetricType
MagicMock = mock.MagicMock
MetricType = goodput_utils.MetricType
ValueType = gcp_metrics.ValueType

patch = mock.patch
_TEST_UPLOAD_INTERVAL = 1


class GoodputMonitorTests(absltest.TestCase):
  """Tests for the GoodputMonitor class."""

  def setUp(self):
    super().setUp()
    self.job_name = 'test-run'
    self.logger_name = 'test-logger'
    self.tensorboard_dir = 'test-dir'

  def _create_timeseries(
      self, metric_type: str, labels: dict, value: float
  ) -> monitoring_v3.TimeSeries:
    ts = monitoring_v3.TimeSeries()
    ts.metric.type = metric_type
    ts.metric.labels.update(labels)
    ts.resource.type = 'compute.googleapis.com/Workload'
    ts.resource.labels.update({
        'location': 'test-location',
        'workload_id': 'test-run',
        'replica_id': 'test-replica-id',
    })
    ts.points.append(
        monitoring_v3.Point(
            value=monitoring_v3.TypedValue(double_value=value),
        )
    )
    return ts

  def _compare_calls_ignore_time_series(
      self, expected_call, actual_call
  ) -> bool:
    if (
        expected_call.args != actual_call.args
        or expected_call.kwargs.keys() != actual_call.kwargs.keys()
    ):
      return False

    for key, expected_value in expected_call.kwargs.items():
      actual_value = actual_call.kwargs[key]
      if key == 'time_series':
        continue
      if expected_value != actual_value:
        return False

    return True

  def _setup_mock_goodput_monitor(
      self, mock_logging_client, mock_summary_writer, mock_metric_service_client
  ) -> GoodputMonitor:
    mock_client = MagicMock()
    mock_metric_service_client.return_value = mock_client
    mock_logging_client.return_value = MagicMock()
    mock_summary_writer.return_value = MagicMock()

    gcp_options = GCPOptions(
        enable_gcp_goodput_metrics=True,
        project_id='test-project',
        location='test-location',
        acc_type='test-acc-type',
        replica_id='test-replica-id',
    )

    return GoodputMonitor(
        job_name='test-run',
        logger_name='test-logger',
        tensorboard_dir='/tmp',
        upload_interval=1,
        monitoring_enabled=True,
        gcp_options=gcp_options,
    )

  @patch('tensorboardX.writer.SummaryWriter')
  @patch('google.cloud.logging.Client')
  def test_goodput_monitor_init(self, mock_logger_client, mock_summary_writer):
    mock_summary_writer.return_value = MagicMock()
    mock_logger_client.return_value = MagicMock()
    goodput_monitor = GoodputMonitor(
        self.job_name,
        self.logger_name,
        self.tensorboard_dir,
        upload_interval=_TEST_UPLOAD_INTERVAL,
        monitoring_enabled=True,
    )
    # Objects should be initialized correctly.
    self.assertIsNotNone(goodput_monitor)
    self.assertIs(goodput_monitor._writer, mock_summary_writer.return_value)
    self.assertIsNotNone(goodput_monitor._goodput_calculator)

    # Process management events should be initialized correctly.
    self.assertIsNotNone(goodput_monitor._step_deviation_termination_event)
    self.assertFalse(goodput_monitor._step_deviation_termination_event.is_set())
    self.assertIsNone(goodput_monitor._step_deviation_process)
    self.assertIsNotNone(goodput_monitor._goodput_termination_event)
    self.assertFalse(goodput_monitor._goodput_termination_event.is_set())
    self.assertIsNone(goodput_monitor._goodput_process)

  @patch('tensorboardX.writer.SummaryWriter')
  @patch('google.cloud.logging.Client')
  def test_goodput_monitor_env_overrides(
      self, mock_logger_client, mock_summary_writer
  ):
    mock_summary_writer.return_value = MagicMock()
    mock_logger_client.return_value = MagicMock()

    with mock.patch.dict(
        'os.environ',
        {
            'ML_GOODPUT_GCS_SYNC_INTERVAL_SECONDS': '120',
            'ML_GOODPUT_CACHE_DIR': '/tmp/custom_cache_dir',
        },
    ):
      goodput_monitor = GoodputMonitor(
          self.job_name,
          self.logger_name,
          self.tensorboard_dir,
          upload_interval=_TEST_UPLOAD_INTERVAL,
          monitoring_enabled=True,
      )
      self.assertEqual(
          goodput_monitor._worker_config['gcs_sync_interval_seconds'], 120
      )
      self.assertEqual(
          goodput_monitor._worker_config['cache_dir'], '/tmp/custom_cache_dir'
      )

  @patch('tensorboardX.writer.SummaryWriter')
  @patch.object(monitoring, 'GoodputCalculator')
  def test_goodput_monitor_min_step_time(
      self, mock_calculator_cls, mock_summary_writer
  ):
    """min_step_time reaches both the in-process and the worker calculators."""
    mock_summary_writer.return_value = MagicMock()
    goodput_monitor = GoodputMonitor(
        self.job_name,
        self.logger_name,
        self.tensorboard_dir,
        upload_interval=_TEST_UPLOAD_INTERVAL,
        monitoring_enabled=True,
        min_step_time=0.0,
    )
    self.assertEqual(goodput_monitor._worker_config['min_step_time'], 0.0)

    monitoring._create_goodput_calculator(goodput_monitor._worker_config)

    self.assertLen(mock_calculator_cls.call_args_list, 2)
    for call in mock_calculator_cls.call_args_list:
      self.assertEqual(call.kwargs['min_step_time'], 0.0)

  @patch('tensorboardX.writer.SummaryWriter')
  @patch('google.cloud.logging.Client')
  def test_cumulative_goodput_query_uses_configured_ideal_step_time(
      self, mock_logger_client, mock_summary_writer
  ):
    mock_summary_writer.return_value = MagicMock()
    mock_logger_client.return_value = MagicMock()
    goodput_monitor = GoodputMonitor(
        self.job_name,
        self.logger_name,
        self.tensorboard_dir,
        upload_interval=_TEST_UPLOAD_INTERVAL,
        monitoring_enabled=True,
        configured_ideal_step_time=2.5,
        gcp_options=GCPOptions(
            enable_gcp_goodput_metrics=False,
            enable_gcp_step_deviation_metrics=False,
        ),
    )
    mock_calculator = MagicMock()
    mock_calculator.get_job_goodput.return_value = (100.0, {}, 1)
    goodput_monitor._goodput_calculator = mock_calculator

    goodput_monitor._final_goodput_query_and_upload()
    mock_calculator.get_job_goodput.assert_called_once_with(
        include_badput_breakdown=False, configured_ideal_step_time=2.5
    )

    mock_calculator.get_job_goodput.reset_mock()
    monitoring._query_and_upload_goodput_once(
        mock_calculator,
        MagicMock(),
        None,
        goodput_monitor._worker_config,
        pid=0,
    )
    mock_calculator.get_job_goodput.assert_called_once_with(
        include_badput_breakdown=False, configured_ideal_step_time=2.5
    )

  @patch('tensorboardX.writer.SummaryWriter')
  @patch('google.cloud.logging.Client')
  def test_goodput_monitor_passes_read_knobs(
      self, mock_logger_client, mock_summary_writer
  ):
    mock_summary_writer.return_value = MagicMock()
    mock_logger_client.return_value = MagicMock()

    goodput_monitor = GoodputMonitor(
        self.job_name,
        self.logger_name,
        self.tensorboard_dir,
        upload_interval=_TEST_UPLOAD_INTERVAL,
        monitoring_enabled=True,
        read_overlap_seconds=45.0,
        read_lag_seconds=5.0,
    )

    worker_config = goodput_monitor._worker_config
    self.assertEqual(worker_config['read_overlap_seconds'], 45.0)
    self.assertEqual(worker_config['read_lag_seconds'], 5.0)
    calculator = goodput_monitor._goodput_calculator
    self.assertEqual(calculator._read_overlap_seconds, 45.0)
    self.assertEqual(calculator._read_lag_seconds, 5.0)
    worker_calculator = monitoring._create_goodput_calculator(worker_config)
    self.assertEqual(worker_calculator._read_overlap_seconds, 45.0)
    self.assertEqual(worker_calculator._read_lag_seconds, 5.0)

  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring.GoodputMonitor._final_goodput_query_and_upload'
  )
  @patch('multiprocessing.Event')
  @patch('multiprocessing.Process')
  @patch('tensorboardX.writer.SummaryWriter')
  @patch('google.cloud.logging.Client')
  def test_multiprocess_goodput_monitor_start_and_stop(
      self,
      mock_logger_client,
      mock_summary_writer,
      mock_process,
      mock_event,
      mock_final_goodput_upload,
  ):
    mock_process_instance = mock_process.return_value
    mock_process_instance.is_alive.return_value = True

    mock_goodput_termination_event = MagicMock()
    mock_goodput_final_flush_event = MagicMock()
    mock_step_deviation_termination_event = MagicMock()
    mock_step_deviation_final_flush_event = MagicMock()
    mock_rolling_window_termination_event = MagicMock()
    mock_rolling_window_final_flush_event = MagicMock()
    mock_event.side_effect = [
        mock_goodput_termination_event,
        mock_goodput_final_flush_event,
        mock_step_deviation_termination_event,
        mock_step_deviation_final_flush_event,
        mock_rolling_window_termination_event,
        mock_rolling_window_final_flush_event,
    ]

    mock_summary_writer.return_value = MagicMock()
    mock_logger_client.return_value = MagicMock()

    goodput_monitor = monitoring.GoodputMonitor(
        self.job_name,
        self.logger_name,
        self.tensorboard_dir,
        upload_interval=_TEST_UPLOAD_INTERVAL,
        monitoring_enabled=True,
    )

    goodput_monitor.start_goodput_uploader()
    mock_process.assert_called_once_with(
        target=monitoring._goodput_worker,
        args=(
            goodput_monitor._worker_config,
            mock_goodput_termination_event,
            mock_goodput_final_flush_event,
        ),
        daemon=True,
    )
    mock_process_instance.start.assert_called_once()
    mock_goodput_termination_event.clear.assert_called_once()
    mock_goodput_final_flush_event.clear.assert_called_once()
    goodput_monitor.stop_goodput_uploader()
    # The worker is asked to perform the final flush itself (using its warm
    # cache) before exiting.
    mock_goodput_final_flush_event.set.assert_called_once()
    mock_goodput_termination_event.set.assert_called_once()
    mock_process_instance.join.assert_any_call(timeout=10.0)

    mock_process_instance.terminate.assert_called_once()
    mock_process_instance.kill.assert_called_once()
    self.assertEqual(mock_process_instance.join.call_count, 3)
    # Since the worker process was running, the cold parent-side fallback
    # query should not run.
    mock_final_goodput_upload.assert_not_called()
    self.assertIsNone(goodput_monitor._goodput_process)

  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring.GoodputMonitor._final_goodput_query_and_upload'
  )
  @patch('multiprocessing.Event')
  @patch('multiprocessing.Process')
  @patch('tensorboardX.writer.SummaryWriter')
  @patch('google.cloud.logging.Client')
  def test_multiprocess_goodput_monitor_start_and_stop_skip_final_flush(
      self,
      mock_logger_client,
      mock_summary_writer,
      mock_process,
      mock_event,
      mock_final_goodput_upload,
  ):
    mock_process_instance = mock_process.return_value
    mock_process_instance.is_alive.return_value = True
    mock_event.side_effect = lambda: MagicMock()

    mock_summary_writer.return_value = MagicMock()
    mock_logger_client.return_value = MagicMock()

    goodput_monitor = monitoring.GoodputMonitor(
        self.job_name,
        self.logger_name,
        self.tensorboard_dir,
        upload_interval=_TEST_UPLOAD_INTERVAL,
        monitoring_enabled=True,
        skip_final_flush=True,
    )

    goodput_monitor.start_goodput_uploader()
    goodput_monitor.stop_goodput_uploader()
    goodput_monitor._goodput_final_flush_event.set.assert_not_called()
    mock_final_goodput_upload.assert_not_called()

  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring.GoodputMonitor._final_goodput_query_and_upload'
  )
  @patch('multiprocessing.Event')
  @patch('multiprocessing.Process')
  @patch('tensorboardX.writer.SummaryWriter')
  @patch('google.cloud.logging.Client')
  def test_multiprocess_goodput_monitor_stop_override_skip_final_flush(
      self,
      mock_logger_client,
      mock_summary_writer,
      mock_process,
      mock_event,
      mock_final_goodput_upload,
  ):
    mock_process_instance = mock_process.return_value
    mock_process_instance.is_alive.return_value = True
    mock_event.side_effect = lambda: MagicMock()

    mock_summary_writer.return_value = MagicMock()
    mock_logger_client.return_value = MagicMock()

    goodput_monitor = monitoring.GoodputMonitor(
        self.job_name,
        self.logger_name,
        self.tensorboard_dir,
        upload_interval=_TEST_UPLOAD_INTERVAL,
        monitoring_enabled=True,
        skip_final_flush=False,
    )

    goodput_monitor.start_goodput_uploader()
    goodput_monitor.stop_goodput_uploader(skip_final_flush=True)
    goodput_monitor._goodput_final_flush_event.set.assert_not_called()
    mock_final_goodput_upload.assert_not_called()

  @patch('tensorboardX.writer.SummaryWriter')
  @patch('google.cloud.logging.Client')
  def test_final_flush_timeout_defaults_to_process_termination_timeout(
      self, mock_logger_client, mock_summary_writer
  ):
    mock_summary_writer.return_value = MagicMock()
    mock_logger_client.return_value = MagicMock()
    goodput_monitor = monitoring.GoodputMonitor(
        self.job_name,
        self.logger_name,
        self.tensorboard_dir,
        upload_interval=_TEST_UPLOAD_INTERVAL,
        monitoring_enabled=True,
    )
    self.assertEqual(
        goodput_monitor._final_flush_timeout_seconds,
        monitoring._PROCESS_TERMINATION_TIMEOUT_SECONDS,
    )

  @patch('tensorboardX.writer.SummaryWriter')
  @patch('google.cloud.logging.Client')
  def test_worker_join_timeout_uses_final_flush_timeout_when_flushing(
      self, mock_logger_client, mock_summary_writer
  ):
    """When a final flush is requested, the join must wait long enough to cover the worker's warm flush, so it should use final_flush_timeout_seconds rather than the fixed process-termination timeout."""
    mock_summary_writer.return_value = MagicMock()
    mock_logger_client.return_value = MagicMock()
    goodput_monitor = monitoring.GoodputMonitor(
        self.job_name,
        self.logger_name,
        self.tensorboard_dir,
        upload_interval=_TEST_UPLOAD_INTERVAL,
        monitoring_enabled=True,
        final_flush_timeout_seconds=45,
    )
    self.assertEqual(
        goodput_monitor._worker_join_timeout(should_skip=False), 45
    )
    # With nothing to flush, there's no extra wait to budget for, so the
    # fixed process-termination timeout applies regardless of
    # final_flush_timeout_seconds.
    self.assertEqual(
        goodput_monitor._worker_join_timeout(should_skip=True),
        monitoring._PROCESS_TERMINATION_TIMEOUT_SECONDS,
    )

  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring.GoodputMonitor._final_goodput_query_and_upload'
  )
  @patch('multiprocessing.Event')
  @patch('multiprocessing.Process')
  @patch('tensorboardX.writer.SummaryWriter')
  @patch('google.cloud.logging.Client')
  def test_stop_goodput_uploader_joins_with_custom_final_flush_timeout(
      self,
      mock_logger_client,
      mock_summary_writer,
      mock_process,
      mock_event,
      mock_final_goodput_upload,
  ):
    mock_process_instance = mock_process.return_value
    mock_process_instance.is_alive.return_value = False
    mock_event.side_effect = lambda: MagicMock()
    mock_summary_writer.return_value = MagicMock()
    mock_logger_client.return_value = MagicMock()

    goodput_monitor = monitoring.GoodputMonitor(
        self.job_name,
        self.logger_name,
        self.tensorboard_dir,
        upload_interval=_TEST_UPLOAD_INTERVAL,
        monitoring_enabled=True,
        final_flush_timeout_seconds=45,
    )

    goodput_monitor.start_goodput_uploader()
    goodput_monitor.stop_goodput_uploader()

    mock_process_instance.join.assert_any_call(timeout=45)

  def test_run_with_timeout_none_blocks_until_done(self):
    func = MagicMock()
    monitoring._run_with_timeout(func, None, 'test op')
    func.assert_called_once()

  def test_run_with_timeout_completes_in_time(self):
    func = MagicMock()
    monitoring._run_with_timeout(func, 5, 'test op')
    func.assert_called_once()

  def test_run_with_timeout_abandons_slow_func(self):
    started = threading.Event()

    def slow_func():
      started.set()
      time.sleep(5)

    start_time = time.monotonic()
    monitoring._run_with_timeout(slow_func, 0.1, 'slow op')
    elapsed = time.monotonic() - start_time

    self.assertTrue(started.wait(timeout=1))
    self.assertLess(elapsed, 1)

  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring._query_and_upload_goodput_once'
  )
  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring._create_gcp_metrics_sender'
  )
  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring._create_tensorboard_writer'
  )
  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring._create_goodput_calculator'
  )
  def test_goodput_worker_performs_warm_final_flush_when_requested(
      self,
      mock_create_calculator,
      mock_create_writer,
      mock_create_metrics_sender,
      mock_query_and_upload_once,
  ):
    mock_create_writer.return_value = MagicMock()
    termination_event = threading.Event()
    termination_event.set()  # Loop body never runs.
    final_flush_event = threading.Event()
    final_flush_event.set()

    monitoring._goodput_worker(
        {'job_name': 'test-run', 'include_badput_breakdown': False, 'upload_interval': 1},
        termination_event,
        final_flush_event,
    )

    mock_query_and_upload_once.assert_called_once()

  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring._query_and_upload_goodput_once'
  )
  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring._create_gcp_metrics_sender'
  )
  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring._create_tensorboard_writer'
  )
  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring._create_goodput_calculator'
  )
  def test_goodput_worker_skips_final_flush_when_not_requested(
      self,
      mock_create_calculator,
      mock_create_writer,
      mock_create_metrics_sender,
      mock_query_and_upload_once,
  ):
    mock_create_writer.return_value = MagicMock()
    termination_event = threading.Event()
    termination_event.set()  # Loop body never runs.
    final_flush_event = threading.Event()  # Not set: skip_final_flush case.

    monitoring._goodput_worker(
        {'job_name': 'test-run', 'include_badput_breakdown': False, 'upload_interval': 1},
        termination_event,
        final_flush_event,
    )

    mock_query_and_upload_once.assert_not_called()

  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring._query_and_upload_goodput_once'
  )
  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring._create_gcp_metrics_sender'
  )
  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring._create_tensorboard_writer'
  )
  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring._create_goodput_calculator'
  )
  def test_goodput_worker_notices_termination_promptly_during_long_interval(
      self,
      mock_create_calculator,
      mock_create_writer,
      mock_create_metrics_sender,
      mock_query_and_upload_once,
  ):
    """A blind time.sleep(upload_interval) would make the worker miss termination_event until the interval elapses, risking forceful termination before the final flush ever runs. termination_event.wait(timeout=...) must wake up immediately instead."""
    mock_create_writer.return_value = MagicMock()
    termination_event = threading.Event()
    final_flush_event = threading.Event()
    final_flush_event.set()

    worker_thread = threading.Thread(
        target=monitoring._goodput_worker,
        args=(
            {
                'job_name': 'test-run',
                'include_badput_breakdown': False,
                # Deliberately much longer than any reasonable termination
                # timeout, to prove the worker doesn't just sleep through it.
                'upload_interval': 100,
            },
            termination_event,
            final_flush_event,
        ),
    )
    worker_thread.start()
    time.sleep(0.05)
    termination_event.set()
    worker_thread.join(timeout=1)

    self.assertFalse(worker_thread.is_alive())
    # Exactly one call: the final flush. No periodic cycle ever ran.
    mock_query_and_upload_once.assert_called_once()

  def _patch_monitoring_clock(self) -> dict:
    """Replaces time.sleep/time.monotonic with a fake clock for this test."""
    clock = {'now': 0.0, 'sleeps': []}

    def fake_sleep(seconds):
      clock['sleeps'].append(seconds)
      clock['now'] += seconds

    self.enter_context(mock.patch.object(monitoring.time, 'sleep', fake_sleep))
    self.enter_context(
        mock.patch.object(monitoring.time, 'monotonic', lambda: clock['now'])
    )
    return clock

  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring._query_and_upload_goodput_once'
  )
  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring._create_gcp_metrics_sender'
  )
  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring._create_tensorboard_writer'
  )
  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring._create_goodput_calculator'
  )
  def test_goodput_worker_final_flush_waits_until_job_end_entry_is_readable(
      self,
      mock_create_calculator,
      mock_create_writer,
      mock_create_metrics_sender,
      mock_query_and_upload_once,
  ):
    """The final flush polls (without uploading) about once per second until the job end entry is readable, then uploads exactly once."""
    mock_create_writer.return_value = MagicMock()
    calculator = mock_create_calculator.return_value
    calculator.has_job_end_entry.side_effect = [False, False, True]
    clock = self._patch_monitoring_clock()
    termination_event = threading.Event()
    termination_event.set()  # Loop body never runs.
    final_flush_event = threading.Event()
    final_flush_event.set()

    with self.assertLogs(monitoring.logger, level='INFO') as logs:
      monitoring._goodput_worker(
          {
              'job_name': 'test-run',
              'include_badput_breakdown': False,
              'upload_interval': 1,
              'wait_for_job_end_seconds': 2,
          },
          termination_event,
          final_flush_event,
      )

    self.assertEqual(calculator.get_job_goodput.call_count, 2)
    self.assertEqual(clock['sleeps'], [1.0, 1.0])
    mock_query_and_upload_once.assert_called_once()
    self.assertTrue(any('is readable' in line for line in logs.output))

  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring._query_and_upload_goodput_once'
  )
  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring._create_gcp_metrics_sender'
  )
  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring._create_tensorboard_writer'
  )
  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring._create_goodput_calculator'
  )
  def test_goodput_worker_final_flush_stops_waiting_for_job_end_at_budget(
      self,
      mock_create_calculator,
      mock_create_writer,
      mock_create_metrics_sender,
      mock_query_and_upload_once,
  ):
    mock_create_writer.return_value = MagicMock()
    calculator = mock_create_calculator.return_value
    calculator.has_job_end_entry.return_value = False
    clock = self._patch_monitoring_clock()
    termination_event = threading.Event()
    termination_event.set()  # Loop body never runs.
    final_flush_event = threading.Event()
    final_flush_event.set()

    with self.assertLogs(monitoring.logger, level='INFO') as logs:
      monitoring._goodput_worker(
          {
              'job_name': 'test-run',
              'include_badput_breakdown': False,
              'upload_interval': 1,
              'wait_for_job_end_seconds': 2.5,
          },
          termination_event,
          final_flush_event,
      )

    # The last poll is shortened to what is left of the budget.
    self.assertEqual(clock['sleeps'], [1.0, 1.0, 0.5])
    self.assertEqual(calculator.get_job_goodput.call_count, 3)
    mock_query_and_upload_once.assert_called_once()
    self.assertTrue(any('not readable' in line for line in logs.output))

  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring._query_and_upload_goodput_once'
  )
  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring._create_gcp_metrics_sender'
  )
  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring._create_tensorboard_writer'
  )
  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring._create_goodput_calculator'
  )
  @patch('tensorboardX.writer.SummaryWriter')
  @patch('google.cloud.logging.Client')
  def test_goodput_worker_final_flush_does_not_wait_for_job_end_by_default(
      self,
      mock_logger_client,
      mock_summary_writer,
      mock_create_calculator,
      mock_create_writer,
      mock_create_metrics_sender,
      mock_query_and_upload_once,
  ):
    mock_summary_writer.return_value = MagicMock()
    mock_logger_client.return_value = MagicMock()
    mock_create_writer.return_value = MagicMock()
    goodput_monitor = monitoring.GoodputMonitor(
        self.job_name,
        self.logger_name,
        self.tensorboard_dir,
        upload_interval=_TEST_UPLOAD_INTERVAL,
        monitoring_enabled=True,
    )
    self.assertEqual(
        goodput_monitor._worker_config['wait_for_job_end_seconds'], 0.0
    )
    calculator = mock_create_calculator.return_value
    termination_event = threading.Event()
    termination_event.set()  # Loop body never runs.
    final_flush_event = threading.Event()
    final_flush_event.set()

    with mock.patch.object(monitoring.time, 'sleep') as mock_sleep:
      monitoring._goodput_worker(
          goodput_monitor._worker_config, termination_event, final_flush_event
      )

    # Exactly one final cycle, no polling at all.
    calculator.has_job_end_entry.assert_not_called()
    calculator.get_job_goodput.assert_not_called()
    mock_sleep.assert_not_called()
    mock_query_and_upload_once.assert_called_once()

  @patch('tensorboardX.writer.SummaryWriter')
  @patch('google.cloud.logging.Client')
  def test_wait_for_job_end_seconds_is_clamped_to_final_flush_timeout(
      self, mock_logger_client, mock_summary_writer
  ):
    """The wait must fit inside final_flush_timeout_seconds, which bounds the worker join (and the no-worker fallback) covering the whole final flush."""
    mock_summary_writer.return_value = MagicMock()
    mock_logger_client.return_value = MagicMock()

    with self.assertLogs(monitoring.logger, level='WARNING') as logs:
      goodput_monitor = monitoring.GoodputMonitor(
          self.job_name,
          self.logger_name,
          self.tensorboard_dir,
          upload_interval=_TEST_UPLOAD_INTERVAL,
          monitoring_enabled=True,
          gcp_options=GCPOptions(
              enable_gcp_goodput_metrics=False,
              enable_gcp_step_deviation_metrics=False,
          ),
          final_flush_timeout_seconds=5,
          wait_for_job_end_seconds=30,
      )
    self.assertEqual(
        goodput_monitor._worker_config['wait_for_job_end_seconds'], 5
    )
    self.assertLen(logs.output, 1)
    self.assertIn('clamping', logs.output[0])

    # With no final flush timeout there is nothing to clamp to.
    goodput_monitor = monitoring.GoodputMonitor(
        self.job_name,
        self.logger_name,
        self.tensorboard_dir,
        upload_interval=_TEST_UPLOAD_INTERVAL,
        monitoring_enabled=True,
        gcp_options=GCPOptions(
            enable_gcp_goodput_metrics=False,
            enable_gcp_step_deviation_metrics=False,
        ),
        final_flush_timeout_seconds=None,
        wait_for_job_end_seconds=30,
    )
    self.assertEqual(
        goodput_monitor._worker_config['wait_for_job_end_seconds'], 30
    )

  @patch.object(goodput_utils, 'get_accelerator_type', return_value=None)
  @patch.object(goodput_utils, 'get_node_zone', return_value=None)
  @patch.object(goodput_utils, 'get_gcp_project_id', return_value=None)
  @patch('tensorboardX.writer.SummaryWriter')
  @patch('google.cloud.logging.Client')
  def test_gcp_options_are_not_shared_between_monitors(
      self, mock_logger_client, mock_summary_writer, *_
  ):
    """Disabling GCM for one monitor must not leak into later monitors."""
    mock_summary_writer.return_value = MagicMock()
    mock_logger_client.return_value = MagicMock()
    caller_options = GCPOptions()

    with self.assertLogs(monitoring.logger, level='WARNING') as logs:
      first_monitor = monitoring.GoodputMonitor(
          self.job_name,
          self.logger_name,
          self.tensorboard_dir,
          upload_interval=_TEST_UPLOAD_INTERVAL,
          monitoring_enabled=True,
      )
      monitoring.GoodputMonitor(
          self.job_name,
          self.logger_name,
          self.tensorboard_dir,
          upload_interval=_TEST_UPLOAD_INTERVAL,
          monitoring_enabled=True,
      )
      monitoring.GoodputMonitor(
          self.job_name,
          self.logger_name,
          self.tensorboard_dir,
          upload_interval=_TEST_UPLOAD_INTERVAL,
          monitoring_enabled=True,
          gcp_options=caller_options,
      )

    warning = 'Project ID or location could not be determined'
    self.assertLen(logs.output, 3)
    self.assertIn(warning, logs.output[0])
    self.assertIn(warning, logs.output[1])
    self.assertIn(warning, logs.output[2])
    self.assertFalse(
        first_monitor._worker_config['gcp_options'].enable_gcp_goodput_metrics
    )
    self.assertEqual(caller_options, GCPOptions())

  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring._create_tensorboard_writer'
  )
  @patch('tensorboardX.writer.SummaryWriter')
  @patch('google.cloud.logging.Client')
  def test_final_goodput_query_and_upload_waits_for_job_end_entry(
      self, mock_logger_client, mock_summary_writer, mock_create_writer
  ):
    """The no-worker fallback applies the same bounded wait before its query."""
    mock_summary_writer.return_value = MagicMock()
    mock_logger_client.return_value = MagicMock()
    mock_create_writer.return_value = MagicMock()
    goodput_monitor = monitoring.GoodputMonitor(
        self.job_name,
        self.logger_name,
        self.tensorboard_dir,
        upload_interval=_TEST_UPLOAD_INTERVAL,
        monitoring_enabled=True,
        wait_for_job_end_seconds=2,
    )
    calculator = MagicMock()
    calculator.has_job_end_entry.side_effect = [False, True]
    calculator.get_job_goodput.return_value = (50.0, {}, 3)
    goodput_monitor._goodput_calculator = calculator
    clock = self._patch_monitoring_clock()

    goodput_monitor._final_goodput_query_and_upload()

    # One poll while waiting, then the final query itself.
    self.assertEqual(calculator.get_job_goodput.call_count, 2)
    self.assertEqual(clock['sleeps'], [1.0])
    summary_writer = mock_create_writer.return_value.__enter__.return_value
    summary_writer.add_scalar.assert_called_once()


  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring.GoodputMonitor._final_goodput_query_and_upload'
  )
  @patch('tensorboardX.writer.SummaryWriter')
  @patch('google.cloud.logging.Client')
  def test_goodput_monitor_stop_without_start_uses_timeout_bounded_cold_flush(
      self,
      mock_logger_client,
      mock_summary_writer,
      mock_final_goodput_upload,
  ):
    """If the uploader was never started, there's no warm worker cache to use, so stop_goodput_uploader falls back to a one-off query bounded by final_flush_timeout_seconds."""
    mock_summary_writer.return_value = MagicMock()
    mock_logger_client.return_value = MagicMock()
    mock_final_goodput_upload.side_effect = lambda: time.sleep(5)

    goodput_monitor = monitoring.GoodputMonitor(
        self.job_name,
        self.logger_name,
        self.tensorboard_dir,
        upload_interval=_TEST_UPLOAD_INTERVAL,
        monitoring_enabled=True,
        final_flush_timeout_seconds=0.1,
    )

    # start_goodput_uploader() is intentionally not called: no worker process
    # ever ran, so there is no warm cache for it to flush before exiting.
    start_time = time.monotonic()
    goodput_monitor.stop_goodput_uploader()
    elapsed = time.monotonic() - start_time

    mock_final_goodput_upload.assert_called_once()
    self.assertLess(elapsed, 1)

  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring.GoodputMonitor._write_goodput_to_tensorboard'
  )
  @patch('tensorboardX.writer.SummaryWriter')
  @patch('google.cloud.logging.Client')
  async def test_goodput_monitor_start_goodput_uploader_success(
      self, mock_logger_client, mock_summary_writer, mock_goodput_to_tensorboard
  ):
    mock_summary_writer.return_value = MagicMock()
    mock_goodput_to_tensorboard.return_value = MagicMock()
    mock_logger_client.return_value = MagicMock()
    goodput_monitor = monitoring.GoodputMonitor(
        self.job_name,
        self.logger_name,
        self.tensorboard_dir,
        upload_interval=_TEST_UPLOAD_INTERVAL,
        monitoring_enabled=True,
    )
    goodput_monitor.start_goodput_uploader()
    self.assertIsNotNone(goodput_monitor._goodput_process)
    self.assertFalse(goodput_monitor._goodput_termination_event.is_set())
    mock_goodput_to_tensorboard.assert_called_once()
    mock_summary_writer.return_value.add_scalar.assert_called_once()
    goodput_monitor.stop_goodput_uploader()
    self.assertIsNone(goodput_monitor._goodput_process)
    self.assertTrue(goodput_monitor._goodput_termination_event.is_set())

  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring.GoodputMonitor._write_goodput_to_tensorboard'
  )
  @patch('tensorboardX.writer.SummaryWriter')
  @patch('google.cloud.logging.Client')
  async def test_goodput_monitor_start_goodput_uploader_failure(
      self, mock_logger_client, mock_summary_writer, mock_goodput_to_tensorboard
  ):
    mock_logger_client.return_value = MagicMock()
    mock_summary_writer.return_value = MagicMock()
    mock_goodput_to_tensorboard.side_effect = ValueError('Test Error')
    goodput_monitor = monitoring.GoodputMonitor(
        self.job_name,
        self.logger_name,
        self.tensorboard_dir,
        upload_interval=_TEST_UPLOAD_INTERVAL,
        monitoring_enabled=True,
    )
    goodput_monitor.start_goodput_uploader()
    self.assertIsNotNone(goodput_monitor._goodput_process)
    self.assertTrue(goodput_monitor._goodput_process.is_alive())
    self.assertFalse(goodput_monitor._goodput_termination_event.is_set())
    mock_goodput_to_tensorboard.assert_called_once()
    with self.assertRaisesRegex(ValueError, 'Test Error'):
      goodput_monitor._query_and_upload_goodput()
    mock_summary_writer.return_value.add_scalar.assert_not_called()
    goodput_monitor.stop_goodput_uploader()
    self.assertIsNone(goodput_monitor._goodput_process)
    self.assertFalse(goodput_monitor._goodput_process.is_alive())
    self.assertTrue(goodput_monitor._goodput_termination_event.is_set())

  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring.GoodputMonitor._write_badput_to_tensorboard'
  )
  @patch('tensorboardX.writer.SummaryWriter')
  @patch('google.cloud.logging.Client')
  async def test_goodput_monitor_start_badput_uploader_success(
      self, mock_logger_client, mock_summary_writer, mock_badput_to_tensorboard
  ):
    mock_summary_writer.return_value = MagicMock()
    mock_badput_to_tensorboard.return_value = MagicMock()
    mock_logger_client.return_value = MagicMock()
    goodput_monitor = monitoring.GoodputMonitor(
        self.job_name,
        self.logger_name,
        self.tensorboard_dir,
        upload_interval=_TEST_UPLOAD_INTERVAL,
        monitoring_enabled=True,
        include_badput_breakdown=True,
    )

    goodput_monitor.start_goodput_uploader()
    self.assertIsNotNone(goodput_monitor._goodput_process)
    self.assertTrue(goodput_monitor._goodput_process.is_alive())
    self.assertFalse(goodput_monitor._goodput_termination_event.is_set())
    self.assertTrue(goodput_monitor._include_badput_breakdown)

    mock_badput_to_tensorboard.assert_called_once()
    mock_summary_writer.return_value.add_scalar.assert_called_once()

    goodput_monitor.stop_goodput_uploader()
    self.assertFalse(goodput_monitor._goodput_process.is_alive())
    self.assertIsNone(goodput_monitor._goodput_process)
    self.assertTrue(goodput_monitor._goodput_termination_event.is_set())

  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring.GoodputMonitor._write_step_deviation_to_tensorboard'
  )
  @patch('tensorboardX.writer.SummaryWriter')
  @patch('google.cloud.logging.Client')
  async def test_goodput_monitor_start_step_deviation_uploader_success(
      self,
      mock_logger_client,
      mock_summary_writer,
      mock_step_deviation_to_tensorboard,
  ):
    mock_logger_client.return_value = MagicMock()
    mock_summary_writer.return_value = MagicMock()
    mock_step_deviation_to_tensorboard.return_value = MagicMock()
    goodput_monitor = monitoring.GoodputMonitor(
        self.job_name,
        self.logger_name,
        self.tensorboard_dir,
        upload_interval=_TEST_UPLOAD_INTERVAL,
        monitoring_enabled=True,
        include_step_deviation=True,
    )
    goodput_monitor.start_step_deviation_uploader()
    self.assertTrue(goodput_monitor._step_deviation_process.is_alive())
    self.assertIsNotNone(goodput_monitor._step_deviation_process)
    self.assertFalse(goodput_monitor._step_deviation_termination_event.is_set())
    mock_step_deviation_to_tensorboard.assert_called_once()
    mock_summary_writer.return_value.add_scalar.assert_called_once()
    goodput_monitor.stop_step_deviation_uploader()
    self.assertFalse(goodput_monitor._step_deviation_process.is_alive())
    self.assertIsNone(goodput_monitor._step_deviation_process)
    self.assertTrue(goodput_monitor._step_deviation_termination_event.is_set())

  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring.GoodputMonitor._write_step_deviation_to_tensorboard'
  )
  @patch('tensorboardX.writer.SummaryWriter')
  @patch('google.cloud.logging.Client')
  async def test_goodput_monitor_start_step_deviation_uploader_failure(
      self,
      mock_logger_client,
      mock_summary_writer,
      mock_query_and_upload_step_deviation,
  ):
    mock_logger_client.return_value = MagicMock()
    mock_summary_writer.return_value = MagicMock()
    mock_query_and_upload_step_deviation.side_effect = ValueError('Test Error')
    goodput_monitor = monitoring.GoodputMonitor(
        self.job_name,
        self.logger_name,
        self.tensorboard_dir,
        upload_interval=_TEST_UPLOAD_INTERVAL,
        monitoring_enabled=True,
        include_step_deviation=True,
    )
    goodput_monitor.start_step_deviation_uploader()
    self.assertTrue(goodput_monitor._step_deviation_process.is_alive())
    self.assertIsNotNone(goodput_monitor._step_deviation_process)
    self.assertFalse(goodput_monitor._step_deviation_termination_event.is_set())
    mock_query_and_upload_step_deviation.assert_called_once()
    with self.assertRaisesRegex(ValueError, 'Test Error'):
      goodput_monitor._query_and_upload_step_deviation()
    mock_summary_writer.return_value.add_scalar.assert_not_called()
    goodput_monitor.stop_step_deviation_uploader()
    self.assertFalse(goodput_monitor._step_deviation_process.is_alive())
    self.assertIsNone(goodput_monitor._step_deviation_process)
    self.assertTrue(goodput_monitor._step_deviation_termination_event.is_set())

  def test_start_step_deviation_uploader_is_deprecated(self):
    goodput_monitor = GoodputMonitor(
        self.job_name,
        self.logger_name,
        self.tensorboard_dir,
        upload_interval=_TEST_UPLOAD_INTERVAL,
        monitoring_enabled=False,
    )
    with self.assertWarns(DeprecationWarning):
      with self.assertLogs(monitoring.logger, level='WARNING') as logs:
        goodput_monitor.start_step_deviation_uploader()
    self.assertLen(logs.output, 1)
    self.assertIn('start_step_deviation_uploader is deprecated', logs.output[0])

  def _create_step_deviation_monitor(self, cache_dir: str) -> GoodputMonitor:
    return GoodputMonitor(
        self.job_name,
        self.logger_name,
        self.tensorboard_dir,
        upload_interval=_TEST_UPLOAD_INTERVAL,
        monitoring_enabled=True,
        include_step_deviation=True,
        gcp_options=GCPOptions(
            enable_gcp_goodput_metrics=False,
            enable_gcp_step_deviation_metrics=False,
        ),
        cache_dir=cache_dir,
    )

  @patch('tensorboardX.writer.SummaryWriter')
  @patch('google.cloud.logging.Client')
  def test_step_deviation_uploader_uses_separate_cache_dir(
      self, mock_logger_client, mock_summary_writer
  ):
    """The step deviation worker does not append to the goodput timeline."""
    mock_logger_client.return_value = MagicMock()
    mock_summary_writer.return_value = MagicMock()
    cache_dir = self.create_tempdir().full_path
    goodput_monitor = self._create_step_deviation_monitor(cache_dir)

    with patch.object(monitoring.multiprocessing, 'Process') as mock_process:
      with self.assertWarns(DeprecationWarning):
        goodput_monitor.start_step_deviation_uploader()
    goodput_monitor._step_deviation_process = None

    worker_config = mock_process.call_args.kwargs['args'][0]
    self.assertEqual(
        worker_config['cache_dir'], os.path.join(cache_dir, 'step_deviation')
    )
    self.assertEqual(goodput_monitor._worker_config['cache_dir'], cache_dir)

  @patch('tensorboardX.writer.SummaryWriter')
  @patch('google.cloud.logging.Client')
  def test_final_step_deviation_query_uses_separate_cache_dir(
      self, mock_logger_client, mock_summary_writer
  ):
    """Without a worker, the final step deviation query uses its own cache."""
    mock_logger_client.return_value = MagicMock()
    mock_summary_writer.return_value = MagicMock()
    cache_dir = self.create_tempdir().full_path
    goodput_monitor = self._create_step_deviation_monitor(cache_dir)

    with patch.object(monitoring, '_create_goodput_calculator') as mock_create:
      mock_create.return_value.get_step_deviation.return_value = {1: 0.5}
      goodput_monitor.stop_step_deviation_uploader()

    mock_create.assert_called_once()
    self.assertEqual(
        mock_create.call_args.args[0]['cache_dir'],
        os.path.join(cache_dir, 'step_deviation'),
    )
    mock_create.return_value.get_step_deviation.assert_called_once_with(None)

  def test_job_end_poll_uses_configured_ideal_step_time(self):
    """The job-end poll passes the configured ideal step time."""
    calculator = MagicMock()
    calculator.has_job_end_entry.side_effect = [False, True]
    self._patch_monitoring_clock()
    monitoring._wait_for_job_end_entry(
        calculator,
        {
            'job_name': self.job_name,
            'include_badput_breakdown': False,
            'wait_for_job_end_seconds': 2,
            'configured_ideal_step_time': 2.5,
        },
        pid=0,
    )
    calculator.get_job_goodput.assert_called_once_with(
        include_badput_breakdown=False, configured_ideal_step_time=2.5
    )

  @patch('google.cloud.monitoring_v3.MetricServiceClient')
  @patch('tensorboardX.writer.SummaryWriter')
  @patch('google.cloud.logging.Client')
  def test_send_goodput_metrics_to_gcp_success(
      self,
      mock_logging_client,
      mock_summary_writer,
      mock_metric_service_client,
  ):
    mock_client = MagicMock()
    mock_metric_service_client.return_value = mock_client
    mock_logging_client.return_value = MagicMock()
    mock_summary_writer.return_value = MagicMock()

    gcp_options = GCPOptions(
        enable_gcp_goodput_metrics=True,
        project_id='test-project',
        location='test-location',
        acc_type='test-acc-type',
        replica_id='test-replica-id',
        cluster_name='test-cluster-name',
    )

    goodput_monitor = GoodputMonitor(
        self.job_name,
        self.logger_name,
        self.tensorboard_dir,
        upload_interval=_TEST_UPLOAD_INTERVAL,
        monitoring_enabled=True,
        gcp_options=gcp_options,
    )

    # Mock the get_job_goodput_details to return test data
    goodput_monitor._goodput_calculator.get_job_goodput_details = MagicMock(
        return_value={
            MetricType.GOODPUT_TIME.value: {
                GoodputType.TOTAL: 10.0,
            },
            MetricType.BADPUT_TIME.value: {
                BadputType.TPU_INITIALIZATION: 2.0,
                BadputType.DATA_LOADING_SYNC: 1.0,
            },
            MetricType.DISRUPTION_COUNT.value: 0,
            MetricType.MAX_PRODUCTIVE_STEP.value: 2,
            MetricType.TOTAL_ELAPSED_TIME.value: 20.0,
            MetricType.STEP_TIME_DEVIATION.value: {
                0: 1.0,
                1: 1.0,
                2: 1.0,
            },
            MetricType.IDEAL_STEP_TIME.value: 1.0,
        }
    )

    details = goodput_monitor._goodput_calculator.get_job_goodput_details()
    monitoring._upload_goodput_metrics_to_gcm(
        goodput_monitor._metrics_sender,
        details,
        goodput_monitor._worker_config,
    )

    expected_calls = [
        mock.call.create_time_series(
            name='projects/test-project',
            time_series=[
                self._create_timeseries(
                    'compute.googleapis.com/workload/goodput_time',
                    {
                        'goodput_source': 'TOTAL',
                        'accelerator_type': 'test-acc-type',
                        'cluster_name': 'test-cluster-name',
                    },
                    10.0,
                )
            ],
        ),
        mock.call.create_time_series(
            name='projects/test-project',
            time_series=[
                self._create_timeseries(
                    'compute.googleapis.com/workload/badput_time',
                    {
                        'badput_source': 'TPU_INITIALIZATION',
                        'accelerator_type': 'test-acc-type',
                        'cluster_name': 'test-cluster-name',
                    },
                    2.0,
                )
            ],
        ),
        mock.call.create_time_series(
            name='projects/test-project',
            time_series=[
                self._create_timeseries(
                    'compute.googleapis.com/workload/badput_time',
                    {
                        'badput_source': 'DATA_LOADING_SYNC',
                        'accelerator_type': 'test-acc-type',
                        'cluster_name': 'test-cluster-name',
                    },
                    1.0,
                )
            ],
        ),
        mock.call.create_time_series(
            name='projects/test-project',
            time_series=[
                self._create_timeseries(
                    'compute.googleapis.com/workload/disruptions',
                    {
                        'accelerator_type': 'test-acc-type',
                        'window_type': 'CUMULATIVE',
                        'cluster_name': 'test-cluster-name',
                    },
                    0,
                )
            ],
        ),
        mock.call.create_time_series(
            name='projects/test-project',
            time_series=[
                self._create_timeseries(
                    'compute.googleapis.com/workload/max_productive_steps',
                    {
                        'accelerator_type': 'test-acc-type',
                        'cluster_name': 'test-cluster-name',
                    },
                    2,
                )
            ],
        ),
        mock.call.create_time_series(
            name='projects/test-project',
            time_series=[
                self._create_timeseries(
                    'compute.googleapis.com/workload/total_elapsed_time',
                    {
                        'accelerator_type': 'test-acc-type',
                        'window_type': 'CUMULATIVE',
                        'cluster_name': 'test-cluster-name',
                    },
                    20.0,
                )
            ],
        ),
        mock.call.create_time_series(
            name='projects/test-project',
            time_series=[
                self._create_timeseries(
                    'compute.googleapis.com/workload/step_time_deviation',
                    {
                        'accelerator_type': 'test-acc-type',
                        'cluster_name': 'test-cluster-name',
                    },
                    1.0,
                )
            ],
        ),
        mock.call.create_time_series(
            name='projects/test-project',
            time_series=[
                self._create_timeseries(
                    'compute.googleapis.com/workload/performance',
                    {
                        'accelerator_type': 'test-acc-type',
                        'cluster_name': 'test-cluster-name',
                    },
                    1.0,
                )
            ],
        ),
    ]

    actual_calls = mock_client.create_time_series.call_args_list

    # Verify each call individually
    for expected_call in expected_calls:
      self.assertTrue(
          any(
              self._compare_calls_ignore_time_series(expected_call, actual)
              for actual in actual_calls
          ),
          f'Expected call not found: {expected_call}',
      )

  @patch('google.cloud.monitoring_v3.MetricServiceClient')
  @patch('tensorboardX.writer.SummaryWriter')
  @patch('google.cloud.logging.Client')
  def test_send_goodput_metrics_to_gcp_exception(
      self,
      mock_logging_client,
      mock_summary_writer,
      mock_metric_service_client,
  ):
    mock_client = MagicMock()
    mock_client.create_time_series.side_effect = Exception('Test Exception')
    mock_metric_service_client.return_value = mock_client
    mock_logging_client.return_value = MagicMock()
    mock_summary_writer.return_value = MagicMock()

    gcp_options = GCPOptions(
        enable_gcp_goodput_metrics=True,
        project_id='test-project',
        location='test-location',
        acc_type='test-acc-type',
        replica_id='test-replica-id',
    )

    goodput_monitor = GoodputMonitor(
        self.job_name,
        self.logger_name,
        self.tensorboard_dir,
        upload_interval=_TEST_UPLOAD_INTERVAL,
        monitoring_enabled=True,
        gcp_options=gcp_options,
    )

    # Mock the get_job_goodput_details to return test data
    goodput_monitor._goodput_calculator.get_job_goodput_details = MagicMock(
        return_value={
            MetricType.GOODPUT_TIME.value: {
                GoodputType.TOTAL: 10.0,
            },
            MetricType.BADPUT_TIME.value: {
                BadputType.DATA_LOADING_SYNC: 2.0,
            },
            MetricType.DISRUPTION_COUNT.value: 0,
            MetricType.MAX_PRODUCTIVE_STEP.value: 2,
            MetricType.TOTAL_ELAPSED_TIME.value: 20.0,
            MetricType.STEP_TIME_DEVIATION.value: {
                0: 1.0,
                1: 1.0,
                2: 1.0,
            },
            MetricType.IDEAL_STEP_TIME.value: 1.0,
        }
    )

    details = goodput_monitor._goodput_calculator.get_job_goodput_details()
    monitoring._upload_goodput_metrics_to_gcm(
        goodput_monitor._metrics_sender,
        details,
        goodput_monitor._worker_config
    )

    # Verify that create_time_series was called, even if it raised an exception
    mock_client.create_time_series.assert_called_once()

  @patch('google.cloud.monitoring_v3.MetricServiceClient')
  @patch('tensorboardX.writer.SummaryWriter')
  @patch('google.cloud.logging.Client')
  def test_send_goodput_metrics_to_gcp_exclusion(
      self,
      mock_logging_client,
      mock_summary_writer,
      mock_metric_service_client
  ):
    mock_client = MagicMock()
    mock_metric_service_client.return_value = mock_client
    mock_logging_client.return_value = MagicMock()
    mock_summary_writer.return_value = MagicMock()

    gcp_options = GCPOptions(
        enable_gcp_goodput_metrics=True,
        project_id='test-project',
        location='test-location',
        acc_type='test-acc-type',
        replica_id='test-replica-id',
    )

    goodput_monitor = GoodputMonitor(
        self.job_name,
        self.logger_name,
        self.tensorboard_dir,
        upload_interval=_TEST_UPLOAD_INTERVAL,
        monitoring_enabled=True,
        gcp_options=gcp_options,
    )

    # Mock the get_job_goodput_details to return test data, including an
    # excluded type
    goodput_monitor._goodput_calculator.get_job_goodput_details = MagicMock(
        return_value={
            MetricType.GOODPUT_TIME.value: {
                GoodputType.TOTAL: 10.0,
            },
            MetricType.BADPUT_TIME.value: {
                BadputType.TPU_INITIALIZATION: 2.0,
                BadputType.DATA_LOADING_SYNC: 1.0,
                BadputType.DATA_LOADING_ASYNC: (
                    3.0
                ),  # DATA_LOADING_ASYNC is in ACTIVITY_EXCLUSION_LIST
            },
            MetricType.DISRUPTION_COUNT.value: 0,
            MetricType.MAX_PRODUCTIVE_STEP.value: 2,
            MetricType.TOTAL_ELAPSED_TIME.value: 20.0,
            MetricType.STEP_TIME_DEVIATION.value: {
                0: 1.0,
                1: 1.0,
                2: 1.0,
            },
            MetricType.IDEAL_STEP_TIME.value: 1.0,
        }
    )

    details = goodput_monitor._goodput_calculator.get_job_goodput_details()
    monitoring._upload_goodput_metrics_to_gcm(
        goodput_monitor._metrics_sender,
        details,
        goodput_monitor._worker_config
    )

    # Verify that create_time_series was called with the correct data,
    # excluding DATA_LOADING_ASYNC
    expected_calls = [
        mock.call.create_time_series(
            name='projects/test-project',
            time_series=[
                self._create_timeseries(
                    'compute.googleapis.com/workload/goodput_time',
                    {
                        'goodput_source': 'TOTAL',
                        'accelerator_type': 'test-acc-type',
                    },
                    10.0,
                )
            ],
        ),
        mock.call.create_time_series(
            name='projects/test-project',
            time_series=[
                self._create_timeseries(
                    'compute.googleapis.com/workload/badput_time',
                    {
                        'badput_source': 'TPU_INITIALIZATION',
                        'accelerator_type': 'test-acc-type',
                    },
                    2.0,
                )
            ],
        ),
        mock.call.create_time_series(
            name='projects/test-project',
            time_series=[
                self._create_timeseries(
                    'compute.googleapis.com/workload/badput_time',
                    {
                        'badput_source': 'DATA_LOADING_SYNC',
                        'accelerator_type': 'test-acc-type',
                    },
                    1.0,
                )
            ],
        ),
        mock.call.create_time_series(
            name='projects/test-project',
            time_series=[
                self._create_timeseries(
                    'compute.googleapis.com/workload/disruptions',
                    {
                        'accelerator_type': 'test-acc-type',
                        'window_type': 'CUMULATIVE',
                    },
                    0,
                )
            ],
        ),
        mock.call.create_time_series(
            name='projects/test-project',
            time_series=[
                self._create_timeseries(
                    'compute.googleapis.com/workload/max_productive_steps',
                    {
                        'accelerator_type': 'test-acc-type',
                    },
                    2,
                )
            ],
        ),
        mock.call.create_time_series(
            name='projects/test-project',
            time_series=[
                self._create_timeseries(
                    'compute.googleapis.com/workload/total_elapsed_time',
                    {
                        'accelerator_type': 'test-acc-type',
                        'window_type': 'CUMULATIVE',
                    },
                    20.0,
                )
            ],
        ),
        mock.call.create_time_series(
            name='projects/test-project',
            time_series=[
                self._create_timeseries(
                    'compute.googleapis.com/workload/step_time_deviation',
                    {
                        'accelerator_type': 'test-acc-type',
                    },
                    1.0,
                )
            ],
        ),
        mock.call.create_time_series(
            name='projects/test-project',
            time_series=[
                self._create_timeseries(
                    'compute.googleapis.com/workload/performance',
                    {
                        'accelerator_type': 'test-acc-type',
                    },
                    1.0,
                )
            ],
        ),
    ]

    actual_calls = mock_client.create_time_series.call_args_list

    # Verify each call individually
    for expected_call in expected_calls:
      self.assertTrue(
          any(
              self._compare_calls_ignore_time_series(expected_call, actual)
              for actual in actual_calls
          ),
          f'Expected call not found: {expected_call}',
      )
    # Verify unexpected calls are not made
    for actual_call in actual_calls:
      for ts in actual_call.kwargs.get('time_series', []):
        if (
            'badput_source' in ts.metric.labels
            and ts.metric.labels['badput_source'] == 'DATA_LOADING_ASYNC'
        ):
          self.fail(f'Unexpected call found: {ts}')

  @patch('google.cloud.monitoring_v3.MetricServiceClient')
  @patch('tensorboardX.writer.SummaryWriter')
  @patch('google.cloud.logging.Client')
  def test_send_interval_goodput_metrics_to_gcp(
      self,
      mock_logging_client,
      mock_summary_writer,
      mock_metric_service_client,
  ):
    mock_client = MagicMock()
    mock_metric_service_client.return_value = mock_client
    mock_logging_client.return_value = MagicMock()
    mock_summary_writer.return_value = MagicMock()

    gcp_options = GCPOptions(
        enable_gcp_goodput_metrics=True,
        project_id='test-project',
        location='test-location',
        acc_type='test-acc-type',
        replica_id='test-replica-id',
    )

    goodput_monitor = GoodputMonitor(
        self.job_name,
        self.logger_name,
        self.tensorboard_dir,
        upload_interval=_TEST_UPLOAD_INTERVAL,
        monitoring_enabled=True,
        gcp_options=gcp_options,
    )

    # Mock the get_job_goodput_details to return test data
    goodput_monitor._goodput_calculator.get_interval_metric_details = MagicMock(
        return_value={
            IntervalMetricType.INTERVAL_GOODPUT.value: {
                GoodputType.TOTAL: 90.0,
            },
            IntervalMetricType.INTERVAL_BADPUT.value: {
                BadputType.TPU_INITIALIZATION: 2.0,
                BadputType.DATA_LOADING_SYNC: 8.0,
            },
            IntervalMetricType.INTERVAL_SIZE.value: 100,
        }
    )

    details = goodput_monitor._goodput_calculator.get_interval_metric_details()
    monitoring._upload_interval_goodput_metrics_to_gcm(
        goodput_monitor._metrics_sender,
        details,
        goodput_monitor._worker_config
    )

    expected_calls = [
        mock.call.create_time_series(
            name='projects/test-project',
            time_series=[
                self._create_timeseries(
                    'compute.googleapis.com/workload/interval_goodput',
                    {
                        'goodput_source': 'TOTAL',
                        'accelerator_type': 'test-acc-type',
                        'rolling_window_size': '100',
                    },
                    90.0,
                )
            ],
        ),
        mock.call.create_time_series(
            name='projects/test-project',
            time_series=[
                self._create_timeseries(
                    'compute.googleapis.com/workload/interval_badput',
                    {
                        'badput_source': 'TPU_INITIALIZATION',
                        'accelerator_type': 'test-acc-type',
                        'rolling_window_size': '100',
                    },
                    2.0,
                )
            ],
        ),
        mock.call.create_time_series(
            name='projects/test-project',
            time_series=[
                self._create_timeseries(
                    'compute.googleapis.com/workload/interval_badput',
                    {
                        'badput_source': 'DATA_LOADING_SYNC',
                        'accelerator_type': 'test-acc-type',
                        'rolling_window_size': '100',
                    },
                    8.0,
                )
            ],
        ),
    ]

    actual_calls = mock_client.create_time_series.call_args_list

    # Verify each call individually
    for expected_call in expected_calls:
      self.assertTrue(
          any(
              self._compare_calls_ignore_time_series(expected_call, actual)
              for actual in actual_calls
          ),
          f'Expected call not found: {expected_call}',
      )

  @patch('google.cloud.monitoring_v3.MetricServiceClient')
  @patch('tensorboardX.writer.SummaryWriter')
  @patch('google.cloud.logging.Client')
  def test_send_goodput_metrics_custom_sync_events(
      self, mock_logging_client, mock_summary_writer, mock_metric_service_client
  ):
    mock_client = MagicMock()
    mock_metric_service_client.return_value = mock_client
    mock_logging_client.return_value = MagicMock()
    mock_summary_writer.return_value = MagicMock()

    gcp_options = GCPOptions(
        enable_gcp_goodput_metrics=True,
        project_id='test-project',
        location='test-location',
        acc_type='test-acc-type',
        replica_id='test-replica-id',
    )

    goodput_monitor = GoodputMonitor(
        self.job_name,
        self.logger_name,
        self.tensorboard_dir,
        upload_interval=_TEST_UPLOAD_INTERVAL,
        monitoring_enabled=True,
        gcp_options=gcp_options,
    )

    # Mock the get_job_goodput_details to return test data, including an
    # excluded type
    goodput_monitor._goodput_calculator.get_job_goodput_details = MagicMock(
        return_value={
            MetricType.GOODPUT_TIME.value: {
                GoodputType.TOTAL: 10.0,
            },
            MetricType.BADPUT_TIME.value: {
                BadputType.TPU_INITIALIZATION: 2.0,
                BadputType.DATA_LOADING_SYNC: 1.0,
                BadputType.CUSTOM_BADPUT_EVENTS: {
                    'EVAL_STEP': 3.0,
                    'SDC_COMPILATION': 4.0,
                },
            },
            MetricType.DISRUPTION_COUNT.value: 0,
            MetricType.MAX_PRODUCTIVE_STEP.value: 2,
            MetricType.TOTAL_ELAPSED_TIME.value: 20.0,
            MetricType.STEP_TIME_DEVIATION.value: {
                0: 1.0,
                1: 1.0,
                2: 1.0,
            },
            MetricType.IDEAL_STEP_TIME.value: 1.0,
        }
    )

    details = goodput_monitor._goodput_calculator.get_job_goodput_details()
    monitoring._upload_goodput_metrics_to_gcm(
        goodput_monitor._metrics_sender,
        details,
        goodput_monitor._worker_config
    )

    expected_calls = [
        mock.call.create_time_series(
            name='projects/test-project',
            time_series=[
                self._create_timeseries(
                    'compute.googleapis.com/workload/goodput_time',
                    {
                        'goodput_source': 'TOTAL',
                        'accelerator_type': 'test-acc-type',
                    },
                    10.0,
                )
            ],
        ),
        mock.call.create_time_series(
            name='projects/test-project',
            time_series=[
                self._create_timeseries(
                    'compute.googleapis.com/workload/badput_time',
                    {
                        'badput_source': 'TPU_INITIALIZATION',
                        'accelerator_type': 'test-acc-type',
                    },
                    2.0,
                )
            ],
        ),
        mock.call.create_time_series(
            name='projects/test-project',
            time_series=[
                self._create_timeseries(
                    'compute.googleapis.com/workload/badput_time',
                    {
                        'badput_source': 'DATA_LOADING_SYNC',
                        'accelerator_type': 'test-acc-type',
                    },
                    1.0,
                )
            ],
        ),
        mock.call.create_time_series(
            name='projects/test-project',
            time_series=[
                self._create_timeseries(
                    'compute.googleapis.com/workload/disruptions',
                    {
                        'accelerator_type': 'test-acc-type',
                        'window_type': 'CUMULATIVE',
                    },
                    0,
                )
            ],
        ),
        mock.call.create_time_series(
            name='projects/test-project',
            time_series=[
                self._create_timeseries(
                    'compute.googleapis.com/workload/max_productive_steps',
                    {
                        'accelerator_type': 'test-acc-type',
                    },
                    2,
                )
            ],
        ),
        mock.call.create_time_series(
            name='projects/test-project',
            time_series=[
                self._create_timeseries(
                    'compute.googleapis.com/workload/total_elapsed_time',
                    {
                        'accelerator_type': 'test-acc-type',
                        'window_type': 'CUMULATIVE',
                    },
                    20.0,
                )
            ],
        ),
        mock.call.create_time_series(
            name='projects/test-project',
            time_series=[
                self._create_timeseries(
                    'compute.googleapis.com/workload/step_time_deviation',
                    {
                        'accelerator_type': 'test-acc-type',
                    },
                    1.0,
                )
            ],
        ),
        mock.call.create_time_series(
            name='projects/test-project',
            time_series=[
                self._create_timeseries(
                    'compute.googleapis.com/workload/performance',
                    {
                        'accelerator_type': 'test-acc-type',
                    },
                    1.0,
                )
            ],
        ),
    ]

    actual_calls = mock_client.create_time_series.call_args_list

    # Verify each call individually
    for expected_call in expected_calls:
      self.assertTrue(
          any(
              self._compare_calls_ignore_time_series(expected_call, actual_call)
              for actual_call in actual_calls
          ),
          f'Expected call not found: {expected_call}',
      )

  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring.GoodputMonitor._final_interval_goodput_query_and_upload'
  )
  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring.GoodputMonitor._final_step_deviation_query_and_upload'
  )
  @patch(
      'cloud_goodput.ml_goodput_measurement.src.monitoring.GoodputMonitor._final_goodput_query_and_upload'
  )
  async def test_goodput_monitor_final_query_and_upload(
      self,
      mock_final_goodput_query_and_upload,
      mock_final_step_deviation_query_and_upload,
      mock_final_interval_goodput_query_and_upload,
  ):
    mock_final_goodput_query_and_upload.return_value = MagicMock()
    mock_final_step_deviation_query_and_upload.return_value = MagicMock()
    mock_final_interval_goodput_query_and_upload.return_value = MagicMock()
    goodput_monitor = monitoring.GoodputMonitor(
        self.job_name,
        self.logger_name,
        self.tensorboard_dir,
        upload_interval=_TEST_UPLOAD_INTERVAL,
        monitoring_enabled=True,
    )
    goodput_monitor.__del__()
    mock_final_goodput_query_and_upload.assert_called_once()
    mock_final_step_deviation_query_and_upload.assert_called_once()
    mock_final_interval_goodput_query_and_upload.assert_called_once()

  @patch('google.cloud.monitoring_v3.MetricServiceClient')
  @patch('tensorboardX.writer.SummaryWriter')
  @patch('google.cloud.logging.Client')
  def test_upload_goodput_metrics_includes_cluster_name(
      self,
      mock_logging_client,
      mock_summary_writer,
      mock_metric_service_client,
  ):
    """Verifies that cluster_name label is attached when configured."""
    mock_client = MagicMock()
    mock_metric_service_client.return_value = mock_client
    mock_logging_client.return_value = MagicMock()
    mock_summary_writer.return_value = MagicMock()

    gcp_options = GCPOptions(
        enable_gcp_goodput_metrics=True,
        project_id='test-project',
        location='test-location',
        acc_type='test-acc-type',
        replica_id='test-replica-id',
        cluster_name='test-cluster',
    )

    goodput_monitor = GoodputMonitor(
        self.job_name,
        self.logger_name,
        self.tensorboard_dir,
        upload_interval=_TEST_UPLOAD_INTERVAL,
        monitoring_enabled=True,
        gcp_options=gcp_options,
    )
    goodput_monitor._goodput_calculator.get_job_goodput_details = MagicMock(
        return_value={
            MetricType.GOODPUT_TIME.value: {
                GoodputType.TOTAL: 90.0,
            },
            MetricType.BADPUT_TIME.value: {},
            MetricType.DISRUPTION_COUNT.value: 0,
            MetricType.MAX_PRODUCTIVE_STEP.value: 0,
            MetricType.TOTAL_ELAPSED_TIME.value: 0.0,
            MetricType.STEP_TIME_DEVIATION.value: {},
            MetricType.IDEAL_STEP_TIME.value: 0.0,
        }
    )

    details = goodput_monitor._goodput_calculator.get_job_goodput_details()
    monitoring._upload_goodput_metrics_to_gcm(
        goodput_monitor._metrics_sender,
        details,
        goodput_monitor._worker_config,
    )

    mock_client.create_time_series.assert_called_once()
    call_kwargs = mock_client.create_time_series.call_args.kwargs
    actual_time_series_list = call_kwargs['time_series']

    goodput_ts = next(
        (
            ts
            for ts in actual_time_series_list
            if ts.metric.type == 'compute.googleapis.com/workload/goodput_time'
        ),
        None,
    )
    self.assertIsNotNone(
        goodput_ts, 'Goodput time metric not found in upload call'
    )
    self.assertIn('cluster_name', goodput_ts.metric.labels)
    self.assertEqual(goodput_ts.metric.labels['cluster_name'], 'test-cluster')


_HELPER_ENV_VAR = '_GOODPUT_GUARD_TEST_HELPER'
_SUBPROCESS_TIMEOUT_SECONDS = 60


def _guard_test_worker(ready_event):
  monitoring._arm_parent_death_guard()
  ready_event.set()
  print('worker alive', flush=True)
  time.sleep(300)


def _run_guard_helper_from_env() -> None:
  """Entrypoint for subprocess-based parent-death guard tests."""
  payload = json.loads(os.environ[_HELPER_ENV_VAR])
  mode = payload['mode']

  if mode == 'sigterm':
    marker = payload['marker']

    def _parent_sigterm(signum, frame):
      del signum, frame
      with open(marker, 'a', encoding='utf-8') as f:
        f.write(f'{os.getpid()}\n')
      raise SystemExit(143)

    signal.signal(signal.SIGTERM, _parent_sigterm)
    ctx = multiprocessing.get_context('fork')
    ready = ctx.Event()
    proc = ctx.Process(target=_guard_test_worker, args=(ready,), daemon=True)
    proc.start()
    assert ready.wait(
        timeout=_SUBPROCESS_TIMEOUT_SECONDS
    ), 'worker failed to start'
    monitoring._terminate_process(proc, 'Test worker')
    assert not proc.is_alive()
    assert proc.exitcode == -signal.SIGTERM, f'got {proc.exitcode}'
    sys.exit(0)

  ctx = multiprocessing.get_context(payload['start_method'])
  procs = []

  def _start_workers():
    for _ in range(payload['worker_count']):
      ev = ctx.Event()
      p = ctx.Process(target=_guard_test_worker, args=(ev,), daemon=True)
      p.start()
      assert ev.wait(
          timeout=_SUBPROCESS_TIMEOUT_SECONDS
      ), 'worker failed to start'
      procs.append(p)

  if payload['non_main_thread']:
    errors = []

    def _start_workers_capturing_error():
      try:
        _start_workers()
      except BaseException as exc:  # pylint: disable=broad-exception-caught
        errors.append(exc)

    t = threading.Thread(target=_start_workers_capturing_error)
    t.start()
    t.join(timeout=_SUBPROCESS_TIMEOUT_SECONDS)
    assert not t.is_alive(), 'worker startup thread timed out'
    if errors:
      raise errors[0]
  else:
    _start_workers()
    time.sleep(0.3)
    assert all(p.is_alive() for p in procs), 'worker exited prematurely'

  if payload['crash_mode'] == 'SIGKILL':
    os.kill(os.getpid(), signal.SIGKILL)
  elif payload['crash_mode'] == 'OS_EXIT':
    os._exit(2)
  raise ValueError(payload['crash_mode'])


class ParentDeathGuardTests(absltest.TestCase):
  """Tests for the worker parent-death guard and bounded termination."""

  def _run_helper_subprocess(self, payload: dict[str, Any]):
    """Re-executes this test binary in helper mode with stdout/stderr piped."""
    env = os.environ.copy()
    env[_HELPER_ENV_VAR] = json.dumps(payload)
    if sys.executable:
      # When running under pytest with conftest.py's synthetic `cloud_goodput`
      # shim, a fresh interpreter (and its spawn/forkserver children) won't
      # load conftest.py. Inject a minimal sitecustomize.py in a tempdir so
      # the shim is registered before importing this file.
      shim = sys.modules.get('cloud_goodput')
      if (
          shim is not None
          and getattr(shim, '__spec__', None) is None
          and getattr(shim, '__path__', None)
      ):
        shim_dir = self.create_tempdir().full_path
        shim_paths = [str(p) for p in shim.__path__]
        with open(
            os.path.join(shim_dir, 'sitecustomize.py'), 'w', encoding='utf-8'
        ) as f:
          f.write(
              'import sys, types\n'
              "if 'cloud_goodput' not in sys.modules:\n"
              "  _m = types.ModuleType('cloud_goodput')\n"
              f'  _m.__path__ = {shim_paths!r}\n'
              "  _m.__package__ = 'cloud_goodput'\n"
              "  sys.modules['cloud_goodput'] = _m\n"
          )
        existing_pypath = env.get('PYTHONPATH', '')
        env['PYTHONPATH'] = (
            f'{shim_dir}{os.pathsep}{existing_pypath}'
            if existing_pypath
            else shim_dir
        )
      cmd = [sys.executable, os.path.abspath(__file__)]
    else:
      cmd = [os.path.abspath(sys.argv[0])]
    return subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        timeout=_SUBPROCESS_TIMEOUT_SECONDS,
        check=False,
    )

  def test_terminate_process_stops_after_sigterm_when_child_exits(self):
    proc = MagicMock()
    proc.pid = 12345
    proc.is_alive.return_value = False

    monitoring._terminate_process(proc, 'Cumulative goodput')

    proc.terminate.assert_called_once_with()
    proc.join.assert_called_once_with(
        timeout=monitoring._FORCE_KILL_JOIN_TIMEOUT_SECONDS
    )
    proc.kill.assert_not_called()

  def test_terminate_process_falls_back_to_sigkill(self):
    proc = MagicMock()
    proc.pid = 12345
    proc.is_alive.return_value = True

    with self.assertLogs(monitoring.logger, level='WARNING') as logs:
      monitoring._terminate_process(proc, 'Rolling window')

    proc.terminate.assert_called_once_with()
    proc.kill.assert_called_once_with()
    self.assertEqual(
        proc.join.call_args_list,
        [
            mock.call(timeout=monitoring._FORCE_KILL_JOIN_TIMEOUT_SECONDS),
            mock.call(timeout=monitoring._FORCE_KILL_JOIN_TIMEOUT_SECONDS),
        ],
    )
    self.assertTrue(
        any('still alive' in msg and 'SIGKILL' in msg for msg in logs.output)
    )

  def test_arm_parent_death_guard_is_noop_in_main_process(self):
    sentinel_handler = lambda signum, frame: None
    prev_handler = signal.signal(signal.SIGTERM, sentinel_handler)
    try:
      threads_before = {t.name for t in threading.enumerate()}
      monitoring._arm_parent_death_guard()
      threads_after = {t.name for t in threading.enumerate()}
      self.assertIs(signal.getsignal(signal.SIGTERM), sentinel_handler)
      self.assertNotIn(
          'goodput-parent-watchdog', threads_after - threads_before
      )
    finally:
      signal.signal(signal.SIGTERM, prev_handler)

  def test_arm_parent_death_guard_continues_if_watchdog_thread_fails(self):
    fake_parent = MagicMock()
    fake_parent.pid = os.getppid()
    with (
        patch.object(
            monitoring.multiprocessing,
            'parent_process',
            return_value=fake_parent,
        ),
        patch.object(monitoring.signal, 'signal'),
        patch.object(
            monitoring.threading.Thread,
            'start',
            side_effect=RuntimeError('cannot start thread'),
        ),
        self.assertLogs(monitoring.logger, level='WARNING') as logs,
    ):
      monitoring._arm_parent_death_guard()
    self.assertTrue(
        any('Failed to start parent-death watchdog' in m for m in logs.output)
    )

  def test_wait_for_parent_exit_skips_ppid_check_under_forkserver(self):
    """When check_ppid is False (forkserver), watchdog relies only on join."""
    fake_parent = MagicMock()
    fake_parent.pid = os.getppid() + 1000
    fake_parent.is_alive.side_effect = [True, False]

    self.assertTrue(
        monitoring._wait_for_parent_exit(fake_parent, check_ppid=False)
    )
    fake_parent.join.assert_called_once_with(
        timeout=monitoring._PARENT_WATCHDOG_POLL_SECONDS
    )

  def test_wait_for_parent_exit_detects_ppid_change_when_sentinel_open(self):
    """Under fork/spawn, os.getppid() fallback exits even if sentinel stays open."""
    fake_parent = MagicMock()
    fake_parent.pid = 4242
    fake_parent.is_alive.return_value = True

    with patch.object(monitoring.os, 'getppid', side_effect=[4242, 1]):
      self.assertTrue(
          monitoring._wait_for_parent_exit(fake_parent, check_ppid=True)
      )
    fake_parent.join.assert_called_once_with(
        timeout=monitoring._PARENT_WATCHDOG_POLL_SECONDS
    )

  def test_wait_for_parent_exit_returns_false_on_watchdog_error(self):
    """Errors from is_alive()/join() disable the guard instead of exiting."""
    fake_parent = MagicMock()
    fake_parent.pid = 4242
    fake_parent.is_alive.side_effect = OSError('bad sentinel fd')

    with self.assertLogs(monitoring.logger, level='WARNING') as logs:
      self.assertFalse(
          monitoring._wait_for_parent_exit(fake_parent, check_ppid=False)
      )
    self.assertTrue(
        any('continuing without parent-death guard' in m for m in logs.output)
    )

  def test_workers_arm_parent_death_guard_on_entry(self):
    """All three worker entrypoints arm the parent-death guard immediately."""
    termination_event = threading.Event()
    termination_event.set()
    final_flush_event = threading.Event()
    config = {
        'job_name': 'test-run',
        'upload_interval': 1,
        'step_deviation_interval_seconds': 1,
        'rolling_windows': [],
    }
    workers = [
        monitoring._goodput_worker,
        monitoring._step_deviation_worker,
        monitoring._rolling_window_worker,
    ]
    for worker_fn in workers:
      with self.subTest(worker=worker_fn.__name__):
        with (
            patch.object(monitoring, '_arm_parent_death_guard') as mock_arm,
            patch.object(monitoring, '_create_goodput_calculator'),
            patch.object(
                monitoring,
                '_create_tensorboard_writer',
                return_value=MagicMock(),
            ),
            patch.object(monitoring, '_create_gcp_metrics_sender'),
        ):
          worker_fn(config, termination_event, final_flush_event)
        mock_arm.assert_called_once_with()

  def test_guarded_workers_exit_on_fatal_parent_death_and_release_stdout(self):
    """Workers exit promptly on parent crash and close the stdout pipe."""
    available_methods = set(multiprocessing.get_all_start_methods())
    cases = [
        ('fork', 'SIGKILL', 2, False, -signal.SIGKILL),
        ('fork', 'OS_EXIT', 1, True, 2),
    ]
    if sys.executable:
      cases.extend([
          ('spawn', 'SIGKILL', 1, False, -signal.SIGKILL),
          ('forkserver', 'SIGKILL', 1, False, -signal.SIGKILL),
      ])
    cases = [c for c in cases if c[0] in available_methods]
    if not cases:
      self.skipTest('No supported multiprocessing start methods available.')
    for method, crash_mode, worker_count, non_main, expected_rc in cases:
      with self.subTest(
          start_method=method,
          crash_mode=crash_mode,
          worker_count=worker_count,
          non_main_thread=non_main,
      ):
        result = self._run_helper_subprocess({
            'mode': 'crash',
            'start_method': method,
            'crash_mode': crash_mode,
            'worker_count': worker_count,
            'non_main_thread': non_main,
        })
        self.assertEqual(
            result.returncode,
            expected_rc,
            f'stderr={result.stderr.decode(errors="replace")}',
        )
        self.assertIn(
            b'Parent process exited; terminating Goodput worker.',
            result.stderr,
        )

  def test_forked_worker_resets_inherited_sigterm_handler(self):
    """Process.terminate() does not invoke a parent-installed SIGTERM handler."""
    if 'fork' not in multiprocessing.get_all_start_methods():
      self.skipTest('fork start method is not available on this platform.')
    marker_path = os.path.join(self.create_tempdir().full_path, 'preempted')
    result = self._run_helper_subprocess({
        'mode': 'sigterm',
        'marker': marker_path,
    })
    self.assertEqual(
        result.returncode,
        0,
        f'stderr={result.stderr.decode(errors="replace")}',
    )
    self.assertFalse(os.path.exists(marker_path))


if __name__ == '__main__':
  if _HELPER_ENV_VAR in os.environ:
    _run_guard_helper_from_env()
  else:
    absltest.main()
