# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Tests for report_builder."""

from unittest import mock

from absl.testing import absltest
from cloud_goodput.ml_goodput_measurement.timeline import builder
from cloud_goodput.ml_goodput_measurement.timeline import event_parser
from cloud_goodput.ml_goodput_measurement.timeline import metrics
from cloud_goodput.ml_goodput_measurement.timeline import report_builder
from cloud_goodput.ml_goodput_measurement.timeline import report_model

# A run of 10s steps 0-2, without disruptions.
_NO_DISRUPTION_ENTRIES = [
    {'job_start_time': 100.0},
    {'step_count': 0, 'step_start_time': 110.0},
    {'step_count': 1, 'step_start_time': 120.0},
    {'step_count': 2, 'step_start_time': 130.0},
    {'job_end_time': 140.0},
]

# An elastic slice down after step 2 and a recovery that repeats steps 1-2:
# 40s of downtime (phases 1-8), 5s of JIT compile overhead and 20s of lost
# progress (see event_parser_test.test_extract_recovery_incidents_10_phases).
_RECOVERY_ENTRIES = [
    {'job_start_time': 100.0},
    {'step_count': 0, 'step_start_time': 110.0},
    {'step_count': 1, 'step_start_time': 120.0},
    {'step_count': 2, 'step_start_time': 130.0},
    {
        'elastic_wait_start_time': 142.0,
        'elastic_wait_event_type': 'elastic_slice_down',
    },
    {
        'elastic_wait_end_time': 152.0,
        'elastic_wait_event_type': 'elastic_slice_down',
    },
    {'elastic_reinit_start_time': 152.0},
    {'tpu_init_start_time': 155.0},
    {'tpu_init_end_time': 160.0},
    {'training_prep_start_time': 160.0},
    {
        'checkpoint_manager_start_time': 164.0,
        'checkpoint_manager_duration_secs': 6.0,
        'event_type': 'restore',
    },
    {'training_prep_end_time': 170.0},
    {'elastic_reinit_end_time': 178.0},
    {'data_loading_start_time': 178.0},
    {'data_loading_end_time': 180.0},
    {'step_count': 1, 'step_start_time': 180.0},
    {'step_count': 2, 'step_start_time': 195.0},
    {'step_count': 3, 'step_start_time': 205.0},
    {'job_end_time': 215.0},
]


def _segments(entries):
  return builder.build_timeline(event_parser.parse_entries(entries))


def _mock_goodput():
  # The goodput calculator needs more than these elastic logs: (goodput %,
  # badput breakdown, last step, total job time).
  return mock.patch.object(
      metrics, 'calculate_goodput_metrics', return_value=(80.0, {}, 3, 115.0)
  )


class BuildTimelineReportTest(absltest.TestCase):

  def test_without_entries_has_no_summary(self):
    segments = _segments(_NO_DISRUPTION_ENTRIES)
    report = report_builder.build_timeline_report(segments, 'wl')
    self.assertEqual(report.workload_id, 'wl')
    self.assertEmpty(report.warnings)
    self.assertIsNone(report.summary)
    # Without entries, the overview has no panels.
    self.assertEqual(
        report.overview_badges, ('Full Timeline & Sub-Event Overlay',)
    )
    self.assertLen(report.runs, 1)
    run = report.runs[0]
    self.assertEqual(run.run_idx, 0)
    self.assertEqual(run.label, 'Startup')
    self.assertEqual(run.title, 'Run 1 \u2014 Startup')
    self.assertIsNone(run.breakdown_figure)
    self.assertIsNotNone(run.figure)

  def test_summary_without_disruptions(self):
    segments = _segments(_NO_DISRUPTION_ENTRIES)
    report = report_builder.build_timeline_report(
        segments, 'wl', entries=_NO_DISRUPTION_ENTRIES
    )
    self.assertEmpty(report.warnings)
    summary = report.summary
    # 30s of the 40s job are productive.
    self.assertAlmostEqual(summary.goodput.pct, 75.0)
    self.assertEqual(summary.goodput.total_job_time_s, 40.0)
    self.assertEqual(summary.goodput.last_step, 2)
    self.assertAlmostEqual(summary.goodput.productive_s, 30.0)
    # No incidents: the MTTR comes from the timeline metrics.
    timeline_metrics = metrics.calculate_timeline_metrics(segments)
    self.assertEqual(summary.mtbi_s, timeline_metrics['mtbi'])
    self.assertEqual(summary.mttr_s, timeline_metrics['mttr'])
    self.assertEqual(summary.downtime_s, summary.mttr_s)
    self.assertEqual(summary.recovery.num_incidents, 0)
    self.assertEqual(
        [p.key for p in summary.recovery.phases],
        metrics.RECOVERY_PHASE_ORDER,
    )
    self.assertFalse(any(p.is_active for p in summary.recovery.phases))

  def test_summary_and_runs_of_a_recovery(self):
    segments = _segments(_RECOVERY_ENTRIES)
    with _mock_goodput():
      report = report_builder.build_timeline_report(
          segments, 'wl', entries=_RECOVERY_ENTRIES
      )
    self.assertEmpty(report.warnings)
    summary = report.summary
    self.assertEqual(
        summary.goodput,
        report_model.Goodput(
            pct=80.0, productive_s=92.0, total_job_time_s=115.0, last_step=3
        ),
    )
    recovery = summary.recovery
    self.assertEqual(recovery.num_incidents, 1)
    self.assertAlmostEqual(summary.mttr_s, 65.0)
    self.assertAlmostEqual(recovery.min_mttr_s, 65.0)
    self.assertAlmostEqual(recovery.max_mttr_s, 65.0)
    # Time to Recover: phases 1-8 and the JIT compile overhead.
    self.assertAlmostEqual(summary.downtime_s, 45.0)
    self.assertAlmostEqual(summary.downtime_pct_of_mttr, 45.0 / 65.0 * 100.0)
    self.assertAlmostEqual(recovery.mean_lost_progress_s, 20.0)
    self.assertAlmostEqual(summary.lost_pct_of_mttr, 20.0 / 65.0 * 100.0)
    self.assertAlmostEqual(recovery.mean_rolled_back_steps, 2.0)

    phases = {p.key: p for p in recovery.phases}
    self.assertEqual(list(phases), metrics.RECOVERY_PHASE_ORDER)
    teardown = phases['fault_detection_teardown']
    self.assertEqual(
        teardown.label, metrics.RECOVERY_PHASE_LABELS[teardown.key]
    )
    self.assertAlmostEqual(teardown.mean_s, 2.0)
    self.assertAlmostEqual(teardown.min_s, 2.0)
    self.assertAlmostEqual(teardown.max_s, 2.0)
    self.assertAlmostEqual(teardown.pct_of_mttr, 2.0 / 65.0 * 100.0)
    self.assertTrue(teardown.is_active)
    self.assertAlmostEqual(phases['lost_progress'].mean_s, 20.0)
    self.assertAlmostEqual(
        sum(p.pct_of_mttr for p in recovery.phases), 100.0, places=3
    )

    self.assertEqual([r.run_idx for r in report.runs], [0, 1])
    startup, recovery_run = report.runs
    self.assertEqual(startup.title, 'Run 1 \u2014 Startup')
    self.assertIsNone(startup.breakdown_figure)
    self.assertEqual(startup.span.step_range, (0, 2))
    self.assertEqual(recovery_run.label, 'Recovery #1')
    self.assertEqual(recovery_run.title, 'Run 2 \u2014 Recovery #1')
    # The recovery run starts with the interruption before it.
    interruption = next(
        s for s in segments if s.kind == builder.EventType.INTERRUPTION
    )
    self.assertEqual(recovery_run.span.start, interruption.start)
    self.assertEqual(recovery_run.span.end, 215.0)
    self.assertEqual(recovery_run.span.span_s, 215.0 - interruption.start)
    self.assertEqual(recovery_run.span.step_range, (1, 3))
    self.assertIsNotNone(recovery_run.breakdown_figure)
    self.assertIn(
        'Run 2 \u2014 Recovery #1 \u2014 Recovery Time Breakdown',
        recovery_run.breakdown_figure.layout.title.text,
    )

  def test_failing_metrics_are_warnings_in_order(self):
    segments = _segments(_NO_DISRUPTION_ENTRIES)
    with mock.patch.object(
        metrics, 'calculate_goodput_metrics', side_effect=ValueError('zero')
    ), mock.patch.object(
        metrics,
        'calculate_timeline_metrics',
        side_effect=RuntimeError('<no windows>'),
    ), mock.patch.object(
        metrics, 'extract_recovery_incidents', side_effect=KeyError('step')
    ):
      report = report_builder.build_timeline_report(
          segments, 'wl', entries=_NO_DISRUPTION_ENTRIES
      )
    self.assertEqual(
        report.warnings,
        (
            report_model.MetricWarning(
                'Recovery incidents', "KeyError: 'step'"
            ),
            report_model.MetricWarning('Goodput', 'ValueError: zero'),
            report_model.MetricWarning(
                'MTBI / MTTR', 'RuntimeError: <no windows>'
            ),
        ),
    )
    # Every metric is N/A, but the summary and the rest are still built.
    summary = report.summary
    self.assertIsNone(summary.goodput)
    self.assertIsNone(summary.mtbi_s)
    self.assertIsNone(summary.mttr_s)
    self.assertIsNone(summary.downtime_s)
    self.assertIsNone(summary.downtime_pct_of_mttr)
    self.assertIsNone(summary.lost_pct_of_mttr)
    self.assertIsNone(summary.recovery)
    self.assertLen(report.runs, 1)

  def test_goodput_failure_keeps_other_metrics(self):
    segments = _segments(_NO_DISRUPTION_ENTRIES)
    with mock.patch.object(
        metrics, 'calculate_goodput_metrics', side_effect=KeyError('directory')
    ):
      report = report_builder.build_timeline_report(
          segments, 'wl', entries=_NO_DISRUPTION_ENTRIES
      )
    self.assertEqual(
        report.warnings,
        (report_model.MetricWarning('Goodput', "KeyError: 'directory'"),),
    )
    self.assertIsNone(report.summary.goodput)
    self.assertEqual(report.summary.recovery.num_incidents, 0)
    self.assertIsNotNone(report.summary.mtbi_s)

  def test_recovery_failure_keeps_other_metrics(self):
    segments = _segments(_RECOVERY_ENTRIES)
    with _mock_goodput(), mock.patch.object(
        metrics, 'extract_recovery_incidents', side_effect=KeyError('step')
    ):
      report = report_builder.build_timeline_report(
          segments, 'wl', entries=_RECOVERY_ENTRIES
      )
    self.assertEqual(
        report.warnings,
        (report_model.MetricWarning('Recovery incidents', "KeyError: 'step'"),),
    )
    summary = report.summary
    self.assertIsNotNone(summary.goodput)
    self.assertIsNotNone(summary.mtbi_s)
    # Without the incidents, there is no MTTR.
    self.assertIsNone(summary.mttr_s)
    self.assertIsNone(summary.recovery)
    # Nor a recovery breakdown.
    self.assertIsNone(report.runs[1].breakdown_figure)

  def test_zero_mttr_has_zero_shares(self):
    segments = _segments(_NO_DISRUPTION_ENTRIES)
    with mock.patch.object(
        metrics,
        'calculate_timeline_metrics',
        return_value={'mtbi': 10.0, 'mttr': 0.0},
    ):
      report = report_builder.build_timeline_report(
          segments, 'wl', entries=_NO_DISRUPTION_ENTRIES
      )
    self.assertEmpty(report.warnings)
    self.assertEqual(report.summary.mtbi_s, 10.0)
    self.assertEqual(report.summary.mttr_s, 0.0)
    self.assertEqual(report.summary.downtime_s, 0.0)
    self.assertEqual(report.summary.downtime_pct_of_mttr, 0.0)
    self.assertEqual(report.summary.lost_pct_of_mttr, 0.0)

  def test_timeline_metrics_failure_keeps_incident_mttr(self):
    segments = _segments(_RECOVERY_ENTRIES)
    with _mock_goodput(), mock.patch.object(
        metrics,
        'calculate_timeline_metrics',
        side_effect=RuntimeError('no windows'),
    ):
      report = report_builder.build_timeline_report(
          segments, 'wl', entries=_RECOVERY_ENTRIES
      )
    self.assertEqual(
        report.warnings,
        (
            report_model.MetricWarning(
                'MTBI / MTTR', 'RuntimeError: no windows'
            ),
        ),
    )
    summary = report.summary
    self.assertIsNone(summary.mtbi_s)
    # The MTTR and the Time to Recover still come from the incidents.
    self.assertAlmostEqual(summary.mttr_s, 65.0)
    self.assertAlmostEqual(summary.downtime_s, 45.0)
    self.assertAlmostEqual(summary.downtime_pct_of_mttr, 45.0 / 65.0 * 100.0)
    self.assertEqual(summary.recovery.num_incidents, 1)

  def test_timeline_metrics_failure_without_incidents_has_no_mttr(self):
    segments = _segments(_NO_DISRUPTION_ENTRIES)
    with mock.patch.object(
        metrics,
        'calculate_timeline_metrics',
        side_effect=RuntimeError('no windows'),
    ):
      report = report_builder.build_timeline_report(
          segments, 'wl', entries=_NO_DISRUPTION_ENTRIES
      )
    self.assertEqual(
        report.warnings,
        (
            report_model.MetricWarning(
                'MTBI / MTTR', 'RuntimeError: no windows'
            ),
        ),
    )
    summary = report.summary
    # Without incidents, the MTTR would come from the timeline metrics.
    self.assertIsNone(summary.mtbi_s)
    self.assertIsNone(summary.mttr_s)
    self.assertIsNone(summary.downtime_s)
    self.assertIsNone(summary.downtime_pct_of_mttr)
    self.assertIsNone(summary.lost_pct_of_mttr)
    self.assertEqual(summary.recovery.num_incidents, 0)
    self.assertIsNotNone(summary.goodput)

  def test_zero_total_job_time_has_no_productive_time(self):
    segments = _segments(_NO_DISRUPTION_ENTRIES)
    with mock.patch.object(
        metrics, 'calculate_goodput_metrics', return_value=(50.0, {}, 2, 0.0)
    ):
      report = report_builder.build_timeline_report(
          segments, 'wl', entries=_NO_DISRUPTION_ENTRIES
      )
    self.assertEmpty(report.warnings)
    self.assertEqual(
        report.summary.goodput,
        report_model.Goodput(
            pct=50.0, productive_s=0.0, total_job_time_s=0.0, last_step=2
        ),
    )

  def test_run_without_its_incident_has_no_breakdown(self):
    segments = _segments(_RECOVERY_ENTRIES)
    rec_stats = metrics.extract_recovery_incidents(_RECOVERY_ENTRIES, segments)
    self.assertLen(rec_stats.incidents, 1)
    # The only incident belongs to another run than Run 2 (run_idx 1).
    rec_stats.incidents[0].incident_idx = 5
    with _mock_goodput(), mock.patch.object(
        metrics, 'extract_recovery_incidents', return_value=rec_stats
    ):
      report = report_builder.build_timeline_report(
          segments, 'wl', entries=_RECOVERY_ENTRIES
      )
    self.assertEmpty(report.warnings)
    self.assertEqual([r.run_idx for r in report.runs], [0, 1])
    self.assertIsNone(report.runs[1].breakdown_figure)
    self.assertIsNotNone(report.runs[1].figure)

  def test_summary_error_is_a_metrics_summary_warning(self):
    segments = _segments(_NO_DISRUPTION_ENTRIES)
    # A phase without its stats makes the summary fail as a whole.
    with mock.patch.object(
        metrics,
        'extract_recovery_incidents',
        return_value=metrics.RecoverySummaryStats(
            phase_stats={'fault_detection_teardown': {}}
        ),
    ):
      report = report_builder.build_timeline_report(
          segments, 'wl', entries=_NO_DISRUPTION_ENTRIES
      )
    self.assertEqual(
        report.warnings,
        (report_model.MetricWarning('Metrics summary', "KeyError: 'mean'"),),
    )
    self.assertIsNone(report.summary)
    self.assertLen(report.runs, 1)


if __name__ == '__main__':
  absltest.main()
