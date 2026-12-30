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


"""Builds the view model of the goodput timeline page (see report_model)."""

from typing import Any, Callable, Optional, TypeVar, Union

from cloud_goodput.ml_goodput_measurement.timeline import builder
from cloud_goodput.ml_goodput_measurement.timeline import events
from cloud_goodput.ml_goodput_measurement.timeline import metrics
from cloud_goodput.ml_goodput_measurement.timeline import report_model
from cloud_goodput.ml_goodput_measurement.timeline.constants import phases as phase_constants
from cloud_goodput.ml_goodput_measurement.timeline.constants import thresholds
from cloud_goodput.ml_goodput_measurement.timeline.figures import timeline as timeline_figures
import pandas as pd

# The Workload Overview badge labels of the panels below its Gantt rows, by
# their name in the figure's layout.meta['panels'].
_OVERVIEW_BADGE = 'Full Timeline & Sub-Event Overlay'
_PANEL_BADGES = {
    'step_time': 'Step Time vs. Baseline',
    'slices': 'Elastic Slices',
}

_T = TypeVar('_T')


def _metric_or_warn(
    label: str,
    compute: Callable[[], _T],
    warnings: list[report_model.MetricWarning],
) -> Optional[_T]:
  """Returns compute(), or None after adding its error to `warnings`.

  A metric that fails shows N/A in its card and its error in the Warnings box,
  instead of a misleading 0 or the other metrics being dropped.

  Args:
    label: The metric, e.g. 'Goodput'; the first part of the warning.
    compute: Computes the metric.
    warnings: The warnings to append to.

  Returns:
    The metric, or None if compute raised.
  """
  try:
    return compute()
  except Exception as e:  # pylint: disable=broad-exception-caught
    warnings.append(report_model.MetricWarning.from_error(label, e))
    return None


def _build_summary(
    segments: list[builder.Segment],
    workload_id: str,
    entries: Union[list[dict[str, Any]], pd.DataFrame],
    rec_stats: Optional[metrics.RecoverySummaryStats],
    warnings: list[report_model.MetricWarning],
) -> Optional[report_model.Summary]:
  """Computes the metrics summary.

  Each metric is computed on its own: one that fails is None and adds its
  error to `warnings`, and the other metrics are still computed.

  Args:
    segments: The workload timeline.
    workload_id: The workload, for the Goodput calculation.
    entries: Goodput log payloads, or a DataFrame of LogRecords.
    rec_stats: The recovery incidents; None if they could not be extracted.
    warnings: The errors of the metrics are appended.

  Returns:
    The summary; None if it could not be built, with the error in `warnings`.
  """
  try:
    goodput = _metric_or_warn(
        'Goodput',
        lambda: metrics.calculate_goodput_metrics(entries, workload_id),
        warnings,
    )
    timeline_metrics = _metric_or_warn(
        'MTBI / MTTR',
        lambda: metrics.calculate_timeline_metrics(segments),
        warnings,
    )
    mtbi = timeline_metrics['mtbi'] if timeline_metrics else None
    rec_ok = rec_stats is not None
    if rec_stats is None:
      rec_stats = metrics.RecoverySummaryStats()

    if rec_ok and rec_stats.num_incidents > 0:
      mttr_val = rec_stats.mean_mttr_s
      jit_mean = rec_stats.phase_stats.get('jit_compile_overhead', {}).get(
          'mean', 0.0
      )
      downtime_val = rec_stats.mean_downtime_s + jit_mean
    elif rec_ok and timeline_metrics:
      mttr_val = timeline_metrics['mttr']
      downtime_val = mttr_val
    else:
      mttr_val = None
      downtime_val = None

    # The 10 recovery sub-phases, which sum to 100% of the MTTR.
    phases = []
    for key in phase_constants.RECOVERY_PHASE_ORDER:
      pstat = rec_stats.phase_stats.get(
          key, {'mean': 0.0, 'min': 0.0, 'max': 0.0, 'pct_of_mttr': 0.0}
      )
      phases.append(
          report_model.PhaseRow(
              key=key,
              label=phase_constants.RECOVERY_PHASE_LABELS[key],
              mean_s=pstat['mean'],
              min_s=pstat['min'],
              max_s=pstat['max'],
              pct_of_mttr=pstat['pct_of_mttr'],
              is_active=pstat['mean'] > thresholds.ACTIVE_PHASE_MIN_S,
          )
      )

    if mttr_val:
      downtime_pct = (downtime_val or 0.0) / mttr_val * 100.0
      lost_pct = rec_stats.mean_lost_progress_s / mttr_val * 100.0
    elif mttr_val is None:
      downtime_pct = lost_pct = None
    else:
      downtime_pct = lost_pct = 0.0

    goodput_model = None
    if goodput is not None:
      goodput_val, _, last_step, total_job_time = goodput
      productive_s = (
          (goodput_val / 100.0) * total_job_time if total_job_time > 0 else 0.0
      )
      goodput_model = report_model.Goodput(
          pct=goodput_val,
          productive_s=productive_s,
          total_job_time_s=total_job_time,
          last_step=last_step,
      )

    recovery = None
    if rec_ok:
      recovery = report_model.Recovery(
          num_incidents=rec_stats.num_incidents,
          min_mttr_s=rec_stats.min_mttr_s,
          max_mttr_s=rec_stats.max_mttr_s,
          mean_lost_progress_s=rec_stats.mean_lost_progress_s,
          mean_rolled_back_steps=rec_stats.mean_rolled_back_steps,
          phases=tuple(phases),
      )

    return report_model.Summary(
        goodput=goodput_model,
        mtbi_s=mtbi,
        mttr_s=mttr_val,
        downtime_s=downtime_val,
        downtime_pct_of_mttr=downtime_pct,
        lost_pct_of_mttr=lost_pct,
        recovery=recovery,
    )
  except Exception as e:  # pylint: disable=broad-exception-caught
    warnings.append(
        report_model.MetricWarning.from_error(
            report_model.SUMMARY_WARNING_LABEL, e
        )
    )
    return None


def _run_segments(
    segments: list[builder.Segment], run_idx: int
) -> list[builder.Segment]:
  """Returns the segments of a run, with the interruption that started it."""
  return [
      s
      for s in segments
      if (s.run_idx == run_idx and s.kind != events.EventType.INTERRUPTION)
      or (s.kind == events.EventType.INTERRUPTION and s.run_idx == run_idx - 1)
  ]


def _run_span(
    run_segs: list[builder.Segment], run_idx: int
) -> Optional[report_model.RunSpan]:
  """Returns when a run ran; None if it has no segments."""
  if not run_segs:
    return None
  r_start = min(s.start for s in run_segs)
  r_end = max(s.end for s in run_segs)
  step_ranges = [
      s.meta['step_range']
      for s in run_segs
      if 'step_range' in s.meta and s.run_idx == run_idx
  ]
  step_range = None
  if step_ranges:
    step_range = (
        min(r[0] for r in step_ranges),
        max(r[1] for r in step_ranges),
    )
  return report_model.RunSpan(
      start=r_start,
      end=r_end,
      span_s=max(0.0, r_end - r_start),
      step_range=step_range,
  )


def build_timeline_report(
    segments: list[builder.Segment],
    workload_id: str,
    entries: Optional[Union[list[dict[str, Any]], pd.DataFrame]] = None,
) -> report_model.TimelineReport:
  """Computes the metrics and builds the figures of the timeline page.

  A metric that fails is None (shown as N/A) with its error in the report's
  warnings, and the rest of the page is still built.

  Args:
    segments: The workload timeline, see builder.build_timeline.
    workload_id: The workload.
    entries: Goodput log payloads, or a DataFrame of LogRecords; without them,
      the page has no metrics summary.

  Returns:
    The report.
  """
  warnings: list[report_model.MetricWarning] = []
  rec_stats = None
  summary = None
  if entries is not None:
    rec_stats = _metric_or_warn(
        'Recovery incidents',
        lambda: metrics.extract_recovery_incidents(entries, segments),
        warnings,
    )
    summary = _build_summary(
        segments, workload_id, entries, rec_stats, warnings
    )

  overview_fig = timeline_figures.build_overview_figure(
      segments,
      workload_id,
      entries=entries,
      # Without them (see Warnings), the hover texts leave out the recovery
      # phases rather than extracting the incidents again.
      rec_stats=(
          metrics.RecoverySummaryStats()
          if rec_stats is None and entries is not None
          else rec_stats
      ),
  )
  overview_badges = [_OVERVIEW_BADGE] + [
      _PANEL_BADGES[p]
      for p in (overview_fig.layout.meta or {}).get('panels', [])
      if p in _PANEL_BADGES
  ]

  runs = []
  for run_idx in sorted({s.run_idx for s in segments}):
    run_segs = _run_segments(segments, run_idx)
    label = timeline_figures.run_label(run_idx)
    run_title = f'Run {run_idx + 1} \u2014 {label}'

    breakdown_fig = None
    if run_idx > 0 and rec_stats and rec_stats.incidents:
      target_inc = next(
          (inc for inc in rec_stats.incidents if inc.incident_idx == run_idx),
          None,
      )
      if target_inc is not None:
        breakdown_fig = timeline_figures.build_recovery_breakdown_figure(
            target_inc, run_title
        )

    runs.append(
        report_model.RunSection(
            run_idx=run_idx,
            label=label,
            title=run_title,
            span=_run_span(run_segs, run_idx),
            breakdown_figure=breakdown_fig,
            figure=timeline_figures.build_figure(run_segs, run_title),
        )
    )

  return report_model.TimelineReport(
      workload_id=workload_id,
      warnings=tuple(warnings),
      summary=summary,
      overview_figure=overview_fig,
      overview_badges=tuple(overview_badges),
      runs=tuple(runs),
  )
