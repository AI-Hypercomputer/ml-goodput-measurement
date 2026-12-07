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


"""Renderer for the goodput timeline.

Builds the page's report with report_builder, formats its numbers and picks the
colors of the recovery sub-phases, then renders templates/timeline*.html.j2.
The plotly figure divs are the only HTML built here.
"""

import dataclasses
from typing import Any, Optional, Union

from cloud_goodput.ml_goodput_measurement.timeline import builder
from cloud_goodput.ml_goodput_measurement.timeline import formatting
from cloud_goodput.ml_goodput_measurement.timeline import report_builder
from cloud_goodput.ml_goodput_measurement.timeline import report_model
from cloud_goodput.ml_goodput_measurement.timeline import templating
from cloud_goodput.ml_goodput_measurement.timeline.figures import timeline as timeline_figures
import markupsafe
import pandas as pd
import plotly.graph_objects as go

# Re-exported: the figure builders moved to figures/timeline.py.
build_overview_figure = timeline_figures.build_overview_figure
build_figure = timeline_figures.build_figure
build_recovery_breakdown_figure = (
    timeline_figures.build_recovery_breakdown_figure
)

_NA = 'N/A'
# The chip and bar color of a recovery sub-phase without a PHASE_COLORS entry,
# and of one that took no time (base.css --accent and --border).
_DEFAULT_PHASE_COLOR = '#1a73e8'
_INACTIVE_PHASE_COLOR = '#dadce0'
# Passed as `post_script` to `Figure.to_html` for the figures that make room
# for a legend that wraps (see static/fit_legend.js).
_FIT_LEGEND_JS = 'fit_legend.js'


@dataclasses.dataclass(frozen=True)
class _NavLink:
  """A link of the navigation bar, see macros.nav."""

  href: str
  text: str
  note: str = ''
  css_class: str = ''


@dataclasses.dataclass(frozen=True)
class _PhaseRowView:
  """A row of the Per-Recovery Incident Breakdown table.

  Attributes:
    label: The sub-phase.
    mean: The formatted mean duration.
    min_max: The formatted shortest and longest durations.
    pct: The formatted share of the MTTR, e.g. '5.3%'.
    bar_width: The width of the share's bar, in percent of its track.
    color: The color of the chip and the bar.
    css_class: 'active' or 'inactive', with 'lost' for the lost progress.
  """

  label: str
  mean: str
  min_max: str
  pct: str
  bar_width: str
  color: str
  css_class: str


@dataclasses.dataclass(frozen=True)
class _GoodputView:
  pct: str
  productive: str
  total_job_time: str
  last_step: int


@dataclasses.dataclass(frozen=True)
class _RecoveryView:
  """The recovery incidents of the summary, formatted."""

  incidents: str
  disruptions: str
  min_mttr: str
  max_mttr: str
  lost_progress: str
  rolled_back_steps: str
  phases: tuple[_PhaseRowView, ...]


@dataclasses.dataclass(frozen=True)
class _SummaryView:
  """The metrics summary, formatted; N/A for a metric that failed."""

  goodput: Optional[_GoodputView]
  mtbi: str
  mttr: str
  downtime: str
  downtime_pct: str
  lost_pct: str
  recovery: Optional[_RecoveryView]


@dataclasses.dataclass(frozen=True)
class _SpanView:
  start: str
  end: str
  duration: str
  steps: str


@dataclasses.dataclass(frozen=True)
class _RunView:
  """The section of a run."""

  run_idx: int
  title: str
  span: Optional[_SpanView]
  breakdown_div: Optional[markupsafe.Markup]
  figure_div: markupsafe.Markup


def _duration_or_na(seconds: Optional[float]) -> str:
  return _NA if seconds is None else formatting.fmt_duration(seconds)


def _pct_or_na(pct: Optional[float]) -> str:
  return _NA if pct is None else f'{pct:.1f}%'


def _figure_div(
    fig: go.Figure,
    include_plotlyjs: bool = False,
    post_script: Optional[str] = None,
) -> markupsafe.Markup:
  """Returns the div of a plotly figure, the only HTML not from a template."""
  return markupsafe.Markup(
      fig.to_html(
          full_html=False,
          include_plotlyjs=include_plotlyjs,
          post_script=post_script,
      )
  )


def _phase_row_view(
    row: report_model.PhaseRow, mean_rolled_back_steps: float
) -> _PhaseRowView:
  """Formats a recovery sub-phase row of the breakdown table."""
  min_max = (
      f'{formatting.fmt_duration(row.min_s)} /'
      f' {formatting.fmt_duration(row.max_s)}'
  )
  css_class = 'active' if row.is_active else 'inactive'
  if row.key == 'lost_progress':
    min_max += f' (Avg {mean_rolled_back_steps:.1f} repeated steps)'
    css_class += ' lost'
  color = (
      timeline_figures.PHASE_COLORS.get(row.key, _DEFAULT_PHASE_COLOR)
      if row.is_active
      else _INACTIVE_PHASE_COLOR
  )
  return _PhaseRowView(
      label=row.label,
      mean=formatting.fmt_duration(row.mean_s),
      min_max=min_max,
      pct=f'{row.pct_of_mttr:.1f}%',
      bar_width=f'{min(100.0, max(0.0, row.pct_of_mttr)):.1f}',
      color=color,
      css_class=css_class,
  )


def _summary_view(summary: report_model.Summary) -> _SummaryView:
  """Formats the metrics summary for templates/timeline_summary.html.j2."""
  goodput = None
  if summary.goodput is not None:
    goodput = _GoodputView(
        pct=f'{summary.goodput.pct:.2f}%',
        productive=formatting.fmt_duration(summary.goodput.productive_s),
        total_job_time=formatting.fmt_duration(
            summary.goodput.total_job_time_s
        ),
        last_step=summary.goodput.last_step,
    )
  recovery = None
  if summary.recovery is not None:
    rec = summary.recovery
    recovery = _RecoveryView(
        incidents=f'{rec.num_incidents} Incidents',
        disruptions=formatting.plural(rec.num_incidents, 'Disruption'),
        min_mttr=formatting.fmt_duration(rec.min_mttr_s),
        max_mttr=formatting.fmt_duration(rec.max_mttr_s),
        lost_progress=formatting.fmt_duration(rec.mean_lost_progress_s),
        rolled_back_steps=f'{rec.mean_rolled_back_steps:.1f}',
        phases=tuple(
            _phase_row_view(row, rec.mean_rolled_back_steps)
            for row in rec.phases
        ),
    )
  return _SummaryView(
      goodput=goodput,
      mtbi=_duration_or_na(summary.mtbi_s),
      mttr=_duration_or_na(summary.mttr_s),
      downtime=_duration_or_na(summary.downtime_s),
      downtime_pct=_pct_or_na(summary.downtime_pct_of_mttr),
      lost_pct=_pct_or_na(summary.lost_pct_of_mttr),
      recovery=recovery,
  )


def _summary_html_or_warn(
    summary: report_model.Summary,
    warnings: list[report_model.MetricWarning],
) -> Optional[markupsafe.Markup]:
  """Renders the summary, or returns None after adding its error to `warnings`.

  An error while formatting the summary leaves it out of the page instead of
  failing the whole page.

  Args:
    summary: The metrics summary.
    warnings: The warnings to append to.

  Returns:
    The summary HTML, rendered (and so escaped) by its template; None if it
    could not be rendered.
  """
  try:
    # Markup: the output of an autoescaped template, already escaped.
    return markupsafe.Markup(
        templating.render(
            'timeline_summary.html.j2', summary=_summary_view(summary)
        )
    )
  except Exception as e:  # pylint: disable=broad-exception-caught
    warnings.append(
        report_model.MetricWarning.from_error(
            report_model.SUMMARY_WARNING_LABEL, e
        )
    )
    return None


def _span_view(span: Optional[report_model.RunSpan]) -> Optional[_SpanView]:
  if span is None:
    return None
  steps = ''
  if span.step_range is not None:
    first, last = span.step_range
    steps = f'{first}\u2013{last}'
  return _SpanView(
      start=formatting.fmt_dt(span.start),
      end=formatting.fmt_dt(span.end),
      duration=formatting.fmt_duration(span.span_s),
      steps=steps,
  )


def _sections_context(
    report: report_model.TimelineReport, include_plotlyjs: bool
) -> dict[str, Any]:
  """Returns the context of templates/timeline_sections.html.j2."""
  warnings = list(report.warnings)
  # Rendered first: an error while formatting the summary is one more warning,
  # counted in the navigation and listed in the Warnings box.
  summary_html = (
      _summary_html_or_warn(report.summary, warnings)
      if report.summary is not None
      else None
  )

  nav_links = [_NavLink('#overview', 'Overview', css_class='ov')]
  nav_links.extend(
      _NavLink(f'#run-{run.run_idx}', f'Run {run.run_idx + 1}', note=run.label)
      for run in report.runs
  )
  if warnings:
    nav_links.append(
        _NavLink(
            '#warnings', f'\u26a0 Warnings ({len(warnings)})', css_class='alert'
        )
    )

  fit_legend_js = templating.read_static(_FIT_LEGEND_JS)
  runs = [
      _RunView(
          run_idx=run.run_idx,
          title=run.title,
          span=_span_view(run.span),
          breakdown_div=(
              _figure_div(run.breakdown_figure)
              if run.breakdown_figure is not None
              else None
          ),
          figure_div=_figure_div(run.figure, post_script=fit_legend_js),
      )
      for run in report.runs
  ]
  return dict(
      nav_links=nav_links,
      warnings=warnings,
      summary_html=summary_html,
      overview_badges=report.overview_badges,
      overview_div=_figure_div(
          report.overview_figure,
          include_plotlyjs=include_plotlyjs,
          post_script=fit_legend_js,
      ),
      runs=runs,
  )


def to_html_file(
    segments: list[builder.Segment],
    workload_id: str,
    path: str,
    entries: Optional[Union[list[dict[str, Any]], pd.DataFrame]] = None,
) -> None:
  """Writes the full interactive goodput timeline to a standalone HTML file."""
  report = report_builder.build_timeline_report(segments, workload_id, entries)
  html = templating.render(
      'timeline.html.j2',
      workload_id=report.workload_id,
      **_sections_context(report, include_plotlyjs=True),
  )
  with open(path, 'w', encoding='utf-8') as f:
    f.write(html)


def to_html_div(
    segments: list[builder.Segment],
    workload_id: str,
    entries: Optional[Union[list[dict[str, Any]], pd.DataFrame]] = None,
) -> str:
  """Returns the timeline's sections as an HTML snippet, without its CSS.

  The navigation, warnings, metrics summary, overview and runs, with the
  classes of static/timeline.css but no <style> and no inline styles (apart
  from the data-driven bar widths and phase colors): the embedding page styles
  them. To look like the standalone page, it inlines templating.read_static()
  of 'base.css' and 'timeline.css'; note that base.css also styles elements
  such as body, header, table and a. The plotly.js library is not included.

  Args:
    segments: The timeline segments.
    workload_id: The workload.
    entries: The log entries, for the metrics summary.

  Returns:
    The HTML snippet.
  """
  report = report_builder.build_timeline_report(segments, workload_id, entries)
  return templating.render(
      'timeline_sections.html.j2',
      **_sections_context(report, include_plotlyjs=False),
  )
