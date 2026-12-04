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


"""Renderer for the goodput timeline."""

import html as html_lib
from typing import Any, Optional, Sequence, Union

from cloud_goodput.ml_goodput_measurement.timeline import builder
from cloud_goodput.ml_goodput_measurement.timeline import formatting
from cloud_goodput.ml_goodput_measurement.timeline import report_builder
from cloud_goodput.ml_goodput_measurement.timeline import report_model
from cloud_goodput.ml_goodput_measurement.timeline.figures import timeline as timeline_figures
import pandas as pd

# Re-exported: the figure builders moved to figures/timeline.py.
build_overview_figure = timeline_figures.build_overview_figure
build_figure = timeline_figures.build_figure
build_recovery_breakdown_figure = (
    timeline_figures.build_recovery_breakdown_figure
)

_HTML_PAGE = """\
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title}</title>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
      padding: 0 1.5rem 3.5rem;
      color: #0f172a;
      background-color: #f8fafc;
      line-height: 1.45;
    }}
    .page-container {{ max-width: 1640px; margin: 0 auto; }}
    .page-header {{
      display: flex; align-items: center; justify-content: space-between;
      padding: 1.25rem 0 0.85rem;
    }}
    h1 {{
      font-size: 1.35rem; font-weight: 700; color: #0f172a;
      letter-spacing: -0.02em;
    }}
    .subtitle-badge {{
      font-size: 0.78rem; font-weight: 600; color: #475569;
      background: #e2e8f0; padding: 0.25rem 0.65rem; border-radius: 9999px;
    }}
    nav {{
      position: sticky; top: 0;
      background: rgba(255, 255, 255, 0.92);
      backdrop-filter: blur(8px);
      border: 1px solid #e2e8f0;
      border-radius: 10px;
      padding: 0.5rem 0.75rem;
      margin-bottom: 1.25rem;
      box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
      z-index: 100; display: flex; flex-wrap: wrap; gap: 0.35rem;
      align-items: center;
      max-height: 140px; overflow-y: auto;
    }}
    nav .label {{
      font-size: 0.72rem; font-weight: 600; text-transform: uppercase;
      letter-spacing: 0.04em; color: #64748b; margin-right: 0.35rem;
      white-space: nowrap;
    }}
    nav a {{
      font-size: 0.75rem; font-weight: 500; color: #334155;
      background: #f1f5f9; border: 1px solid #e2e8f0;
      text-decoration: none; padding: 0.22rem 0.6rem;
      border-radius: 6px; white-space: nowrap;
      transition: all 0.15s ease;
    }}
    nav a:hover {{
      background: #eff6ff; color: #1d4ed8; border-color: #bfdbfe;
    }}
    nav a.ov {{
      font-weight: 600; color: #1d4ed8; background: #eff6ff;
      border: 1px solid #93c5fd;
    }}
    section.section-card {{
      margin-top: 1.5rem; scroll-margin-top: 4.5rem;
      background: #ffffff; border: 1px solid #e2e8f0;
      border-radius: 12px; padding: 1.15rem 1.35rem;
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04), 0 1px 2px rgba(15, 23, 42, 0.02);
    }}
    .section-header {{
      display: flex; align-items: center; justify-content: space-between;
      flex-wrap: wrap; gap: 0.5rem;
      padding-bottom: 0.65rem; margin-bottom: 0.5rem;
      border-bottom: 1px solid #f1f5f9;
    }}
    h2 {{
      font-size: 1.02rem; font-weight: 700; color: #0f172a;
      display: flex; align-items: center; gap: 0.5rem;
    }}
    .run-meta-badge {{
      font-size: 0.76rem; font-weight: 500; color: #475569;
      background: #f8fafc; border: 1px solid #e2e8f0;
      padding: 0.2rem 0.6rem; border-radius: 6px;
    }}
    a.back {{
      font-size: 0.75rem; font-weight: 500; color: #64748b;
      background: #f8fafc; border: 1px solid #e2e8f0;
      padding: 0.2rem 0.55rem; border-radius: 6px;
      text-decoration: none; transition: all 0.15s ease;
    }}
    a.back:hover {{ color: #1d4ed8; background: #eff6ff; border-color: #bfdbfe; }}
    .chart-divider {{
      border-top: 1px dashed #e2e8f0; margin: 0.6rem 0;
    }}
  </style>
</head>
<body>
  <div class="page-container">
    <div class="page-header">
      <h1>Goodput Events Timeline &mdash; {workload_id}</h1>
      <span class="subtitle-badge">Interactive Workload &amp; MTTR Diagnostics</span>
    </div>
    {body}
  </div>
</body>
</html>
"""

_NA = 'N/A'
# Shown under a KPI card whose metric failed; the error is in the Warnings box.
_SEE_WARNINGS = '<a href="#warnings" style="color:inherit;">See Warnings</a>'


def _duration_or_na(seconds: Optional[float]) -> str:
  return _NA if seconds is None else formatting.fmt_duration(seconds)


def _pct_or_na(pct: Optional[float]) -> str:
  return _NA if pct is None else f'{pct:.1f}%'


def _build_warnings_html(
    warnings: Sequence[report_model.MetricWarning],
) -> str:
  """Builds the Warnings box listing every metric error; '' if none."""
  if not warnings:
    return ''
  items = ''.join(
      '<li style="margin:0.3rem 0;"><b>'
      f'{html_lib.escape(w.label)}</b>: <code style="font-size:0.8rem;'
      ' background:#fee2e2; padding:1px 5px; border-radius:4px;'
      ' white-space:pre-wrap; word-break:break-word;">'
      f'{html_lib.escape(w.error)}</code></li>'
      for w in warnings
  )
  n = len(warnings)
  return (
      '<div id="warnings" class="warnings-box" role="alert" style="margin:'
      ' 0.5rem 0 1.25rem; padding: 1rem 1.25rem; border: 1px solid #fca5a5;'
      ' border-left: 6px solid #dc2626; border-radius: 10px; background:'
      ' #fef2f2;">'
      '<div style="font-size: 0.95rem; font-weight: 700; color: #991b1b;'
      ' margin-bottom: 0.35rem;">\u26a0 '
      f'{formatting.plural(n, "warning")}: some metrics are unavailable'
      ' (N/A)</div>'
      '<ul style="margin: 0; padding-left: 1.25rem; color: #7f1d1d;'
      f' font-size: 0.85rem; line-height: 1.45;">{items}</ul>'
      '</div>'
  )


def _phase_row_html(
    row: report_model.PhaseRow, mean_rolled_back_steps: float
) -> str:
  """Builds a recovery sub-phase row of the breakdown table."""
  phase_color = timeline_figures.PHASE_COLORS.get(row.key, '#3b82f6')
  is_active = row.is_active
  min_max_str = (
      f'{formatting.fmt_duration(row.min_s)} /'
      f' {formatting.fmt_duration(row.max_s)}'
  )
  if row.key == 'lost_progress':
    row_bg = '#fffbeb' if is_active else '#f8fafc'
    text_color = '#92400e' if is_active else '#94a3b8'
    min_max_str += f' (Avg {mean_rolled_back_steps:.1f} repeated steps)'
  else:
    row_bg = '#ffffff' if is_active else '#f8fafc'
    text_color = '#0f172a' if is_active else '#94a3b8'

  pct = row.pct_of_mttr
  bar_width_pct = min(100.0, max(0.0, pct))
  color_dot = (
      '<span style="display:inline-block;width:9px;height:9px;'
      f'border-radius:3px;background:{phase_color if is_active else "#cbd5e1"};'
      'margin-right:8px;vertical-align:middle;"></span>'
  )
  pct_cell = (
      '<div style="display:flex;align-items:center;justify-content:flex-end;gap:8px;">'
      '<div style="width:72px;height:6px;background:#e2e8f0;border-radius:999px;overflow:hidden;">'
      '<div'
      f' style="width:{bar_width_pct:.1f}%;height:100%;background:{phase_color if is_active else "#cbd5e1"};border-radius:999px;"></div>'
      '</div>'
      '<span'
      f' style="min-width:42px;text-align:right;font-variant-numeric:tabular-nums;">{pct:.1f}%</span>'
      '</div>'
  )
  return (
      f'<tr style="background:{row_bg}; color:{text_color};'
      ' border-bottom:1px solid #f1f5f9;"><td style="padding:7px 10px;'
      f' font-weight:{500 if is_active else 400};">'
      f'{color_dot}{row.label}</td><td'
      ' style="padding:7px 10px; text-align:right; font-weight:600;'
      ' font-variant-numeric:tabular-nums;">'
      f'{formatting.fmt_duration(row.mean_s)}</td><td'
      ' style="padding:7px 10px; text-align:right; font-size:0.8rem;'
      ' color:#475569;'
      f' font-variant-numeric:tabular-nums;">{min_max_str}</td><td'
      f' style="padding:7px 10px; text-align:right;">{pct_cell}</td></tr>'
  )


def _build_summary_html(summary: report_model.Summary) -> str:
  """Builds the 5-KPI banner and the breakdown table with inline bars.

  A metric that could not be computed shows N/A, with a link to the Warnings
  box.

  Args:
    summary: The metrics summary.

  Returns:
    The summary HTML.
  """
  recovery = summary.recovery
  if recovery is not None:
    # Per-Recovery Incident MTTR Breakdown (10 sub-phases summing to 100% of
    # MTTR), then the total.
    mttr_rows = [
        _phase_row_html(row, recovery.mean_rolled_back_steps)
        for row in recovery.phases
    ]
    mttr_rows.append(
        '<tr style="background:#eff6ff; font-weight:700; color:#1e40af;'
        ' border-top:2px solid #3b82f6;"><td style="padding:9px 10px;">Total'
        ' Time to Recover (MTTR)</td><td style="padding:9px 10px;'
        ' text-align:right;'
        ' font-variant-numeric:tabular-nums;">'
        f'{_duration_or_na(summary.mttr_s)}</td><td'
        ' style="padding:9px 10px; text-align:right; font-size:0.8rem;'
        ' font-variant-numeric:tabular-nums;">'
        f'{formatting.fmt_duration(recovery.min_mttr_s)}'
        f' / {formatting.fmt_duration(recovery.max_mttr_s)}</td><td'
        ' style="padding:9px 10px; text-align:right;'
        ' font-variant-numeric:tabular-nums;">100.0%</td></tr>'
    )
  else:
    mttr_rows = [
        '<tr style="background:#fef2f2; color:#991b1b;"><td colspan="4"'
        f' style="padding:9px 10px;">{_NA}: the recovery incidents could'
        f' not be extracted. {_SEE_WARNINGS}.</td></tr>'
    ]
  downtime_pct_text = _pct_or_na(summary.downtime_pct_of_mttr)
  lost_pct_text = _pct_or_na(summary.lost_pct_of_mttr)

  # Goodput card: green with the value, red with N/A when it failed.
  goodput = summary.goodput
  if goodput is not None:
    goodput_text = f'{goodput.pct:.2f}%'
    goodput_detail = (
        f'{formatting.fmt_duration(goodput.productive_s)} preserved'
        ' productive /'
        f' {formatting.fmt_duration(goodput.total_job_time_s)} total job time'
        f' &bull; Step {goodput.last_step}'
    )
    goodput_colors = ('#ecfdf5', '#a7f3d0', '#10b981', '#047857', '#065f46')
  else:
    goodput_text = _NA
    goodput_detail = f'Goodput unavailable. {_SEE_WARNINGS}.'
    goodput_colors = ('#fef2f2', '#fecaca', '#dc2626', '#b91c1c', '#991b1b')
  g_bg, g_border, g_accent, g_title, g_text = goodput_colors

  if recovery is not None:
    incidents_text = f'{recovery.num_incidents} Incidents'
    disruptions_label = formatting.plural(recovery.num_incidents, 'Disruption')
    mttr_min_max = (
        f'Min: {formatting.fmt_duration(recovery.min_mttr_s)} / Max:'
        f' {formatting.fmt_duration(recovery.max_mttr_s)}'
    )
    lost_text = formatting.fmt_duration(recovery.mean_lost_progress_s)
    lost_detail = (
        f'Avg <b>{recovery.mean_rolled_back_steps:.1f} repeated steps</b>'
        f' ({lost_pct_text} of MTTR)'
    )
  else:
    incidents_text = _NA
    disruptions_label = f'{_NA} Disruptions'
    mttr_min_max = _SEE_WARNINGS
    lost_text = _NA
    lost_detail = _SEE_WARNINGS

  return f"""
<div class="goodput-summary-box" style="margin: 0.5rem 0 1.5rem; padding: 1.35rem 1.5rem; border: 1px solid #e2e8f0; border-radius: 12px; background-color: #ffffff; box-shadow: 0 1px 3px rgba(15,23,42,0.04), 0 1px 2px rgba(15,23,42,0.02);">
  <h3 style="margin-bottom: 0.9rem; font-size: 1.05rem; font-weight: 700; color: #0f172a;">Workload Metrics &amp; Recovery Summary</h3>

  <!-- Top Row: 5 Executive KPI Cards -->
  <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 0.85rem; margin-bottom: 1.35rem;">
    <div style="padding: 0.9rem 1.05rem; border-radius: 10px; background: {g_bg}; border: 1px solid {g_border}; border-left: 4px solid {g_accent};">
      <div style="font-size: 0.72rem; font-weight: 700; color: {g_title}; text-transform: uppercase; letter-spacing: 0.04em;">Goodput %</div>
      <div style="font-size: 1.6rem; font-weight: 800; color: {g_text}; margin: 0.2rem 0; font-variant-numeric: tabular-nums;">{goodput_text}</div>
      <div style="font-size: 0.76rem; color: {g_text};">{goodput_detail}</div>
    </div>

    <div style="padding: 0.9rem 1.05rem; border-radius: 10px; background: #f8fafc; border: 1px solid #e2e8f0; border-left: 4px solid #64748b;">
      <div style="font-size: 0.72rem; font-weight: 700; color: #475569; text-transform: uppercase; letter-spacing: 0.04em;">Disruptions &amp; MTBI</div>
      <div style="font-size: 1.6rem; font-weight: 800; color: #0f172a; margin: 0.2rem 0; font-variant-numeric: tabular-nums;">{incidents_text}</div>
      <div style="font-size: 0.76rem; color: #475569;">MTBI: <b>{_duration_or_na(summary.mtbi_s)}</b> between disruptions</div>
    </div>

    <div style="padding: 0.9rem 1.05rem; border-radius: 10px; background: #eff6ff; border: 1px solid #bfdbfe; border-left: 4px solid #3b82f6;">
      <div style="font-size: 0.72rem; font-weight: 700; color: #1d4ed8; text-transform: uppercase; letter-spacing: 0.04em;">Total MTTR</div>
      <div style="font-size: 1.6rem; font-weight: 800; color: #1e3a8a; margin: 0.2rem 0; font-variant-numeric: tabular-nums;">{_duration_or_na(summary.mttr_s)}</div>
      <div style="font-size: 0.76rem; color: #1e40af;">Time to Recover + Lost Progress &bull; {mttr_min_max}</div>
    </div>

    <div style="padding: 0.9rem 1.05rem; border-radius: 10px; background: #f8fafc; border: 1px solid #e2e8f0; border-left: 4px solid #475569;">
      <div style="font-size: 0.72rem; font-weight: 700; color: #475569; text-transform: uppercase; letter-spacing: 0.04em;">Time to Recover</div>
      <div style="font-size: 1.6rem; font-weight: 800; color: #0f172a; margin: 0.2rem 0; font-variant-numeric: tabular-nums;">{_duration_or_na(summary.downtime_s)}</div>
      <div style="font-size: 0.76rem; color: #475569;">Phases 1\u20139 ({downtime_pct_text} of MTTR)</div>
    </div>

    <div style="padding: 0.9rem 1.05rem; border-radius: 10px; background: #fffbeb; border: 1px solid #fde68a; border-left: 4px solid #f59e0b;">
      <div style="font-size: 0.72rem; font-weight: 700; color: #b45309; text-transform: uppercase; letter-spacing: 0.04em;">Lost Progress</div>
      <div style="font-size: 1.6rem; font-weight: 800; color: #92400e; margin: 0.2rem 0; font-variant-numeric: tabular-nums;">{lost_text}</div>
      <div style="font-size: 0.76rem; color: #92400e;">{lost_detail}</div>
    </div>
  </div>

  <!-- Second Row: Per-Recovery Incident Breakdown Table -->
  <div>
    <h4 style="font-size: 0.82rem; font-weight: 700; color: #1e40af; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 0.6rem;">
      Per-Recovery Incident Breakdown (Mean across {disruptions_label})
    </h4>
    <div style="border: 1px solid #e2e8f0; border-radius: 8px; overflow: hidden;">
      <table style="width: 100%; border-collapse: collapse; font-size: 0.84rem;">
        <thead>
          <tr style="background: #f1f5f9; color: #334155; border-bottom: 1px solid #cbd5e1;">
            <th style="padding: 8px 10px; text-align: left; font-weight: 600;">Recovery Sub-Phase</th>
            <th style="padding: 8px 10px; text-align: right; font-weight: 600;">Mean</th>
            <th style="padding: 8px 10px; text-align: right; font-weight: 600;">Min / Max</th>
            <th style="padding: 8px 10px; text-align: right; font-weight: 600;">% MTTR</th>
          </tr>
        </thead>
        <tbody>
          {''.join(mttr_rows)}
        </tbody>
      </table>
    </div>
  </div>
</div>
"""


def _run_meta_badge_html(span: Optional[report_model.RunSpan]) -> str:
  """Builds the badge with when a run ran and its steps; '' without span."""
  if span is None:
    return ''
  step_txt = ''
  if span.step_range is not None:
    first, last = span.step_range
    step_txt = f' &bull; Steps {first}\u2013{last}'
  return (
      f'<span class="run-meta-badge">{formatting.fmt_dt(span.start)} \u2192'
      f' {formatting.fmt_dt(span.end)}'
      f' ({formatting.fmt_duration(span.span_s)}){step_txt}</span>'
  )


def _summary_html_or_warn(
    summary: report_model.Summary,
    warnings: list[report_model.MetricWarning],
) -> str:
  """Returns the summary HTML, or '' after adding its error to `warnings`.

  An error while formatting the summary leaves it out of the page instead of
  failing the whole page.

  Args:
    summary: The metrics summary.
    warnings: The warnings to append to.

  Returns:
    The summary HTML; '' if it could not be built.
  """
  try:
    return _build_summary_html(summary)
  except Exception as e:  # pylint: disable=broad-exception-caught
    warnings.append(
        report_model.MetricWarning.from_error(
            report_model.SUMMARY_WARNING_LABEL, e
        )
    )
    return ''


def _assemble_sections(
    report: report_model.TimelineReport, include_plotlyjs: bool
) -> str:
  """Combines navigation, warnings, metrics summary, overview, and runs."""
  warnings = list(report.warnings)
  # Built first: an error while formatting the summary is one more warning,
  # counted in the navigation and listed in the Warnings box.
  summary_html = (
      _summary_html_or_warn(report.summary, warnings)
      if report.summary is not None
      else ''
  )

  nav_items = [
      '<span class="label">Jump to:</span>',
      '<a class="ov" href="#overview">Overview</a>',
  ]
  for run in report.runs:
    nav_items.append(
        f'<a href="#run-{run.run_idx}">Run {run.run_idx + 1}'
        '<span style="font-size:0.68rem;color:#64748b">'
        f' ({html_lib.escape(run.label)})</span></a>'
    )
  if warnings:
    nav_items.append(
        '<a href="#warnings" style="color:#b91c1c;border-color:#fca5a5;'
        f'background:#fef2f2;">\u26a0 Warnings ({len(warnings)})</a>'
    )

  parts = [
      '<nav>' + ''.join(nav_items) + '</nav>',
      _build_warnings_html(warnings),
      summary_html,
  ]

  overview_div = report.overview_figure.to_html(
      full_html=False,
      include_plotlyjs=include_plotlyjs,
      post_script=timeline_figures.FIT_LEGEND_JS,
  )
  badge = ' &bull; '.join(html_lib.escape(b) for b in report.overview_badges)
  parts.append(
      '<section id="overview" class="section-card"><div'
      ' class="section-header"><h2>Workload Overview</h2><span'
      f' class="run-meta-badge">{badge}</span></div>'
      f'{overview_div}</section>'
  )

  for run in report.runs:
    breakdown_div = ''
    if run.breakdown_figure is not None:
      breakdown_div = (
          run.breakdown_figure.to_html(full_html=False, include_plotlyjs=False)
          + '<div class="chart-divider"></div>'
      )
    run_div = run.figure.to_html(
        full_html=False,
        include_plotlyjs=False,
        post_script=timeline_figures.FIT_LEGEND_JS,
    )
    parts.append(
        f'<section id="run-{run.run_idx}" class="section-card">'
        '<div class="section-header">'
        f'<h2>{html_lib.escape(run.title)}</h2>'
        '<div style="display:flex;align-items:center;gap:0.5rem;">'
        f'{_run_meta_badge_html(run.span)}'
        '<a class="back" href="#overview">\u2191 Overview</a>'
        '</div>'
        '</div>'
        f'{breakdown_div}'
        f'{run_div}'
        '</section>'
    )

  return '\n'.join(parts)


def to_html_file(
    segments: list[builder.Segment],
    workload_id: str,
    path: str,
    entries: Optional[Union[list[dict[str, Any]], pd.DataFrame]] = None,
) -> None:
  """Writes the full interactive goodput timeline to a standalone HTML file."""
  report = report_builder.build_timeline_report(segments, workload_id, entries)
  body = _assemble_sections(report, include_plotlyjs=True)
  html = _HTML_PAGE.format(
      title=f'Goodput Events Timeline - {html_lib.escape(report.workload_id)}',
      workload_id=html_lib.escape(report.workload_id),
      body=body,
  )
  with open(path, 'w', encoding='utf-8') as f:
    f.write(html)


def to_html_div(
    segments: list[builder.Segment],
    workload_id: str,
    entries: Optional[Union[list[dict[str, Any]], pd.DataFrame]] = None,
) -> str:
  """Returns the HTML div snippet containing the goodput timeline tabs."""
  report = report_builder.build_timeline_report(segments, workload_id, entries)
  return _assemble_sections(report, include_plotlyjs=False)
