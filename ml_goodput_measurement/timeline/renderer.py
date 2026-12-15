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

Builds the page's report with report_builder and renders
templates/timeline*.html.j2 directly from report_model. The plotly figure divs
are the only HTML built here.
"""

from typing import Any, Optional, Union

from cloud_goodput.ml_goodput_measurement.timeline import builder
from cloud_goodput.ml_goodput_measurement.timeline import report_builder
from cloud_goodput.ml_goodput_measurement.timeline import report_model
from cloud_goodput.ml_goodput_measurement.timeline import templating
from cloud_goodput.ml_goodput_measurement.timeline.figures import timeline as timeline_figures
import markupsafe
import pandas as pd
import plotly.graph_objects as go

# The chip and bar color of a recovery sub-phase without a PHASE_COLORS entry,
# and of one that took no time (base.css --accent and --border).
_DEFAULT_PHASE_COLOR = '#1a73e8'
_INACTIVE_PHASE_COLOR = '#dadce0'


def _figure_div(
    fig: go.Figure, include_plotlyjs: bool = False
) -> markupsafe.Markup:
  """Returns the div of a plotly figure, the only HTML not from a template."""
  return markupsafe.Markup(
      fig.to_html(full_html=False, include_plotlyjs=include_plotlyjs)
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
            'timeline_summary.html.j2',
            summary=summary,
            phase_colors=timeline_figures.PHASE_COLORS,
            default_phase_color=_DEFAULT_PHASE_COLOR,
            inactive_phase_color=_INACTIVE_PHASE_COLOR,
        )
    )
  except Exception as e:  # pylint: disable=broad-exception-caught
    warnings.append(
        report_model.MetricWarning.from_error(
            report_model.SUMMARY_WARNING_LABEL, e
        )
    )
    return None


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

  nav_links = [{'href': '#overview', 'text': 'Overview', 'css_class': 'ov'}]
  nav_links.extend(
      {
          'href': f'#run-{run.run_idx}',
          'text': f'Run {run.run_idx + 1}',
          'note': run.label,
      }
      for run in report.runs
  )
  if warnings:
    nav_links.append({
        'href': '#warnings',
        'text': f'\u26a0 Warnings ({len(warnings)})',
        'css_class': 'alert',
    })

  runs = [
      (
          run,
          (
              _figure_div(run.breakdown_figure)
              if run.breakdown_figure is not None
              else None
          ),
          _figure_div(run.figure),
      )
      for run in report.runs
  ]
  return dict(
      nav_links=nav_links,
      warnings=warnings,
      summary_html=summary_html,
      overview_badges=report.overview_badges,
      overview_div=_figure_div(
          report.overview_figure, include_plotlyjs=include_plotlyjs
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
