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

"""Cross-run comparison of goodput and recovery metrics across workloads.

Compares several workloads side by side, for example the same model trained
with different recovery strategies. Each workload is summarized with the same
metrics as its single-workload timeline page (Goodput, MTBI and the 10-phase
recovery breakdown from metrics.extract_recovery_incidents). The model and the
scale (slices × chips per slice) of a workload are read from the GKE audit log
entry that created its JobSet; see compare_data.load_jobset. The comparison is
rendered as:

  * a cross-run comparison table with a model column and a row per group (by
    default the model plus the scale, e.g. 'Llama-3.1-405B · 2×1k'): Goodput,
    incidents and MTBI, mean MTTR, Time to Recover, Lost Progress, a mini bar
    with each phase group's share of MTTR and the primary bottleneck. Each
    group has a baseline that the "vs. baseline" changes, the "N× faster/slower
    MTTR" text and the MTTR colors compare with;
  * one Recovery anatomy chart per group: (A) mean recovery time per
    incident, stacked by phase group, and (B) each group's share of MTTR;
    hovering a bar segment lists its 10-phase breakdown, and a collapsed
    table under the chart lists the phase groups and all sub-phases;
  * an optional CSV file with one row per workload.

compare_data has the config, the log and JobSet loading, the workload
summaries and their groups; compare_model the view model of the page (what is
shown and compared, and the tone of each value, without HTML or colors);
figures/compare.py the Recovery anatomy chart; templates/compare.html.j2 and
compare_macros.html.j2 the markup, and static/compare.css its styles. This
module renders the view model with the templates (it picks the CSS classes
and colors of the tones, row kinds and phase groups, and converts the charts
to plotly divs), writes the CSV and the text table, and re-exports the names
that callers such as main.py use.
"""

import csv
import datetime
import os
from typing import Any, Optional, Sequence, Union

from cloud_goodput.ml_goodput_measurement.timeline import compare_data
from cloud_goodput.ml_goodput_measurement.timeline import compare_model
from cloud_goodput.ml_goodput_measurement.timeline import formatting
from cloud_goodput.ml_goodput_measurement.timeline import metrics
from cloud_goodput.ml_goodput_measurement.timeline import templating
from cloud_goodput.ml_goodput_measurement.timeline.figures import compare as compare_figures
import markupsafe

# Re-exported, so that callers such as main.py only need this module.
PhaseGroup = compare_data.PhaseGroup
PHASE_GROUPS = compare_data.PHASE_GROUPS
parse_shape = compare_data.parse_shape
shape_chips = compare_data.shape_chips
format_scale_chips = compare_data.format_scale_chips
format_chips = compare_data.format_chips
JobSetInfo = compare_data.JobSetInfo
WorkloadSpec = compare_data.WorkloadSpec
GroupInfo = compare_data.GroupInfo
ComparisonConfig = compare_data.ComparisonConfig
config_from_dict = compare_data.config_from_dict
load_config = compare_data.load_config
read_entries_file = compare_data.read_entries_file
display_name = compare_data.display_name
load_entries = compare_data.load_entries
parse_jobset_request = compare_data.parse_jobset_request
load_jobset = compare_data.load_jobset
jobset_warnings = compare_data.jobset_warnings
LoadedWorkload = compare_data.LoadedWorkload
load_workloads = compare_data.load_workloads
WorkloadSummary = compare_data.WorkloadSummary
summarize_workload = compare_data.summarize_workload
SummaryGroup = compare_data.SummaryGroup
check_baselines = compare_data.check_baselines
group_summaries = compare_data.group_summaries
build_comparison_figure = compare_figures.build_comparison_figure

_TOOL_NAME = 'ml-goodput-measurement timeline'

# CSS class of a table cell, an MTTR ratio or a "vs. baseline" change by its
# compare_model tone; see base.css and compare.css.
_TONE_CLASSES = {'good': 'good', 'warn': 'warn', 'bad': 'bad'}
# CSS class of a breakdown table row by its compare_model kind.
_BREAKDOWN_ROW_CLASSES = {'subtotal': 'subtotal', 'total': 'total'}
# Chip color of the sub-phases that are in no phase group.
_UNGROUPED_PHASE_COLOR = '#cbd5e1'
_PHASE_GROUP_COLORS = {g.key: g.color for g in PHASE_GROUPS}
_PHASE_GROUP_COLORS[compare_model.UNGROUPED] = _UNGROUPED_PHASE_COLOR


def _style_context() -> dict[str, Any]:
  """The classes and colors that compare_macros.html.j2 reads."""
  return {
      'tone_classes': _TONE_CLASSES,
      'row_classes': _BREAKDOWN_ROW_CLASSES,
      'phase_colors': _PHASE_GROUP_COLORS,
  }


def _chart_div(
    card: compare_model.ChartCard, include_plotlyjs: Union[bool, str]
) -> markupsafe.Markup:
  """The Recovery anatomy chart of a chart card, as a plotly div.

  Args:
    card: The chart card.
    include_plotlyjs: Passed to plotly.

  Returns:
    The chart HTML. It is the only HTML of the page that is not built by the
    templates, and is trusted as is.
  """
  fig = compare_figures.build_comparison_figure(
      card.summaries, title=card.figure_title, subtitle=card.figure_subtitle
  )
  return markupsafe.Markup(
      fig.to_html(
          full_html=False,
          include_plotlyjs=include_plotlyjs,
          config={
              'displaylogo': False,
              'toImageButtonOptions': {
                  'format': 'png',
                  'filename': card.png_filename,
                  'scale': 2,
              },
          },
      )
  )


def to_comparison_html(
    summaries: Sequence[WorkloadSummary],
    title: str = '',
    subtitle: str = '',
    description: str = '',
    groups: Sequence[GroupInfo] = (),
    include_plotlyjs: Union[bool, str] = True,
) -> str:
  """Returns a standalone HTML page comparing the workloads.

  The page has the cross-run comparison table (a Model column and a row per
  group; each group compares with its baseline), one Recovery anatomy chart
  per group (its hover lists the sub-phases, and collapsed tables under it
  list the phase groups and sub-phases) and the metric definitions.

  Args:
    summaries: The workloads.
    title: Page title.
    subtitle: Text under the title.
    description: Paragraph above the comparison table.
    groups: Group order and descriptions.
    include_plotlyjs: Passed to plotly for the first chart; later charts reuse
      it.

  Returns:
    The HTML page.
  """
  page = compare_model.comparison_page(
      summaries,
      title=title,
      subtitle=subtitle,
      description=description,
      groups=groups,
  )
  charts = [
      (card, _chart_div(card, include_plotlyjs if i == 0 else False))
      for i, card in enumerate(page.charts)
  ]
  generated = datetime.datetime.now(datetime.timezone.utc).strftime(
      '%Y-%m-%d %H:%M UTC'
  )
  return templating.render(
      'compare.html.j2',
      page=page,
      charts=charts,
      tool=_TOOL_NAME,
      generated=generated,
      goodput_green=compare_model.GOODPUT_GREEN,
      goodput_yellow=compare_model.GOODPUT_YELLOW,
      change_pct=compare_model.CHANGE_PCT,
      phase_groups=PHASE_GROUPS,
      phase_labels=metrics.RECOVERY_PHASE_LABELS,
      **_style_context(),
  )


def output_file(path: Optional[str], default_name: str) -> str:
  """Returns the file to write and creates its directory if needed.

  Args:
    path: A file name, kept as is; a directory (one that exists, or a path
      ending with a slash), where `default_name` is written; or None, for
      `default_name` in the current directory.
    default_name: The file name used when `path` is not a file name.
  """
  if not path:
    path = default_name
  elif path.endswith(os.sep) or os.path.isdir(path):
    path = os.path.join(path, default_name)
  os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
  return path


def to_comparison_html_file(
    summaries: Sequence[WorkloadSummary],
    path: str,
    title: str = '',
    subtitle: str = '',
    description: str = '',
    groups: Sequence[GroupInfo] = (),
) -> None:
  """Writes the comparison page to a standalone HTML file."""
  page = to_comparison_html(
      summaries,
      title=title,
      subtitle=subtitle,
      description=description,
      groups=groups,
  )
  with open(path, 'w', encoding='utf-8') as f:
    f.write(page)


def csv_rows(
    summaries: Sequence[WorkloadSummary], groups: Sequence[GroupInfo] = ()
) -> list[dict[str, Any]]:
  """Returns one flat dict per workload; durations are in seconds.

  Args:
    summaries: The workloads.
    groups: Group order and descriptions; see group_summaries.

  Returns:
    The rows; is_group_baseline marks the baseline of each group.
  """
  baselines = [g.baseline for g in group_summaries(summaries, groups)]
  rows = []
  for s in summaries:
    stats = s.rec_stats
    row: dict[str, Any] = {
        'label': s.label,
        'workload_id': s.workload_id,
        'model': s.model,
        'group': s.group,
        'is_group_baseline': any(s is b for b in baselines),
        'timeline_url': s.timeline_url,
        'shape': s.shape,
        'note': s.note,
        'num_incidents': s.num_incidents,
        'goodput_pct': '' if s.goodput_pct is None else round(s.goodput_pct, 3),
        'total_job_time_s': round(s.total_job_time_s, 3),
        'last_step': s.last_step,
        'baseline_step_time_s': round(s.baseline_step_time_s, 3),
        'mtbi_s': round(s.mtbi_s, 3),
        'mean_mttr_s': round(s.mean_mttr_s, 3),
        'min_mttr_s': round(stats.min_mttr_s, 3),
        'max_mttr_s': round(stats.max_mttr_s, 3),
        'mean_time_to_recover_s': round(s.mean_time_to_recover_s, 3),
        'mean_downtime_s': round(stats.mean_downtime_s, 3),
        'mean_lost_progress_s': round(s.mean_lost_progress_s, 3),
        'mean_rolled_back_steps': round(stats.mean_rolled_back_steps, 3),
    }
    for g in PHASE_GROUPS:
      row[f'group_{g.key}_mean_s'] = round(s.group_mean_s(g), 3)
    for g in PHASE_GROUPS:
      row[f'group_{g.key}_pct_of_mttr'] = round(s.group_share_pct(g), 3)
    for phase in metrics.RECOVERY_PHASE_ORDER:
      row[f'phase_{phase}_mean_s'] = round(s.phase_mean_s(phase), 3)
    rows.append(row)
  return rows


def to_csv_file(
    summaries: Sequence[WorkloadSummary],
    path: str,
    groups: Sequence[GroupInfo] = (),
) -> None:
  """Writes csv_rows() to a CSV file."""
  rows = csv_rows(summaries, groups)
  with open(path, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else [])
    writer.writeheader()
    writer.writerows(rows)


def format_text_table(summaries: Sequence[WorkloadSummary]) -> str:
  """Returns a plain-text table of the headline metrics for the terminal."""
  header = [
      'Workload',
      'Incidents',
      'Goodput',
      'MTBI',
      'MTTR',
      'Time to Recover',
      'Lost Progress',
  ]
  table = [header]
  for s in summaries:
    has_inc = s.num_incidents > 0
    table.append([
        s.label,
        str(s.num_incidents),
        formatting.fmt_goodput_pct(s.goodput_pct),
        formatting.fmt_duration(s.mtbi_s) if s.mtbi_s > 0 else '-',
        formatting.fmt_duration(s.mean_mttr_s) if has_inc else '-',
        formatting.fmt_duration(s.mean_time_to_recover_s) if has_inc else '-',
        formatting.fmt_duration(s.mean_lost_progress_s) if has_inc else '-',
    ])
  widths = [max(len(row[c]) for row in table) for c in range(len(header))]
  lines = []
  for row in table:
    cells = [row[0].ljust(widths[0])]
    cells += [v.rjust(w) for v, w in zip(row[1:], widths[1:])]
    lines.append('  '.join(cells))
  return '\n'.join(lines)
