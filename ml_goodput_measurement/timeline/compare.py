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
figures/compare.py the Recovery anatomy chart. This module formats the view
model as HTML and picks its CSS classes and colors, writes the CSV and the
text table, and re-exports the names that callers such as main.py use.
"""

import csv
import datetime
import html
import os
from typing import Any, Optional, Sequence, Union

from cloud_goodput.ml_goodput_measurement.timeline import compare_data
from cloud_goodput.ml_goodput_measurement.timeline import compare_model
from cloud_goodput.ml_goodput_measurement.timeline import formatting
from cloud_goodput.ml_goodput_measurement.timeline import metrics
from cloud_goodput.ml_goodput_measurement.timeline.figures import compare as compare_figures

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


# Text color of a "vs. baseline" change by its compare_model tone.
_GREEN = '#137333'
_RED = '#c5221f'
_GRAY = '#5f6368'
_DELTA_COLORS = {'good': _GREEN, 'bad': _RED}
# CSS class of a table cell or an MTTR ratio by its compare_model tone.
_TONE_CLASSES = {'good': 'g', 'warn': 'y', 'bad': 'r'}
# Chip color of the sub-phases that are in no phase group.
_UNGROUPED_PHASE_COLOR = '#cbd5e1'
_PHASE_GROUP_COLORS = {g.key: g.color for g in PHASE_GROUPS}
_PHASE_GROUP_COLORS[compare_model.UNGROUPED] = _UNGROUPED_PHASE_COLOR
# CSS class of a breakdown table row by its compare_model kind.
_BREAKDOWN_ROW_CLASSES = {'subtotal': 'subtotal', 'total': 'total'}


def _esc(text: Any) -> str:
  return html.escape(str(text), quote=False)


def _nowrap(text: str) -> str:
  """Joins '+1.23 pp' or '18% Wait' with a non-breaking space.

  Only the first space is replaced, the one between the number and its unit or
  group, so a group name with spaces can still wrap.

  Args:
    text: A delta or a phase share part.

  Returns:
    The text with its first space non-breaking.
  """
  return text.replace(' ', '\u00a0', 1)


def _delta_div(delta: Optional[compare_model.Delta]) -> str:
  """Small 'vs. baseline' line under a table cell; '' without a change."""
  if delta is None:
    return ''
  color = _DELTA_COLORS.get(delta.tone, _GRAY)
  # The non-breaking spaces keep '+1.23 pp' and 'vs. baseline' together, so a
  # narrow cell wraps the line between the two.
  return (
      f'<div class="sub delta" style="color:{color}">'
      f'{_nowrap(_esc(delta.text))} vs.\u00a0baseline</div>'
  )


def _ratio_html(ratio: Optional[compare_model.MttrRatio]) -> str:
  if ratio is None:
    return ''
  return f'<b class="{_TONE_CLASSES[ratio.tone]}">{_esc(ratio.text)}</b>'


def _phase_share_html(share: Optional[compare_model.PhaseShare]) -> str:
  """Mini stacked bar of each group's share of MTTR plus a text summary."""
  if share is None:
    return '<span class="mini-sub">No recovery incidents</span>'
  segs = ''.join(
      f'<div class="mini-seg" style="width:{seg.width_pct:.1f}%;'
      f'background:{_PHASE_GROUP_COLORS[seg.group]}"></div>'
      for seg in share.segments
  )
  # Each part, e.g. '18% Wait', does not wrap.
  text = ' \u00b7 '.join(_nowrap(_esc(p)) for p in share.parts)
  return f'<div class="mini-bar">{segs}</div><div class="mini-sub">{text}</div>'


def _bottleneck_html(bottleneck: compare_model.Bottleneck) -> str:
  """The two largest phase groups, plus the MTTR speed-up vs. the baseline."""
  ratio = _ratio_html(bottleneck.ratio)
  text = _esc(bottleneck.text)
  return f'{text} \u00b7 {ratio}' if ratio else text


def _cell_content(cell: compare_model.Cell) -> str:
  sub = f'<div class="sub">{_esc(cell.sub)}</div>' if cell.sub else ''
  return f'{_esc(cell.text)}{sub}{_delta_div(cell.delta)}'


def _mono_td(cell: compare_model.Cell) -> str:
  cls = f'mono {_TONE_CLASSES[cell.tone]}' if cell.tone else 'mono'
  return f'<td class="{cls}">{_cell_content(cell)}</td>'


def _summary_row_html(
    row: compare_model.SummaryRow, show_model_column: bool
) -> str:
  """One table row of the cross-run comparison table."""
  # The cell does not wrap (td.wl) except at the <wbr> after each '_', so long
  # ids such as long_snake_case_run_id wrap but restart-4x1k-1 does not.
  workload = _esc(row.workload_id).replace('_', '_<wbr>')
  if row.timeline_url:
    workload = (
        f'<a href="{html.escape(row.timeline_url)}" target="_blank">'
        f'{workload}</a>'
    )
  cells = []
  if show_model_column:
    cells.append(f'<td class="model"><b>{_esc(row.model)}</b></td>')
  cells += [
      f'<td>{_cell_content(row.mode)}</td>',
      f'<td class="mono wl">{workload}</td>',
      _mono_td(row.scale),
      _mono_td(row.goodput),
      _mono_td(row.incidents),
      _mono_td(row.mttr),
      _mono_td(row.time_to_recover),
      _mono_td(row.lost_progress),
      f'<td>{_phase_share_html(row.phase_share)}</td>',
      f'<td>{_bottleneck_html(row.bottleneck)}</td>',
  ]
  return '<tr>' + ''.join(cells) + '</tr>'


def _summary_table_html(table: compare_model.SummaryTable) -> str:
  """The cross-run comparison table; see compare_model.summary_table."""
  span = len(table.columns)
  rows = []
  for group in table.groups:
    if group.header:
      rows.append(
          f'<tr class="group-row"><td colspan="{span}">'
          f'{_esc(group.header)}</td></tr>'
      )
    if group.note:
      rows.append(
          f'<tr class="group-note"><td colspan="{span}">'
          f'{_esc(group.note)}</td></tr>'
      )
    for row in group.rows:
      rows.append(_summary_row_html(row, table.show_model_column))
  header = ''.join(f'<th>{_esc(c)}</th>' for c in table.columns)
  return (
      '<div class="table-wrap"><table class="summary">'
      f'<thead><tr>{header}</tr></thead><tbody>{"".join(rows)}</tbody>'
      '</table></div>'
  )


def _breakdown_cell_html(cell: compare_model.BreakdownCell) -> str:
  if not cell.share:
    return f'<td class="num">{_esc(cell.value)}</td>'
  return (
      f'<td class="num"><b>{_esc(cell.value)}</b>'
      f'<div class="sub">{_esc(cell.share)}</div></td>'
  )


def _breakdown_table_html(table: compare_model.BreakdownTable) -> str:
  """A phase group or sub-phase table under a Recovery anatomy chart."""
  header_cells = ''.join(
      f'<th class="num">{_esc(c.title)}'
      + (f'<div class="sub">{_esc(c.sub)}</div>' if c.sub else '')
      + '</th>'
      for c in table.columns
  )
  rows = []
  for row in table.rows:
    row_class = _BREAKDOWN_ROW_CLASSES.get(row.kind)
    tr = f'<tr class="{row_class}">' if row_class else '<tr>'
    chip = (
        '<span class="chip"'
        f' style="background:{_PHASE_GROUP_COLORS[row.group]}"></span>'
        if row.group
        else ''
    )
    cells = ''.join(_breakdown_cell_html(c) for c in row.cells)
    rows.append(f'{tr}<td>{chip}{_esc(row.label)}</td>{cells}</tr>')
  return (
      '<div class="table-wrap"><table class="cmp"><thead><tr>'
      f'<th>{_esc(table.first_header)}</th>{header_cells}</tr></thead>'
      f'<tbody>{"".join(rows)}</tbody></table></div>'
  )


def _legend_bar_html() -> str:
  items = ''.join(
      '<span class="leg-item"><span class="leg-dot"'
      f' style="background:{g.color}"></span>{_esc(g.label)}</span>'
      for g in PHASE_GROUPS
  )
  return f'<div class="legend-bar">{items}</div>'


def _footnotes_html(notes: Sequence[str]) -> str:
  """Footnotes under the comparison table, one per distinct note."""
  if not notes:
    return ''
  return (
      '<div class="footnotes">'
      + ''.join(f'<div>{_esc(n)}</div>' for n in notes)
      + '</div>'
  )


def _notes_html(notes: Sequence[compare_model.NoteItem]) -> str:
  """Footnotes and metric definitions."""
  items = [
      f'<li><b>{_esc(item.marker)}</b> {_esc(item.labels)}:'
      f' {_esc(item.note)}</li>'
      for item in notes
  ]
  groups = ''.join(
      f'<li><span class="chip" style="background:{g.color}"></span>'
      f'<b>{_esc(g.label)}</b>: '
      + ', '.join(_esc(metrics.RECOVERY_PHASE_LABELS[p]) for p in g.phases)
      + '</li>'
      for g in PHASE_GROUPS
  )
  definitions = (
      '<li><b>MTTR</b> (per incident, incl. redo) = Time to Recover + Lost'
      ' Progress (phases 1\u201310). Values are means over the incidents of'
      ' each workload; a workload needs at least two runs to have an'
      ' incident.</li>'
      '<li><b>Time to Recover</b> = downtime from the end of the last step'
      ' before the interruption to the first step after it, plus JIT compile'
      ' overhead (phases 1\u20139).</li>'
      '<li><b>Lost Progress</b> = time spent re-running steps that were'
      ' already done before the interruption (rollback), excluding JIT'
      ' compile (phase 10). The <b>Wasted Progress</b> of the timeline page'
      ' is Lost Progress plus the JIT compile overhead of the re-run.</li>'
      '<li><b>MTBI</b> = mean length of a run\u2019s stepping window.</li>'
      '<li><b>Goodput</b> = preserved productive time / total job time,'
      ' from the ml-goodput-measurement library. Cells are green from'
      f' {compare_model.GOODPUT_GREEN:.0f}%, yellow from'
      f' {compare_model.GOODPUT_YELLOW:.0f}% and red below. Goodput is n/a'
      ' when the goodput log has no training step events.</li>'
      '<li><b>Groups</b>: workloads with the same model and scale form a'
      ' group, e.g. Llama-3.1-405B \u00b7 2\u00d71k. The model is the'
      ' config\u2019s "model", else the JobSet\u2019s; the scale is the'
      ' JobSet\u2019s slices \u00d7 chips per slice, else the config\u2019s'
      ' "shape", else the shape in the workload id. A "group" in the config'
      ' overrides model and scale. Each group has'
      ' a <b>baseline</b>: the workload with "baseline": true, else the first'
      ' workload with recovery incidents. A baseline without Goodput or'
      ' recovery incidents stays the baseline; a note at the top of its group'
      ' says what is not compared then.</li>'
      '<li><b>vs. baseline</b> lines compare with the group\u2019s baseline:'
      ' Goodput in percentage points, recovery times in percent. A recovery'
      f' time at least {compare_model.CHANGE_PCT}% lower than the'
      f' baseline\u2019s is green and one at least {compare_model.CHANGE_PCT}%'
      ' higher is red. The <b>Mean MTTR</b> cell colors and the <b>N\u00d7'
      ' faster/slower MTTR</b> text follow the same rule; the baseline itself'
      ' is not colored.</li>'
      '<li><b>Primary Bottleneck</b> lists the two largest phase'
      ' groups.</li>'
      '<li><b>Step time</b> is the steady-state step time (lower median of'
      ' consecutive step deltas; for elastic workloads, of the steps with'
      ' all slices active); a group row shows the range of its'
      ' workloads.</li>'
      '<li><b>Sub-phases</b>: hover a bar segment in the Recovery anatomy'
      ' chart for the mean, share of MTTR and min/max of each of the 10'
      ' recovery sub-phases in that group, or open the breakdown tables'
      ' under the chart.</li>'
  )
  footnotes = f'<h3>Notes</h3><ul>{"".join(items)}</ul>' if items else ''
  return (
      f'<div class="notes">{footnotes}<h3>Definitions</h3><ul>{definitions}'
      f'</ul><h3>Phase groups</h3><ul class="groups">{groups}</ul></div>'
  )


_CSS = """
    :root {
      --bg: #f8f9fa; --surface: #ffffff; --border: #dadce0;
      --text: #202124; --muted: #5f6368; --accent: #1a73e8;
    }
    * { box-sizing: border-box; }
    body {
      font-family: "Google Sans", Roboto, -apple-system, BlinkMacSystemFont,
        "Segoe UI", sans-serif;
      background: var(--bg); color: var(--text); margin: 0;
      padding: 32px 24px 64px; line-height: 1.5;
    }
    .wrap { max-width: 1640px; margin: 0 auto; }
    header {
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 12px; padding: 24px 28px; margin-bottom: 20px;
      display: flex; justify-content: space-between; align-items: flex-start;
      gap: 20px;
    }
    header h1 { margin: 0 0 6px; font-size: 26px; font-weight: 600; }
    header p { margin: 0; color: var(--muted); font-size: 14.5px; }
    header .meta { text-align: right; color: var(--muted); white-space: nowrap; }
    nav {
      position: sticky; top: 0; z-index: 100;
      background: rgba(255, 255, 255, 0.92); backdrop-filter: blur(8px);
      border: 1px solid var(--border); border-radius: 10px;
      padding: 8px 12px; margin-bottom: 8px;
      display: flex; flex-wrap: wrap; gap: 6px; align-items: center;
      font-size: 13px;
    }
    nav .label {
      font-size: 11.5px; font-weight: 600; text-transform: uppercase;
      letter-spacing: 0.04em; color: var(--muted); margin-right: 4px;
    }
    nav a {
      color: #3c4043; background: #f1f3f4; border: 1px solid var(--border);
      text-decoration: none; padding: 3px 10px; border-radius: 6px;
      white-space: nowrap; font-weight: 500;
    }
    nav a:hover { background: #e8f0fe; color: var(--accent); }
    .section { margin: 36px 0 14px; scroll-margin-top: 56px; }
    .section h2 {
      margin: 0 0 4px; font-size: 20px; font-weight: 600; color: var(--accent);
    }
    .section p { margin: 0; color: var(--muted); font-size: 14px; }
    .legend-bar {
      display: flex; flex-wrap: wrap; gap: 22px; background: var(--surface);
      border: 1px solid var(--border); border-radius: 8px; padding: 10px 16px;
      margin-bottom: 14px; font-size: 13px; color: #3c4043;
    }
    .leg-item { display: flex; align-items: center; gap: 8px; font-weight: 500; }
    .leg-dot { width: 12px; height: 12px; border-radius: 2px; display: inline-block; }
    .table-wrap {
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 12px; overflow-x: auto;
      box-shadow: 0 1px 2px rgba(60,64,67,0.06);
    }
    table { width: 100%; border-collapse: collapse; font-size: 13.5px; }
    th, td {
      padding: 11px 14px; text-align: left; border-bottom: 1px solid #e8eaed;
      vertical-align: middle;
    }
    th { background: #f1f3f4; font-weight: 600; color: #3c4043; white-space: nowrap; }
    tbody tr:last-child td { border-bottom: none; }
    table.summary tr.group-row td {
      background: #e8f0fe; color: #174ea6; font-weight: 700; font-size: 13px;
      padding: 7px 10px;
    }
    table.summary tr.group-note td {
      background: #fef7e0; color: #7a4f01; font-size: 12.5px; padding: 6px 10px;
    }
    .mono { font-family: "Roboto Mono", ui-monospace, monospace; font-size: 12.5px; }
    .g { color: #137333; font-weight: 700; }
    .y { color: #b06000; font-weight: 700; }
    .r { color: #c5221f; font-weight: 700; }
    a { color: var(--accent); text-decoration: none; font-weight: 500; }
    a:hover { text-decoration: underline; }
    .mini-bar {
      width: 170px; height: 12px; background: #f1f3f4; border-radius: 3px;
      overflow: hidden; display: flex; margin-bottom: 3px;
    }
    .mini-seg { height: 100%; }
    .mini-sub { font-size: 11px; color: var(--muted); }
    .footnotes { margin: 8px 4px 0; font-size: 12.5px; color: var(--muted); }
    .plots-grid { display: grid; grid-template-columns: 1fr; gap: 20px; margin-top: 14px; }
    .plot-card {
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 12px; padding: 16px;
      box-shadow: 0 1px 2px rgba(60,64,67,0.06);
    }
    .plot-card h3 {
      margin: 0 0 10px; font-size: 15px; display: flex;
      justify-content: space-between; align-items: center; gap: 12px;
    }
    .plot-card .hint { font-size: 12px; font-weight: 400; color: var(--muted); }
    .chart-scroll { overflow-x: auto; }
    .chip {
      display: inline-block; width: 9px; height: 9px; border-radius: 3px;
      margin-right: 8px; vertical-align: middle;
    }
    .notes {
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 12px; padding: 16px 20px; font-size: 13.5px; color: #3c4043;
    }
    .notes h3 { font-size: 14px; margin: 6px 0 4px; color: var(--text); }
    .notes ul { margin: 0 0 10px 20px; padding: 0; }
    .notes ul.groups { list-style: none; margin-left: 2px; }
    .notes li { margin: 3px 0; }
    .sub {
      font-size: 11.5px; color: var(--muted); font-weight: 400;
      white-space: nowrap; margin-top: 1px;
    }
    .sub.delta { white-space: normal; }
    table.summary th { white-space: normal; vertical-align: bottom; }
    table.summary th, table.summary td { padding: 11px 10px; }
    table.summary td.model, table.summary td.wl { white-space: nowrap; }
    details.breakdown { margin-top: 12px; }
    details.breakdown summary {
      cursor: pointer; font-size: 13px; font-weight: 600; color: var(--accent);
    }
    details.breakdown .table-wrap { margin-top: 10px; box-shadow: none; }
    table.cmp { font-size: 13px; }
    table.cmp th, table.cmp td { padding: 7px 12px; }
    table.cmp th { vertical-align: bottom; }
    table.cmp .num { text-align: right; font-variant-numeric: tabular-nums; }
    table.cmp tr.subtotal td { background: #f8f9fa; font-weight: 600; }
    table.cmp tr.total td {
      background: #e8f0fe; color: #174ea6; font-weight: 700;
      border-top: 2px solid var(--accent);
    }
"""

_PAGE_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title}</title>
  <style>{css}</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>{title}</h1>
      <p>{subtitle}</p>
    </div>
    <div class="meta mono">
      Tool: <b>{tool}</b><br>{badge}
    </div>
  </header>
{body}
</div>
</body>
</html>
"""


def _section_heading(section_id: str, title: str, text: str) -> str:
  para = f'<p>{text}</p>' if text else ''
  return (
      f'<div class="section" id="{section_id}"><h2>{_esc(title)}</h2>{para}'
      '</div>'
  )


def _chart_html(
    card: compare_model.ChartCard, include_plotlyjs: Union[bool, str]
) -> str:
  """One Recovery anatomy chart card for a group of workloads.

  Under the chart, a collapsed section has the group's phase-group and
  sub-phase tables.

  Args:
    card: The chart card.
    include_plotlyjs: Passed to plotly.

  Returns:
    The chart card HTML.
  """
  fig = compare_figures.build_comparison_figure(
      card.summaries, title=card.figure_title, subtitle=card.figure_subtitle
  )
  chart = fig.to_html(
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
  breakdown = (
      '<details class="breakdown"><summary>Breakdown tables: phase groups and'
      ' the 10 recovery sub-phases, mean per incident</summary>'
      f'{_breakdown_table_html(card.group_table)}'
      f'{_breakdown_table_html(card.phase_table)}</details>'
  )
  return (
      f'<div class="plot-card"><h3><span>{_esc(card.heading)}</span>'
      '<span class="hint">'
      'Mean per incident \u00b7 hover a bar for the sub-phase breakdown'
      ' \u00b7 camera icon downloads a PNG</span></h3>'
      f'<div class="chart-scroll">{chart}</div>{breakdown}</div>'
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
  plot_cards = [
      _chart_html(card, include_plotlyjs if i == 0 else False)
      for i, card in enumerate(page.charts)
  ]
  nav = (
      '<nav><span class="label">Jump to:</span>'
      '<a href="#table">Comparison table</a>'
      '<a href="#chart">Recovery anatomy</a>'
      '<a href="#notes">Definitions</a></nav>'
  )
  body = '\n'.join([
      nav,
      _section_heading(
          'table', '1. Cross-Run Comparison Table', _esc(page.table_text)
      ),
      _legend_bar_html(),
      _summary_table_html(page.table),
      _footnotes_html(page.footnotes),
      _section_heading(
          'chart',
          '2. Recovery Anatomy',
          'Mean recovery time per incident, stacked by phase group (A), and'
          ' each group\u2019s share of MTTR (B). Hover a bar segment for the'
          ' sub-phase breakdown, or open the breakdown tables under a'
          ' chart.',
      ),
      f'<div class="plots-grid">{"".join(plot_cards)}</div>',
      _section_heading('notes', '3. Notes & Definitions', ''),
      _notes_html(page.notes),
  ])
  generated = datetime.datetime.now(datetime.timezone.utc).strftime(
      '%Y-%m-%d %H:%M UTC'
  )
  return _PAGE_TEMPLATE.format(
      title=_esc(page.title),
      subtitle=_esc(page.subtitle),
      css=_CSS,
      tool=_TOOL_NAME,
      badge=f'{page.num_workloads} workloads \u00b7 generated {generated}',
      body=body,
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
