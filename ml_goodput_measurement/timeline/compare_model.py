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

"""View model of the cross-run comparison page.

Turns the workload summaries of compare_data into frozen dataclasses that hold
the texts and the display state of the comparison page, without any HTML:
which values are compared with a group's baseline, the "vs. baseline"
changes, the cell colors, the mini bars and the breakdown tables. Colors are
the CSS classes 'g' (green: good or faster), 'y' (yellow) and 'r' (red: bad or
slower), or '' for no color. compare.py formats a ComparisonPage as HTML.
"""

import dataclasses
import re
from typing import Optional, Sequence

from cloud_goodput.ml_goodput_measurement.timeline import compare_data
from cloud_goodput.ml_goodput_measurement.timeline import formatting
from cloud_goodput.ml_goodput_measurement.timeline import metrics

DEFAULT_TITLE = 'Goodput Cross-Run Comparison'
DEFAULT_SUBTITLE = (
    'Cross-run comparison table and recovery anatomy, mean per incident.'
)
_NOTE_MARKERS = ('*', '\u2020', '\u2021', '\u00a7', '\u00b6')
# Goodput % cell color: green from GOODPUT_GREEN, yellow from
# GOODPUT_YELLOW, red below.
GOODPUT_GREEN = 85.0
GOODPUT_YELLOW = 60.0
# A recovery time (MTTR, Time to Recover, Lost Progress) is faster (green) or
# slower (red) than its group's baseline when its "vs. baseline" change is at
# least this many percent. The MTTR cell color and the "N× faster/slower MTTR"
# text use the same rule, so they always agree with the change shown.
CHANGE_PCT = 5
DASH = '\u2014'
TABLE_COLUMNS = (
    'Recovery Mode',
    'Workload',
    'Scale',
    'Goodput %',
    'Incidents (MTBI)',
    'Mean MTTR (incl. Redo)',
    'Time to Recover (Phases 1\u20139)',
    'Lost Progress (Phase 10)',
    'Mean MTTR Phase Share',
    'Primary Bottleneck',
)
# Chip color of the sub-phases that are in no phase group.
_UNGROUPED_PHASE_COLOR = '#cbd5e1'


def format_goodput(summary: compare_data.WorkloadSummary) -> str:
  # Two decimals, like the Goodput card of the timeline page.
  if summary.goodput_pct is None:
    return 'n/a'
  return f'{summary.goodput_pct:.2f}%'


def note_markers(
    summaries: Sequence[compare_data.WorkloadSummary],
) -> list[str]:
  """Returns a footnote marker per workload ('' for workloads without note).

  Workloads with the same note text share a marker.

  Args:
    summaries: The workloads.

  Returns:
    One marker per workload.
  """
  by_note: dict[str, str] = {}
  for s in summaries:
    if s.note and s.note not in by_note:
      count = len(by_note)
      base = _NOTE_MARKERS[count % len(_NOTE_MARKERS)]
      by_note[s.note] = base * (count // len(_NOTE_MARKERS) + 1)
  return [by_note.get(s.note, '') for s in summaries]


def footnotes(
    summaries: Sequence[compare_data.WorkloadSummary], markers: Sequence[str]
) -> list[str]:
  """One footnote per distinct note, e.g. '* Shorter run.'."""
  return list(
      dict.fromkeys(
          f'{marker} {s.note}'
          for s, marker in zip(summaries, markers)
          if marker
      )
  )


def baseline_note(group: compare_data.SummaryGroup) -> str:
  """Says which values of a group are not compared with its baseline.

  Goodput is not compared when the baseline has no Goodput but another
  workload of the group has, and recovery times are not compared when the
  baseline has no recovery incidents but another workload has.

  Args:
    group: The group.

  Returns:
    The note, or '' if every value is compared.
  """
  base = group.baseline
  if base is None:
    return ''
  others = [s for s in group.summaries if s is not base]
  no_goodput = base.goodput_pct is None and any(
      s.goodput_pct is not None for s in others
  )
  no_incidents = not base.num_incidents and any(s.num_incidents for s in others)
  if no_goodput and no_incidents:
    return (
        f'No vs. baseline changes: the baseline, {base.label}, has no Goodput'
        ' and no recovery incidents.'
    )
  if no_goodput:
    return (
        f'Goodput is not compared: the baseline, {base.label}, has no Goodput.'
    )
  if no_incidents:
    return (
        'Recovery times are not compared: the baseline,'
        f' {base.label}, has no recovery incidents.'
    )
  return ''


def goodput_class(pct: Optional[float]) -> str:
  """Goodput cell color: 'g', 'y' or 'r'; '' without Goodput."""
  if pct is None:
    return ''
  if pct >= GOODPUT_GREEN:
    return 'g'
  return 'y' if pct >= GOODPUT_YELLOW else 'r'


def pct_change(value: float, base: float) -> Optional[int]:
  """Percent change from base to value, truncated toward 0 as shown.

  Truncating keeps the shown change and its color consistent: a change shown
  as -5% is at least 5% lower.

  Args:
    value: The workload's value.
    base: The baseline's value.

  Returns:
    The change in whole percent, or None if base is not positive.
  """
  if base <= 0:
    return None
  return int((value - base) / base * 100.0)


def change_class(value: float, base: float) -> str:
  """'g' if value is at least CHANGE_PCT lower than base, 'r' if higher."""
  pct = pct_change(value, base)
  if pct is None or abs(pct) < CHANGE_PCT:
    return ''
  return 'g' if pct < 0 else 'r'


def compares_recovery(
    s: compare_data.WorkloadSummary, base: compare_data.WorkloadSummary
) -> bool:
  """Whether the recovery times of s are compared with the baseline's."""
  return base is not s and s.num_incidents > 0 and base.num_incidents > 0


def mttr_class(
    s: compare_data.WorkloadSummary,
    base: Optional[compare_data.WorkloadSummary],
) -> str:
  """MTTR cell color vs. the group's baseline; the baseline is not colored."""
  if base is None or not compares_recovery(s, base):
    return ''
  return change_class(s.mean_mttr_s, base.mean_mttr_s)


@dataclasses.dataclass(frozen=True)
class Delta:
  """A "vs. baseline" change, shown in a small line under a table cell."""

  text: str  # E.g. '-50%', '0%' or '+3.46\u00a0pp'.
  css_class: str  # 'g' (better), 'r' (worse) or '' (no notable change).


def delta(value: float, base: float, points: bool = False) -> Optional[Delta]:
  """The change of a value vs. the baseline's.

  Args:
    value: The workload's value.
    base: The baseline's value.
    points: Whether the values are Goodput percentages: the change is then in
      percentage points and higher is better. Otherwise they are recovery
      times: the change is in percent, lower is better and only changes of
        CHANGE_PCT or more are colored.

  Returns:
    The change, or None if there is no change to show.
  """
  if points:
    diff = round(value - base, 2) + 0.0  # + 0.0 turns -0.0 into 0.0.
    # The non-breaking space keeps '+1.23 pp' together.
    text = f'{diff:+.2f}\u00a0pp'
    css_class = 'g' if diff > 0 else 'r' if diff < 0 else ''
  else:
    pct = pct_change(value, base)
    if pct is None:
      return None
    text = f'{pct:+d}%' if pct else '0%'
    css_class = change_class(value, base)
  return Delta(text=text, css_class=css_class)


@dataclasses.dataclass(frozen=True)
class MttrRatio:
  """'N× faster MTTR' or 'N× slower MTTR' vs. the group's baseline."""

  text: str
  css_class: str  # 'g' (faster) or 'r' (slower).


def mttr_ratio(
    s: compare_data.WorkloadSummary,
    base: Optional[compare_data.WorkloadSummary],
) -> Optional[MttrRatio]:
  """The MTTR speed-up or slow-down vs. the baseline, if it is notable."""
  if base is None or not compares_recovery(s, base):
    return None
  if s.mean_mttr_s <= 0 or base.mean_mttr_s <= 0:
    return None
  side = change_class(s.mean_mttr_s, base.mean_mttr_s)
  if side == 'g':
    ratio = base.mean_mttr_s / s.mean_mttr_s
    return MttrRatio(f'{ratio:.1f}\u00d7 faster MTTR', 'g')
  if side == 'r':
    ratio = s.mean_mttr_s / base.mean_mttr_s
    return MttrRatio(f'{ratio:.1f}\u00d7 slower MTTR', 'r')
  return None


@dataclasses.dataclass(frozen=True)
class ShareSegment:
  """One phase group's segment of a mini bar."""

  width_pct: float  # Share of MTTR.
  color: str


@dataclasses.dataclass(frozen=True)
class PhaseShare:
  """Mini stacked bar of each phase group's share of MTTR, plus a text."""

  segments: tuple[ShareSegment, ...]  # Groups with a share above 0.
  text: str  # E.g. '18%\u00a0Wait · 22%\u00a0Init · ...', all groups.


def phase_share(s: compare_data.WorkloadSummary) -> Optional[PhaseShare]:
  """The phase share of a workload, or None without recovery incidents."""
  if not s.num_incidents:
    return None
  segments, texts = [], []
  for g in compare_data.PHASE_GROUPS:
    pct = s.group_share_pct(g)
    if pct > 0:
      segments.append(ShareSegment(width_pct=pct, color=g.color))
    texts.append(f'{pct:.0f}%\u00a0{g.short}')
  return PhaseShare(segments=tuple(segments), text=' \u00b7 '.join(texts))


@dataclasses.dataclass(frozen=True)
class Bottleneck:
  """The two largest phase groups, plus the MTTR ratio vs. the baseline."""

  text: str  # E.g. 'Lost Progress 20.0s (30.8%) + Init 14.0s (21.5%)'.
  ratio: Optional[MttrRatio] = None


def bottleneck(
    s: compare_data.WorkloadSummary,
    base: Optional[compare_data.WorkloadSummary],
) -> Bottleneck:
  """The primary bottleneck of a workload; a dash without incidents."""
  if not s.num_incidents:
    return Bottleneck(text=DASH)
  top = sorted(compare_data.PHASE_GROUPS, key=s.group_mean_s, reverse=True)[:2]
  parts = [
      f'{g.brief} {formatting.fmt_duration(s.group_mean_s(g))}'
      f' ({s.group_share_pct(g):.1f}%)'
      for g in top
      if s.group_mean_s(g) > 0
  ]
  return Bottleneck(text=' + '.join(parts) or DASH, ratio=mttr_ratio(s, base))


def scale_range(summaries: Sequence[compare_data.WorkloadSummary]) -> str:
  """The smallest and largest shape by chip count, e.g. '2×1k–4×1k'."""
  shapes = sorted({s.shape for s in summaries if s.shape})
  if len(shapes) == 1:
    return shapes[0]
  sized: list[tuple[int, str]] = []
  for shape in shapes:
    chips = compare_data.shape_chips(shape)
    if chips:
      sized.append((chips, shape))
  if not sized:
    return ''
  sized.sort()
  (lo_chips, lo), (hi_chips, hi) = sized[0], sized[-1]
  return lo if lo_chips == hi_chips else f'{lo}\u2013{hi}'


def group_row_text(group: compare_data.SummaryGroup) -> str:
  """E.g. 'Llama-405B (Scale 2×1k–4×1k · Step time 9.80–10.40s)'.

  The scale range is left out when the group name or description already has
  those shapes, e.g. 'Llama-405B · 2×1k–4×1k'. The step time is the
  steady-state step time of the workloads, as a range if they differ.

  Args:
    group: The group.

  Returns:
    The group row text.
  """
  parts = [group.description] if group.description else []
  scale = scale_range(group.summaries)
  known = compare_data.name_key(f'{group.name} {group.description}')
  if scale and not all(
      compare_data.name_key(sh) in known for sh in scale.split('\u2013')
  ):
    parts.append(f'Scale {scale}')
  step_times = sorted(
      s.baseline_step_time_s
      for s in group.summaries
      if s.baseline_step_time_s > 0
  )
  if step_times:
    lo, hi = f'{step_times[0]:.2f}', f'{step_times[-1]:.2f}'
    parts.append(
        f'Step time {lo}s' if lo == hi else f'Step time {lo}\u2013{hi}s'
    )
  detail = ' \u00b7 '.join(parts)
  return f'{group.name} ({detail})' if detail else group.name


@dataclasses.dataclass(frozen=True)
class Cell:
  """A cell of the comparison table."""

  text: str
  sub: str = ''  # Small line under the text, e.g. 'Job time 1.2h'.
  delta: Optional[Delta] = None  # Change vs. the baseline, under sub.
  css_class: str = ''  # Color of the cell: 'g', 'y', 'r' or ''.


@dataclasses.dataclass(frozen=True)
class SummaryRow:
  """One workload's row of the comparison table."""

  model: str  # The model, or a dash.
  mode: Cell  # Label and footnote marker; sub 'baseline' for the baseline.
  workload_id: str
  timeline_url: str  # Link of the workload id; '' for none.
  scale: Cell
  goodput: Cell
  incidents: Cell
  mttr: Cell
  time_to_recover: Cell
  lost_progress: Cell
  phase_share: Optional[PhaseShare]  # None without recovery incidents.
  bottleneck: Bottleneck


def summary_row(
    s: compare_data.WorkloadSummary,
    group: compare_data.SummaryGroup,
    marker: str,
) -> SummaryRow:
  """The table row of one workload of a group."""
  base = group.baseline
  is_baseline = base is s and len(group.summaries) > 1
  mode = Cell(f'{s.label}{marker}', sub='baseline' if is_baseline else '')
  scale = Cell(
      compare_data.format_scale_chips(s.shape) or DASH,
      sub=(
          f'Step time {s.baseline_step_time_s:.2f}s'
          if s.baseline_step_time_s > 0
          else ''
      ),
  )
  goodput_delta = None
  if (
      base is not None
      and base is not s
      and s.goodput_pct is not None
      and base.goodput_pct is not None
  ):
    goodput_delta = delta(s.goodput_pct, base.goodput_pct, points=True)
  goodput = Cell(
      format_goodput(s),
      delta=goodput_delta,
      css_class=goodput_class(s.goodput_pct),
  )
  incidents = str(s.num_incidents)
  if s.num_incidents and s.mtbi_s > 0:
    incidents += f' ({formatting.fmt_duration(s.mtbi_s)})'
  job_time = (
      f'Job time {formatting.fmt_duration(s.total_job_time_s)}'
      if s.total_job_time_s > 0
      else ''
  )
  if s.num_incidents:
    stats = s.rec_stats
    mttr_range = ''
    if s.num_incidents > 1:
      mttr_range = (
          f'{formatting.fmt_duration(stats.min_mttr_s)} \u2013'
          f' {formatting.fmt_duration(stats.max_mttr_s)}'
      )
    ttr_pct = (
        s.mean_time_to_recover_s / s.mean_mttr_s * 100.0
        if s.mean_mttr_s > 0
        else 0.0
    )
    mttr_delta = ttr_delta = lost_delta = None
    if base is not None and compares_recovery(s, base):
      mttr_delta = delta(s.mean_mttr_s, base.mean_mttr_s)
      ttr_delta = delta(s.mean_time_to_recover_s, base.mean_time_to_recover_s)
      lost_delta = delta(s.mean_lost_progress_s, base.mean_lost_progress_s)
    mttr = Cell(
        f'{formatting.fmt_duration(s.mean_mttr_s)} ({s.mean_mttr_s:.0f}s)',
        sub=mttr_range,
        delta=mttr_delta,
        css_class=mttr_class(s, base),
    )
    ttr = Cell(
        f'{formatting.fmt_duration(s.mean_time_to_recover_s)} ({ttr_pct:.1f}%)',
        delta=ttr_delta,
    )
    lost = Cell(
        f'{formatting.fmt_duration(s.mean_lost_progress_s)} /'
        f' {stats.mean_rolled_back_steps:.1f} steps'
        f' ({s.group_share_pct(compare_data.PHASE_GROUPS[-1]):.1f}%)',
        delta=lost_delta,
    )
  else:
    mttr, ttr, lost = Cell(DASH), Cell(DASH), Cell(DASH)
  return SummaryRow(
      model=s.model or DASH,
      mode=mode,
      workload_id=s.workload_id,
      timeline_url=s.timeline_url,
      scale=scale,
      goodput=goodput,
      incidents=Cell(incidents, sub=job_time),
      mttr=mttr,
      time_to_recover=ttr,
      lost_progress=lost,
      phase_share=phase_share(s),
      bottleneck=bottleneck(s, base),
  )


@dataclasses.dataclass(frozen=True)
class TableGroup:
  """The rows of one group of the comparison table."""

  header: str  # Group row text; '' for an unnamed group (no group row).
  note: str  # What is not compared with the baseline; '' if all is.
  rows: tuple[SummaryRow, ...]


@dataclasses.dataclass(frozen=True)
class SummaryTable:
  """The cross-run comparison table: one row per workload, grouped."""

  columns: tuple[str, ...]
  show_model_column: bool
  groups: tuple[TableGroup, ...]


def summary_table(
    groups: Sequence[compare_data.SummaryGroup], markers_by_id: dict[str, str]
) -> SummaryTable:
  """The cross-run comparison table.

  A Model column is shown when any workload sets a model, and each named
  group starts with a group row. Within a group, the "vs. baseline" changes,
  the MTTR colors and the "N× faster/slower MTTR" text compare with the
  group's baseline. When the baseline lacks Goodput or recovery incidents, a
  note row at the start of the group says what is not compared.

  Args:
    groups: The workloads, grouped.
    markers_by_id: Footnote marker per workload id.

  Returns:
    The table.
  """
  show_model_column = any(s.model for g in groups for s in g.summaries)
  return SummaryTable(
      columns=(('Model',) if show_model_column else ()) + TABLE_COLUMNS,
      show_model_column=show_model_column,
      groups=tuple(
          TableGroup(
              header=group_row_text(group) if group.name else '',
              note=baseline_note(group),
              rows=tuple(
                  summary_row(s, group, markers_by_id.get(s.workload_id, ''))
                  for s in group.summaries
              ),
          )
          for group in groups
      ),
  )


@dataclasses.dataclass(frozen=True)
class WorkloadColumn:
  """Header of a workload's column in a breakdown table."""

  title: str  # Label and footnote marker.
  sub: str  # The workload id if it differs from the label, else ''.


@dataclasses.dataclass(frozen=True)
class BreakdownCell:
  """A duration in a breakdown table."""

  value: str  # E.g. '12.0s', or a dash without recovery incidents.
  share: str = ''  # Share of MTTR, e.g. '18.5%'; '' for totals and dashes.


@dataclasses.dataclass(frozen=True)
class BreakdownRow:
  """A row of a breakdown table: a phase group or sub-phase, or a total."""

  label: str
  cells: tuple[BreakdownCell, ...]  # One per workload.
  color: str = ''  # Color chip before the label; '' for none.
  kind: str = ''  # '' for a phase, 'subtotal' or 'total'.


@dataclasses.dataclass(frozen=True)
class BreakdownTable:
  """Mean time per incident of each phase (rows) per workload (columns)."""

  first_header: str
  columns: tuple[WorkloadColumn, ...]
  rows: tuple[BreakdownRow, ...]


def _workload_columns(
    summaries: Sequence[compare_data.WorkloadSummary], markers: Sequence[str]
) -> tuple[WorkloadColumn, ...]:
  return tuple(
      WorkloadColumn(
          title=f'{s.label}{marker}',
          sub=s.workload_id if s.label != s.workload_id else '',
      )
      for s, marker in zip(summaries, markers)
  )


def _value_cells(
    summaries: Sequence[compare_data.WorkloadSummary], means_s: Sequence[float]
) -> tuple[BreakdownCell, ...]:
  cells = []
  for s, mean_s in zip(summaries, means_s):
    if not s.num_incidents:
      cells.append(BreakdownCell(DASH))
      continue
    pct = mean_s / s.mean_mttr_s * 100.0 if s.mean_mttr_s > 0 else 0.0
    cells.append(
        BreakdownCell(formatting.fmt_duration(mean_s), share=f'{pct:.1f}%')
    )
  return tuple(cells)


def _total_row(
    summaries: Sequence[compare_data.WorkloadSummary], label: str
) -> BreakdownRow:
  return BreakdownRow(
      label=label,
      cells=tuple(
          BreakdownCell(
              formatting.fmt_duration(s.mean_mttr_s)
              if s.num_incidents
              else DASH
          )
          for s in summaries
      ),
      kind='total',
  )


def group_table(
    summaries: Sequence[compare_data.WorkloadSummary], markers: Sequence[str]
) -> BreakdownTable:
  """Mean time per incident of each phase group (rows) per workload."""
  rows = [
      BreakdownRow(
          label=group.label,
          cells=_value_cells(
              summaries, [s.group_mean_s(group) for s in summaries]
          ),
          color=group.color,
      )
      for group in compare_data.PHASE_GROUPS
  ]
  rows.append(_total_row(summaries, 'Total MTTR (mean per incident)'))
  return BreakdownTable(
      first_header='Phase group',
      columns=_workload_columns(summaries, markers),
      rows=tuple(rows),
  )


def phase_table(
    summaries: Sequence[compare_data.WorkloadSummary], markers: Sequence[str]
) -> BreakdownTable:
  """Mean time per incident of each of the 10 recovery sub-phases."""
  group_of = {p: g for g in compare_data.PHASE_GROUPS for p in g.phases}
  rows = [
      BreakdownRow(
          label=metrics.RECOVERY_PHASE_LABELS[phase],
          cells=_value_cells(
              summaries, [s.phase_mean_s(phase) for s in summaries]
          ),
          color=(
              group_of[phase].color
              if phase in group_of
              else _UNGROUPED_PHASE_COLOR
          ),
      )
      for phase in metrics.RECOVERY_PHASE_ORDER
  ]
  rows.append(
      BreakdownRow(
          label='Time to Recover (phases 1\u20139)',
          cells=_value_cells(
              summaries, [s.mean_time_to_recover_s for s in summaries]
          ),
          kind='subtotal',
      )
  )
  rows.append(_total_row(summaries, 'Total MTTR (phases 1\u201310)'))
  return BreakdownTable(
      first_header='Recovery sub-phase',
      columns=_workload_columns(summaries, markers),
      rows=tuple(rows),
  )


@dataclasses.dataclass(frozen=True)
class ChartCard:
  """One Recovery anatomy chart of a group, with its breakdown tables."""

  heading: str  # E.g. 'Llama-405B · 4×1k · 2 workloads'.
  summaries: tuple[compare_data.WorkloadSummary, ...]
  figure_title: str
  figure_subtitle: str
  png_filename: str  # Name of the PNG download, without extension.
  group_table: BreakdownTable
  phase_table: BreakdownTable


def chart_card(
    group: compare_data.SummaryGroup,
    title: str,
    subtitle: str,
    markers_by_id: dict[str, str],
) -> ChartCard:
  """The chart card of a group.

  Args:
    group: The workloads of the chart.
    title: Chart title for an unnamed group.
    subtitle: Chart subtitle for a group without description.
    markers_by_id: Footnote marker per workload id.

  Returns:
    The chart card.
  """
  markers = [markers_by_id.get(s.workload_id, '') for s in group.summaries]
  n = len(group.summaries)
  return ChartCard(
      heading=(
          f'{group.name or "All workloads"} \u00b7'
          f' {formatting.plural(n, "workload")}'
      ),
      summaries=tuple(group.summaries),
      figure_title=group.name or title,
      figure_subtitle=group.description or subtitle,
      png_filename=(
          'goodput_recovery_anatomy_'
          + re.sub(r'[^0-9A-Za-z]+', '_', group.name or 'all').strip('_')
      ),
      group_table=group_table(group.summaries, markers),
      phase_table=phase_table(group.summaries, markers),
  )


@dataclasses.dataclass(frozen=True)
class NoteItem:
  """A footnote in the Notes section: the workloads that share a note."""

  marker: str
  labels: str  # The workloads' labels, comma-separated.
  note: str


def note_items(
    summaries: Sequence[compare_data.WorkloadSummary], markers: Sequence[str]
) -> tuple[NoteItem, ...]:
  """One item per footnote marker, in order of first appearance."""
  labels_by_marker: dict[str, list[str]] = {}
  note_by_marker: dict[str, str] = {}
  for s, marker in zip(summaries, markers):
    if marker:
      labels_by_marker.setdefault(marker, []).append(s.label)
      note_by_marker[marker] = s.note
  return tuple(
      NoteItem(
          marker=marker, labels=', '.join(labels), note=note_by_marker[marker]
      )
      for marker, labels in labels_by_marker.items()
  )


@dataclasses.dataclass(frozen=True)
class ComparisonPage:
  """Everything shown on the comparison page."""

  title: str
  subtitle: str
  num_workloads: int
  table_text: str  # Paragraph above the comparison table.
  table: SummaryTable
  footnotes: tuple[str, ...]  # Under the comparison table.
  charts: tuple[ChartCard, ...]  # One per group.
  notes: tuple[NoteItem, ...]  # Footnotes in the Notes section.


def comparison_page(
    summaries: Sequence[compare_data.WorkloadSummary],
    title: str = '',
    subtitle: str = '',
    description: str = '',
    groups: Sequence[compare_data.GroupInfo] = (),
) -> ComparisonPage:
  """The view model of the comparison page; see compare.to_comparison_html.

  Args:
    summaries: The workloads.
    title: Page title; DEFAULT_TITLE if empty.
    subtitle: Text under the title; DEFAULT_SUBTITLE if empty.
    description: Paragraph above the comparison table.
    groups: Group order and descriptions.

  Returns:
    The page.

  Raises:
    ValueError: If there are no workloads, or a group has more than one
      "baseline": true workload.
  """
  if not summaries:
    raise ValueError('No workloads to compare.')
  title = title or DEFAULT_TITLE
  subtitle = subtitle or DEFAULT_SUBTITLE
  markers = note_markers(summaries)
  markers_by_id = {s.workload_id: m for s, m in zip(summaries, markers)}
  summary_groups = compare_data.group_summaries(summaries, groups)
  n = len(summaries)
  table_text = description or (
      f'{formatting.plural(n, "workload")}; MTTR, Time to Recover and'
      ' Lost Progress are means per recovery incident. Changes and MTTR'
      ' colors compare with the baseline of each group.'
  )
  return ComparisonPage(
      title=title,
      subtitle=subtitle,
      num_workloads=n,
      table_text=table_text,
      table=summary_table(summary_groups, markers_by_id),
      footnotes=tuple(footnotes(summaries, markers)),
      charts=tuple(
          chart_card(g, title, subtitle, markers_by_id) for g in summary_groups
      ),
      notes=note_items(summaries, markers),
  )
