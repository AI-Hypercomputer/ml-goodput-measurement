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


"""Plotly figures of the goodput timeline page."""

import bisect
import collections
from typing import Any, NamedTuple, Optional, Sequence, Union

from cloud_goodput.ml_goodput_measurement.timeline import builder
from cloud_goodput.ml_goodput_measurement.timeline import event_parser
from cloud_goodput.ml_goodput_measurement.timeline import events
from cloud_goodput.ml_goodput_measurement.timeline import formatting
from cloud_goodput.ml_goodput_measurement.timeline import metrics
from cloud_goodput.ml_goodput_measurement.timeline import step_times
from cloud_goodput.ml_goodput_measurement.timeline.constants import phases
from cloud_goodput.ml_goodput_measurement.timeline.constants import styles
from cloud_goodput.ml_goodput_measurement.timeline.constants import thresholds
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

_TIMELINE_FONT_FAMILY = (
    'Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif'
)
_HOVER_FONT_FAMILY = 'Inter, system-ui, sans-serif'
_COLOR_ACTIVE_BTN_BG = '#dbeafe'
_COLOR_LEGEND_BG = 'rgba(248, 250, 252, 0.92)'
_COLOR_PANEL_LEGEND_BG = 'rgba(255, 255, 255, 0.88)'
_COLOR_INTERRUPTION_ACCENT = '#fca5a5'
_BREAKDOWN_ACTIVE_BORDER_COLOR = 'rgba(15, 23, 42, 0.12)'

_OVERVIEW_KIND_LABELS: dict[events.EventType, str] = {
    events.EventType.STEP_BLOCK: 'Stepping',
    events.EventType.WASTED_PROGRESS: 'Stepping',
    events.EventType.STARTUP: 'Startup / Recovery',
    events.EventType.INTERRUPTION: 'Interruption',
}
_OVERVIEW_STARTUP_SUBEVENTS: frozenset[events.EventType] = frozenset({
    events.EventType.ELASTIC_REINIT,
    events.EventType.ELASTIC_SCALE_UP,
    events.EventType.ELASTIC_SLICE_DOWN,
    events.EventType.TRAINING_PREP,
    events.EventType.TPU_INIT,
    events.EventType.CHECKPOINT_RESTORE,
    events.EventType.SNAPSHOT_SAVE,
    events.EventType.AOT_COMPILE,
    events.EventType.DATA_LOADING,
    events.EventType.CUSTOM,
})
_OVERVIEW_STEPPING_SUBEVENTS: frozenset[events.EventType] = frozenset({
    events.EventType.PRODUCTIVE_STEPS,
    events.EventType.LOST_PROGRESS,
    events.EventType.JIT_COMPILE,
    events.EventType.CHECKPOINT_SAVE,
    events.EventType.CUSTOM,
})
# Z-order priority from bottom (0 = holding containers) to top (small nested
# sub-events). Productive Steps and Lost Progress are the parts of their
# containers outside the JIT Compile Overhead, so they sit just below it.
# Checkpoint Save can happen while steps run, so it is drawn above all three.
_Z_ORDER_PRIORITY: dict[events.EventType, int] = {
    events.EventType.INTERRUPTION: 0,
    events.EventType.STARTUP: 1,
    events.EventType.STEP_BLOCK: 2,
    events.EventType.WASTED_PROGRESS: 3,
    events.EventType.ELASTIC_REINIT: 4,
    events.EventType.ELASTIC_SCALE_UP: 5,
    events.EventType.ELASTIC_SLICE_DOWN: 6,
    events.EventType.TRAINING_PREP: 7,
    events.EventType.TPU_INIT: 8,
    events.EventType.CHECKPOINT_RESTORE: 9,
    events.EventType.SNAPSHOT_SAVE: 9,
    events.EventType.AOT_COMPILE: 10,
    events.EventType.PRODUCTIVE_STEPS: 11,
    events.EventType.LOST_PROGRESS: 12,
    events.EventType.JIT_COMPILE: 13,
    events.EventType.DATA_LOADING: 14,
    events.EventType.CHECKPOINT_SAVE: 15,
    events.EventType.CUSTOM: 16,
}
_DEFAULT_Z_ORDER = 50
_MID_TIER_SUBEVENTS: frozenset[events.EventType] = frozenset({
    events.EventType.ELASTIC_REINIT,
    events.EventType.TRAINING_PREP,
    events.EventType.ELASTIC_SCALE_UP,
    events.EventType.ELASTIC_SLICE_DOWN,
})
_OVERVIEW_ROW_ORDER: tuple[str, ...] = (
    'Stepping',
    'Startup / Recovery',
    'Interruption',
)

# Bar tier styles: (bar_width, corner_radius, border_color, border_width).
_WASTED_PROGRESS_BAR_STYLE = (0.68, 6, 'rgba(217, 119, 6, 0.4)', 1.2)
_STEP_BLOCK_BAR_STYLE = (0.68, 6, 'rgba(5, 150, 105, 0.4)', 1.2)
_CONTAINER_BAR_STYLE = (0.68, 6, 'rgba(15, 23, 42, 0.14)', 1.0)
_MID_TIER_BAR_STYLE = (0.48, 4, styles.COLOR_WHITE, 1.4)
_CHECKPOINT_SAVE_BAR_STYLE = (0.48, 3, styles.COLOR_WHITE, 1.6)
_SUBEVENT_BAR_STYLE = (0.42, 3, styles.COLOR_WHITE, 1.4)

# Overview figure geometry in pixels. The Gantt rows, legend, range selector,
# range slider and title keep the sizes and offsets they had before the panels
# below the rows were added (a 465px figure with 150px top and 45px bottom).
# The top margin fits two rows of legend; static/fit_legend.js makes room for
# more.
_OVERVIEW_TOP_PX = 150
_OVERVIEW_BOTTOM_PX = 45
_OVERVIEW_GANTT_PX = 270
_OVERVIEW_STEP_TIME_PX = 150
_OVERVIEW_SLICES_PX = 115
_OVERVIEW_PANEL_GAP_PX = 36
_OVERVIEW_LEGEND_GAP_PX = 65
_OVERVIEW_RANGESELECTOR_GAP_PX = 8
_OVERVIEW_RANGESLIDER_PX = 19
_OVERVIEW_TITLE_TOP_PX = 14
_OVERVIEW_MARGIN_L_PX = 135
_OVERVIEW_MARGIN_R_PX = 25
# Per-run timeline geometry in pixels: a 100px plot, with the "Event Type"
# legend 15px above it and the title 12px below the top of the figure.
_RUN_TOP_PX = 95
_RUN_BOTTOM_PX = 45
_RUN_PLOT_PX = 100
_RUN_LEGEND_GAP_PX = 15
_RUN_TITLE_TOP_PX = 12
_RUN_MARGIN_L_PX = 115
_RUN_MARGIN_R_PX = 25
# When the "Event Type" legend of the overview or of a run's timeline wraps
# into more rows than the top margin fits, static/fit_legend.js makes the
# margin and the figure taller, so that the legend stays at least this far
# below the title.
_FIT_LEGEND_TITLE_GAP_PX = 8
_SUBEVENT_MIN_VIS_FRACTION = 0.004
_CONTAINER_MIN_VIS_S = 0.05

# Step-time panel: steps slower than thresholds.SLOW_STEP_FACTOR times their
# expected step time are slow, and the y-axis stops at max(2.5 x baseline,
# 1.1 x p95) so a few very slow steps do not flatten the rest.
_STEP_TIME_RANGE_FACTOR = 2.5
_STEP_TIME_RANGE_PERCENTILE = 0.95
_STEP_TIME_HEADROOM_FACTOR = 1.1
_STEP_MARKER_SIZE_CLIPPED = 7
_STEP_MARKER_SIZE_SLOW = 5.5
_STEP_MARKER_SIZE_NORMAL = 3.5
_STEP_LINE_COLOR = '#0284c7'
# Slow steps during a checkpoint save or a JIT compile overhead segment get the
# Gantt color of that sub-event; only the other slow steps are red.
_SLOW_STEP_COLOR = '#e11d48'
_CKPT_STEP_COLOR = styles.EVENT_STYLE_MAP[
    events.EventType.CHECKPOINT_SAVE
].color
_JIT_STEP_COLOR = styles.EVENT_STYLE_MAP[events.EventType.JIT_COMPILE].color
_BASELINE_COLOR = styles.COLOR_TEXT_SECONDARY
_BASELINE_BAND_COLOR = 'rgba(16, 185, 129, 0.10)'

# Elastic-slices panel.
_SLICES_Y_HEADROOM_FACTOR = 1.15
_SLICES_INT_TICK_MAX = 8
_ACTIVE_SLICE_FILL_COLOR = 'rgba(5, 150, 105, 0.12)'
_SLICE_COLORS: dict[str, str] = {
    'active': '#059669',
    'available': '#2563eb',
    'total': styles.COLOR_TEXT_SUBTLE,
}

# Recovery breakdown bar chart geometry.
_BREAKDOWN_BAR_WIDTH = 0.64
_BREAKDOWN_TRACK_BG_FACTOR = 1.02
_BREAKDOWN_TRACK_MAX_FACTOR = 1.32
_BREAKDOWN_HEIGHT_PX = 365
_BREAKDOWN_MARGIN_T_PX = 48
_BREAKDOWN_MARGIN_B_PX = 42
_BREAKDOWN_MARGIN_L_PX = 270
_BREAKDOWN_MARGIN_R_PX = 110


def run_label(run_idx: int) -> str:
  """Returns 'Startup' for the first run, else 'Recovery #<run_idx>'."""
  return 'Startup' if run_idx == 0 else f'Recovery #{run_idx}'


def _style_tier_for_kind(
    kind: Optional[events.EventType],
) -> tuple[float, int, str, float]:
  """Returns (bar_width, cornerradius, border_color, border_width)."""
  if kind is None or kind in _OVERVIEW_KIND_LABELS:
    if kind == events.EventType.WASTED_PROGRESS:
      return _WASTED_PROGRESS_BAR_STYLE
    if kind == events.EventType.STEP_BLOCK:
      return _STEP_BLOCK_BAR_STYLE
    return _CONTAINER_BAR_STYLE
  if kind in _MID_TIER_SUBEVENTS:
    return _MID_TIER_BAR_STYLE
  if kind == events.EventType.CHECKPOINT_SAVE:
    return _CHECKPOINT_SAVE_BAR_STYLE
  return _SUBEVENT_BAR_STYLE


def _fix_legend(
    fig: go.Figure,
    kind_label_map: Optional[dict[events.EventType, str]] = None,
) -> None:
  """Deduplicates figure legend and applies nested bar styling."""
  seen: set[events.EventType] = set()
  for trace in fig.data:
    trace_color = getattr(trace.marker, 'color', None)
    matched = next(
        (
            k
            for k, s in styles.EVENT_STYLE_MAP.items()
            if s.color == trace_color
        ),
        None,
    )
    bar_w, radius, b_color, b_width = _style_tier_for_kind(matched)
    trace.width = bar_w
    trace.marker.cornerradius = radius
    trace.marker.line = dict(color=b_color, width=b_width)

    label = (
        kind_label_map[matched]
        if (kind_label_map and matched and matched in kind_label_map)
        else (styles.EVENT_STYLE_MAP[matched].row_label if matched else None)
    )
    if matched and matched not in seen and label:
      trace.name = label
      trace.showlegend = True
      seen.add(matched)
    else:
      trace.showlegend = False


def _add_topmost_hover_layer(fig: go.Figure, df: pd.DataFrame) -> None:
  """Makes the hover tooltip match the bar that is visually on top.

  With overlaid bars, plotly picks the hovered bar with a heuristic that
  favours bars whose end is close to the cursor, so a wide container bar
  (e.g. Wasted Progress) can win over the sub-event drawn on top of it (e.g.
  Checkpoint Save or Lost Progress). To make hover deterministic, all drawn
  bars are made non-hoverable and a transparent hover-only layer is added.
  The layer is cut at every bar boundary, so at any time point all candidate
  hover bars share the same extent and plotly only discriminates on bar
  thickness: the thinnest bar under the cursor wins. For each elementary
  interval it holds the topmost bar plus every lower bar that is thicker than
  all bars above it (reachable only by hovering its visible outer edge).

  Args:
    fig: Figure built by px.timeline from `df`, after `_fix_legend`.
    df: Records with Task, Start, Finish, Color, Hover and ZOrder columns, in
      draw order.
  """
  color_to_kind = {s.color: k for k, s in styles.EVENT_STYLE_MAP.items()}
  fig.update_traces(hoverinfo='skip', hovertemplate=None)

  ys, bases, durs_ms, widths, hovers = [], [], [], [], []
  for task, grp in df.groupby('Task', sort=False):
    bars = [
        (
            r.Start,
            r.Finish,
            r.ZOrder,
            draw_idx,
            _style_tier_for_kind(color_to_kind.get(r.Color))[0],
            r.Hover,
        )
        for draw_idx, r in enumerate(grp.itertuples(index=False))
        if r.Finish > r.Start
    ]
    bounds = sorted({b[0] for b in bars} | {b[1] for b in bars})
    for iv_start, iv_end in zip(bounds, bounds[1:]):
      covering = [b for b in bars if b[0] <= iv_start and b[1] >= iv_end]
      # Topmost first: higher z-order, then later in draw order.
      covering.sort(key=lambda b: (b[2], b[3]), reverse=True)
      max_width = 0.0
      for _, _, _, _, width, hover in covering:
        if width > max_width + 1e-9:
          ys.append(task)
          bases.append(iv_start)
          durs_ms.append((iv_end - iv_start).total_seconds() * 1000.0)
          widths.append(width)
          hovers.append(hover)
          max_width = width

  if not ys:
    return
  fig.add_trace(
      go.Bar(
          y=ys,
          base=bases,
          x=durs_ms,
          width=widths,
          orientation='h',
          marker=dict(color='rgba(0,0,0,0)', line=dict(width=0)),
          customdata=hovers,
          hovertemplate='%{customdata}<extra></extra>',
          showlegend=False,
          name='',
      )
  )


def _hover(
    seg: builder.Segment, extra_lines: str = '', title_override: str = ''
) -> str:
  header = title_override or seg.label
  lbl = styles.COLOR_BORDER
  return (
      f'<b>{header}</b><br><span style="color:{lbl}">Start:</span>   '
      f' {formatting.fmt_dt(seg.start)}<br><span'
      f' style="color:{lbl}">End:</span>     '
      f' {formatting.fmt_dt(seg.end)}<br><span'
      f' style="color:{lbl}">Duration:</span>'
      f' <b>{formatting.fmt_duration(seg.duration_s)}</b>'
      f' ({seg.duration_s:.1f}s)'
      + extra_lines
  )


def _get_sub_event_details(
    overview_seg: builder.Segment,
    all_segments: list[builder.Segment],
    rec_stats: Optional[metrics.RecoverySummaryStats] = None,
) -> str:
  """Builds segment-specific hover details for Workload Overview bars."""
  lines = []
  if 'step_range' in overview_seg.meta:
    s0, s1 = overview_seg.meta['step_range']
    count = int(overview_seg.meta.get('count') or (s1 - s0 + 1))
    lines.append(f'Steps: {s0}\u2013{s1} ({count} steps)')
    if count > 0 and overview_seg.duration_s > 0:
      lines.append(
          f'Avg step time: {overview_seg.duration_s / count:.2f}s/step'
      )

  if overview_seg.kind == events.EventType.INTERRUPTION:
    lines.append('<b>Detection, Teardown, Infra Recovery</b>')
    if (
        'last_step' in overview_seg.meta
        and overview_seg.meta['last_step'] is not None
    ):
      lines.append(
          f'Last step before disruption: {overview_seg.meta["last_step"]}'
      )
    if rec_stats and rec_stats.incidents:
      target_inc = next(
          (
              inc
              for inc in rec_stats.incidents
              if inc.incident_idx == overview_seg.run_idx + 1
          ),
          None,
      )
      if target_inc is not None and target_inc.rolled_back_steps > 0:
        lines.append(
            'Lost progress on restart:'
            f' {target_inc.rolled_back_steps} repeated steps'
            f' ({formatting.fmt_duration(target_inc.lost_progress_s)})'
        )
    return ('<br>' + '<br>'.join(lines)) if lines else ''

  if overview_seg.kind == events.EventType.STARTUP:
    sub_segs = []
    for s in all_segments:
      if s.kind in _OVERVIEW_KIND_LABELS:
        continue
      if s.run_idx != overview_seg.run_idx:
        continue
      if s.kind in _OVERVIEW_STARTUP_SUBEVENTS:
        if max(s.start, overview_seg.start) < min(s.end, overview_seg.end):
          sub_segs.append(s)

    if sub_segs:
      grouped = collections.defaultdict(float)
      for s in sub_segs:
        grouped[s.label] += s.duration_s

      lines.append('<br><b>Recorded Sub-events:</b>')
      for label, dur in sorted(
          grouped.items(), key=lambda x: x[1], reverse=True
      ):
        lines.append(f'- {label}: {formatting.fmt_duration(dur)}')

  return ('<br>' + '<br>'.join(lines)) if lines else ''


def _stepping_runs(
    steps: list[tuple[int, float]],
    segments: list[builder.Segment],
) -> list[tuple[int, list[step_times.StepDelta]]]:
  """Returns the step times of every run as (run_idx, deltas), in time order.

  Only steps inside a run's stepping window count, so the gap from the last
  step before an interruption to the first step after it is not a step time.
  Runs without two consecutive steps are left out.

  Args:
    steps: (step number, start time) pairs, by time.
    segments: The workload timeline, see builder.build_timeline.
  """
  runs = []
  for run_idx, (lo, hi) in sorted(
      metrics.stepping_windows(segments).items(), key=lambda item: item[1]
  ):
    # The window starts at the run's first step and ends after its last one.
    deltas = step_times.consecutive_step_deltas(
        [p for p in steps if lo <= p[1] < hi]
    )
    if deltas:
      runs.append((run_idx, deltas))
  return runs


def _panel_legend(fig: go.Figure, text: str, yaxis: str) -> None:
  """Adds a small legend right above the top-right corner of a panel.

  It sits in the gap above the panel (_OVERVIEW_PANEL_GAP_PX), so it does not
  cover the panel's points.

  Args:
    fig: The overview figure.
    text: The legend, one line of HTML.
    yaxis: The panel's y-axis id, e.g. 'y2'.
  """
  fig.add_annotation(
      text=text,
      xref='x domain',
      x=1,
      xanchor='right',
      yref=f'{yaxis} domain',
      y=1,
      yanchor='bottom',
      yshift=2,
      showarrow=False,
      align='right',
      font=dict(size=10.5, color=styles.COLOR_TEXT_SECONDARY),
      bgcolor=_COLOR_PANEL_LEGEND_BG,
      bordercolor=styles.COLOR_GRID,
      borderwidth=1,
      borderpad=3,
  )


def _panel_yaxis(title: str, y_max: float) -> dict[str, Any]:
  """Layout shared by the y-axes of the panels below the Gantt rows."""
  return dict(
      title=dict(
          text=title, font=dict(size=11, color=styles.COLOR_TEXT_MUTED),
          standoff=8,
      ),
      range=[0, y_max],
      fixedrange=True,
      anchor='x',
      tickfont=dict(size=10.5, color=styles.COLOR_TEXT_MUTED),
      showgrid=True,
      gridcolor=styles.COLOR_GRID,
      zeroline=False,
      linecolor=styles.COLOR_BORDER,
  )


def _add_step_time_panel(
    fig: go.Figure,
    runs: list[tuple[int, list[step_times.StepDelta]]],
    baseline: step_times.Baseline,
    yaxis: str,
    checkpoint_saves: Sequence[tuple[float, float]] = (),
    jit_compiles: Sequence[tuple[float, float]] = (),
) -> dict[str, Any]:
  """Adds the step time vs. baseline panel; returns its y-axis layout.

  One point per step (x = step start, y = time to the next step), with a gap
  between runs. A step is slow when it takes more than
  thresholds.SLOW_STEP_FACTOR times its expected time (see
  step_times.Baseline): the baseline, or for a step with fewer active elastic
  slices the step time measured with them, drawn as a dotted line with the
  normal range band raised or lowered to match. A step with fewer active slices
  but no expected time (too few steps ran with them) is never slow. Slow steps
  during a checkpoint save or a JIT compile overhead segment get its Gantt
  color and a diamond or a square; the other slow steps are red. Steps above
  the chart range are drawn at the top as triangles.

  Args:
    fig: The overview figure.
    runs: The step times of every run, see _stepping_runs; not empty.
    baseline: The workload's baseline; its step time is > 0.
    yaxis: The trace y-axis id, e.g. 'y2'.
    checkpoint_saves: (start, end) of every checkpoint save.
    jit_compiles: (start, end) of every JIT compile overhead segment.

  Returns:
    The layout of the panel's y-axis.
  """
  baseline_s = baseline.step_time_s
  all_deltas = [d for _, deltas in runs for d in deltas]
  slices = [baseline.slices(d.start, d.end) for d in all_deltas]
  expected_times = [baseline.expected_s(d.start, d.end) for d in all_deltas]
  ckpts = step_times.overlapping(checkpoint_saves, all_deltas)
  jits = step_times.overlapping(jit_compiles, all_deltas)
  times = sorted(d.delta_s for d in all_deltas)
  p95 = times[int(_STEP_TIME_RANGE_PERCENTILE * (len(times) - 1))]
  slow_from = thresholds.SLOW_STEP_FACTOR * baseline_s
  max_expected = max((t for t in expected_times if t), default=0.0)
  y_max = max(
      _STEP_TIME_RANGE_FACTOR * baseline_s,
      _STEP_TIME_HEADROOM_FACTOR * p95,
      # Keeps the raised band of the steps with fewer active slices in range.
      _STEP_TIME_HEADROOM_FACTOR * thresholds.SLOW_STEP_FACTOR * max_expected,
  )

  xs, ys, colors, symbols, sizes, hovers = [], [], [], [], [], []
  # Consecutive steps of a run with the same fewer active slices and an
  # expected time, as [start, end, expected time].
  stretches: list[list[float]] = []
  slow_kinds = set()
  i = 0
  for run_idx, deltas in runs:
    if xs:
      # Breaks the line between runs.
      xs.append(None)
      ys.append(None)
      colors.append(_STEP_LINE_COLOR)
      symbols.append('circle')
      sizes.append(0)
      hovers.append('')
    prev_slices = None
    for d in deltas:
      counts, expected = slices[i], expected_times[i]
      ckpt, jit = ckpts[i], jits[i]
      i += 1
      fewer = counts is not None and counts[0] < counts[1]
      if not fewer:
        vs = f'{d.delta_s / baseline_s:.2f}\u00d7 baseline ({baseline_s:.2f}s)'
      elif expected is None:
        vs = (
            f'{counts[0]} of {counts[1]} slices active: no expected time'
            f' (fewer than {thresholds.MIN_STEPS_FOR_EXPECTED} steps with them)'
        )
      else:
        if counts == prev_slices:
          stretches[-1][1] = d.end
        else:
          stretches.append([d.start, d.end, expected])
        vs = (
            f'{d.delta_s / expected:.2f}\u00d7 expected ({expected:.2f}s: lower'
            f' median of the steps with {counts[0]} of {counts[1]} slices'
            ' active)'
        )
      prev_slices = counts if fewer and expected is not None else None

      slow = (
          expected is not None
          and d.delta_s > thresholds.SLOW_STEP_FACTOR * expected
      )
      color, symbol, why = _STEP_LINE_COLOR, 'circle', ''
      if slow:
        reasons = []
        if ckpt:
          reasons.append(
              'checkpoint save'
              f' ({formatting.fmt_duration(ckpt[1] - ckpt[0])}) during the'
              ' step'
          )
        if jit:
          reasons.append('JIT compile overhead after the (re)start')
        if ckpt:
          kind, color, symbol = 'ckpt', _CKPT_STEP_COLOR, 'diamond'
        elif jit:
          kind, color, symbol = 'jit', _JIT_STEP_COLOR, 'square'
        else:
          kind, color = 'other', _SLOW_STEP_COLOR
          reasons.append('no checkpoint save or JIT compile in the step')
        slow_kinds.add(kind)
        why = f'<br><i>Slow: {"; ".join(reasons)}</i>'
      clipped = d.delta_s > y_max
      note = '<br><i>Off the chart; drawn at the top</i>' if clipped else ''
      xs.append(formatting.to_dt(d.start))
      ys.append(min(d.delta_s, y_max))
      colors.append(color)
      symbols.append('triangle-up' if clipped else symbol)
      if clipped:
        marker_size = _STEP_MARKER_SIZE_CLIPPED
      elif slow:
        marker_size = _STEP_MARKER_SIZE_SLOW
      else:
        marker_size = _STEP_MARKER_SIZE_NORMAL
      sizes.append(marker_size)
      hovers.append(
          f'<b>Step {d.step} \u2192 {d.step + 1}</b><br>'
          f'<span style="color:{styles.COLOR_BORDER}">Step time:</span>'
          f' <b>{d.delta_s:.2f}s</b> \u00b7 {vs}{why}{note}'
          f'<br><span style="color:{styles.COLOR_BORDER}">Start:</span>'
          f' {formatting.fmt_dt(d.start)}'
          f'<br>Run {run_idx + 1} \u2014 {run_label(run_idx)}'
      )

  # Normal range band, across the whole panel width.
  fig.add_shape(
      type='rect',
      xref='x domain',
      x0=0,
      x1=1,
      yref=yaxis,
      y0=0,
      y1=slow_from,
      fillcolor=_BASELINE_BAND_COLOR,
      line=dict(width=0),
      layer='below',
  )
  # While fewer slices are active, the band goes up or down to the expected
  # step time; lowering it paints the plot background over the band.
  for start, end, expected in stretches:
    fig.add_shape(
        type='rect',
        xref='x',
        x0=formatting.to_dt(start),
        x1=formatting.to_dt(end),
        yref=yaxis,
        y0=slow_from,
        y1=thresholds.SLOW_STEP_FACTOR * expected,
        fillcolor=(
            _BASELINE_BAND_COLOR
            if expected > baseline_s
            else styles.COLOR_PLOT_BG
        ),
        line=dict(width=0),
        layer='below',
    )
  # Baseline line, across the whole panel width.
  fig.add_shape(
      type='line',
      xref='x domain',
      x0=0,
      x1=1,
      yref=yaxis,
      y0=baseline_s,
      y1=baseline_s,
      line=dict(color=_BASELINE_COLOR, width=1.2, dash='dash'),
      layer='below',
  )
  if stretches:
    # The expected step time while fewer slices are active.
    ex, ey = [], []
    for start, end, expected in stretches:
      ex += [formatting.to_dt(start), formatting.to_dt(end), None]
      ey += [expected, expected, None]
    fig.add_trace(
        go.Scatter(
            x=ex,
            y=ey,
            mode='lines',
            line=dict(color=_BASELINE_COLOR, width=1.2, dash='dot'),
            hoverinfo='skip',
            yaxis=yaxis,
            name='Expected step time',
            showlegend=False,
        )
    )
  fig.add_trace(
      go.Scatter(
          x=xs,
          y=ys,
          mode='lines+markers',
          line=dict(color=_STEP_LINE_COLOR, width=1.1),
          marker=dict(
              color=colors, symbol=symbols, size=sizes, line=dict(width=0)
          ),
          customdata=hovers,
          hovertemplate='%{customdata}<extra></extra>',
          yaxis=yaxis,
          name='Step time',
          showlegend=False,
      )
  )

  vs_label = 'expected' if stretches else 'baseline'
  threshold = f'> {thresholds.SLOW_STEP_FACTOR:.2f}\u00d7 {vs_label}'
  kinds = [
      f'<span style="color:{color}">{glyph} {label}</span>'
      for kind, color, glyph, label in (
          ('ckpt', _CKPT_STEP_COLOR, '\u25c6', 'checkpoint save'),
          ('jit', _JIT_STEP_COLOR, '\u25a0', 'JIT compile'),
      )
      if kind in slow_kinds
  ]
  if kinds:
    kinds.append(f'<span style="color:{_SLOW_STEP_COLOR}">\u25cf other</span>')
    slow_legend = f'Slow ({threshold}): ' + '\u00a0\u00a0'.join(kinds)
  else:
    slow_legend = (
        f'<span style="color:{_SLOW_STEP_COLOR}">\u25cf {threshold}</span>'
    )
  legend = [
      f'<span style="color:{_STEP_LINE_COLOR}">\u25cf Step time</span>',
      slow_legend,
      (
          f'<span style="color:{_BASELINE_COLOR}">\u254c Baseline'
          f' {baseline_s:.2f}s</span>'
      ),
  ]
  if stretches:
    legend.append(
        f'<span style="color:{_BASELINE_COLOR}">\u2504 Expected with fewer'
        ' slices</span>'
    )
  _panel_legend(fig, '\u00a0\u00a0\u00a0'.join(legend), yaxis)
  return dict(_panel_yaxis('Step time (s)', y_max), ticksuffix='s')


def _add_slices_panel(
    fig: go.Figure,
    slice_counts: list[tuple[float, int, int, int]],
    timeline_end: float,
    yaxis: str,
) -> dict[str, Any]:
  """Adds the elastic slice counts panel; returns its y-axis layout.

  Step lines of the total, available and active slice counts; each count
  holds until the next report, the last one until the end of the timeline.
  Hovering an interval shows its counts and when it started and ended.

  Args:
    fig: The overview figure.
    slice_counts: (timestamp, active, available, total) reports, by time.
    timeline_end: The end of the timeline, Unix seconds.
    yaxis: The trace y-axis id, e.g. 'y3'.

  Returns:
    The layout of the panel's y-axis.
  """
  bounds = [c[0] for c in slice_counts]
  bounds.append(max(timeline_end, bounds[-1]))
  xs = [formatting.to_dt(t) for t in bounds]
  max_count = max(max(c[1:]) for c in slice_counts)
  y_max = max(max_count, 1) * _SLICES_Y_HEADROOM_FACTOR

  # (name, column of slice_counts, color, line style, fill); active is drawn
  # last, on top of the others.
  for name, col, color, line, fill in (
      ('Total slices', 3, 'total', dict(width=1.4, dash='dot'), None),
      ('Available slices', 2, 'available', dict(width=1.6), None),
      (
          'Active slices',
          1,
          'active',
          dict(width=2),
          _ACTIVE_SLICE_FILL_COLOR,
      ),
  ):
    ys = [c[col] for c in slice_counts]
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys + ys[-1:],  # The last count holds until the timeline end.
            name=name,
            mode='lines',
            line_shape='hv',
            line=dict(color=_SLICE_COLORS[color], **line),
            fill='tozeroy' if fill else None,
            fillcolor=fill,
            yaxis=yaxis,
            hoverinfo='skip',
            showlegend=False,
        )
    )

  # Hover layer: a transparent bar per interval between two reports, so the
  # counts show wherever the cursor is in the panel.
  starts, widths_ms, hovers = [], [], []
  lbl = styles.COLOR_BORDER
  for (t0, active, avail, total), t1 in zip(slice_counts, bounds[1:]):
    if t1 <= t0:
      continue
    share = f' ({active / total * 100:.0f}% active)' if total > 0 else ''
    latest = ' \u00b7 latest report' if t1 == bounds[-1] else ''
    starts.append(formatting.to_dt(t0))
    widths_ms.append((t1 - t0) * 1000.0)
    hovers.append(
        '<b>Elastic slices</b><br>'
        f'<span style="color:{lbl}">Active:</span> <b>{active}</b> \u00b7'
        f' <span style="color:{lbl}">Available:</span> {avail} \u00b7'
        f' <span style="color:{lbl}">Total:</span> {total}{share}'
        f'<br><span style="color:{lbl}">From:</span> {formatting.fmt_dt(t0)}'
        f'<br><span style="color:{lbl}">Until:</span> {formatting.fmt_dt(t1)}'
        f' ({formatting.fmt_duration(t1 - t0)}){latest}'
    )
  if starts:
    fig.add_trace(
        go.Bar(
            x=starts,
            y=[y_max] * len(starts),
            width=widths_ms,
            offset=0,
            marker=dict(color='rgba(0,0,0,0)', line=dict(width=0)),
            customdata=hovers,
            hovertemplate='%{customdata}<extra></extra>',
            yaxis=yaxis,
            showlegend=False,
            name='',
        )
    )
  _panel_legend(
      fig,
      '\u00a0\u00a0\u00a0'.join(
          f'<span style="color:{_SLICE_COLORS[key]}">{glyph} {label}</span>'
          for key, glyph, label in (
              ('active', '\u25ac', 'Active'),
              ('available', '\u25ac', 'Available'),
              ('total', '\u2504', 'Total'),
          )
      ),
      yaxis,
  )
  layout = _panel_yaxis('Slices', y_max)
  if max_count <= _SLICES_INT_TICK_MAX:
    layout.update(tick0=0, dtick=1)
  return layout


class _Panel(NamedTuple):
  """A panel drawn below the Gantt rows of the overview figure."""

  name: str  # Listed in layout.meta['panels'].
  yaxis: str  # The y-axis id of its traces, e.g. 'y2'.
  height_px: int
  yaxis_layout: dict[str, Any]


def build_overview_figure(
    segments: list[builder.Segment],
    workload_id: str,
    entries: Optional[Union[list[dict[str, Any]], pd.DataFrame]] = None,
    rec_stats: Optional[metrics.RecoverySummaryStats] = None,
    parsed: Optional[event_parser.ParsedLogs] = None,
) -> go.Figure:
  """Builds the overview figure: the run timeline plus workload-level panels.

  Below the Gantt rows (Stepping, Startup / Recovery, Interruption), on the
  same x-axis, come the step time vs. baseline panel (when two consecutive
  steps exist) and the elastic slice counts panel (when the log has
  elastic_slice_counts, which McJAX and non-elastic workloads do not log).
  `layout.meta['panels']` lists the drawn panels.

  Args:
    segments: The workload timeline, see builder.build_timeline.
    workload_id: Shown in the title.
    entries: Goodput log payloads, or a DataFrame of LogRecords; the source of
      `rec_stats` and `parsed` when those are not given.
    rec_stats: Recovery stats for the hover texts.
    parsed: Parsed log entries for the panels.

  Returns:
    The figure.
  """
  overview_segs = [s for s in segments if s.kind in _OVERVIEW_KIND_LABELS]
  if not overview_segs:
    fig = go.Figure()
    fig.update_layout(title=f'No data for {workload_id}')
    return fig

  if rec_stats is None and entries is not None:
    rec_stats = metrics.extract_recovery_incidents(entries, segments)
  if parsed is None and entries is not None:
    parsed = event_parser.parse_entries(metrics.to_raw_entries(entries))

  records = []
  startup_windows = [
      (s.run_idx, s.start, s.end, s)
      for s in overview_segs
      if s.kind == events.EventType.STARTUP
  ]
  stepping_windows = [
      (s.run_idx, s.start, s.end, s)
      for s in overview_segs
      if s.kind in (
          events.EventType.STEP_BLOCK,
          events.EventType.WASTED_PROGRESS,
      )
  ]

  # 1. Holding base segments first (bottom of the overlay z-order)
  for seg in sorted(
      overview_segs, key=lambda s: _Z_ORDER_PRIORITY.get(s.kind, 0)
  ):
    style = styles.EVENT_STYLE_MAP.get(seg.kind)
    sub_details = _get_sub_event_details(seg, segments, rec_stats=rec_stats)
    run_desc = f'<br>Run: {seg.run_idx + 1} \u2014 {run_label(seg.run_idx)}'
    records.append({
        'Task': _OVERVIEW_KIND_LABELS[seg.kind],
        'Start': formatting.to_dt(seg.start),
        'Finish': formatting.to_dt(seg.end),
        'Color': style.color if style else styles.FALLBACK_EVENT_COLOR,
        'Hover': _hover(seg, f'{run_desc}{sub_details}'),
        'ZOrder': _Z_ORDER_PRIORITY.get(seg.kind, 0),
    })

  # 2. Sub-events overlaid onto 'Startup / Recovery' and 'Stepping' rows
  sub_candidates = [s for s in segments if s.kind not in _OVERVIEW_KIND_LABELS]
  sub_candidates.sort(
      key=lambda s: (
          _Z_ORDER_PRIORITY.get(s.kind, _DEFAULT_Z_ORDER),
          -s.duration_s,
      )
  )

  def _find_window(s, windows, require_overlap):
    return next(
        (
            parent_seg
            for r_idx, st, ed, parent_seg in windows
            if r_idx == s.run_idx
            and (not require_overlap or max(s.start, st) < min(s.end, ed))
        ),
        None,
    )

  for s in sub_candidates:
    style = styles.EVENT_STYLE_MAP.get(s.kind)
    run_desc = f'<br>Run: {s.run_idx + 1} \u2014 {run_label(s.run_idx)}'

    # Prefer the row whose window the sub-event overlaps in time (custom
    # events can occur during both startup and stepping).
    matching_startup = (
        _find_window(s, startup_windows, require_overlap=True)
        if s.kind in _OVERVIEW_STARTUP_SUBEVENTS
        else None
    )
    matching_step = (
        _find_window(s, stepping_windows, require_overlap=True)
        if s.kind in _OVERVIEW_STEPPING_SUBEVENTS and matching_startup is None
        else None
    )
    if matching_startup is None and matching_step is None:
      # Skip fallback for DATA_LOADING so that per-step data loading during
      # stepping does not land on the 'Startup / Recovery' row.
      if (
          s.kind != events.EventType.DATA_LOADING
          and s.kind in _OVERVIEW_STARTUP_SUBEVENTS
      ):
        matching_startup = _find_window(
            s, startup_windows, require_overlap=False
        )
      if matching_startup is None and s.kind in _OVERVIEW_STEPPING_SUBEVENTS:
        matching_step = _find_window(s, stepping_windows, require_overlap=False)

    if matching_startup is not None:
      pct_of_startup = (
          (s.duration_s / matching_startup.duration_s * 100.0)
          if matching_startup.duration_s > 0
          else 0.0
      )
      sub_extra = (
          f'{run_desc}<br>Share of {run_label(s.run_idx)}:'
          f' {pct_of_startup:.1f}% ({formatting.fmt_duration(s.duration_s)} /'
          f' {formatting.fmt_duration(matching_startup.duration_s)})'
      )
      records.append({
          'Task': 'Startup / Recovery',
          'Start': formatting.to_dt(s.start),
          'Finish': formatting.to_dt(s.end),
          'Color': style.color if style else styles.FALLBACK_EVENT_COLOR,
          'Hover': _hover(s, sub_extra),
          'ZOrder': _Z_ORDER_PRIORITY.get(s.kind, _DEFAULT_Z_ORDER),
      })
    elif matching_step is not None:
      sub_extra = run_desc
      # Productive Steps and Lost Progress are parts of their container, so
      # their hover does not repeat it.
      if s.kind not in (
          events.EventType.PRODUCTIVE_STEPS,
          events.EventType.LOST_PROGRESS,
      ):
        sub_extra += f'<br>Occurs during: {matching_step.label}'
      records.append({
          'Task': 'Stepping',
          'Start': formatting.to_dt(s.start),
          'Finish': formatting.to_dt(s.end),
          'Color': style.color if style else styles.FALLBACK_EVENT_COLOR,
          'Hover': _hover(s, sub_extra),
          'ZOrder': _Z_ORDER_PRIORITY.get(s.kind, _DEFAULT_Z_ORDER),
      })

  df = pd.DataFrame(records)
  df = df.sort_values('ZOrder', kind='mergesort')
  row_order = [r for r in _OVERVIEW_ROW_ORDER if r in df['Task'].values]

  fig = px.timeline(
      df,
      x_start='Start',
      x_end='Finish',
      y='Task',
      color='Color',
      color_discrete_map={c: c for c in df['Color'].unique()},
      category_orders={'Task': row_order},
  )
  _fix_legend(fig)
  _add_topmost_hover_layer(fig, df)

  # Panels below the Gantt rows, top to bottom, each on its own y-axis of the
  # shared x-axis. They go after the hover layer above.
  panels: list[_Panel] = []
  if parsed is not None:
    step_runs = _stepping_runs(parsed.steps, segments)
    if step_runs:
      # With elastic slice counts, steps with fewer active slices are compared
      # with their expected time, not with the full-capacity baseline.
      baseline = step_times.Baseline(parsed.steps, parsed.elastic_slice_counts)
      layout = _add_step_time_panel(
          fig,
          step_runs,
          baseline,
          'y2',
          checkpoint_saves=parsed.checkpoint_save,
          jit_compiles=[
              (s.start, s.end)
              for s in segments
              if s.kind == events.EventType.JIT_COMPILE
          ],
      )
      panels.append(_Panel('step_time', 'y2', _OVERVIEW_STEP_TIME_PX, layout))
    if parsed.elastic_slice_counts:
      timeline_end = max(s.end for s in overview_segs)
      layout = _add_slices_panel(
          fig, parsed.elastic_slice_counts, timeline_end, 'y3'
      )
      panels.append(_Panel('slices', 'y3', _OVERVIEW_SLICES_PX, layout))

  heights = [_OVERVIEW_GANTT_PX] + [p.height_px for p in panels]
  plot_h = sum(heights) + _OVERVIEW_PANEL_GAP_PX * len(panels)
  domains = []
  top_px = plot_h
  for h in heights:
    domains.append([(top_px - h) / plot_h, top_px / plot_h])
    top_px -= h + _OVERVIEW_PANEL_GAP_PX
  height = _OVERVIEW_TOP_PX + plot_h + _OVERVIEW_BOTTOM_PX
  # The x-axis ticks go under the bottom panel.
  bottom_yaxis = panels[-1].yaxis if panels else 'y'

  fig.update_xaxes(
      title=dict(
          text='Time (UTC)', font=dict(size=12, color=styles.COLOR_TEXT_MUTED)
      ),
      tickfont=dict(size=11, color=styles.COLOR_TEXT_MUTED),
      gridcolor=styles.COLOR_GRID,
      griddash='dot',
      linecolor=styles.COLOR_BORDER,
      anchor=bottom_yaxis,
      rangeslider=dict(
          visible=True,
          thickness=_OVERVIEW_RANGESLIDER_PX / plot_h,
          bgcolor=styles.COLOR_TRACK_BG,
          bordercolor=styles.COLOR_BORDER,
          borderwidth=1,
      ),
      rangeselector=dict(
          x=0,
          xanchor='left',
          y=1 + _OVERVIEW_RANGESELECTOR_GAP_PX / plot_h,
          yanchor='bottom',
          bgcolor=styles.COLOR_TRACK_BG,
          activecolor=_COLOR_ACTIVE_BTN_BG,
          bordercolor=styles.COLOR_BORDER,
          borderwidth=1,
          font=dict(size=11, color=styles.COLOR_TEXT_SECONDARY),
          buttons=[
              dict(count=1, label='1h', step='hour', stepmode='backward'),
              dict(count=6, label='6h', step='hour', stepmode='backward'),
              dict(count=12, label='12h', step='hour', stepmode='backward'),
              dict(count=1, label='1d', step='day', stepmode='backward'),
              dict(step='all', label='All'),
          ],
      ),
  )
  yaxes = {
      'yaxis': dict(
          domain=domains[0],
          anchor='x',
          title=dict(text=''),
          autorange='reversed',
          fixedrange=True,
          tickfont=dict(size=12, color=styles.COLOR_TEXT_DARK),
          showgrid=True,
          gridcolor=styles.COLOR_GRID,
          linecolor=styles.COLOR_BORDER,
      )
  }
  for p, domain in zip(panels, domains[1:]):
    yaxes[p.yaxis.replace('y', 'yaxis')] = dict(p.yaxis_layout, domain=domain)
  fig.update_layout(
      font=dict(
          family=_TIMELINE_FONT_FAMILY,
          color=styles.COLOR_INK,
      ),
      title=dict(
          text=f'<b>Overview \u2014 {workload_id}</b>',
          y=1 - _OVERVIEW_TITLE_TOP_PX / height,
          x=0.0,
          xanchor='left',
          yanchor='top',
          font=dict(size=14, color=styles.COLOR_INK),
      ),
      barmode='overlay',
      legend_title=dict(
          text='<b>Event Type</b>',
          font=dict(size=11.5, color=styles.COLOR_TEXT_SECONDARY),
      ),
      legend=dict(
          orientation='h',
          yanchor='bottom',
          y=1 + _OVERVIEW_LEGEND_GAP_PX / plot_h,
          xanchor='left',
          x=0,
          bgcolor=_COLOR_LEGEND_BG,
          bordercolor=styles.COLOR_GRID,
          borderwidth=1,
          font=dict(size=11.5, color=styles.COLOR_TEXT_SECONDARY),
      ),
      hoverlabel=dict(
          bgcolor=styles.COLOR_INK,
          bordercolor=styles.COLOR_TEXT_SECONDARY,
          font=dict(
              family=_HOVER_FONT_FAMILY,
              size=12,
              color=styles.COLOR_PLOT_BG,
          ),
          align='left',
      ),
      margin=dict(
          t=_OVERVIEW_TOP_PX,
          b=_OVERVIEW_BOTTOM_PX,
          l=_OVERVIEW_MARGIN_L_PX,
          r=_OVERVIEW_MARGIN_R_PX,
      ),
      paper_bgcolor=styles.COLOR_WHITE,
      plot_bgcolor=styles.COLOR_PLOT_BG,
      height=height,
      meta=dict(
          panels=[p.name for p in panels],
          # Read by static/fit_legend.js.
          fit_legend=dict(
              min_top_px=_OVERVIEW_TOP_PX,
              title_top_px=_OVERVIEW_TITLE_TOP_PX,
              title_gap_px=_FIT_LEGEND_TITLE_GAP_PX,
          ),
      ),
      **yaxes,
  )
  return fig


def build_recovery_breakdown_figure(
    incident: metrics.RecoveryIncident,
    run_title: str,
) -> go.Figure:
  """Builds a Recovery Time Breakdown bar chart with Duration (s) on X-axis."""
  fig = go.Figure()

  labels_rev = []
  values_rev = []
  colors_rev = []
  border_colors_rev = []
  texts_rev = []
  hovers_rev = []

  # Add the 10 recovery sub-phases from top to bottom.
  lbl = styles.COLOR_BORDER
  for key in reversed(phases.RECOVERY_PHASE_ORDER):
    raw_lbl = phases.RECOVERY_PHASE_LABELS[key]
    val_s = float(incident.phases.get(key, 0.0))
    pct = (val_s / incident.mttr_s * 100.0) if incident.mttr_s > 0 else 0.0
    is_active = val_s > thresholds.ACTIVE_PHASE_MIN_S
    color = (
        styles.PHASE_COLORS.get(key, styles.COLOR_TEXT_SUBTLE)
        if is_active
        else styles.COLOR_GRID
    )
    b_color = (
        _BREAKDOWN_ACTIVE_BORDER_COLOR if is_active else styles.COLOR_BORDER
    )
    if is_active:
      styled_lbl = f'<b>{raw_lbl}</b>'
    else:
      styled_lbl = (
          f'<span style="color:{styles.COLOR_TEXT_INACTIVE}">{raw_lbl}</span>'
      )
    txt = (
        f' <b>{formatting.fmt_duration(val_s)}</b>'
        f' ({val_s:.1f}s \u2022 {pct:.1f}%)'
        if is_active
        else (
            f' <span style="color:{styles.COLOR_TEXT_INACTIVE}">0.0s'
            ' (0.0%)</span>'
        )
    )
    hover = (
        f'<b>{raw_lbl}</b><br><span style="color:{lbl}">Duration:</span>'
        f' <b>{formatting.fmt_duration(val_s)}</b> ({val_s:.2f}s)<br><span'
        f' style="color:{lbl}">Share of Incident MTTR:</span>'
        f' <b>{pct:.1f}%</b>'
    )
    if key == 'lost_progress' and incident.rolled_back_steps > 0:
      hover += (
          f'<br><span style="color:{lbl}">Repeated steps:</span>'
          f' <b>{incident.rolled_back_steps}</b>'
      )
    labels_rev.append(styled_lbl)
    values_rev.append(val_s)
    colors_rev.append(color)
    border_colors_rev.append(b_color)
    texts_rev.append(txt)
    hovers_rev.append(hover)

  max_val = max(values_rev) if values_rev else 1.0
  track_max = max(1.0, max_val * _BREAKDOWN_TRACK_MAX_FACTOR)

  # Subtle background track bars for visual alignment
  fig.add_trace(
      go.Bar(
          y=labels_rev,
          x=[max(0.5, max_val * _BREAKDOWN_TRACK_BG_FACTOR)] * len(labels_rev),
          base=0,
          orientation='h',
          width=_BREAKDOWN_BAR_WIDTH,
          marker=dict(
              color=styles.COLOR_TRACK_BG,
              cornerradius=4,
              line=dict(color=styles.COLOR_GRID, width=0.5),
          ),
          hoverinfo='skip',
          showlegend=False,
      )
  )

  fig.add_trace(
      go.Bar(
          y=labels_rev,
          x=values_rev,
          base=0,
          orientation='h',
          width=_BREAKDOWN_BAR_WIDTH,
          marker=dict(
              color=colors_rev,
              cornerradius=4,
              line=dict(color=border_colors_rev, width=1.0),
          ),
          text=texts_rev,
          textposition='outside',
          textfont=dict(size=11.5, color=styles.COLOR_TEXT_DARK),
          cliponaxis=False,
          customdata=hovers_rev,
          hovertemplate='%{customdata}<extra></extra>',
          showlegend=False,
      )
  )

  fig.update_xaxes(
      title=dict(
          text='Duration (seconds)',
          font=dict(size=12, color=styles.COLOR_TEXT_MUTED),
      ),
      tickfont=dict(size=11, color=styles.COLOR_TEXT_MUTED),
      range=[0, track_max],
      gridcolor=styles.COLOR_GRID,
      griddash='dot',
      zeroline=True,
      zerolinecolor=styles.COLOR_TEXT_INACTIVE,
      zerolinewidth=1.2,
  )
  fig.update_yaxes(
      title='',
      fixedrange=True,
      tickfont=dict(size=11.5, color=styles.COLOR_TEXT_DARK),
  )
  fig.update_layout(
      font=dict(
          family=_TIMELINE_FONT_FAMILY,
          color=styles.COLOR_INK,
      ),
      title=dict(
          text=(
              f'<b>{run_title} \u2014 Recovery Time Breakdown</b> <span'
              f' style="font-size:12px;color:{styles.COLOR_TEXT_MUTED};font-weight:normal">(Total'
              f' MTTR: {formatting.fmt_duration(incident.mttr_s)} /'
              f' {incident.mttr_s:.1f}s \u2022 Time to Recover:'
              f' {formatting.fmt_duration(incident.downtime_s + incident.phases.get("jit_compile_overhead", 0.0))}'
              ' \u2022 Lost Progress:'
              f' {formatting.fmt_duration(incident.lost_progress_s)})</span>'
          ),
          x=0.0,
          xanchor='left',
          font=dict(size=13.5, color=styles.COLOR_INK),
      ),
      barmode='overlay',
      hoverlabel=dict(
          bgcolor=styles.COLOR_INK,
          bordercolor=styles.COLOR_TEXT_SECONDARY,
          font=dict(
              family=_HOVER_FONT_FAMILY,
              size=12,
              color=styles.COLOR_PLOT_BG,
          ),
          align='left',
      ),
      paper_bgcolor=styles.COLOR_WHITE,
      plot_bgcolor=styles.COLOR_PLOT_BG,
      margin=dict(
          t=_BREAKDOWN_MARGIN_T_PX,
          b=_BREAKDOWN_MARGIN_B_PX,
          l=_BREAKDOWN_MARGIN_L_PX,
          r=_BREAKDOWN_MARGIN_R_PX,
      ),
      height=_BREAKDOWN_HEIGHT_PX,
  )
  return fig


def build_figure(segments: list[builder.Segment], title: str) -> go.Figure:
  """Builds a continuous bar chart for a run with wall-clock Time (UTC)."""
  if not segments:
    fig = go.Figure()
    fig.update_layout(title=f'No data - {title}')
    return fig

  run_start = min(s.start for s in segments)
  run_end = max(s.end for s in segments)
  total_span = max(1.0, run_end - run_start)

  # Sort segments so containers draw first and sub-events draw on top.
  sorted_segs = sorted(
      segments,
      key=lambda s: (
          _Z_ORDER_PRIORITY.get(s.kind, _DEFAULT_Z_ORDER),
          -s.duration_s,
          s.start,
      ),
  )

  # Containers partition the run; sub-events are capped at the end of the
  # container they sit in, and per-step Data Loading (inside a stepping
  # container) is not drawn.
  containers = sorted(
      (s for s in segments if s.kind in _OVERVIEW_KIND_LABELS),
      key=lambda s: s.start,
  )
  container_starts = [c.start for c in containers]

  def _container_of(seg: builder.Segment) -> Optional[builder.Segment]:
    i = bisect.bisect_right(container_starts, seg.start) - 1
    if i >= 0 and seg.start < containers[i].end + thresholds.TIME_EPSILON_S:
      return containers[i]
    return None

  per_run_legend_map = {events.EventType.INTERRUPTION: 'Infra Recovery'}

  records = []
  lbl = styles.COLOR_BORDER
  for seg in sorted_segs:
    style = styles.EVENT_STYLE_MAP.get(seg.kind)
    color = style.color if style else styles.FALLBACK_EVENT_COLOR
    is_interruption = seg.kind == events.EventType.INTERRUPTION
    display_title = 'Infra Recovery' if is_interruption else seg.label

    true_dur = max(0.0, seg.duration_s)
    # Ensure short sub-events remain clickable over wide holding bars.
    is_sub = seg.kind not in _OVERVIEW_KIND_LABELS
    vis_dur = (
        max(true_dur, total_span * _SUBEVENT_MIN_VIS_FRACTION)
        if is_sub
        else max(true_dur, _CONTAINER_MIN_VIS_S)
    )
    container = _container_of(seg) if is_sub else None
    if seg.kind == events.EventType.DATA_LOADING and (
        container is None or container.kind != events.EventType.STARTUP
    ):
      # Per-step data loading is asynchronous and fully overlapped with the
      # step, so it is not drawn (the overview skips it as well).
      continue

    extra = ''
    if is_interruption:
      extra += (
          f'<br><b style="color:{_COLOR_INTERRUPTION_ACCENT}">Detection,'
          ' Teardown, Infra Recovery</b>'
      )
    if 'step_range' in seg.meta:
      s0, s1 = seg.meta['step_range']
      cnt = int(seg.meta.get('count') or (s1 - s0 + 1))
      extra += (
          f'<br><span style="color:{lbl}">Steps:</span> <b>{s0}\u2013{s1}</b>'
          f' ({cnt} total)'
      )
      if cnt > 0 and true_dur > 0:
        extra += (
            f'<br><span style="color:{lbl}">Avg step time:</span>'
            f' <b>{true_dur / cnt:.2f}s/step</b>'
        )
    if 'last_step' in seg.meta and seg.meta['last_step'] is not None:
      extra += (
          f'<br><span style="color:{lbl}">Last step before disruption:</span>'
          f' {seg.meta["last_step"]}'
      )
    if 'custom_type' in seg.meta:
      extra += (
          f'<br><span style="color:{lbl}">Event type:</span>'
          f' {seg.meta["custom_type"]}'
      )

    finish_ts = seg.end
    if is_sub:
      finish_ts = min(run_end, seg.start + vis_dur)
      if container is not None:
        # Keep the visibility widening inside the container the sub-event
        # sits in so it never spills onto the next phase.
        finish_ts = min(finish_ts, max(container.end, seg.end))
    records.append({
        'Task': 'Run Timeline',
        'Start': formatting.to_dt(seg.start),
        'Finish': formatting.to_dt(finish_ts),
        'Color': color,
        'Hover': _hover(seg, extra, title_override=display_title),
        'ZOrder': _Z_ORDER_PRIORITY.get(seg.kind, _DEFAULT_Z_ORDER),
    })

  df = pd.DataFrame(records)
  df = df.sort_values('ZOrder', kind='mergesort')

  fig = px.timeline(
      df,
      x_start='Start',
      x_end='Finish',
      y='Task',
      color='Color',
      color_discrete_map={c: c for c in df['Color'].unique()},
      category_orders={'Task': ['Run Timeline']},
  )
  _fix_legend(
      fig,
      kind_label_map=per_run_legend_map,
  )
  _add_topmost_hover_layer(fig, df)

  fig.update_xaxes(
      title=dict(
          text='Time (UTC)',
          font=dict(size=12, color=styles.COLOR_TEXT_MUTED),
      ),
      tickfont=dict(size=11, color=styles.COLOR_TEXT_MUTED),
      mirror='allticks',
      showspikes=True,
      spikemode='across',
      spikesnap='cursor',
      spikecolor=styles.COLOR_TEXT_SUBTLE,
      spikethickness=1,
      spikedash='dot',
      gridcolor=styles.COLOR_GRID,
      griddash='dot',
      linecolor=styles.COLOR_BORDER,
  )
  height = _RUN_TOP_PX + _RUN_PLOT_PX + _RUN_BOTTOM_PX
  fig.update_layout(
      font=dict(
          family=_TIMELINE_FONT_FAMILY,
          color=styles.COLOR_INK,
      ),
      title=dict(
          text=(
              f'<b>{title} \u2014 Continuous Event Timeline</b> <span'
              f' style="font-size:12px;color:{styles.COLOR_TEXT_MUTED};font-weight:normal">(Total'
              f' Span: {formatting.fmt_duration(total_span)} /'
              f' {total_span:.1f}s)</span>'
          ),
          y=1 - _RUN_TITLE_TOP_PX / height,
          x=0.0,
          xanchor='left',
          yanchor='top',
          font=dict(size=13.5, color=styles.COLOR_INK),
      ),
      barmode='overlay',
      yaxis_title='',
      legend_title=dict(
          text='<b>Event Type</b>',
          font=dict(size=11.5, color=styles.COLOR_TEXT_SECONDARY),
      ),
      legend=dict(
          orientation='h',
          yanchor='bottom',
          y=1 + _RUN_LEGEND_GAP_PX / _RUN_PLOT_PX,
          xanchor='left',
          x=0,
          bgcolor=_COLOR_LEGEND_BG,
          bordercolor=styles.COLOR_GRID,
          borderwidth=1,
          font=dict(size=11.5, color=styles.COLOR_TEXT_SECONDARY),
      ),
      hoverlabel=dict(
          bgcolor=styles.COLOR_INK,
          bordercolor=styles.COLOR_TEXT_SECONDARY,
          font=dict(
              family=_HOVER_FONT_FAMILY,
              size=12,
              color=styles.COLOR_PLOT_BG,
          ),
          align='left',
      ),
      margin=dict(
          t=_RUN_TOP_PX,
          b=_RUN_BOTTOM_PX,
          l=_RUN_MARGIN_L_PX,
          r=_RUN_MARGIN_R_PX,
      ),
      paper_bgcolor=styles.COLOR_WHITE,
      plot_bgcolor=styles.COLOR_PLOT_BG,
      height=height,
      # Read by static/fit_legend.js.
      meta=dict(
          fit_legend=dict(
              min_top_px=_RUN_TOP_PX,
              title_top_px=_RUN_TITLE_TOP_PX,
              title_gap_px=_FIT_LEGEND_TITLE_GAP_PX,
          )
      ),
  )
  fig.update_yaxes(
      fixedrange=True,
      tickfont=dict(size=12, color=styles.COLOR_TEXT_DARK),
      linecolor=styles.COLOR_BORDER,
  )
  return fig
