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

"""Plotly figure of the cross-run comparison page: the recovery anatomy."""

from typing import Sequence

from cloud_goodput.ml_goodput_measurement.timeline import compare_data
from cloud_goodput.ml_goodput_measurement.timeline import formatting
from cloud_goodput.ml_goodput_measurement.timeline import metrics
import plotly.graph_objects as go

_FONT = (
    '"Google Sans", Roboto, -apple-system, BlinkMacSystemFont, "Segoe UI",'
    ' sans-serif'
)
# Panel A labels a segment with its time from this fraction of the largest
# MTTR in the chart on.
_MIN_VALUE_LABEL_FRACTION = 0.06
# Panel B labels a segment with its share of MTTR from this percentage on.
_MIN_SHARE_LABEL_PCT = 3.0


def _pick_unit(max_seconds: float) -> tuple[str, float, str]:
  """Returns (suffix, divisor, name) of the chart unit for the largest MTTR."""
  if max_seconds < 120:
    return 's', 1.0, 'seconds'
  if max_seconds < 3 * 3600:
    return 'm', 60.0, 'minutes'
  return 'h', 3600.0, 'hours'


_HOVER_MUTED = '<span style="color:#cbd5e1">'
_HOVER_RULE = (
    '<span'
    ' style="color:#475569">\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500</span>'
)


def _group_hover(
    summary: compare_data.WorkloadSummary, group: compare_data.PhaseGroup
) -> str:
  """Hover text for one phase-group bar segment.

  Lists the group mean, every sub-phase of the group (mean, share of MTTR and
  min/max over the incidents) and the workload's Time to Recover and MTTR, so
  the chart replaces a per-sub-phase table.

  Args:
    summary: The workload.
    group: The phase group of the bar segment.

  Returns:
    HTML for plotly's hovertemplate.
  """
  mean_s = summary.group_mean_s(group)
  mttr_s = summary.mean_mttr_s
  lines = [
      f'<b>{formatting.escape_plotly_html(group.label)}</b>',
      f'{_HOVER_MUTED}{formatting.escape_plotly_html(summary.label)}</span>',
      (
          f'Mean per incident: <b>{formatting.fmt_duration(mean_s)}</b>'
          f' ({mean_s:.1f}s) \u2022'
          f' <b>{summary.group_share_pct(group):.1f}%</b> of MTTR'
      ),
      _HOVER_RULE,
  ]
  for phase in group.phases:
    stats = summary.rec_stats.phase_stats.get(phase, {})
    phase_mean_s = float(stats.get('mean', 0.0))
    pct = phase_mean_s / mttr_s * 100.0 if mttr_s > 0 else 0.0
    line = (
        f'{_HOVER_MUTED}'
        f'{formatting.escape_plotly_html(metrics.RECOVERY_PHASE_LABELS[phase])}'
        f':</span> {formatting.fmt_duration(phase_mean_s)} ({pct:.1f}%)'
    )
    if summary.num_incidents > 1 and phase_mean_s > 0:
      line += (
          f' \u00b7 min {formatting.fmt_duration(float(stats.get("min", 0.0)))}'
          f' \u00b7 max {formatting.fmt_duration(float(stats.get("max", 0.0)))}'
      )
    lines.append(line)
  if group.key == 'lost':
    lines.append(
        f'{_HOVER_MUTED}Avg repeated steps:</span>'
        f' {summary.rec_stats.mean_rolled_back_steps:.1f}'
    )
  lines += [
      _HOVER_RULE,
      (
          f'{_HOVER_MUTED}Time to Recover (1\u20139):</span>'
          f' {formatting.fmt_duration(summary.mean_time_to_recover_s)} \u00b7'
          f' {_HOVER_MUTED}MTTR (1\u201310):</span>'
          f' {formatting.fmt_duration(mttr_s)} \u00b7'
          f' {_HOVER_MUTED}Incidents:</span> {summary.num_incidents}'
      ),
  ]
  return '<br>'.join(lines)


def _row_label(title: str, subline_parts: Sequence[str]) -> str:
  subline = ' \u00b7 '.join(
      formatting.escape_plotly_html(p) for p in subline_parts if p
  )
  return (
      f'<b>{formatting.escape_plotly_html(title)}</b><br>'
      f'<span style="font-size:11px;color:#64748b">{subline}</span>'
  )


def build_comparison_figure(
    summaries: Sequence[compare_data.WorkloadSummary],
    title: str = '',
    subtitle: str = '',
    width: int = 1150,
) -> go.Figure:
  """Builds the two-panel cross-run recovery chart.

  Panel A stacks the mean time per incident of each phase group; panel B shows
  each group's share of the workload's MTTR. Workloads are listed top to
  bottom in the given order.

  Args:
    summaries: The workloads to compare.
    title: Chart title.
    subtitle: Chart subtitle.
    width: Figure width in pixels. The figure has a fixed size so that the label
      column and titles line up in the PNG download.

  Returns:
    The plotly figure.
  """
  if not summaries:
    raise ValueError('No workloads to compare.')
  n = len(summaries)
  markers = formatting.note_markers([s.note for s in summaries])
  max_mttr = max(s.mean_mttr_s for s in summaries)
  unit, divisor, unit_name = _pick_unit(max_mttr)

  titles, sublines_a, sublines_b = [], [], []
  for s, marker in zip(summaries, markers):
    wid = s.workload_id if s.label != s.workload_id else ''
    incidents = f'{s.num_incidents} incident' + (
        's' if s.num_incidents != 1 else ''
    )
    titles.append(s.label + marker)
    sublines_a.append([
        wid,
        # Same unit as the bar-end totals.
        f'MTTR {s.mean_mttr_s / divisor:.1f}{unit}' if s.num_incidents else '',
        f'Goodput {formatting.fmt_goodput_pct(s.goodput_pct)}',
    ])
    sublines_b.append([
        wid,
        s.shape,
        incidents,
        f'MTBI {formatting.fmt_duration(s.mtbi_s)}' if s.mtbi_s > 0 else '',
    ])
  labels_a = [_row_label(t, sub) for t, sub in zip(titles, sublines_a)]
  labels_b = [_row_label(t, sub) for t, sub in zip(titles, sublines_b)]

  # Layout geometry in pixels. The label column fits the longest label
  # (13px bold) and subline (11px).
  longest_title = max(len(t) for t in titles)
  longest_sub = max(
      len(' \u00b7 '.join(p for p in sub if p))
      for sub in sublines_a + sublines_b
  )
  label_w = int(min(500, max(240, longest_title * 7.8, longest_sub * 6.0) + 24))
  right = 90
  row_h = 58
  panel_h = n * row_h
  gap = 80
  footnotes = list(
      dict.fromkeys(
          f'{marker} {s.note}'
          for s, marker in zip(summaries, markers)
          if marker
      )
  )
  top = 52 + (18 if subtitle else 0) + 30 + 30
  bottom = 26 + 18 * len(footnotes)
  height = top + 2 * panel_h + gap + bottom
  plot_w = width - label_w - right
  plot_h = 2 * panel_h + gap
  x_left = -(label_w - 12) / plot_w  # Paper x of the label column's left edge.
  dom_b_top = panel_h / plot_h
  dom_a_bottom = (panel_h + gap) / plot_h

  fig = go.Figure()
  ys = list(range(n))
  # Plotly shrinks the font of a label to fit its segment.
  inside_text = dict(
      textposition='inside',
      insidetextanchor='middle',
      textangle=0,
      constraintext='inside',
      textfont=dict(color='#ffffff', size=12),
  )
  min_label = _MIN_VALUE_LABEL_FRACTION * max_mttr / divisor  # Chart units.
  for group in compare_data.PHASE_GROUPS:
    hovers = [_group_hover(s, group) for s in summaries]
    shares = [s.group_share_pct(group) for s in summaries]
    values = [s.group_mean_s(group) / divisor for s in summaries]
    common = dict(
        orientation='h',
        y=ys,
        width=0.62,
        name=group.label,
        legendgroup=group.key,
        marker=dict(color=group.color, line=dict(color='#ffffff', width=0.8)),
        customdata=hovers,
        hovertemplate='%{customdata}<extra></extra>',
    )
    fig.add_trace(
        go.Bar(
            x=values,
            xaxis='x',
            yaxis='y',
            # Segments below _MIN_VALUE_LABEL_FRACTION of the largest MTTR are
            # too narrow for a label; their value is in the hover.
            text=[
                f'<b>{v:.1f}{unit}</b>' if v > 0 and v >= min_label else ''
                for v in values
            ],
            **inside_text,
            **common,
        )
    )
    fig.add_trace(
        go.Bar(
            x=shares,
            xaxis='x2',
            yaxis='y2',
            showlegend=False,
            # Segments below _MIN_SHARE_LABEL_PCT are too narrow for a label;
            # their value is in the hover.
            text=[
                f'{v:.0f}%' if v >= _MIN_SHARE_LABEL_PCT else '' for v in shares
            ],
            **inside_text,
            **common,
        )
    )

  annotations = []
  for i, s in enumerate(summaries):
    for yref, label in (('y', labels_a[i]), ('y2', labels_b[i])):
      annotations.append(
          dict(
              xref='paper',
              x=x_left,
              yref=yref,
              y=i,
              text=label,
              xanchor='left',
              yanchor='middle',
              align='left',
              showarrow=False,
              font=dict(size=13, color='#0f172a'),
          )
      )
    if s.num_incidents:
      annotations.append(
          dict(
              xref='x',
              x=s.mean_mttr_s / divisor,
              yref='y',
              y=i,
              text=f'<b>{s.mean_mttr_s / divisor:.1f}{unit}</b>',
              xanchor='left',
              xshift=6,
              showarrow=False,
              font=dict(size=12.5, color='#0f172a'),
          )
      )
    else:
      for xref, yref in (('x', 'y'), ('x2', 'y2')):
        annotations.append(
            dict(
                xref=xref,
                x=0,
                yref=yref,
                y=i,
                text='<i>No recovery incidents</i>',
                xanchor='left',
                showarrow=False,
                font=dict(size=12, color='#94a3b8'),
            )
        )
  panel_titles = (
      (
          1.0,
          (
              '<b>A \u00b7 Mean recovery per incident</b> <span'
              f' style="color:#64748b">({unit_name}, linear scale)</span>'
          ),
      ),
      (
          dom_b_top,
          (
              '<b>B \u00b7 Where the recovery time goes</b> <span'
              ' style="color:#64748b">(share of MTTR)</span>'
          ),
      ),
  )
  for y, text in panel_titles:
    annotations.append(
        dict(
            xref='paper',
            x=x_left,
            yref='paper',
            y=y,
            yshift=8,
            text=text,
            xanchor='left',
            yanchor='bottom',
            showarrow=False,
            font=dict(size=13.5, color='#0f172a'),
        )
    )
  for k, note in enumerate(footnotes):
    annotations.append(
        dict(
            xref='paper',
            x=x_left,
            yref='paper',
            y=0,
            yshift=-14 - 18 * k,
            text=(
                '<span style="color:#64748b">'
                f'{formatting.escape_plotly_html(note)}</span>'
            ),
            xanchor='left',
            yanchor='top',
            showarrow=False,
            font=dict(size=11.5),
        )
    )

  raw_title = title or f'Recovery anatomy across {n} runs'
  title_text = f'<b>{formatting.escape_plotly_html(raw_title)}</b>'
  if subtitle:
    title_text += (
        '<br><span style="font-size:13px;color:#64748b;font-weight:normal">'
        f'{formatting.escape_plotly_html(subtitle)}</span>'
    )
  x_max = max_mttr / divisor * 1.14 if max_mttr > 0 else 1.0
  hidden_axis = dict(
      showticklabels=False, showgrid=False, zeroline=False, fixedrange=True
  )
  fig.update_layout(
      barmode='stack',
      width=width,
      height=height,
      autosize=False,
      margin=dict(l=label_w, r=right, t=top, b=bottom),
      font=dict(family=_FONT, color='#0f172a'),
      title=dict(
          text=title_text,
          xref='container',
          x=12 / width,
          xanchor='left',
          yref='container',
          y=1 - 14 / height,
          yanchor='top',
          font=dict(size=19, color='#0f172a'),
      ),
      legend=dict(
          orientation='h',
          # A horizontal legend above the plot that is anchored in the left
          # margin may use the margin width too, so the groups fit on one row.
          xref='paper',
          x=x_left,
          xanchor='left',
          yref='paper',
          y=1 + 38 / plot_h,
          yanchor='bottom',
          font=dict(size=12, color='#334155'),
          traceorder='normal',
      ),
      xaxis=dict(
          domain=[0, 1],
          anchor='y',
          range=[0, x_max],
          ticksuffix=unit,
          showgrid=True,
          gridcolor='#eef2f7',
          zeroline=False,
          fixedrange=True,
          tickfont=dict(size=11, color='#64748b'),
      ),
      yaxis=dict(
          domain=[dom_a_bottom, 1],
          anchor='x',
          range=[n - 0.5, -0.5],
          **hidden_axis,
      ),
      xaxis2=dict(domain=[0, 1], anchor='y2', range=[0, 100], **hidden_axis),
      yaxis2=dict(
          domain=[0, dom_b_top],
          anchor='x2',
          range=[n - 0.5, -0.5],
          **hidden_axis,
      ),
      annotations=annotations,
      hoverlabel=dict(
          bgcolor='#0f172a',
          bordercolor='#334155',
          font=dict(family=_FONT, size=12, color='#f8fafc'),
          align='left',
      ),
      paper_bgcolor='#ffffff',
      plot_bgcolor='#ffffff',
  )
  return fig
