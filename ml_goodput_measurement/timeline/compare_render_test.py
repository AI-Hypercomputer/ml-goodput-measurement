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

"""Smoke tests for comparison page HTML rendering, CSV, and text outputs."""

import csv
import dataclasses
import os
import re
from typing import Optional

from absl.testing import absltest
from cloud_goodput.ml_goodput_measurement.timeline import compare
from cloud_goodput.ml_goodput_measurement.timeline import compare_data
from cloud_goodput.ml_goodput_measurement.timeline import compare_model
from cloud_goodput.ml_goodput_measurement.timeline import metrics
from cloud_goodput.ml_goodput_measurement.timeline import templating

_GROUP = 'Llama-405B \u00b7 4\u00d71k'


def _summary(
    workload_id: str,
    label: str = '',
    *,
    model: str = '',
    group: str = '',
    shape: str = '',
    timeline_url: str = '',
    note: str = '',
    goodput_pct: Optional[float] = 75.0,
    scale: float = 0.0,
) -> compare_data.WorkloadSummary:
  """Builds a WorkloadSummary; scale > 0 adds one scaled 10-phase incident."""
  if scale > 0:
    phases = {
        'fault_detection_teardown': 2.0 * scale,
        'slice_wait_reschedule': 10.0 * scale,
        'pathways_cluster_init': 3.0 * scale,
        'tpu_mesh_model_init': 5.0 * scale,
        'data_iterator_init': 4.0 * scale,
        'checkpoint_restore': 6.0 * scale,
        'aot_xla_compilation': 8.0 * scale,
        'first_batch_data_loading': 2.0 * scale,
        'jit_compile_overhead': 5.0 * scale,
        'lost_progress': 20.0 * scale,
    }
    rec_stats = metrics.RecoverySummaryStats(
        num_incidents=1,
        mean_mttr_s=65.0 * scale,
        min_mttr_s=65.0 * scale,
        max_mttr_s=65.0 * scale,
        mean_downtime_s=40.0 * scale,
        mean_lost_progress_s=20.0 * scale,
        mean_rolled_back_steps=2.0,
        baseline_step_time_s=10.0 * scale,
        phase_stats={
            k: {'mean': v, 'min': v, 'max': v} for k, v in phases.items()
        },
    )
  else:
    rec_stats = metrics.RecoverySummaryStats(baseline_step_time_s=10.0)
  return compare_data.WorkloadSummary(
      workload_id=workload_id,
      label=label or workload_id,
      model=model,
      group=group,
      shape=shape,
      timeline_url=timeline_url,
      note=note,
      goodput_pct=goodput_pct,
      total_job_time_s=115.0 * (scale or 1.0),
      last_step=3,
      mtbi_s=42.0 * (scale or 1.0) if scale > 0 else 0.0,
      rec_stats=rec_stats,
  )


class CompareRenderTest(absltest.TestCase):
  """Smoke tests for compare.py HTML rendering and file outputs."""

  def setUp(self):
    super().setUp()
    self.summaries = [
        _summary(
            'restart-4x1k-1',
            'Restart',
            model='Llama-405B',
            group=_GROUP,
            shape='4\u00d71k',
            timeline_url='runs/restart-4x1k-1.html',
            scale=1.0,
        ),
        _summary(
            'resize-4x1k-2',
            'Resize',
            model='Llama-405B',
            group=_GROUP,
            shape='4\u00d71k',
            note='Shorter run.',
            scale=2.0,
        ),
        _summary('wl-single'),
    ]

  def test_standalone_page_smoke(self):
    page = compare.to_comparison_html(
        self.summaries,
        groups=[compare_data.GroupInfo(_GROUP, 'TPU7x')],
    )
    self.assertStartsWith(page, '<!DOCTYPE html>')
    self.assertEndsWith(page.rstrip(), '</html>')
    # Standalone: shared/page CSS is inlined, and plotly.js is inlined once
    # across both group charts (first chart only).
    base_css = page.index(templating.read_static('base.css'))
    self.assertGreater(
        page.index(templating.read_static('compare.css')), base_css
    )
    self.assertEqual(page.count('plotly.js v'), 1)
    self.assertEqual(page.count('class="plotly-graph-div"'), 2)
    # Every page section is present, in order.
    section_ids = ('id="table"', 'id="chart"', 'id="notes"')
    positions = [page.index(s) for s in section_ids]
    self.assertEqual(positions, sorted(positions))
    for removed in ('kpis', 'groups', 'phases'):
      self.assertNotIn(f'id="{removed}"', page)
    # Inline styles are only data-driven colors/widths plus plotly's div height.
    for style in set(re.findall(r'style="([^"]*)"', page)):
      if 'height:' in style:
        continue
      self.assertRegex(style, r'^(width:\d+\.\d%;)?background:#[0-9a-f]{6}$')

  def test_minimal_ungrouped_page_smoke(self):
    single = dataclasses.replace(self.summaries[2], model='', group='')
    page = compare.to_comparison_html([single], include_plotlyjs=False)
    self.assertStartsWith(page, '<!DOCTYPE html>')
    self.assertEndsWith(page.rstrip(), '</html>')
    self.assertIn(templating.read_static('base.css'), page)
    self.assertIn(templating.read_static('compare.css'), page)
    for section in ('table', 'chart', 'notes'):
      self.assertIn(f'id="{section}"', page)

  def test_hostile_input_is_escaped(self):
    s = dataclasses.replace(
        self.summaries[0],
        workload_id='wl_<a>&_1',
        label='<b>Restart</b>',
        shape='4x<1k>',
        note='Note <i>&</i>',
        model='Llama<405B>',
        group='G<1> & 2',
        timeline_url='runs/a.html?x=1&y="2"',
    )
    page = compare.to_comparison_html(
        [s],
        title='Recovery <script>x</script> & more',
        subtitle='Sub <title>',
        description='Three <modes>.',
        include_plotlyjs=False,
    )
    self.assertIn('Recovery &lt;script&gt;x&lt;/script&gt; &amp; more', page)
    self.assertIn('Sub &lt;title&gt;', page)
    self.assertIn('Three &lt;modes&gt;.', page)
    self.assertIn('Llama&lt;405B&gt;', page)
    self.assertIn('&lt;b&gt;Restart&lt;/b&gt;', page)
    self.assertIn('wl_<wbr>&lt;a&gt;&amp;_<wbr>1', page)
    self.assertIn('wl_&lt;a&gt;&amp;_1', page)
    self.assertIn('4x&lt;1k&gt;', page)
    self.assertIn('G&lt;1&gt; &amp; 2', page)
    self.assertIn('Note &lt;i&gt;&amp;&lt;/i&gt;', page)
    self.assertIn('href="runs/a.html?x=1&amp;y=&#34;2&#34;"', page)
    for raw in (
        '<script>x</script>',
        'Sub <title>',
        'Three <modes>.',
        '<b>Restart</b>',
        'wl_<a>',
        '4x<1k>',
        '<i>&</i>',
        'Llama<405B>',
        'G<1>',
        # Plotly figure JSON encodes '<', '>' and '/' as \u003c/\u003e/\u002f.
        r'\u003cb\u003eRestart',
        r'wl_\u003ca\u003e',
        r'4x\u003c1k\u003e',
        r'G\u003c1\u003e',
        r'Sub \u003ctitle\u003e',
    ):
      self.assertNotIn(raw, page)

  def test_macros_smoke(self):
    macros = (
        templating.environment().get_template('compare_macros.html.j2').module
    )
    # Only the first space becomes NBSP; 'vs.&nbsp;baseline' stays intact.
    delta = macros.delta(compare_model.Delta('+3.46 pp', 'good'))
    self.assertIn('good', delta)
    self.assertIn('+3.46\u00a0pp', delta)
    self.assertIn('vs.&nbsp;baseline', delta)

    share = compare_model.PhaseShare(
        segments=(), parts=('18% Wait', '7% Data Load')
    )
    share_html = macros.phase_share(share, compare._PHASE_GROUP_COLORS)
    self.assertIn('18%\u00a0Wait', share_html)
    self.assertIn('7%\u00a0Data Load', share_html)

    cell = macros.cell_content(compare_model.Cell('1.1m', sub='<a & b>'))
    self.assertIn('&lt;a &amp; b&gt;', cell)
    self.assertNotIn('<a & b>', cell)

    ratio = macros.ratio(
        compare_model.MttrRatio('2.0\u00d7 faster MTTR', 'good')
    )
    self.assertIn('good', ratio)
    self.assertIn('2.0\u00d7 faster MTTR', ratio)

    # StrictUndefined requires UNGROUPED to remain in _PHASE_GROUP_COLORS.
    ungrouped = compare_model.BreakdownTable(
        first_header='Recovery sub-phase',
        columns=(),
        rows=(
            compare_model.BreakdownRow(
                'New phase', cells=(), group=compare_model.UNGROUPED
            ),
        ),
    )
    self.assertIn(
        compare._UNGROUPED_PHASE_COLOR,
        macros.breakdown_table(ungrouped, compare._PHASE_GROUP_COLORS),
    )

  def test_timeline_url_safety_and_attributes(self):
    page = compare.to_comparison_html(
        self.summaries[:1], include_plotlyjs=False
    )
    self.assertIn(
        'href="runs/restart-4x1k-1.html" target="_blank"'
        ' rel="noopener noreferrer"',
        page,
    )
    # A summary built without WorkloadSpec validation is checked at render time.
    unsafe = dataclasses.replace(
        self.summaries[0], timeline_url='javascript:alert(1)'
    )
    unsafe_page = compare.to_comparison_html([unsafe], include_plotlyjs=False)
    self.assertNotIn('javascript:', unsafe_page)
    self.assertNotIn('target="_blank"', unsafe_page)
    self.assertIn('restart-4x1k-1', unsafe_page)

  def test_long_workload_id_can_wrap(self):
    s = dataclasses.replace(self.summaries[2], workload_id='long_snake_case_id')
    page = compare.to_comparison_html([s], include_plotlyjs=False)
    self.assertIn('long_<wbr>snake_<wbr>case_<wbr>id', page)

  def test_csv(self):
    path = os.path.join(self.create_tempdir().full_path, 'cmp.csv')
    compare.to_csv_file(self.summaries, path)
    with open(path, encoding='utf-8') as f:
      rows = list(csv.DictReader(f))
    self.assertLen(rows, 3)
    self.assertEqual(rows[0]['label'], 'Restart')
    self.assertEqual(rows[0]['model'], 'Llama-405B')
    self.assertEqual(rows[0]['group'], _GROUP)
    self.assertEqual(
        [r['is_group_baseline'] for r in rows], ['True', 'False', 'True']
    )
    self.assertEqual(rows[0]['timeline_url'], 'runs/restart-4x1k-1.html')
    self.assertEqual(rows[0]['shape'], '4\u00d71k')
    self.assertAlmostEqual(float(rows[0]['baseline_step_time_s']), 10.0)
    self.assertAlmostEqual(float(rows[0]['mean_mttr_s']), 65.0)
    self.assertAlmostEqual(
        sum(
            float(rows[0][f'group_{g.key}_mean_s'])
            for g in compare_data.PHASE_GROUPS
        ),
        65.0,
        places=2,
    )
    self.assertAlmostEqual(float(rows[1]['group_lost_mean_s']), 40.0)
    self.assertEqual(rows[2]['num_incidents'], '0')
    for phase in metrics.RECOVERY_PHASE_ORDER:
      self.assertIn(f'phase_{phase}_mean_s', rows[0])

    # Baseline override is reflected in csv_rows.
    self.summaries[1].baseline_override = True
    overridden_rows = compare.csv_rows(self.summaries)
    self.assertEqual(
        [r['is_group_baseline'] for r in overridden_rows], [False, True, True]
    )

  def test_text_table(self):
    lines = compare.format_text_table(self.summaries).splitlines()
    self.assertLen(lines, 4)
    self.assertIn('Restart', lines[1])
    self.assertIn('1.1m', lines[1])
    self.assertIn('wl-single', lines[3])
    no_goodput = dataclasses.replace(self.summaries[2], goodput_pct=None)
    self.assertIn('n/a', compare.format_text_table([no_goodput]))

  def test_output_file(self):
    tmp = self.create_tempdir().full_path
    # A file name is kept, and its directory created.
    path = compare.output_file(os.path.join(tmp, 'new', 'cmp.html'), 'x.html')
    self.assertEqual(path, os.path.join(tmp, 'new', 'cmp.html'))
    self.assertTrue(os.path.isdir(os.path.join(tmp, 'new')))
    # A directory, existing or ending with a slash, gets the default name.
    self.assertEqual(
        compare.output_file(tmp, 'x.html'), os.path.join(tmp, 'x.html')
    )
    path = compare.output_file(os.path.join(tmp, 'out') + os.sep, 'x.csv')
    self.assertEqual(path, os.path.join(tmp, 'out', 'x.csv'))
    self.assertTrue(os.path.isdir(os.path.join(tmp, 'out')))
    # No path: the default name in the current directory.
    self.assertEqual(compare.output_file(None, 'x.html'), 'x.html')


if __name__ == '__main__':
  absltest.main()
