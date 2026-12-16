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

"""Smoke tests for timeline HTML rendering and Plotly figure escaping."""

import re
from unittest import mock

from absl.testing import absltest
from cloud_goodput.ml_goodput_measurement.timeline import builder
from cloud_goodput.ml_goodput_measurement.timeline import event_parser
from cloud_goodput.ml_goodput_measurement.timeline import events
from cloud_goodput.ml_goodput_measurement.timeline import metrics
from cloud_goodput.ml_goodput_measurement.timeline import renderer
from cloud_goodput.ml_goodput_measurement.timeline import report_model
from cloud_goodput.ml_goodput_measurement.timeline import templating
from cloud_goodput.ml_goodput_measurement.timeline.figures import timeline as timeline_figures

_SIMPLE_ENTRIES = [
    {'job_start_time': 100.0},
    {'step_count': 0, 'step_start_time': 110.0},
    {'step_count': 1, 'step_start_time': 120.0},
    {'job_end_time': 140.0},
]

# Two runs with an elastic recovery and slice counts so every page section
# renders (summary, overview with panels, startup run, and recovery run).
_RECOVERY_ENTRIES = [
    {'job_start_time': 0.0},
    {'tpu_init_start_time': 0.0},
    {
        'elastic_slice_counts_timestamp': 0.0,
        'elastic_active_slices': 4,
        'elastic_available_slices': 4,
        'elastic_total_slices': 4,
    },
    {'tpu_init_end_time': 10.0},
    {'step_count': 1, 'step_start_time': 15.0},
    {'step_count': 2, 'step_start_time': 20.0},
    {'step_count': 3, 'step_start_time': 25.0},
    {'step_count': 4, 'step_start_time': 30.0},
    {
        'elastic_wait_start_time': 32.0,
        'elastic_wait_event_type': 'elastic_scale_up',
    },
    {
        'elastic_slice_counts_timestamp': 32.0,
        'elastic_active_slices': 3,
        'elastic_available_slices': 3,
        'elastic_total_slices': 4,
    },
    {
        'elastic_wait_end_time': 40.0,
        'elastic_wait_event_type': 'elastic_scale_up',
    },
    {'elastic_reinit_start_time': 40.0},
    {'elastic_reinit_end_time': 48.0},
    {
        'elastic_slice_counts_timestamp': 48.0,
        'elastic_active_slices': 4,
        'elastic_available_slices': 4,
        'elastic_total_slices': 4,
    },
    {'step_count': 5, 'step_start_time': 50.0},
    {'step_count': 6, 'step_start_time': 62.0},
    {'step_count': 7, 'step_start_time': 67.0},
    {'job_end_time': 80.0},
]


def _segments(entries):
  return builder.build_timeline(event_parser.parse_entries(entries))


def _all_hover_texts(fig) -> list[str]:
  texts = []
  for tr in fig.data:
    if tr.customdata is not None:
      texts.extend(str(item) for item in tr.customdata)
  return texts


class RendererTest(absltest.TestCase):
  """Smoke tests for the rendered timeline page and snippet."""

  def _render_file(self, entries, workload_id='wl'):
    segments = _segments(_RECOVERY_ENTRIES)
    path = self.create_tempfile().full_path
    renderer.to_html_file(segments, workload_id, path, entries=entries)
    with open(path, encoding='utf-8') as f:
      return f.read()

  def test_html_file_smoke(self):
    page = self._render_file(_RECOVERY_ENTRIES)
    self.assertStartsWith(page, '<!DOCTYPE html>')
    self.assertEndsWith(page.rstrip(), '</html>')
    # Standalone: shared/page CSS and plotly.js are inlined.
    self.assertEqual(page.count('<style>'), 1)
    self.assertIn(templating.read_static('base.css'), page)
    self.assertIn(templating.read_static('timeline.css'), page)
    self.assertEqual(page.count('plotly.js v'), 1)
    self.assertGreater(page.count('class="plotly-graph-div"'), 1)
    # One shared script handles legend wrapping across all charts.
    self.assertEqual(page.count("gd.on('plotly_afterplot', fitLegend)"), 1)
    self.assertNotIn('{plot_id}', page)
    # Every page section is present; no warnings on a clean run.
    for section_id in ('overview', 'run-0', 'run-1'):
      self.assertIn(f'id="{section_id}"', page)
    self.assertIn('Workload Metrics &amp; Recovery Summary', page)
    self.assertNotIn('id="warnings"', page)

  def test_html_file_without_entries(self):
    page = self._render_file(None)
    for section_id in ('overview', 'run-0', 'run-1'):
      self.assertIn(f'id="{section_id}"', page)
    self.assertNotIn('Workload Metrics &amp; Recovery Summary', page)
    self.assertNotIn('id="warnings"', page)

  def test_html_div_smoke(self):
    div = renderer.to_html_div(
        _segments(_RECOVERY_ENTRIES), 'wl', entries=_RECOVERY_ENTRIES
    )
    # Only the sections: no document wrapper, CSS, or plotly.js.
    self.assertNotIn('<html', div)
    self.assertNotIn('<style', div)
    self.assertNotIn('plotly.js v', div)
    for section_id in ('overview', 'run-0', 'run-1'):
      self.assertIn(f'id="{section_id}"', div)
    self.assertNotIn('id="warnings"', div)
    # Summary inline styles are strictly data-driven colors and bar widths.
    summary = div[div.index('tl-summary') : div.index('id="overview"')]
    styles = re.findall(r'style="([^"]*)"', summary)
    self.assertNotEmpty(styles)
    for style in styles:
      self.assertRegex(style, r'^(width: [0-9.]+%; )?background: #[0-9a-f]{6}$')

  def test_html_div_without_entries(self):
    div = renderer.to_html_div(_segments(_RECOVERY_ENTRIES), 'wl', entries=None)
    self.assertNotIn('<style', div)
    self.assertNotIn('tl-summary', div)
    self.assertNotIn('id="warnings"', div)
    for section_id in ('overview', 'run-0', 'run-1'):
      self.assertIn(f'id="{section_id}"', div)

  def test_warnings_and_na_when_metrics_fail(self):
    segments = _segments(_SIMPLE_ENTRIES)
    with mock.patch.object(
        metrics, 'calculate_goodput_metrics', side_effect=KeyError('directory')
    ):
      div = renderer.to_html_div(segments, 'test-wl', entries=_SIMPLE_ENTRIES)
    self.assertIn('id="warnings"', div)
    self.assertIn('KeyError: &#39;directory&#39;', div)
    self.assertIn('Goodput unavailable.', div)
    self.assertIn('0 Incidents', div)

    with mock.patch.object(
        metrics, 'calculate_goodput_metrics', side_effect=ValueError('zero')
    ), mock.patch.object(
        metrics,
        'calculate_timeline_metrics',
        side_effect=RuntimeError('<no windows>'),
    ), mock.patch.object(
        metrics, 'extract_recovery_incidents', side_effect=KeyError('step')
    ):
      div = renderer.to_html_div(segments, 'test-wl', entries=_SIMPLE_ENTRIES)
    self.assertIn('id="warnings"', div)
    self.assertIn('RuntimeError: &lt;no windows&gt;', div)
    self.assertNotIn('<no windows>', div)
    self.assertIn('id="overview"', div)

  def test_summary_rendering_error_becomes_warning(self):
    segments = _segments(_SIMPLE_ENTRIES)
    real_render = templating.render

    def fail_summary(template, **context):
      if template == 'timeline_summary.html.j2':
        raise TypeError('bad duration')
      return real_render(template, **context)

    with mock.patch.object(
        metrics, 'calculate_goodput_metrics', side_effect=ValueError('zero')
    ), mock.patch.object(templating, 'render', side_effect=fail_summary):
      div = renderer.to_html_div(segments, 'test-wl', entries=_SIMPLE_ENTRIES)
    self.assertNotIn('Workload Metrics &amp; Recovery Summary', div)
    self.assertIn('id="warnings"', div)
    self.assertIn('\u26a0 Warnings (2)', div)  # Built by _sections_context.
    self.assertIn(report_model.SUMMARY_WARNING_LABEL, div)
    self.assertIn('TypeError: bad duration', div)
    self.assertLess(
        div.index('ValueError: zero'), div.index('TypeError: bad duration')
    )
    self.assertIn('id="overview"', div)
    self.assertIn('id="run-0"', div)

  def test_html_file_escapes_hostile_input(self):
    hostile_id = 'wl<b>&<script>x</script>'
    page = self._render_file(_RECOVERY_ENTRIES, workload_id=hostile_id)
    self.assertIn('wl&lt;b&gt;&amp;&lt;script&gt;x&lt;/script&gt;', page)
    self.assertNotIn('wl<b>', page)
    self.assertNotIn('<script>x</script>', page)
    # Plotly figure JSON: plotly.io writes '<', '>' and '/' as \u003c, \u003e
    # and \u002f, so an unescaped title would show up as wl\u003cb\u003e.
    self.assertNotIn(r'wl\u003cb\u003e', page)
    self.assertIn(r'wl&lt;b&gt;&amp;&lt;script&gt;x&lt;\u002fscript&gt;', page)


class TimelineFiguresEscapingTest(absltest.TestCase):
  """Plotly hover HTML and figure titles escape untrusted log/caller strings."""

  def test_overview_figure_escapes_empty_and_populated_titles_and_hovers(self):
    hostile_id = 'wl<b>&1'
    empty_fig = timeline_figures.build_overview_figure([], hostile_id)
    self.assertIn('wl&lt;b&gt;&amp;1', empty_fig.layout.title.text)
    self.assertNotIn('<b>', empty_fig.layout.title.text)

    entries = [
        {'job_start_time': 0.0},
        {'tpu_init_start_time': 0.0},
        {
            'custom_badput_event_type': '<a href="x">bad&1</a>',
            'custom_badput_event_start_time': 2.0,
        },
        {
            'custom_badput_event_type': '<a href="x">bad&1</a>',
            'custom_badput_event_end_time': 6.0,
        },
        {'tpu_init_end_time': 10.0},
        {'step_count': 1, 'step_start_time': 15.0},
        {'step_count': 2, 'step_start_time': 20.0},
        {'job_end_time': 25.0},
    ]
    segments = _segments(entries)
    fig = timeline_figures.build_overview_figure(
        segments, hostile_id, entries=entries
    )
    self.assertIn('wl&lt;b&gt;&amp;1', fig.layout.title.text)
    self.assertNotIn('wl<b>', fig.layout.title.text)

    hovers = '\n'.join(_all_hover_texts(fig))
    self.assertIn('&lt;a href="x"&gt;bad&amp;1&lt;/a&gt;', hovers)
    self.assertIn('Recorded Sub-events:', hovers)
    self.assertIn('- &lt;a href="x"&gt;bad&amp;1&lt;/a&gt;:', hovers)
    self.assertNotIn('<a href="x">', hovers)

  def test_run_figure_escapes_empty_title_label_and_custom_type(self):
    hostile_title = 'Run <b>&1'
    empty_fig = timeline_figures.build_figure([], hostile_title)
    self.assertIn('Run &lt;b&gt;&amp;1', empty_fig.layout.title.text)
    self.assertNotIn('<b>', empty_fig.layout.title.text)

    segments = [
        builder.Segment(
            kind=events.EventType.STARTUP,
            label='Startup <tag>&1',
            start=0.0,
            end=20.0,
            run_idx=0,
        ),
        builder.Segment(
            kind=events.EventType.CUSTOM,
            label='Custom: <a href="y">&lbl</a>',
            start=2.0,
            end=8.0,
            run_idx=0,
            meta={'custom_type': '<img src=z>&type'},
        ),
    ]
    fig = timeline_figures.build_figure(segments, hostile_title)
    self.assertIn('Run &lt;b&gt;&amp;1', fig.layout.title.text)
    self.assertNotIn('Run <b>', fig.layout.title.text)

    hovers = '\n'.join(_all_hover_texts(fig))
    self.assertIn('Startup &lt;tag&gt;&amp;1', hovers)
    self.assertIn('&lt;a href="y"&gt;&amp;lbl&lt;/a&gt;', hovers)
    self.assertIn('&lt;img src=z&gt;&amp;type', hovers)
    self.assertNotIn('<tag>', hovers)
    self.assertNotIn('<a href="y">', hovers)
    self.assertNotIn('<img src=z>', hovers)

  def test_recovery_breakdown_figure_escapes_run_title_and_phase_labels(self):
    incident = metrics.RecoveryIncident(
        incident_idx=1,
        start_ts=10.0,
        end_ts=30.0,
        downtime_s=15.0,
        lost_progress_s=5.0,
        rolled_back_steps=1,
        mttr_s=20.0,
        phases={'tpu_mesh_model_init': 15.0, 'lost_progress': 5.0},
    )
    fig = timeline_figures.build_recovery_breakdown_figure(
        incident, 'Run <b>&2'
    )
    self.assertIn('Run &lt;b&gt;&amp;2', fig.layout.title.text)
    self.assertNotIn('Run <b>', fig.layout.title.text)
    hovers = '\n'.join(_all_hover_texts(fig))
    self.assertIn('TPU Mesh &amp; Model Init', hovers)
    self.assertNotIn('TPU Mesh & Model Init', hovers)


if __name__ == '__main__':
  absltest.main()
