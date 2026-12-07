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

"""Tests for templating."""

import importlib.resources

from absl.testing import absltest
from cloud_goodput.ml_goodput_measurement.timeline import templating
import jinja2
from jinja2 import nodes
import markupsafe


def _template_names() -> list[str]:
  templates = importlib.resources.files(templating.__package__).joinpath(
      'templates'
  )
  return sorted(t.name for t in templates.iterdir() if t.name.endswith('.j2'))


def _escape_bypasses(source: str) -> list[str]:
  """Returns what turns off the autoescaping in a template source.

  The parsed template is checked rather than its text, so that `|safe` with any
  spacing, `{% filter safe %}` and `{% autoescape False %}` are all found.

  Args:
    source: The template source.

  Returns:
    The `safe` filters and the autoescape blocks of the template.
  """
  ast = templating.environment().parse(source)
  found = [
      f'|{node.name}'
      for node in ast.find_all(nodes.Filter)
      if node.name == 'safe'
  ]
  found.extend(
      '{% autoescape %}' for _ in ast.find_all(nodes.EvalContextModifier)
  )
  return found


class TemplatingTest(absltest.TestCase):

  def test_autoescapes(self):
    out = (
        templating.environment().from_string('{{ x }}').render(x='<script>"\'&')
    )
    self.assertEqual(out, '&lt;script&gt;&#34;&#39;&amp;')

  def test_markup_is_not_escaped(self):
    out = (
        templating.environment()
        .from_string('{{ x }}')
        .render(x=markupsafe.Markup('<b>ok</b>'))
    )
    self.assertEqual(out, '<b>ok</b>')

  def test_missing_template_raises_template_not_found(self):
    with self.assertRaises(jinja2.TemplateNotFound):
      templating.environment().get_template('missing.html.j2')

  def test_undefined_variable_raises(self):
    with self.assertRaises(jinja2.UndefinedError):
      templating.environment().from_string('{{ missing }}').render()

  def test_static_assets_load(self):
    self.assertIn('--accent', templating.read_static('base.css'))
    self.assertIsInstance(templating.static('base.css'), markupsafe.Markup)

  def test_every_template_parses(self):
    names = _template_names()
    self.assertContainsSubset(
        {
            'base.html.j2',
            'macros.html.j2',
            'timeline.html.j2',
            'compare.html.j2',
        },
        set(names),
    )
    env = templating.environment()
    for name in names:
      with self.subTest(name):
        env.get_template(name)

  def test_templates_never_bypass_escaping(self):
    # HTML that must not be escaped is markupsafe.Markup built in Python.
    names = _template_names()
    self.assertNotEmpty(names)
    env = templating.environment()
    for name in names:
      with self.subTest(name):
        source = env.loader.get_source(env, name)[0]
        self.assertEmpty(_escape_bypasses(source))

  def test_escape_bypass_check_catches_every_form(self):
    for source in (
        '{{ x|safe }}',
        '{{ x | safe }}',
        '{{ x|upper|safe }}',
        '{% filter safe %}{{ x }}{% endfilter %}',
        '{% filter upper|safe %}{{ x }}{% endfilter %}',
        '{% autoescape false %}{{ x }}{% endautoescape %}',
        '{% autoescape False %}{{ x }}{% endautoescape %}',
    ):
      with self.subTest(source):
        self.assertNotEmpty(_escape_bypasses(source))
    self.assertEmpty(_escape_bypasses('{{ x|upper }}{{ y|e }}'))

  def test_filters(self):
    env = templating.environment()
    self.assertEqual(env.from_string('{{ 90|duration }}').render(), '1.5m')
    self.assertEqual(
        env.from_string("{{ 3|plural('run') }}").render(), '3 runs'
    )


if __name__ == '__main__':
  absltest.main()
