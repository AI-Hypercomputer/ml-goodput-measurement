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

"""Renders the HTML pages from the Jinja2 templates in templates/.

The templates and static/ assets ship as package data and are read with
importlib.resources, so they load the same way from a source checkout, a
wheel, or a zipped (par) binary.

Every template is HTML: autoescaping is always on, and an undefined variable
raises instead of rendering as ''. Templates never use `|safe`; the only HTML
that is not escaped is markupsafe.Markup built in Python (the plotly divs and
the static assets).
"""

import functools
import importlib.resources
import typing
from typing import Any, Optional

from cloud_goodput.ml_goodput_measurement.timeline import formatting
import jinja2
import markupsafe

_TEMPLATES_DIR = 'templates'
_STATIC_DIR = 'static'


def _read_text(*parts: str) -> str:
  resource = importlib.resources.files(__package__)
  for part in parts:
    resource = resource.joinpath(part)
  return resource.read_text(encoding='utf-8')


def read_static(name: str) -> str:
  """Returns the text of a static/ asset, e.g. 'base.css'."""
  return _read_text(_STATIC_DIR, name)


def static(name: str) -> markupsafe.Markup:
  """Returns a static/ asset to inline into a page, e.g. in a <style>."""
  return markupsafe.Markup(read_static(name))


def _load_template(name: str) -> Optional[str]:
  """Returns the source of a template; None (TemplateNotFound) if missing."""
  try:
    return _read_text(_TEMPLATES_DIR, name)
  except FileNotFoundError:
    return None


@functools.cache
def environment() -> jinja2.Environment:
  """Returns the Jinja2 environment of the pages."""
  env = jinja2.Environment(
      loader=jinja2.FunctionLoader(_load_template),
      autoescape=True,
      undefined=jinja2.StrictUndefined,
      trim_blocks=True,
      lstrip_blocks=True,
      keep_trailing_newline=True,
  )
  # cast: jinja2 types the globals as its built-in helpers only.
  typing.cast(dict[str, Any], env.globals)['static'] = static
  env.filters['duration'] = formatting.fmt_duration
  env.filters['plural'] = formatting.plural  # {{ n|plural('workload') }}
  return env


def render(template: str, **context: Any) -> str:
  """Renders a template of templates/, e.g. 'timeline.html.j2'."""
  return environment().get_template(template).render(**context)
