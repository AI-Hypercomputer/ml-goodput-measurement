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

"""Pytest configuration for timeline unit tests."""

import pathlib
import sys
import types

from absl import flags as _flags

if 'cloud_goodput' not in sys.modules:
  _cloud_goodput = types.ModuleType('cloud_goodput')
  _cloud_goodput.__path__ = [str(pathlib.Path(__file__).parents[3])]
  _cloud_goodput.__package__ = 'cloud_goodput'
  sys.modules['cloud_goodput'] = _cloud_goodput

# absltest.main() is not invoked under pytest, so absl flags are never parsed.
# Mark them as parsed so tests can use flag defaults (e.g. --test_tmpdir, which
# is required by absltest.TestCase.create_tempdir()).
if not _flags.FLAGS.is_parsed():
  _flags.FLAGS.mark_as_parsed()
