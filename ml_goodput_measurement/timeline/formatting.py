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

"""Text formatting shared by the timeline and comparison pages."""

import datetime


def to_dt(unix: float) -> datetime.datetime:
  """Returns the UTC datetime of a unix timestamp."""
  return datetime.datetime.fromtimestamp(unix, tz=datetime.timezone.utc)


def fmt_dt(unix: float) -> str:
  """Formats a unix timestamp, e.g. '2026-01-02 03:04:05 UTC'."""
  return to_dt(unix).strftime('%Y-%m-%d %H:%M:%S') + ' UTC'


def fmt_duration(seconds: float) -> str:
  """Formats a duration in seconds, minutes or hours, e.g. '1.5m'."""
  if seconds < 60:
    return f'{seconds:.1f}s'
  if seconds < 3600:
    return f'{seconds / 60:.1f}m'
  return f'{seconds / 3600:.2f}h'


def plural(n: int, word: str) -> str:
  """Returns e.g. '1 workload' or '3 workloads'."""
  return f'{n} {word}{"s" if n != 1 else ""}'
