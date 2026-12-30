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
import html
from typing import Any, Optional, Sequence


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


def fmt_goodput_pct(pct: Optional[float]) -> str:
  """Formats a Goodput percentage, e.g. '97.25%'; 'n/a' for None."""
  # Two decimals, like the Goodput card of the timeline page.
  if pct is None:
    return 'n/a'
  return f'{pct:.2f}%'


_NOTE_MARKERS = ('*', '\u2020', '\u2021', '\u00a7', '\u00b6')


def escape_plotly_html(text: Any) -> str:
  """Escapes text for Plotly pseudo-HTML (titles, hovers, annotations).

  Plotly parses a subset of HTML tags (such as <a>, <b>, <span>) in text
  fields. Uses quote=False because interpolated values sit in element bodies
  rather than HTML attributes, keeping quotes and apostrophes readable.

  Args:
    text: Plain-text value to embed in Plotly HTML.

  Returns:
    Text with '&', '<', and '>' escaped as HTML entities.
  """
  return html.escape(str(text), quote=False)


def note_markers(notes: Sequence[str]) -> list[str]:
  """Returns a footnote marker per note ('' for an empty note).

  The same note text gets the same marker. After the five markers, they repeat
  doubled ('**', ...), then tripled, and so on.

  Args:
    notes: The note of each workload; '' for none.

  Returns:
    One marker per note.
  """
  by_note: dict[str, str] = {}
  for note in notes:
    if note and note not in by_note:
      count = len(by_note)
      base = _NOTE_MARKERS[count % len(_NOTE_MARKERS)]
      by_note[note] = base * (count // len(_NOTE_MARKERS) + 1)
  return [by_note.get(note, '') for note in notes]
