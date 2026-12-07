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

"""Data layer of the cross-run comparison of goodput and recovery metrics.

Reads the comparison config, loads the goodput logs of the workloads (from
files or Cloud Logging, with a cache), reads the model and scale of each
workload from the GKE audit log entry that created its JobSet, summarizes
each workload (Goodput, MTBI and the 10-phase recovery breakdown from
metrics.extract_recovery_incidents) and groups the summaries for the
comparison table. compare.py renders the comparison page from these.
"""

import concurrent.futures
import dataclasses
import datetime
import json
import os
import re
import threading
import time
from typing import Any, Callable, Optional, Sequence, TypeVar
import urllib.parse

from cloud_goodput.ml_goodput_measurement.timeline import builder
from cloud_goodput.ml_goodput_measurement.timeline import event_parser
from cloud_goodput.ml_goodput_measurement.timeline import events
from cloud_goodput.ml_goodput_measurement.timeline import log_fetcher
from cloud_goodput.ml_goodput_measurement.timeline import metrics


@dataclasses.dataclass(frozen=True)
class PhaseGroup:
  """Recovery sub-phases that are shown as one color in the comparison."""

  key: str
  label: str
  short: str  # Mini-bar text, e.g. '15% Wait'.
  brief: str  # Primary bottleneck text, e.g. 'Slice Wait 1.8m'.
  color: str
  phases: tuple[str, ...]


# Every recovery sub-phase belongs to exactly one group, so the group means of
# a workload add up to its mean MTTR. JIT compile overhead is counted in the
# XLA group, so the last group is Lost Progress (repeated steps, excl. JIT).
# The timeline page's "Wasted Progress" is Lost Progress plus that JIT compile,
# so phase 10 is not called Wasted Progress here.
PHASE_GROUPS: tuple[PhaseGroup, ...] = (
    PhaseGroup(
        key='infra',
        label='Slice Wait / Infra Recovery',
        short='Wait',
        brief='Slice Wait',
        color='#4285f4',
        phases=('fault_detection_teardown', 'slice_wait_reschedule'),
    ),
    PhaseGroup(
        key='init',
        label='Init (Pathways \u00b7 Mesh \u00b7 Data Init)',
        short='Init',
        brief='Init',
        color='#9aa0a6',
        phases=(
            'pathways_cluster_init',
            'tpu_mesh_model_init',
            'data_iterator_init',
            'first_batch_data_loading',
        ),
    ),
    PhaseGroup(
        key='restore',
        label='Ckpt / Snapshot Restore',
        short='Ckpt',
        brief='Ckpt Restore',
        color='#a142f4',
        phases=('checkpoint_restore',),
    ),
    PhaseGroup(
        key='xla',
        label='XLA (AOT + JIT)',
        short='XLA',
        brief='XLA Compile',
        color='#f9ab00',
        phases=('aot_xla_compilation', 'jit_compile_overhead'),
    ),
    PhaseGroup(
        key='lost',
        label='Lost Progress (Repeated Steps)',
        short='Lost',
        brief='Lost Progress',
        color='#ea4335',
        phases=('lost_progress',),
    ),
)

_SPEC_KEYS = (
    'workload_id',
    'label',
    'model',
    'group',
    'baseline',
    'timeline_url',
    'project_id',
    'start_time',
    'end_time',
    'entries_path',
    'shape',
    'note',
)
_CONFIG_KEYS = (
    'title',
    'subtitle',
    'description',
    'groups',
    'project_id',
    'start_time',
    'end_time',
    'model',
    'group',
    'workloads',
)
# Top-level config keys that are defaults for workloads that do not set them.
_DEFAULT_KEYS = ('project_id', 'start_time', 'end_time', 'model', 'group')
_GROUP_KEYS = ('name', 'description')
_SHAPE_RE = re.compile(r'(?<![0-9a-z])(\d+)x(\d+k?)(?![0-9a-z])', re.IGNORECASE)


def parse_shape(workload_id: str) -> str:
  """Returns the slice shape in a workload id, e.g. '4×1k' for 'pw-4x1k-1'."""
  m = _SHAPE_RE.search(workload_id)
  return f'{m.group(1)}\u00d7{m.group(2)}' if m else ''


_SCALE_RE = re.compile(r'(\d+)\s*[\u00d7x]\s*(\d+)(k?)', re.IGNORECASE)


def _shape_size(shape: str) -> Optional[tuple[int, int]]:
  """(slices, chips per slice) of a shape like '4×1k' (4, 1024), or None."""
  m = _SCALE_RE.fullmatch(shape.strip()) if shape else None
  if not m:
    return None
  return int(m.group(1)), int(m.group(2)) * (1024 if m.group(3) else 1)


def shape_chips(shape: str) -> Optional[int]:
  """Returns the chip count of a shape like '4×1k' (4096), or None."""
  size = _shape_size(shape)
  return size[0] * size[1] if size else None


def format_scale_chips(shape: str) -> str:
  """Returns the shape and its chip count, e.g. '4×1k (4,096)' for '4×1k'."""
  chips = shape_chips(shape)
  return f'{shape} ({chips:,})' if chips else shape


def format_chips(chips: int) -> str:
  """A chip count as in shapes: '1k' for 1024, '4k' for 4096, '64' for 64."""
  if chips >= 1024 and chips % 1024 == 0:
    return f'{chips // 1024}k'
  return str(chips)


@dataclasses.dataclass(frozen=True)
class JobSetInfo:
  """Model and scale of a workload, from the request that created its JobSet."""

  name: str = ''  # JobSet name, e.g. 'restart-4x1k-1'.
  model_name: str = ''  # model_name=... in the container args.
  slices: int = 0  # Replicas of the TPU replicated jobs.
  # Pods per replica × TPU chips per pod; 0 if the TPU jobs differ.
  chips_per_slice: int = 0
  accelerator: str = ''  # TPU node selector, e.g. 'tpu7x'.

  @property
  def shape(self) -> str:
    """E.g. '2×1k' for 2 slices of 1,024 chips; '' if unknown."""
    if not self.slices or not self.chips_per_slice:
      return ''
    return f'{self.slices}\u00d7{format_chips(self.chips_per_slice)}'

  def describe(self) -> str:
    """E.g. 'llama3.1-405b, 2×1k (2 slices × 1,024 chips, tpu7x)'."""
    slices = f'{self.slices} slice{"s" if self.slices != 1 else ""}'
    if self.shape:
      detail = f'{slices} \u00d7 {self.chips_per_slice:,} chips'
      if self.accelerator:
        detail += f', {self.accelerator}'
      scale = f'{self.shape} ({detail})'
    elif self.slices:
      scale = f'{slices}, chips per slice unknown'
    else:
      scale = 'no TPU jobs'
    return f'{self.model_name or "no model_name"}, {scale}'


def is_safe_link(url: Any) -> bool:
  """Returns whether `url` may be the href of a link: relative or http(s).

  The link is opened from the comparison page, so no javascript: or data:
  URLs. Browsers drop leading control characters, which urlsplit only strips
  since Python 3.10.12 and 3.11.4, so control characters are rejected.

  Args:
    url: The URL; '' (no link) is safe.

  Returns:
    Whether the URL is a relative path or an http(s) URL.
  """
  return (
      isinstance(url, str)
      and not any(ord(c) < 0x20 or ord(c) == 0x7F for c in url)
      and urllib.parse.urlsplit(url.strip()).scheme in ('', 'http', 'https')
  )


@dataclasses.dataclass
class WorkloadSpec:
  """A workload to compare and where to read its goodput logs from.

  Logs are read from entries_path (JSON list of log payloads) if set, else
  from Cloud Logging.
  """

  workload_id: str
  label: str = ''  # Recovery mode, e.g. 'Full JobSet restart'.
  model: str = ''  # Model column; defaults to the JobSet's model_name.
  group: str = ''  # Table group; defaults to 'model · scale'.
  baseline: bool = False  # Use as its group's baseline.
  timeline_url: str = ''  # Link to the workload's single-run timeline page.
  project_id: Optional[str] = None
  start_time: Optional[str] = None
  end_time: Optional[str] = None
  entries_path: Optional[str] = None
  # Scale, e.g. '2×1k'; the JobSet's is used when it is known.
  shape: str = ''
  note: str = ''

  @classmethod
  def from_dict(cls, d: dict[str, Any]) -> 'WorkloadSpec':
    unknown = sorted(set(d) - set(_SPEC_KEYS))
    if unknown:
      raise ValueError(
          f'Unknown workload keys {unknown}; allowed keys: {list(_SPEC_KEYS)}'
      )
    if not d.get('workload_id'):
      raise ValueError(f'Workload without a workload_id: {d}')
    if not isinstance(d.get('baseline', False), bool):
      raise ValueError(
          f'"baseline" must be true or false: {d["workload_id"]} has'
          f' {d["baseline"]!r}.'
      )
    timeline_url = d.get('timeline_url') or ''
    if not is_safe_link(timeline_url):
      raise ValueError(
          '"timeline_url" must be a relative path or an http(s) URL:'
          f' {d["workload_id"]} has {timeline_url!r}.'
      )
    return cls(**d)


@dataclasses.dataclass
class GroupInfo:
  """A table group (usually a model plus a scale range); order and header."""

  name: str
  description: str = ''

  @classmethod
  def from_item(cls, item: Any) -> 'GroupInfo':
    if isinstance(item, str):
      return cls(name=item)
    if not isinstance(item, dict):
      raise ValueError(f'A group must be a name or an object: {item!r}')
    unknown = sorted(set(item) - set(_GROUP_KEYS))
    if unknown:
      raise ValueError(
          f'Unknown group keys {unknown}; allowed keys: {list(_GROUP_KEYS)}'
      )
    if not item.get('name'):
      raise ValueError(f'Group without a name: {item}')
    return cls(name=item['name'], description=item.get('description') or '')


@dataclasses.dataclass
class ComparisonConfig:
  """Workloads to compare plus the page title, subtitle and groups."""

  workloads: list[WorkloadSpec]
  title: str = ''
  subtitle: str = ''
  description: str = ''  # Paragraph above the comparison table.
  groups: list[GroupInfo] = dataclasses.field(default_factory=list)


def name_key(text: str) -> str:
  """Lower-cased text without spaces and with 'x' for '×'.

  Group names that only differ in these match, and shapes are found in group
  names and descriptions with it.

  Args:
    text: A group name, description or shape.

  Returns:
    The normalized text.
  """
  return re.sub(r'\s+', '', text).lower().replace('\u00d7', 'x')


def _check_baselines(members: Sequence[tuple[str, str, bool]]) -> None:
  """Raises ValueError if a group has more than one "baseline": true.

  Args:
    members: (group, workload id, baseline) of each workload.
  """
  baselines: dict[str, list[str]] = {}
  names: dict[str, str] = {}
  for group, workload_id, is_baseline in members:
    if is_baseline:
      key = name_key(group)
      names.setdefault(key, group)
      baselines.setdefault(key, []).append(workload_id)
  for key, workload_ids in baselines.items():
    if len(workload_ids) > 1:
      group = names[key]
      where = f'group {group!r}' if group else 'the workloads without a group'
      raise ValueError(
          f'More than one "baseline": true in {where}:'
          f' {", ".join(workload_ids)}. Set it on at most one workload per'
          ' group.'
      )


def config_from_dict(
    raw: dict[str, Any], base_dir: Optional[str] = None
) -> ComparisonConfig:
  """Builds a ComparisonConfig from a parsed JSON config.

  Top-level project_id, start_time, end_time, model and group are defaults for
  workloads that do not set them. A workload can be a bare workload id string.
  Relative entries_path values are resolved against base_dir. A workload
  without a group is grouped by its model and scale once they are known (see
  summarize_workload); optional "groups" list the table groups (a name or
  {"name", "description"}) in display order. At most one workload per group
  can set "baseline": true; this is checked here for workloads with a group,
  and by group_summaries for the others.

  Args:
    raw: The parsed JSON object.
    base_dir: Directory of the config file.

  Returns:
    The comparison config.
  """
  if not isinstance(raw, dict):
    raise ValueError('The comparison config must be a JSON object.')
  unknown = sorted(set(raw) - set(_CONFIG_KEYS))
  if unknown:
    raise ValueError(
        f'Unknown config keys {unknown}; allowed keys: {list(_CONFIG_KEYS)}'
    )
  items = raw.get('workloads')
  if not items or not isinstance(items, list):
    raise ValueError(
        'The comparison config needs a non-empty "workloads" list.'
    )
  group_items = raw.get('groups') or []
  if not isinstance(group_items, list):
    raise ValueError('"groups" must be a list of names or objects.')
  defaults = {k: raw[k] for k in _DEFAULT_KEYS if raw.get(k)}
  specs = []
  for item in items:
    if isinstance(item, str):
      item = {'workload_id': item}
    spec = WorkloadSpec.from_dict({**defaults, **item})
    if base_dir and spec.entries_path and not os.path.isabs(spec.entries_path):
      spec.entries_path = os.path.join(base_dir, spec.entries_path)
    specs.append(spec)
  _check_baselines(
      [(s.group, s.workload_id, s.baseline) for s in specs if s.group]
  )
  return ComparisonConfig(
      workloads=specs,
      title=raw.get('title') or '',
      subtitle=raw.get('subtitle') or '',
      description=raw.get('description') or '',
      groups=[GroupInfo.from_item(g) for g in group_items],
  )


def load_config(path: str) -> ComparisonConfig:
  """Reads a JSON comparison config file (see config_from_dict)."""
  with open(path, encoding='utf-8') as f:
    raw = json.load(f)
  return config_from_dict(raw, base_dir=os.path.dirname(os.path.abspath(path)))


def read_entries_file(path: str) -> list[dict[str, Any]]:
  """Reads log payloads from a JSON list or an entries cache file."""
  with open(path, encoding='utf-8') as f:
    data = json.load(f)
  if isinstance(data, dict):
    data = data.get('entries', [])
  if not isinstance(data, list):
    raise ValueError(f'{path}: expected a JSON list of log entries.')
  return data


def display_name(spec: WorkloadSpec) -> str:
  """Returns 'label (workload_id)', or the workload id without a label."""
  if spec.label and spec.label != spec.workload_id:
    return f'{spec.label} ({spec.workload_id})'
  return spec.workload_id


def _is_deadline_error(e: Exception) -> bool:
  names = {cls.__name__ for cls in type(e).__mro__}
  return 'DeadlineExceeded' in names or 'deadline' in str(e).lower()


_T = TypeVar('_T')


def _with_quota_retries(workload_id: str, fetch: Callable[[], _T]) -> _T:
  """Calls fetch, retrying it on Cloud Logging quota errors."""
  waits = log_fetcher.QUOTA_RETRY_WAITS_S
  for attempt, wait_s in enumerate(waits, start=1):
    try:
      return fetch()
    except Exception as e:  # pylint: disable=broad-exception-caught
      if not log_fetcher.is_quota_error(e):
        raise
      print(
          f'  {workload_id}: Cloud Logging quota exceeded; retrying in'
          f' {wait_s}s ({attempt}/{len(waits)}).'
      )
      time.sleep(wait_s)
  return fetch()


def load_entries(
    spec: WorkloadSpec,
    project_id: str,
    cache_dir: Optional[str] = None,
    refresh: bool = False,
) -> list[dict[str, Any]]:
  """Returns the goodput log entries of a workload.

  Reads spec.entries_path if it is set; otherwise fetches the logs from Cloud
  Logging (see log_fetcher.fetch_log_entries). With cache_dir, the fetched
  entries and their timestamps are saved to <cache_dir>/<workload_id>.json,
  even if there are none. Later calls read that file instead of Cloud
  Logging while the project and workload are the same and the requested time
  range is within the cached one (see _cached_entries); entries outside the
  requested range are left out. The file is not refreshed automatically,
  e.g. for a job that was still running when it was read.

  Args:
    spec: The workload.
    project_id: GCP project used when spec.project_id is not set.
    cache_dir: Optional directory for cached entries.
    refresh: Fetch the logs even if they are cached, and update the cache.

  Returns:
    The log entry payloads.
  """
  if spec.entries_path:
    return read_entries_file(spec.entries_path)

  # The workload id names the cache file, so check it before reading the file.
  log_fetcher.check_workload_id(spec.workload_id)
  project = spec.project_id or project_id
  query = {
      'project_id': project,
      'workload_id': spec.workload_id,
      'start_time': spec.start_time,
      'end_time': spec.end_time,
  }
  cache_path = (
      os.path.join(cache_dir, f'{spec.workload_id}.json') if cache_dir else None
  )
  if cache_path and not refresh:
    cached = _read_json(cache_path)
    entries = _cached_entries(cached, query) if cached else None
    if cached and entries is not None:
      fetched_at = cached.get('fetched_at')
      print(
          f'  Using cached entries from {cache_path}'
          + (f', read at {fetched_at}.' if fetched_at else '')
      )
      if _read_before_end(cached, query):
        print(
            '  NOTE: the cache was read before the end of the time range;'
            ' logs written later are not in it (--refresh_cache reads them).'
        )
      return entries

  if not spec.start_time:
    print(
        f'  WARNING: no start_time for {spec.workload_id}. Without a time'
        ' range, Cloud Logging only returns the last 24 hours of logs.'
    )
  timed = log_fetcher.fetch_log_entries(
      project, spec.workload_id, spec.start_time, spec.end_time
  )
  entries = [payload for _, payload in timed]
  if cache_path:
    now = datetime.datetime.now(datetime.timezone.utc)
    _write_cache(
        cache_path,
        {
            'query': query,
            'fetched_at': now.isoformat(timespec='seconds'),
            'timestamps': [timestamp for timestamp, _ in timed],
            'entries': entries,
        },
    )
  return entries


def _parse_time(value: Any) -> datetime.datetime:
  """Parses an ISO 8601 time; a time without a UTC offset is in UTC.

  Args:
    value: The time, e.g. '2026-01-21T18:00:00-08:00'.

  Returns:
    The time with its time zone.

  Raises:
    ValueError: value is not such a time.
  """
  if not isinstance(value, str):
    raise ValueError(f'Not a time: {value!r}')
  t = datetime.datetime.fromisoformat(value.strip().replace('Z', '+00:00'))
  return t if t.tzinfo else t.replace(tzinfo=datetime.timezone.utc)


def _cached_entries(
    cached: dict[str, Any], query: dict[str, Any]
) -> Optional[list[dict[str, Any]]]:
  """The entries of a cache file in the time range of a query, or None.

  A cache file is used for the same query, and for a query with the same
  project and workload whose time range is within the cached one. A query
  without a start or end time is covered by any cached one; a cache without
  one only covers a query without it.

  Args:
    cached: The data of a cache file (see load_entries).
    query: The project, workload and time range to read.

  Returns:
    The cached entries from the query's start to its end time (inclusive), or
    None if the cache does not cover the query.
  """
  entries = cached.get('entries')
  old = cached.get('query')
  if not isinstance(entries, list) or not isinstance(old, dict):
    return None
  if old == query:
    return entries
  timestamps = cached.get('timestamps')
  if (
      old.get('project_id') != query['project_id']
      or old.get('workload_id') != query['workload_id']
      or not isinstance(timestamps, list)
      or len(timestamps) != len(entries)
  ):
    return None  # Another workload, or written by an earlier version.
  try:
    start = _parse_time(query['start_time']) if query['start_time'] else None
    end = _parse_time(query['end_time']) if query['end_time'] else None
    if start and not (
        old.get('start_time') and _parse_time(old['start_time']) <= start
    ):
      return None
    if end and not (
        old.get('end_time') and end <= _parse_time(old['end_time'])
    ):
      return None
  except ValueError:
    return None
  kept = []
  for timestamp, entry in zip(timestamps, entries):
    try:
      t = _parse_time(timestamp)
    except ValueError:
      t = None  # Kept: Cloud Logging returned it for the cached range.
    if t is None or ((not start or t >= start) and (not end or t <= end)):
      kept.append(entry)
  return kept


def _read_before_end(cached: dict[str, Any], query: dict[str, Any]) -> bool:
  """True if a cache file was read before the end of a query's time range.

  The range ends at the query's end time, else at the cached one; without
  either, logs written after the cache was read are missing from it.

  Args:
    cached: The data of a cache file that covers the query.
    query: The project, workload and time range to read.
  """
  fetched_at = cached.get('fetched_at')
  if not fetched_at:
    return False  # Written by an earlier version; the read time is unknown.
  end = query['end_time'] or (cached.get('query') or {}).get('end_time')
  try:
    return not end or _parse_time(end) > _parse_time(fetched_at)
  except ValueError:
    return False


def _read_json(path: str) -> Optional[dict[str, Any]]:
  """The data of a JSON cache file, or None if it is missing or unreadable."""
  if not os.path.exists(path):
    return None
  try:
    with open(path, encoding='utf-8') as f:
      data = json.load(f)
  except (OSError, ValueError) as e:
    print(f'  Ignoring unreadable cache file {path}: {e}')
    return None
  return data if isinstance(data, dict) else None


def _read_cache(
    path: Optional[str], query: dict[str, Any]
) -> Optional[dict[str, Any]]:
  """Returns the data of a cache file if it was written for the same query."""
  cached = _read_json(path) if path else None
  if cached is not None and cached.get('query') == query:
    return cached
  return None


def _write_cache(path: str, data: dict[str, Any]) -> None:
  """Saves data as JSON; prints a warning instead of raising on failure.

  The data is written to a temporary file that is then renamed, so an
  interrupted run, or two workloads with the same id, never leave a partial
  cache file.

  Args:
    path: The cache file.
    data: JSON-serializable data.
  """
  tmp_path = f'{path}.{os.getpid()}.{threading.get_ident()}.tmp'
  try:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(tmp_path, 'w', encoding='utf-8') as f:
      json.dump(data, f)
    os.replace(tmp_path, path)
  except (OSError, TypeError, ValueError) as e:
    print(f'  WARNING: could not write cache file {path}: {e}')
    if os.path.exists(tmp_path):
      os.remove(tmp_path)


# The TPU replicated jobs of a JobSet are those whose containers use this
# resource; the node selector names the TPU type.
_TPU_RESOURCE = 'google.com/tpu'
_TPU_ACCELERATOR_SELECTOR = 'cloud.google.com/gke-tpu-accelerator'
# model_name=... or --model_name=..., but not e.g. base_model_name=...
_MODEL_NAME_RE = re.compile(r'(?<![\w.\-])(?:--)?model_name=[\'"]?([\w.\-]+)')
# The JobSet create entry of a workload is searched from _JOBSET_LOOKBACK
# before to _JOBSET_SLACK after its first goodput event, newest first.
_JOBSET_LOOKBACK = datetime.timedelta(days=2)
_JOBSET_SLACK = datetime.timedelta(minutes=10)


def _number(value: Any) -> Optional[float]:
  """A JSON number or numeric string as a float, else None."""
  if isinstance(value, bool):
    return None
  if isinstance(value, (int, float)):
    return float(value)
  if not isinstance(value, str):
    return None
  try:
    return float(value)
  except ValueError:
    return None


def _container_text(container: dict[str, Any]) -> str:
  """The command and args of a container as one string."""
  parts = []
  for key in ('command', 'args'):
    value = container.get(key) or []
    parts.extend(value if isinstance(value, list) else [value])
  return ' '.join(str(p) for p in parts)


def parse_jobset_request(proto: dict[str, Any]) -> Optional[JobSetInfo]:
  """Reads the model and scale from a jobsets.create audit log entry.

  The TPU replicated jobs are those whose containers use google.com/tpu
  chips. Their replicas add up to the slice count, and their chips per slice
  are the pods per replica (parallelism) times the chips per pod. model_name
  is the first model_name=... in the command or args of any container, e.g.
  of the Pathways head job.

  Args:
    proto: The protoPayload of the audit log entry.

  Returns:
    The JobSet info, or None if it has no TPU jobs and no model_name.
  """
  request = proto.get('request') or {}
  name = (request.get('metadata') or {}).get('name') or str(
      proto.get('resourceName', '')
  ).rsplit('/', 1)[-1]
  slices = 0
  chips_per_slice = set()
  accelerators = []
  model_name = ''
  for job in (request.get('spec') or {}).get('replicatedJobs') or []:
    job_spec = (job.get('template') or {}).get('spec') or {}
    pod_spec = (job_spec.get('template') or {}).get('spec') or {}
    chips_per_pod = 0.0
    for container in pod_spec.get('containers') or []:
      resources = container.get('resources') or {}
      chips = _number((resources.get('limits') or {}).get(_TPU_RESOURCE))
      if chips is None:
        chips = _number((resources.get('requests') or {}).get(_TPU_RESOURCE))
      chips_per_pod += chips or 0.0
      if not model_name:
        m = _MODEL_NAME_RE.search(_container_text(container))
        model_name = m.group(1) if m else ''
    if chips_per_pod <= 0:
      continue
    # Kubernetes defaults replicas and parallelism to 1.
    replicas = _number(job.get('replicas'))
    pods = _number(job_spec.get('parallelism'))
    slices += int(1 if replicas is None else replicas)
    chips_per_slice.add(int((1 if pods is None else pods) * chips_per_pod))
    accelerator = (pod_spec.get('nodeSelector') or {}).get(
        _TPU_ACCELERATOR_SELECTOR
    )
    if accelerator and accelerator not in accelerators:
      accelerators.append(accelerator)
  if not slices and not model_name:
    return None
  return JobSetInfo(
      name=name,
      model_name=model_name,
      slices=slices,
      chips_per_slice=chips_per_slice.pop() if len(chips_per_slice) == 1 else 0,
      accelerator='/'.join(accelerators),
  )


def _first_event_time(
    entries: Sequence[dict[str, Any]],
) -> Optional[datetime.datetime]:
  """The earliest *_time value (Unix seconds) of goodput log payloads."""
  times = []
  for entry in entries:
    if not isinstance(entry, dict):
      continue
    for key, value in entry.items():
      t = _number(value) if key.endswith('_time') else None
      if t is not None and t > 1e9:
        times.append(t)
  if not times:
    return None
  return datetime.datetime.fromtimestamp(min(times), tz=datetime.timezone.utc)


def load_jobset(
    spec: WorkloadSpec,
    project_id: str,
    first_event: datetime.datetime,
    cache_dir: Optional[str] = None,
    refresh: bool = False,
) -> Optional[JobSetInfo]:
  """Returns the model and scale from the JobSet create entry of a workload.

  Searches the Admin Activity audit log for the newest jobsets.create entry of
  <workload_id> or pw-<workload_id> from _JOBSET_LOOKBACK before to
  _JOBSET_SLACK after first_event (see log_fetcher.fetch_jobset_create),
  retrying on quota errors. With cache_dir, the result, also when no entry is
  found, is saved to <cache_dir>/<workload_id>.jobset.json and reused for the
  same project and first_event.

  Args:
    spec: The workload.
    project_id: GCP project used when spec.project_id is not set.
    first_event: The first goodput event of the workload.
    cache_dir: Optional directory for the cached result.
    refresh: Look the JobSet up even if it is cached, and update the cache.

  Returns:
    The JobSet info, or None if no create entry is found.
  """
  log_fetcher.check_workload_id(spec.workload_id)
  project = spec.project_id or project_id
  query = {
      'project_id': project,
      'workload_id': spec.workload_id,
      'first_event': first_event.isoformat(),
      'lookback_s': _JOBSET_LOOKBACK.total_seconds(),
  }
  cache_path = (
      os.path.join(cache_dir, f'{spec.workload_id}.jobset.json')
      if cache_dir
      else None
  )
  cached = None if refresh else _read_cache(cache_path, query)
  if cached is not None:
    info = cached.get('jobset')
    try:
      return JobSetInfo(**info) if info else None
    except TypeError:
      pass  # Written by another version of this tool; look it up again.
  proto = _with_quota_retries(
      spec.workload_id,
      lambda: log_fetcher.fetch_jobset_create(
          project,
          spec.workload_id,
          first_event - _JOBSET_LOOKBACK,
          first_event + _JOBSET_SLACK,
      ),
  )
  info = parse_jobset_request(proto) if proto else None
  if cache_path:
    _write_cache(
        cache_path,
        {'query': query, 'jobset': dataclasses.asdict(info) if info else None},
    )
  return info


def _same_shape(a: str, b: str) -> bool:
  size_a, size_b = _shape_size(a), _shape_size(b)
  if size_a and size_b:
    return size_a == size_b
  return name_key(a) == name_key(b)


def _model_key(model: str) -> str:
  """Letters and digits only, e.g. 'llama31405b' for 'Llama-3.1-405B'."""
  return re.sub(r'[^0-9a-z]', '', model.lower())


def jobset_warnings(spec: WorkloadSpec, jobset: JobSetInfo) -> list[str]:
  """Says where the config or the workload id disagrees with the JobSet.

  The JobSet's scale is used instead of the config's shape and the shape in
  the workload id, and the config's model is shown instead of the JobSet's
  model_name; see summarize_workload.

  Args:
    spec: The workload.
    jobset: Its JobSet.

  Returns:
    One warning per disagreement.
  """
  warnings = []
  if jobset.shape:
    for shape, where in (
        (spec.shape, 'the config'),
        (parse_shape(spec.workload_id), 'the workload id'),
    ):
      if shape and not _same_shape(shape, jobset.shape):
        warnings.append(
            f"shape {shape} in {where} differs from the JobSet's"
            f' {jobset.shape}; using {jobset.shape}.'
        )
    # A group named after one scale, e.g. 'Llama-3.1-405B · 4×1k'.
    group_shapes = [m.group(0) for m in _SCALE_RE.finditer(spec.group)]
    if len(group_shapes) == 1 and not _same_shape(
        group_shapes[0], jobset.shape
    ):
      warnings.append(
          f'shape {group_shapes[0]} in group {spec.group!r} differs from the'
          f" JobSet's {jobset.shape}."
      )
  if (
      spec.model
      and jobset.model_name
      and _model_key(spec.model) != _model_key(jobset.model_name)
  ):
    warnings.append(
        f"model {spec.model!r} in the config differs from the JobSet's"
        f' model_name {jobset.model_name!r}; showing {spec.model!r}.'
    )
  return warnings


@dataclasses.dataclass
class LoadedWorkload:
  """The logs of one workload, or why they could not be loaded."""

  spec: WorkloadSpec
  # Goodput log payloads.
  entries: list[dict[str, Any]] = dataclasses.field(default_factory=list)
  # Why the workload is skipped; empty if its logs were loaded.
  error: str = ''
  # Model and scale from its JobSet, if looked up and found.
  jobset: Optional[JobSetInfo] = None
  # Printed under the workload's status line, e.g. its JobSet and warnings.
  messages: list[str] = dataclasses.field(default_factory=list)


def _load_error(e: Exception) -> str:
  detail = f'{type(e).__name__}: {e}' if str(e) else type(e).__name__
  message = f'failed to load its logs: {detail}'.rstrip('. ')
  if _is_deadline_error(e):
    message += '. Try a narrower time range for this workload'
  return message + '.'


def _lookup_jobset(
    spec: WorkloadSpec,
    project_id: str,
    entries: Sequence[dict[str, Any]],
    cache_dir: Optional[str],
    refresh: bool = False,
) -> tuple[Optional[JobSetInfo], list[str]]:
  """load_jobset for a loaded workload; returns the JobSet and messages."""
  fallback = 'using the config and the workload id.'
  first_event = _first_event_time(entries)
  if first_event is None:
    return None, [f'JobSet not looked up (no event times); {fallback}']
  try:
    jobset = load_jobset(
        spec, project_id, first_event, cache_dir=cache_dir, refresh=refresh
    )
  except Exception as e:  # pylint: disable=broad-exception-caught
    detail = f'{type(e).__name__}: {e}'
    return None, [f'JobSet lookup failed ({detail}); {fallback}']
  if jobset is None:
    days = _JOBSET_LOOKBACK.days
    return None, [
        f'No JobSet create entry in the {days} days before the first goodput'
        f' event ({first_event:%Y-%m-%d %H:%M}Z); {fallback}'
    ]
  return jobset, [f'JobSet {jobset.name}: {jobset.describe()}'] + [
      f'WARNING: {w}' for w in jobset_warnings(spec, jobset)
  ]


def load_workloads(
    specs: Sequence[WorkloadSpec],
    project_id: str,
    cache_dir: Optional[str] = None,
    max_parallel: int = 4,
    jobset_lookup: bool = False,
    refresh: bool = False,
) -> list[LoadedWorkload]:
  """Loads the logs of several workloads, up to max_parallel at a time.

  Cloud Logging queries take seconds to minutes and are I/O bound, so they
  run in a thread pool. A workload whose logs cannot be loaded, or that has
  no log entries, gets an error message instead of stopping the others.

  Args:
    specs: The workloads.
    project_id: GCP project used when a spec has no project_id.
    cache_dir: Optional directory for cached entries and JobSets; see
      load_entries and load_jobset.
    max_parallel: Maximum number of workloads loaded at the same time.
    jobset_lookup: Also read the model and scale of the workloads whose logs
      come from Cloud Logging from their JobSet; see load_jobset. A failed
      lookup only adds a message.
    refresh: Read the logs and JobSets from Cloud Logging even if they are
      cached, and update the cache.

  Returns:
    One LoadedWorkload per spec, in the order of specs.
  """

  def load(spec: WorkloadSpec) -> LoadedWorkload:
    entries = load_entries(
        spec, project_id, cache_dir=cache_dir, refresh=refresh
    )
    if not entries:
      return LoadedWorkload(
          spec,
          error=(
              'no goodput log entries found; check project_id, workload_id'
              ' and the time range.'
          ),
      )
    result = LoadedWorkload(spec, entries=entries)
    if jobset_lookup and not spec.entries_path:
      result.jobset, result.messages = _lookup_jobset(
          spec, project_id, entries, cache_dir, refresh=refresh
      )
    return result

  loaded: dict[int, LoadedWorkload] = {}
  pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, max_parallel))
  try:
    futures = {pool.submit(load, spec): i for i, spec in enumerate(specs)}
    for future in concurrent.futures.as_completed(futures):
      i = futures[future]
      try:
        result = future.result()
      except Exception as e:  # pylint: disable=broad-exception-caught
        result = LoadedWorkload(specs[i], error=_load_error(e))
      loaded[i] = result
      if result.error:
        status = f'SKIPPED, {result.error}'
      else:
        status = f'{len(result.entries)} log entries.'
      print(f'  {display_name(result.spec)}: {status}')
      for message in result.messages:
        print(f'    {message}')
  finally:
    # On Ctrl+C, do not start the workloads that are still queued.
    pool.shutdown(wait=False, cancel_futures=True)
  return [loaded[i] for i in range(len(specs))]


@dataclasses.dataclass
class WorkloadSummary:
  """Comparison metrics of one workload."""

  workload_id: str
  label: str
  model: str = ''
  group: str = ''  # Table group: the spec's group, else 'model · scale'.
  baseline_override: bool = False  # "baseline": true in the config.
  timeline_url: str = ''
  shape: str = ''
  note: str = ''
  goodput_pct: Optional[float] = None  # None if Goodput is unavailable.
  total_job_time_s: float = 0.0
  last_step: int = 0
  mtbi_s: float = 0.0
  rec_stats: metrics.RecoverySummaryStats = dataclasses.field(
      default_factory=metrics.RecoverySummaryStats
  )

  @property
  def num_incidents(self) -> int:
    return self.rec_stats.num_incidents

  @property
  def mean_mttr_s(self) -> float:
    return self.rec_stats.mean_mttr_s

  @property
  def mean_time_to_recover_s(self) -> float:
    """Mean downtime + JIT compile overhead (phases 1-9)."""
    if not self.num_incidents:
      return 0.0
    return self.rec_stats.mean_downtime_s + self.phase_mean_s(
        'jit_compile_overhead'
    )

  @property
  def mean_lost_progress_s(self) -> float:
    return self.rec_stats.mean_lost_progress_s

  @property
  def baseline_step_time_s(self) -> float:
    return self.rec_stats.baseline_step_time_s

  def phase_mean_s(self, phase: str) -> float:
    return float(self.rec_stats.phase_stats.get(phase, {}).get('mean', 0.0))

  def group_mean_s(self, group: PhaseGroup) -> float:
    return sum(self.phase_mean_s(p) for p in group.phases)

  def group_share_pct(self, group: PhaseGroup) -> float:
    if self.mean_mttr_s <= 0:
      return 0.0
    return self.group_mean_s(group) / self.mean_mttr_s * 100.0


# Footnote of a workload whose goodput log has no training steps.
_NO_STEPS_NOTE = 'Goodput n/a: no training step events in its goodput log.'


def _has_steps(segments: Sequence[builder.Segment]) -> bool:
  """Whether the timeline has training steps, productive or repeated."""
  return any(
      s.kind in (events.EventType.STEP_BLOCK, events.EventType.WASTED_PROGRESS)
      for s in segments
  )


def summarize_workload(
    entries: list[dict[str, Any]],
    spec: WorkloadSpec,
    jobset: Optional[JobSetInfo] = None,
) -> WorkloadSummary:
  """Computes the comparison metrics of one workload.

  Without training steps (e.g. a goodput log with only checkpoint events),
  Goodput is n/a and the job time 0, and a footnote is added to the note.

  The model is the config's, else the JobSet's model_name. The scale is the
  JobSet's slices × chips per slice, else the config's shape, else the shape
  in the workload id. The table group is the config's, else 'model · scale',
  e.g. 'Llama-3.1-405B · 2×1k'.

  Args:
    entries: Goodput log payloads.
    spec: The workload.
    jobset: The workload's JobSet, if known; see load_jobset.

  Returns:
    The workload summary.
  """
  segments = builder.build_timeline(event_parser.parse_entries(entries))
  rec_stats = metrics.extract_recovery_incidents(entries, segments)
  mtbi_s = metrics.calculate_timeline_metrics(segments)['mtbi']

  goodput_pct = None
  total_job_time_s = 0.0
  last_step = 0
  note = spec.note
  if not _has_steps(segments):
    # cloud_goodput reports 0% for logs without steps (e.g. only checkpoint
    # events), over a job time that spans just those events. Show n/a and no
    # job time instead, and say why in a footnote.
    note = note.strip()
    if note and not note.endswith(('.', '!', '?')):
      note += '.'
    note = f'{note} {_NO_STEPS_NOTE}'.lstrip()
  else:
    try:
      # calculate_goodput_metrics appends job start/end entries to a list, so
      # give it a copy.
      goodput_val, _, last_step, total_job_time_s = (
          metrics.calculate_goodput_metrics(list(entries), spec.workload_id)
      )
      if total_job_time_s > 0:
        goodput_pct = float(goodput_val)
    except Exception as e:  # pylint: disable=broad-exception-caught
      print(f'  Goodput unavailable for {spec.workload_id}: {e}')

  model = spec.model or (jobset.model_name if jobset else '')
  shape = (
      (jobset.shape if jobset else '')
      or spec.shape
      or parse_shape(spec.workload_id)
  )
  return WorkloadSummary(
      workload_id=spec.workload_id,
      label=spec.label or spec.workload_id,
      model=model,
      group=spec.group or ' \u00b7 '.join(p for p in (model, shape) if p),
      baseline_override=spec.baseline,
      timeline_url=spec.timeline_url,
      shape=shape,
      note=note,
      goodput_pct=goodput_pct,
      total_job_time_s=float(total_job_time_s),
      last_step=int(last_step or 0),
      mtbi_s=float(mtbi_s),
      rec_stats=rec_stats,
  )


@dataclasses.dataclass
class SummaryGroup:
  """Workloads shown under one group row and in one chart."""

  name: str
  description: str
  summaries: list[WorkloadSummary]
  # The workload that the group's "vs. baseline" changes, "N× faster/slower
  # MTTR" text and MTTR colors compare with; see _pick_baseline.
  baseline: Optional[WorkloadSummary] = None


_OTHER_GROUP = 'Other'


def _pick_baseline(
    summaries: Sequence[WorkloadSummary],
) -> Optional[WorkloadSummary]:
  """Returns the baseline of a group of workloads.

  That is the workload with "baseline": true, else the first workload with
  recovery incidents, else the first workload (its Goodput is still compared).
  A "baseline": true workload whose logs could not be loaded has no summary,
  so the default applies then. One whose logs have no Goodput or no incidents
  stays the baseline; see compare_model.baseline_note.

  Args:
    summaries: The workloads of the group, in display order.

  Returns:
    The baseline, or None if there are no workloads.
  """
  for s in summaries:
    if s.baseline_override:
      return s
  for s in summaries:
    if s.num_incidents:
      return s
  return summaries[0] if summaries else None


def check_baselines(summaries: Sequence[WorkloadSummary]) -> None:
  """Raises ValueError if a table group has more than one "baseline": true."""
  _check_baselines(
      [(s.group, s.workload_id, s.baseline_override) for s in summaries]
  )


def group_summaries(
    summaries: Sequence[WorkloadSummary], groups: Sequence[GroupInfo] = ()
) -> list[SummaryGroup]:
  """Groups workloads by WorkloadSummary.group and picks each baseline.

  Groups listed in `groups` come first, in that order; other groups follow in
  order of first appearance. Names match without case and spaces, and with
  'x' for '×'; a listed group is shown with its name from `groups`. When some
  workloads have a group and others do not, the ungrouped ones are listed
  last under 'Other'. Without any group, all workloads form one unnamed group.
  See _pick_baseline for the baseline of a group.

  Args:
    summaries: The workloads.
    groups: Group order and descriptions from the config.

  Returns:
    The non-empty groups in display order.

  Raises:
    ValueError: If a group has more than one "baseline": true workload.
  """
  check_baselines(summaries)
  by_key: dict[str, list[WorkloadSummary]] = {
      name_key(g.name): [] for g in groups
  }
  names = {name_key(g.name): g.name for g in groups}
  descriptions = {name_key(g.name): g.description for g in groups}
  for s in summaries:
    key = name_key(s.group)
    by_key.setdefault(key, []).append(s)
    names.setdefault(key, s.group)
  has_groups = any(s.group for s in summaries)
  result = []
  for key, items in by_key.items():
    if not items:
      continue
    result.append(
        SummaryGroup(
            name=names[key] or (_OTHER_GROUP if has_groups else ''),
            description=descriptions.get(key, ''),
            summaries=items,
            baseline=_pick_baseline(items),
        )
    )
  # Ungrouped workloads go last; the sort is stable.
  result.sort(
      key=lambda g: has_groups and not any(s.group for s in g.summaries)
  )
  return result
