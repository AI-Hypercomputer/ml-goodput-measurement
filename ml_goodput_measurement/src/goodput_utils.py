"""Goodput Utility Classes and Helpers."""

import dataclasses
import datetime
import enum
import logging
import math
from typing import Any, Optional, TypedDict, Union

import numpy as np
import requests
from scipy import stats
from urllib3.util import retry


Retry = retry.Retry
_TIMESTAMP_SUFFIXES = ('_time', '_timestamp', '_at')
_MIN_POSIX_TIMESTAMP = -62135596800.0  # 0001-01-01T00:00:00Z
_MAX_POSIX_TIMESTAMP = 253402300799.0  # 9999-12-31T23:59:59Z
_METADATA_SERVER_URL = 'http://metadata.google.internal/computeMetadata/v1/'
_METADATA_HEADERS = {'Metadata-Flavor': 'Google'}

MACHINE_TYPE_TO_ACCELERATOR_TYPE_MAPPING = {
    'tpu7x': 'TPU-7x',
    'ct6e': 'TPU-v6e',
    'ct5p': 'TPU-v5p',
    'ct5lp': 'TPU-v5e',
    'ct5l': 'TPU-v5e',
    'ct4p': 'TPU-v4p',
    'ct3p': 'TPU-v3',
    'ct3': 'TPU-v3',
    'tpu-v2': 'TPU-v2',
    'tpu': 'TPU',
    'a3-edgegpu': 'NVIDIA-H100',
    'a3-highgpu': 'NVIDIA-H100',
    'a3-megagpu': 'NVIDIA-H100',
    'a3-ultragpu': 'NVIDIA-H200',
    'a4-highgpu': 'NVIDIA-B200',
    'a4x-highgpu': 'NVIDIA-GB200',
    'a4x-maxgpu': 'NVIDIA-GB300',
    'a5x-highgpu': 'NVIDIA-VR200',
    'a2': 'NVIDIA-A100',
    'gpu': 'GPU',
}


@dataclasses.dataclass
class GCPOptions:
  project_id: Optional[str] = None
  location: Optional[str] = None
  replica_id: str = '0'
  acc_type: Optional[str] = None
  cluster_name: Optional[str] = None
  enable_gcp_goodput_metrics: bool = True
  enable_gcp_step_deviation_metrics: bool = True


# Cumulative metric types for upload and monitoring.
class MetricType(enum.Enum):
  """The type of CUMULATIVE Metric."""
  GOODPUT_TIME = 'goodput_time'
  BADPUT_TIME = 'badput_time'
  MAX_PRODUCTIVE_STEP = 'max_productive_step'
  TOTAL_ELAPSED_TIME = 'total_elapsed_time'
  DISRUPTION_COUNT = 'disruption_count'
  STEP_TIME_DEVIATION = 'step_time_deviation'
  IDEAL_STEP_TIME = 'ideal_step_time'
  TOTAL_EXCLUDED_TIME = 'total_excluded_time'


# Interval metric types for upload and monitoring.
class IntervalMetricType(enum.Enum):
  """The type of INTERVAL Metric."""

  INTERVAL_GOODPUT = 'interval_goodput'
  INTERVAL_BADPUT = 'interval_badput'
  INTERVAL_SIZE = 'interval_size'


# Productive time is not broken down by activities yet. As such, we only have
# one type of Goodput which contributes to the total productive time.
class GoodputType(enum.Enum):
  """The type of Goodput."""

  TOTAL = 1


class BadputType(enum.Enum):
  """The type of Badput."""

  TPU_INITIALIZATION = 1
  TRAINING_PREP = 2
  PROGRAM_STARTUP = 3
  DATA_LOADING_SYNC = 4
  DATA_LOADING_ASYNC = 5
  UNPRODUCTIVE_CHECKPOINT_SAVE_TIME = 6
  UNPRODUCTIVE_CHECKPOINT_RESTORE_TIME = 7
  WASTED_PROGRESS_FROM_DISRUPTION = 8
  INFRASTRUCTURE_RECOVERY_FROM_DISRUPTION = 9
  CUSTOM_BADPUT_EVENTS = 10
  OTHER = 11
  ELASTIC_SLICE_DOWN = 12
  ELASTIC_SCALE_UP = 13
  ELASTIC_REINITIALIZATION = 14


class RestartType(enum.Enum):
  """The type of job or elastic restart."""

  INFRA_RESTART = 'infra_restart'
  ELASTIC_SLICE_DOWN = 'elastic_slice_down'
  ELASTIC_SCALE_UP = 'elastic_scale_up'


class WorkloadMetricDetails(TypedDict):
  goodput_time: dict[GoodputType, float]
  badput_time: dict[BadputType, float | dict[str, float]]
  max_productive_step: int
  total_elapsed_time: float
  disruption_count: int
  step_time_deviation: dict[int, float]
  ideal_step_time: float
  total_excluded_time: float


class IntervalWorkloadMetricDetails(TypedDict):
  interval_goodput: dict[GoodputType, float]
  interval_badput: dict[BadputType, float | dict[str, float]]
  interval_size: int  # Unit: seconds.


class ElasticWorkloadMetricDetails(WorkloadMetricDetails, total=False):
  stepping_slice_efficiency: float
  available_slice_efficiency: float


class ElasticIntervalWorkloadMetricDetails(
    IntervalWorkloadMetricDetails, total=False
):
  stepping_slice_efficiency: float
  available_slice_efficiency: float


ACTIVITY_EXCLUSION_LIST = [
    # DATA_LOADING_ASYNC is not a non-productive activity as it is not
    # blocking. Hence, we exclude it from calculating Goodput.
    'DATA_LOADING_ASYNC',
]


class MonitoringWindowType(enum.Enum):
  """The type of Monitoring Window."""

  CUMULATIVE = 'cumulative'
  INTERVAL = 'interval'


_DEFAULT_RECENT_WINDOW_SIZE = 100
_DEFAULT_BASELINE_WINDOW_SIZE = 1000
_DEFAULT_SPIKE_PERCENTILE = 90


class GoodputInfo:
  """Goodput Information."""

  def __init__(
      self,
      total_productive_time: float = 0.0,
      total_elapsed_time: float = 0.0,
      total_unproductive_time: Optional[
          dict[BadputType, Union[float, dict[str, float]]]
      ] = None,
      max_productive_step: int = 0,
      last_recorded_step: int = 0,
      last_updated_timestamp: datetime.datetime = datetime.datetime.now(
          datetime.timezone.utc
      ),
      number_of_disruptions: int = 0,
      total_excluded_time: float = 0.0,
  ):
    self.total_productive_time = total_productive_time
    self.total_elapsed_time = total_elapsed_time

    # We cannot use {} as the default argument directly because it's a mutable
    # default argument.  Mutable default arguments are shared between all
    # instances of the class.  If one instance modifies the default
    # dictionary, it will affect all other instances.  Instead, we use
    # None as a sentinel value and create a new dictionary inside the
    # __init__ method if no dictionary is provided. This ensures each
    # instance gets its own dictionary.
    self.total_unproductive_time = (
        total_unproductive_time or {}
    )
    self.max_productive_step = max_productive_step
    self.last_recorded_step = last_recorded_step
    self.last_updated_timestamp = last_updated_timestamp
    self.number_of_disruptions = number_of_disruptions
    self.total_excluded_time = total_excluded_time


class StepInfo:
  """Step Information."""

  def __init__(
      self,
      ideal_step_time: float,
      step_deviations: dict[int, float],
  ):
    self.ideal_step_time = ideal_step_time
    self.step_deviations = step_deviations


def compute_percentile(values: list[float], percentile: float) -> float:
  """Computes the specified percentile value from a list of floats."""
  if not values:
    return 0.0

  sorted_values = sorted(values)
  index = (len(sorted_values) - 1) * (percentile / 100.0)
  lower_index = int(index)
  upper_index = min(lower_index + 1, len(sorted_values) - 1)

  return sorted_values[lower_index] + (
      sorted_values[upper_index] - sorted_values[lower_index]
  ) * (index - lower_index)


def compute_step_deviation_from_baseline(
    step_time_deviation: dict[int, float],
    mode: MonitoringWindowType = MonitoringWindowType.CUMULATIVE,
    recent_window_size: int = _DEFAULT_RECENT_WINDOW_SIZE,
    baseline_window_size: int = _DEFAULT_BASELINE_WINDOW_SIZE,
    spike_percentile: int = _DEFAULT_SPIKE_PERCENTILE,
) -> float:
  """Computes a spike-sensitive step time deviation metric.

  Args:
    step_time_deviation: Ordered dict (step count -> step deviation in seconds).
    mode: 'cumulative' to compare against a historical baseline; 'interval' to
      reflect short-term spikes only.
    recent_window_size: Number of recent steps to consider for interval mode.
    baseline_window_size: Number of older steps for cumulative baseline.
    spike_percentile: Percentile to use for recent deviation sensitivity.

  Returns:
    The step deviation from the baseline.
  """
  if not step_time_deviation:
    return 0.0

  deviations = [abs(deviation) for deviation in step_time_deviation.values()]
  total_steps = len(deviations)

  if total_steps < _DEFAULT_RECENT_WINDOW_SIZE:
    return np.mean(deviations)  # pyrefly: ignore[bad-return]

  if mode == MonitoringWindowType.INTERVAL:
    recent_deviations = deviations[-recent_window_size:]
    return compute_percentile(recent_deviations, spike_percentile)

  elif mode == MonitoringWindowType.CUMULATIVE:
    if total_steps < (recent_window_size + baseline_window_size):
      recent_deviations = deviations[-recent_window_size:]
      return compute_percentile(recent_deviations, spike_percentile)

    recent_deviations = deviations[-recent_window_size:]
    baseline_deviations = deviations[
        -(recent_window_size + baseline_window_size) : -recent_window_size
    ]

    if not baseline_deviations:
      return compute_percentile(recent_deviations, spike_percentile)

    baseline_median = np.median(baseline_deviations)
    spike_value = compute_percentile(recent_deviations, spike_percentile)
    return spike_value - baseline_median

  else:
    raise ValueError('Unsupported MonitoringWindowType mode: {mode}')


def compute_baseline_step_time(step_times: list[float]) -> float:
  """Computes baseline steady-state step time using the lower median."""
  if not step_times:
    return 0.0
  return sorted(step_times)[(len(step_times) - 1) // 2]


def compute_ideal_step_time(
    step_times: list[float], min_step_time: float = 1.0
) -> Optional[float]:
  """Computes the ideal step time from the observed step times.

  Step times below `min_step_time` are ignored so that spuriously short step
  gaps, such as host dispatch gaps or duplicated step timestamps, do not skew
  the result; pass 0.0 to disable this floor for workloads with sub-second
  steps. The result is the mean of the remaining step times after dropping
  outliers above the median + 3 * MAD.

  Args:
    step_times: Step durations in seconds.
    min_step_time: Shortest step duration, in seconds, to take into account.

  Returns:
    The ideal step time in seconds, or None if no step time qualifies.
  """
  step_times = [
      step_time for step_time in step_times if step_time >= min_step_time
  ]
  if not step_times:
    return None
  # Compute the median absolute deviation (MAD) and median of the step times
  mad = stats.median_abs_deviation(step_times)
  med = np.median(step_times)

  # Normalize the step times to the median + 3 * MAD.
  normal_step_times = [
      step_time for step_time in step_times if step_time <= (med + mad * 3)
  ]
  return np.mean(normal_step_times) if normal_step_times else None  # pyrefly: ignore[bad-return]


def get_anomalous_and_normal_step_times(
    step_times: list[Any],
) -> tuple[list[Any], list[Any]]:
  """Helper function to get anomalous and normal step times."""
  mad = stats.median_abs_deviation(step_times)
  med = np.median(step_times)

  anomalous_step_times = []
  normal_step_times = []
  for step_time in step_times:
    if step_time > (med + mad * 3):
      anomalous_step_times.append(step_time)
    else:
      normal_step_times.append(step_time)

  return anomalous_step_times, normal_step_times


def get_extra_time_from_anomalous_steps(step_times: list[Any]) -> float:
  anomalous_step_times, normal_step_times = get_anomalous_and_normal_step_times(
      step_times
  )
  normal_step_mean = np.mean(normal_step_times)
  return sum(anomalous_step_times) - (
      len(anomalous_step_times) * normal_step_mean
  )

def get_timestamp_from_log_entry(
    entry: dict[str, Any],
) -> Optional[datetime.datetime]:
  """Extracts the earliest valid POSIX timestamp from a structured log entry.

  Matches keys ending with `_time`, `_timestamp`, or `_at`
  (`_TIMESTAMP_SUFFIXES`)
  to structurally exclude duration fields (such as `*_duration_secs` or
  `time_between_consecutive_saves_sec`) and ignores `None`, boolean, non-finite,
  or out-of-range values.

  Args:
    entry: Dictionary payload of a Cloud Logging entry.

  Returns:
    The earliest UTC datetime found in the entry, or None if no valid timestamp
    field exists.
  """
  ts = _get_timestamp_float_from_log_entry(entry)
  if ts is None:
    return None
  try:
    return datetime.datetime.fromtimestamp(ts, datetime.timezone.utc)
  except (ValueError, TypeError, OverflowError):
    return None


def _to_valid_posix_float(value: Any) -> Optional[float]:
  """Converts a numeric non-bool timestamp into a valid UTC POSIX float."""
  if isinstance(value, (int, float)) and not isinstance(value, bool):
    try:
      ts = float(value)
    except OverflowError:
      return None
    if math.isfinite(ts) and _MIN_POSIX_TIMESTAMP <= ts <= _MAX_POSIX_TIMESTAMP:
      return ts
  return None


def _get_timestamp_float_from_log_entry(
    entry: dict[str, Any],
) -> Optional[float]:
  """Extracts the earliest valid POSIX timestamp as a float without datetime."""
  # Fast path for the 3 dominant payload shapes (~98% of timeline entries),
  # only when no other timestamp key can be present in the dict.
  n_keys = len(entry)
  if n_keys <= 3:
    if 'step_start_time' in entry and (
        n_keys == 1
        or (n_keys == 2 and ('job_name' in entry or 'step_count' in entry))
        or (n_keys == 3 and 'job_name' in entry and 'step_count' in entry)
    ):
      return _to_valid_posix_float(entry['step_start_time'])
    if 'data_loading_start_time' in entry and (
        n_keys == 1 or (n_keys == 2 and 'job_name' in entry)
    ):
      return _to_valid_posix_float(entry['data_loading_start_time'])
    if 'data_loading_end_time' in entry and (
        n_keys == 1 or (n_keys == 2 and 'job_name' in entry)
    ):
      return _to_valid_posix_float(entry['data_loading_end_time'])

  earliest: Optional[float] = None
  for entry_label, entry_value in entry.items():
    if entry_label.endswith(_TIMESTAMP_SUFFIXES):
      ts = _to_valid_posix_float(entry_value)
      if ts is not None and (earliest is None or ts < earliest):
        earliest = ts
  return earliest


def sort_chronologically(entries: list[Any]) -> list[Any]:
  """Sorts entries by their own timestamps.

  The calculator replays the timeline as a sequential state machine, so an
  entry that was read late (see `_CloudLogger.read_new_entries`) has to move to
  its chronological position. The sort is stable; an entry without a timestamp
  keeps its position by reusing the previous entry's key. Orbax save and
  restore entries sort by their start time instead of their log time, which is
  harmless because the calculator extracts checkpoint events separately
  (`_extract_checkpoint_save_events`, `_extract_restore_intervals`,
  `CheckpointBadputCalculator`) and matches them to steps by time window.

  Args:
    entries: Entry payloads in the order they were appended to the timeline.

  Returns:
    The same entries in chronological order.
  """
  keys: list[float] = []
  previous_key = float('-inf')
  in_order = True
  for entry in entries:
    timestamp = (
        _get_timestamp_float_from_log_entry(entry)
        if isinstance(entry, dict)
        else None
    )
    if timestamp is not None:
      if timestamp < previous_key:
        in_order = False
      previous_key = timestamp
    keys.append(previous_key)
  if in_order:
    return list(entries)
  return [
      entry for _, entry in sorted(zip(keys, entries), key=lambda pair: pair[0])
  ]


def get_gcp_metadata(category: str, attribute: str, timeout=5, retries=3):
  """Fetch the specified attribute from GCP metadata server.

  Args:
    category (str): The high-level metadata category (ex: 'instance',
      'project').
    attribute (str): The attribute to fetch under this category (ex: 'id',
      'zone').
    timeout (int): Timeout for the request in seconds.
    retries (int): Number of retry attempts for transient failures.

  Returns:
    str: The metadata value as a string, or None if the request fails.
  """
  target_url = f'{_METADATA_SERVER_URL}{category}/{attribute}'

  session = requests.Session()
  retry_strategy = Retry(
      total=retries,
      backoff_factor=0.5,
      # Retry on the following status codes
      status_forcelist=[429, 500, 502, 503, 504],
  )
  adapter = requests.adapters.HTTPAdapter(max_retries=retry_strategy)
  session.mount('http://', adapter)

  try:
    response = session.get(
        target_url, headers=_METADATA_HEADERS, timeout=timeout
    )
    response.raise_for_status()
    return response.text
  except requests.exceptions.RequestException as e:
    logging.warning(
        'Failed to retrieve metadata for %s/%s: %s', category, attribute, e
    )
    return None


def get_gcp_project_id():
  """Returns the project id of the current GCP project."""
  return get_gcp_metadata('project', 'project-id')


def get_node_zone():
  """Returns the zone of the GCE instance."""
  zone_path = get_gcp_metadata('instance', 'zone')
  # example zone_path: "projects/123456789/zones/us-central1-a"
  return zone_path.rsplit('/', 1)[-1] if zone_path else None


def get_accelerator_type():
  """Retrieves the accelerator type from GCP metadata.

  For GKE TPU VMs, it extracts the type from the 'machine-type' metadata.

  Returns:
    str: The accelerator type, or 'UNKNOWN' if not found.
  """
  machine_type_url = get_gcp_metadata('instance', 'machine-type')
  # example machine_type_url: "projects/123456789/machineTypes/a3-highgpu-8g"
  machine_type_name = (
      machine_type_url.split('/')[-1] if machine_type_url else None
  )

  if not machine_type_name:
    return 'UNKNOWN'

  for (
      prefix,
      accelerator_type,
  ) in MACHINE_TYPE_TO_ACCELERATOR_TYPE_MAPPING.items():
    if prefix.lower() in machine_type_name.lower():
      return accelerator_type

  return 'UNKNOWN'


def get_cluster_name() -> Optional[str]:
  """Retrieves the cluster name from GCP metadata server.

  Returns:
    str: The cluster name as a string, or None if not found.
  """
  return get_gcp_metadata('instance', 'attributes/cluster-name')
