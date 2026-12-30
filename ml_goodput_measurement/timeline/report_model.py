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


"""View model of the goodput timeline page.

Frozen dataclasses holding what the page shows, computed by report_builder and
formatted into HTML by renderer: raw numeric values (seconds, percents), labels
and the plotly figures (unlike compare_model, which pre-formats baseline deltas
and composite cell strings in Python). Apart from the figures, which carry their
own styling, they hold no markup, colors or CSS.
"""

import dataclasses
from typing import Optional

import plotly.graph_objects as go


@dataclasses.dataclass(frozen=True)
class MetricWarning:
  """A metric that could not be computed, listed in the Warnings box.

  Attributes:
    label: The metric, e.g. 'Goodput'.
    error: The error, e.g. 'ValueError: no steps'.
  """

  label: str
  error: str

  @classmethod
  def from_error(cls, label: str, error: Exception) -> 'MetricWarning':
    """Returns the warning of `label` failing with `error`."""
    return cls(label, f'{type(error).__name__}: {error}')


# The label of the warning added when the metrics summary cannot be built (by
# report_builder) or formatted (by renderer).
SUMMARY_WARNING_LABEL = 'Metrics summary'


@dataclasses.dataclass(frozen=True)
class Goodput:
  """The workload's goodput.

  Attributes:
    pct: Goodput, in percent.
    productive_s: The productive time, pct of total_job_time_s.
    total_job_time_s: The total job time.
    last_step: The last step of the workload.
  """

  pct: float
  productive_s: float
  total_job_time_s: float
  last_step: int


@dataclasses.dataclass(frozen=True)
class PhaseRow:
  """A recovery sub-phase row of the Per-Recovery Incident Breakdown table.

  Attributes:
    key: The phase, see constants.phases.RECOVERY_PHASE_ORDER.
    label: The phase's name, see constants.phases.RECOVERY_PHASE_LABELS.
    mean_s: The mean duration across the incidents.
    min_s: The shortest duration.
    max_s: The longest duration.
    pct_of_mttr: The mean duration, in percent of the mean MTTR.
    is_active: Whether the phase took time (mean above 0.05s).
  """

  key: str
  label: str
  mean_s: float
  min_s: float
  max_s: float
  pct_of_mttr: float
  is_active: bool


@dataclasses.dataclass(frozen=True)
class Recovery:
  """The recovery incidents of the workload.

  Attributes:
    num_incidents: The number of incidents (disruptions).
    min_mttr_s: The shortest MTTR of an incident.
    max_mttr_s: The longest MTTR of an incident.
    mean_lost_progress_s: The mean lost progress per incident.
    mean_rolled_back_steps: The mean number of repeated steps per incident.
    phases: One row per recovery sub-phase, in
      constants.phases.RECOVERY_PHASE_ORDER.
  """

  num_incidents: int
  min_mttr_s: float
  max_mttr_s: float
  mean_lost_progress_s: float
  mean_rolled_back_steps: float
  phases: tuple[PhaseRow, ...]


@dataclasses.dataclass(frozen=True)
class Summary:
  """The Workload Metrics & Recovery Summary box.

  A metric that could not be computed is None, with its error in the report's
  warnings.

  Attributes:
    goodput: The goodput.
    mtbi_s: The mean time between interruptions.
    mttr_s: The mean time to recover, including lost progress.
    downtime_s: The mean time to recover, without lost progress.
    downtime_pct_of_mttr: downtime_s in percent of mttr_s; 0 if mttr_s is 0.
    lost_pct_of_mttr: The mean lost progress in percent of mttr_s; 0 if mttr_s
      is 0.
    recovery: The recovery incidents; None if they could not be extracted.
  """

  goodput: Optional[Goodput]
  mtbi_s: Optional[float]
  mttr_s: Optional[float]
  downtime_s: Optional[float]
  downtime_pct_of_mttr: Optional[float]
  lost_pct_of_mttr: Optional[float]
  recovery: Optional[Recovery]


@dataclasses.dataclass(frozen=True)
class RunSpan:
  """When a run ran.

  Attributes:
    start: The start of the run, Unix seconds.
    end: The end of the run, Unix seconds.
    span_s: end - start, at least 0.
    step_range: The (first, last) step of the run; None if it has no steps.
  """

  start: float
  end: float
  span_s: float
  step_range: Optional[tuple[int, int]]


@dataclasses.dataclass(frozen=True, eq=False)
class RunSection:
  """The section of a run (the startup or a recovery).

  Attributes:
    run_idx: The run, from 0.
    label: 'Startup' or 'Recovery #<run_idx>'.
    title: E.g. 'Run 2 — Recovery #1'.
    span: When the run ran; None if it has no segments.
    breakdown_figure: The Recovery Time Breakdown of the incident that started
      the run; None for the first run or without the incident.
    figure: The run's timeline.
  """

  run_idx: int
  label: str
  title: str
  span: Optional[RunSpan]
  breakdown_figure: Optional[go.Figure]
  figure: go.Figure


@dataclasses.dataclass(frozen=True, eq=False)
class TimelineReport:
  """The goodput timeline page of a workload.

  Attributes:
    workload_id: The workload.
    warnings: The metrics that could not be computed, in the order they failed.
      If formatting the summary fails, the renderer lists one more
      SUMMARY_WARNING_LABEL warning after these.
    summary: The metrics summary; None without log entries or if it could not be
      built (see warnings).
    overview_figure: The Workload Overview figure.
    overview_badges: The labels of the overview's badge: what it shows.
    runs: One section per run, by run_idx.
  """

  workload_id: str
  warnings: tuple[MetricWarning, ...]
  summary: Optional[Summary]
  overview_figure: go.Figure
  overview_badges: tuple[str, ...]
  runs: tuple[RunSection, ...]
