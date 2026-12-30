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

"""Shared numeric thresholds and retry/concurrency limits for the timeline."""

# General time-boundary comparison tolerance (1 ms).
TIME_EPSILON_S: float = 1e-3

# A delta between consecutive steps that is this long or longer is not a step
# time: it spans an interruption, a slow recovery, or a stall.
MAX_STEP_DELTA_S: float = 600.0

# A step with fewer active slices only has an expected time when at least this
# many steps ran with the same slice counts; see step_times.Baseline.
MIN_STEPS_FOR_EXPECTED: int = 5

# Steps slower than this multiple of their expected time are marked slow (and
# used for initial JIT compile overhead detection across builder, metrics, and
# the step-time overview panel).
SLOW_STEP_FACTOR: float = 1.15

# Number of initial consecutive steps after a (re)start inspected for JIT
# compile overhead.
STARTUP_COMPILATION_WINDOW: int = 3

# A recovery sub-phase whose duration/mean is at most this long is shown as
# inactive.
ACTIVE_PHASE_MIN_S: float = 0.05

# Goodput % cell tone thresholds on the comparison page: 'good' (green) from
# GOODPUT_GREEN_PCT, 'warn' (yellow) from GOODPUT_YELLOW_PCT, 'bad' (red) below.
GOODPUT_GREEN_PCT: float = 85.0
GOODPUT_YELLOW_PCT: float = 60.0

# A recovery time (MTTR, Time to Recover, Lost Progress) is faster ('good') or
# slower ('bad') than its group's baseline when its "vs. baseline" change is at
# least this many percent. The MTTR cell tone and the "N× faster/slower MTTR"
# text use the same rule, so they always agree with the change shown.
NOTABLE_CHANGE_PCT: int = 5

# Waits (seconds) before retrying a Cloud Logging read that hit the read quota
# (60 entries.list requests per minute per project).
QUOTA_RETRY_WAITS_S: tuple[int, ...] = (5, 10, 20)

# Default concurrency for parallel Cloud Logging fetches in compare mode.
DEFAULT_COMPARE_PARALLEL_FETCHES: int = 4
