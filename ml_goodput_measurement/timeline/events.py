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

"""Event types and segment style dataclass of the goodput timeline."""

from dataclasses import dataclass
from enum import Enum


class EventType(str, Enum):

  # Stepping container: the span of a run's productive steps, which holds
  # PRODUCTIVE_STEPS and the JIT_COMPILE overhead of its first steps, the way
  # WASTED_PROGRESS holds LOST_PROGRESS and JIT_COMPILE.
  STEP_BLOCK = 'step_block'
  PRODUCTIVE_STEPS = 'productive_steps'
  WASTED_PROGRESS = 'wasted_progress'
  STARTUP = 'startup'
  TPU_INIT = 'tpu_init'
  TRAINING_PREP = 'training_prep'
  DATA_LOADING = 'data_loading'
  INTERRUPTION = 'interruption'
  CUSTOM = 'custom'
  CHECKPOINT_SAVE = 'checkpoint_save'
  CHECKPOINT_RESTORE = 'checkpoint_restore'
  SNAPSHOT_SAVE = 'snapshot_save'
  ELASTIC_SCALE_UP = 'elastic_scale_up'
  ELASTIC_SLICE_DOWN = 'elastic_slice_down'
  ELASTIC_REINIT = 'elastic_reinit'
  AOT_COMPILE = 'aot_compile'
  JIT_COMPILE = 'jit_compile'
  LOST_PROGRESS = 'lost_progress'


@dataclass(frozen=True)
class SegmentStyle:
  color: str
  row_label: str
