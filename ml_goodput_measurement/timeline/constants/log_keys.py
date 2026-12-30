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

"""Goodput log payload keys and event-type string constants."""

# Core lifecycle and step payload keys.
JOB_START = 'job_start_time'
JOB_END = 'job_end_time'
STEP_COUNT = 'step_count'
LEGACY_STEP_COUNT = 'current_step'
STEP_START = 'step_start_time'
TPU_INIT_START = 'tpu_init_start_time'
TPU_INIT_END = 'tpu_init_end_time'
TRAINING_PREP_START = 'training_prep_start_time'
TRAINING_PREP_END = 'training_prep_end_time'
DATA_LOADING_START = 'data_loading_start_time'
DATA_LOADING_END = 'data_loading_end_time'
CUSTOM_TYPE = 'custom_badput_event_type'
CUSTOM_START = 'custom_badput_event_start_time'
CUSTOM_END = 'custom_badput_event_end_time'

# Checkpoint payload keys.
CKPT_RESTORE_START = 'checkpoint_manager_start_time'
CKPT_RESTORE_DUR = 'checkpoint_manager_duration_secs'
CKPT_SAVE_START = 'checkpoint_manager_blocking_start_time'
CKPT_SAVE_DUR = 'checkpoint_manager_blocking_duration_secs'
EXPLICIT_CKPT_RESTORE_START = 'checkpoint_restore_start_time'
EXPLICIT_CKPT_RESTORE_END = 'checkpoint_restore_end_time'

# Explicit sub-phase & disruption payload keys.
JOB_DISRUPTION = 'job_disruption_time'
DATA_ITERATOR_INIT_START = 'data_iterator_init_start_time'
DATA_ITERATOR_INIT_END = 'data_iterator_init_end_time'
COMPILATION_START = 'compilation_start_time'
COMPILATION_END = 'compilation_end_time'

# Custom badput types (case-insensitive) parsed like the explicit
# checkpoint_restore_* and data_iterator_init_* entries, e.g. from AXLearn.
# A blocking snapshot save counts as phase 6 like the snapshot restore.
SNAPSHOT_RESTORE_CUSTOM_TYPE = 'SNAPSHOT_RESTORE'
SNAPSHOT_SAVE_CUSTOM_TYPE = 'SNAPSHOT_SAVE'
DATA_ITERATOR_INIT_CUSTOM_TYPE = 'DATA_ITERATOR_INIT'

# Elastic payload keys and event-type values.
ELASTIC_WAIT_TYPE = 'elastic_wait_event_type'
ELASTIC_WAIT_START = 'elastic_wait_start_time'
ELASTIC_WAIT_END = 'elastic_wait_end_time'
ELASTIC_REINIT_START = 'elastic_reinit_start_time'
ELASTIC_REINIT_END = 'elastic_reinit_end_time'
ELASTIC_SLICE_COUNTS_TS = 'elastic_slice_counts_timestamp'
ACTIVE_SLICES = 'active_slices'
AVAILABLE_SLICES = 'available_slices'
TOTAL_SLICES = 'total_slices'

ELASTIC_SCALE_UP_EVENT = 'elastic_scale_up'
ELASTIC_SLICE_DOWN_EVENT = 'elastic_slice_down'
ELASTIC_REINIT_EVENT = 'elastic_reinitialization'
ELASTIC_CUSTOM_TYPES: tuple[str, ...] = (
    ELASTIC_SCALE_UP_EVENT,
    ELASTIC_SLICE_DOWN_EVENT,
    ELASTIC_REINIT_EVENT,
)

# Suffixes of duration fields whose names contain 'time', e.g. the
# time_between_consecutive_saves_sec field of checkpoint logs.
DURATION_FIELD_SUFFIXES: tuple[str, ...] = ('_sec', '_secs', '_seconds')
