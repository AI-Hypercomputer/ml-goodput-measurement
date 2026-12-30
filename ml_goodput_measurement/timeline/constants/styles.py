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

"""Shared palette, event styles, and recovery phase colors."""

from cloud_goodput.ml_goodput_measurement.timeline import events

# Shared neutral Slate palette used across Plotly figures and summaries.
COLOR_INK = '#0f172a'
COLOR_TEXT_DARK = '#1e293b'
COLOR_TEXT_SECONDARY = '#334155'
COLOR_TEXT_MUTED = '#475569'
COLOR_TEXT_SUBTLE = '#64748b'
COLOR_TEXT_INACTIVE = '#94a3b8'
COLOR_BORDER = '#cbd5e1'
COLOR_GRID = '#e2e8f0'
COLOR_TRACK_BG = '#f1f5f9'
COLOR_PLOT_BG = '#f8fafc'
COLOR_WHITE = '#ffffff'

# Fallback & inactive phase chip/bar colors.
DEFAULT_PHASE_COLOR = '#1a73e8'
INACTIVE_PHASE_COLOR = '#dadce0'
UNGROUPED_PHASE_COLOR = COLOR_BORDER
FALLBACK_EVENT_COLOR = '#95a5a6'

EVENT_STYLE_MAP: dict[events.EventType, events.SegmentStyle] = {
    events.EventType.STEP_BLOCK: events.SegmentStyle(
        '#a7f3d0', 'Stepping (Productive Steps + JIT compile overhead)'
    ),
    events.EventType.PRODUCTIVE_STEPS: events.SegmentStyle(
        '#10b981', 'Productive Steps (excl. JIT compile)'
    ),
    events.EventType.WASTED_PROGRESS: events.SegmentStyle(
        '#fde68a',
        'Wasted Progress (Lost + JIT compile during wasted progress)',
    ),
    events.EventType.LOST_PROGRESS: events.SegmentStyle(
        '#f59e0b', 'Lost Progress (Repeated Steps, excl. JIT compile)'
    ),
    events.EventType.STARTUP: events.SegmentStyle(
        COLOR_BORDER, 'Startup / Recovery'
    ),
    events.EventType.TPU_INIT: events.SegmentStyle(
        '#f97316', 'Device Init (TPU)'
    ),
    events.EventType.TRAINING_PREP: events.SegmentStyle(
        '#6366f1', 'Training Prep'
    ),
    events.EventType.DATA_LOADING: events.SegmentStyle(
        '#ec4899', 'Data Loading'
    ),
    events.EventType.INTERRUPTION: events.SegmentStyle(
        '#ef4444', 'Interruption'
    ),
    events.EventType.CUSTOM: events.SegmentStyle('#a855f7', 'Custom Badput'),
    events.EventType.CHECKPOINT_SAVE: events.SegmentStyle(
        COLOR_TEXT_DARK, 'Checkpoint Save'
    ),
    events.EventType.CHECKPOINT_RESTORE: events.SegmentStyle(
        '#14b8a6', 'Checkpoint / Snapshot Restore'
    ),
    events.EventType.SNAPSHOT_SAVE: events.SegmentStyle(
        '#84cc16', 'Snapshot Save'
    ),
    events.EventType.ELASTIC_SCALE_UP: events.SegmentStyle(
        '#3b82f6', 'Elastic Scale Up'
    ),
    events.EventType.ELASTIC_SLICE_DOWN: events.SegmentStyle(
        '#dc2626', 'Elastic Slice Down'
    ),
    events.EventType.ELASTIC_REINIT: events.SegmentStyle(
        '#06b6d4', 'Elastic Reinitialization'
    ),
    events.EventType.AOT_COMPILE: events.SegmentStyle(
        '#8b5cf6', 'AOT Compilation'
    ),
    events.EventType.JIT_COMPILE: events.SegmentStyle(
        '#d946ef', 'JIT Compile Overhead'
    ),
}

PHASE_COLORS: dict[str, str] = {
    'fault_detection_teardown': '#dc2626',
    'slice_wait_reschedule': '#ef4444',
    'pathways_cluster_init': '#06b6d4',
    'tpu_mesh_model_init': '#f97316',
    'data_iterator_init': '#6366f1',
    'checkpoint_restore': '#14b8a6',
    'aot_xla_compilation': '#8b5cf6',
    'first_batch_data_loading': '#ec4899',
    'jit_compile_overhead': '#d946ef',
    'lost_progress': '#f59e0b',
}
