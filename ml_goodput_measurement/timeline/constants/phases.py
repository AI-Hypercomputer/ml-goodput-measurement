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

"""Recovery phase definitions and comparison phase groups."""

import dataclasses

RECOVERY_PHASE_ORDER: tuple[str, ...] = (
    'fault_detection_teardown',
    'slice_wait_reschedule',
    'pathways_cluster_init',
    'tpu_mesh_model_init',
    'data_iterator_init',
    'checkpoint_restore',
    'aot_xla_compilation',
    'first_batch_data_loading',
    'jit_compile_overhead',
    'lost_progress',
)

RECOVERY_PHASE_LABELS: dict[str, str] = {
    'fault_detection_teardown': '1. Fault Detection / Teardown Gap',
    'slice_wait_reschedule': '2. Slice Wait / Infra Reschedule',
    'pathways_cluster_init': '3. Pathways Client & Cluster Barrier Init',
    'tpu_mesh_model_init': '4. TPU Mesh & Model Init',
    'data_iterator_init': '5. Data Pipeline (RemoteIterator) Init',
    'checkpoint_restore': '6. Checkpoint / Snapshot Restore',
    'aot_xla_compilation': '7. AOT XLA Compilation & JIT Lowering',
    'first_batch_data_loading': '8. First Batch Data Loading',
    'jit_compile_overhead': '9. JIT Compile Overhead',
    'lost_progress': '10. Lost Progress (Repeated Steps, excl. JIT compile)',
}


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

# Phase group key of sub-phases that belong to no phase group.
UNGROUPED_PHASE_KEY = 'ungrouped'
