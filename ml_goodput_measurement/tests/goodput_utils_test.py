"""Tests to validate the goodput utils."""
from unittest import mock
from absl.testing import absltest
from cloud_goodput.ml_goodput_measurement.src import goodput_utils
import requests


class GoodputUtilsTest(absltest.TestCase):

  def test_gcp_options_defaults(self):
    """Verifies default values for GCPOptions."""
    options = goodput_utils.GCPOptions()
    self.assertIsNone(options.project_id)
    self.assertIsNone(options.location)
    self.assertEqual(options.replica_id, '0')
    self.assertIsNone(options.acc_type)
    self.assertIsNone(options.cluster_name)
    self.assertTrue(options.enable_gcp_goodput_metrics)

  def test_gcp_options_initialization(self):
    """Verifies initialization of GCPOptions with values."""
    options = goodput_utils.GCPOptions(
        project_id='p1',
        location='l1',
        replica_id='1',
        acc_type='tpu',
        cluster_name='test-cluster',
        enable_gcp_goodput_metrics=False,
    )
    self.assertEqual(options.project_id, 'p1')
    self.assertEqual(options.cluster_name, 'test-cluster')

  @mock.patch.object(goodput_utils, 'get_gcp_metadata')
  def test_get_cluster_name_success(self, mock_get_metadata):
    """Tests successful retrieval of cluster name."""
    mock_get_metadata.return_value = 'test-cluster'

    result = goodput_utils.get_cluster_name()
    self.assertEqual(result, 'test-cluster')
    mock_get_metadata.assert_called_once_with(
        'instance', 'attributes/cluster-name'
    )

  @mock.patch.object(goodput_utils, 'get_gcp_metadata')
  def test_get_cluster_name_failure(self, mock_get_metadata):
    """Tests missing cluster name behavior."""
    mock_get_metadata.return_value = None
    result = goodput_utils.get_cluster_name()
    self.assertIsNone(result)

  @mock.patch.object(goodput_utils, 'get_gcp_metadata')
  def test_get_accelerator_type(self, mock_get_metadata):
    """Maps GCE machine types to accelerator labels."""
    expected_accelerator_types = {
        'a3-highgpu-8g': 'NVIDIA-H100',
        'a4-highgpu-8g': 'NVIDIA-B200',
        'a4x-highgpu-4g': 'NVIDIA-GB200',
        'a4x-maxgpu-4g-metal': 'NVIDIA-GB300',
        'a5x-highgpu-4g-metal': 'NVIDIA-VR200',
        'a9-highgpu-8g': 'GPU',  # Hypothetical unmapped GPU machine type.
        'n2-standard-8': 'UNKNOWN',
    }
    for machine_type, expected in expected_accelerator_types.items():
      with self.subTest(machine_type=machine_type):
        mock_get_metadata.return_value = (
            f'projects/123456789/machineTypes/{machine_type}'
        )
        self.assertEqual(goodput_utils.get_accelerator_type(), expected)

  @mock.patch.object(goodput_utils, 'get_gcp_metadata')
  def test_get_accelerator_type_without_metadata(self, mock_get_metadata):
    """Returns UNKNOWN when the machine type is unavailable."""
    mock_get_metadata.return_value = None
    self.assertEqual(goodput_utils.get_accelerator_type(), 'UNKNOWN')

  @mock.patch('requests.Session')
  def test_get_gcp_metadata_success(self, mock_session_cls):
    """Tests metadata fetching success."""
    mock_response = mock.Mock()
    mock_response.status_code = 200
    mock_response.text = 'test-value'
    mock_session = mock_session_cls.return_value
    mock_session.get.return_value = mock_response
    result = goodput_utils.get_gcp_metadata('instance', 'attributes/test-key')
    self.assertEqual(result, 'test-value')
    mock_session.get.assert_called_with(
        'http://metadata.google.internal/computeMetadata/v1/instance/attributes/test-key',
        headers={'Metadata-Flavor': 'Google'},
        timeout=5,
    )

  @mock.patch('requests.Session')
  def test_get_gcp_metadata_404(self, mock_session_cls):
    """Tests metadata fetching failure with 404."""
    mock_response = mock.Mock()
    mock_response.status_code = 404
    mock_response.raise_for_status.side_effect = requests.exceptions.HTTPError(
        '404 Client Error'
    )

    mock_session = mock_session_cls.return_value
    mock_session.get.return_value = mock_response
    result = goodput_utils.get_gcp_metadata('instance', 'missing-key')
    self.assertIsNone(result)

  def test_compute_baseline_step_time(self):
    """Tests lower median baseline calculation for various step sequences."""
    self.assertEqual(goodput_utils.compute_baseline_step_time([]), 0.0)
    self.assertEqual(goodput_utils.compute_baseline_step_time([5.0]), 5.0)
    # 2 steps: lower median selects min
    self.assertEqual(
        goodput_utils.compute_baseline_step_time([10.0, 2.0]), 2.0
    )
    # 3 steps with warmup and delayed compilation
    self.assertEqual(
        goodput_utils.compute_baseline_step_time([1.0, 60.0, 2.0]), 2.0
    )
    # 6 steps with delayed compilation
    self.assertEqual(
        goodput_utils.compute_baseline_step_time([1.0, 60.0, 2.0, 2.0, 2.0, 2.0]),
        2.0,
    )

  def test_compute_ideal_step_time_min_step_time(self):
    """Steps shorter than min_step_time (1 s by default) are ignored."""
    sub_second_steps = [0.10, 0.11, 0.12, 0.10, 0.11, 0.9]
    self.assertIsNone(goodput_utils.compute_ideal_step_time(sub_second_steps))
    # With the floor disabled, the median + 3 * MAD filter drops the 0.9 s step.
    self.assertAlmostEqual(
        goodput_utils.compute_ideal_step_time(
            sub_second_steps, min_step_time=0.0
        ),
        0.108,
    )
    steps = [0.5, 2.0, 2.0, 2.0, 2.0]
    self.assertEqual(goodput_utils.compute_ideal_step_time(steps), 2.0)
    self.assertEqual(
        goodput_utils.compute_ideal_step_time(steps, min_step_time=1.0), 2.0
    )
    self.assertAlmostEqual(
        goodput_utils.compute_ideal_step_time(steps, min_step_time=0.0), 1.7
    )

  def test_sort_chronologically_fast_path_and_edge_cases(self):
    """Validates float-key sorting, already-sorted fast path, and edge cases."""
    ordered = [
        {'job_name': 'j', 'data_loading_start_time': 10.0},
        {'job_name': 'j', 'data_loading_end_time': 10.5},
        {'job_name': 'j', 'step_count': 1, 'step_start_time': 11.0},
        {'no_timestamp': True},
        {'job_name': 'j', 'step_count': 2, 'step_start_time': 12.0},
    ]
    sorted_ordered = goodput_utils.sort_chronologically(ordered)
    self.assertEqual(sorted_ordered, ordered)
    self.assertIsNot(sorted_ordered, ordered)

    out_of_order = [
        {'job_name': 'j', 'step_count': 2, 'step_start_time': 20.0},
        {'no_timestamp': 'sticks_to_step_2'},
        {'job_name': 'j', 'step_count': 1, 'step_start_time': 10.0},
        # Multi-timestamp entry must still pick earliest valid key (5.0).
        {'step_start_time': 30.0, 'job_start_time': 5.0},
        # Invalid / bool / NaN / out-of-range / overflowing int must be ignored.
        {'step_start_time': True},
        {'step_start_time': float('nan')},
        {'step_start_time': 1e20},
        {'step_start_time': 10**400},
    ]
    self.assertEqual(
        goodput_utils.sort_chronologically(out_of_order),
        [
            out_of_order[3],
            out_of_order[4],
            out_of_order[5],
            out_of_order[6],
            out_of_order[7],
            out_of_order[2],
            out_of_order[0],
            out_of_order[1],
        ],
    )
    # get_timestamp_from_log_entry must agree on mixed invalid + valid fields
    # and overflowing integers.
    self.assertEqual(
        goodput_utils.get_timestamp_from_log_entry(
            {'a_time': float('nan'), 'b_time': 100.0}
        ),
        goodput_utils.get_timestamp_from_log_entry({'b_time': 100.0}),
    )
    self.assertIsNone(
        goodput_utils.get_timestamp_from_log_entry({'step_start_time': 10**400})
    )


if __name__ == '__main__':
  absltest.main()
