from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def get_workspace_paths():
    """Return (vehicle_config_path, bagfile_dir) by walking up to the src root."""
    for base_path in Path(__file__).resolve().parents:
        candidate = base_path / 'src' / 'config' / 'vehicle_config.yaml'
        if candidate.exists():
            return str(candidate), str(base_path / 'bagfile')
    root = Path('/home/topst/SC2026/D-Racer-Kit')
    return str(root / 'src' / 'config' / 'vehicle_config.yaml'), str(root / 'bagfile')


def generate_launch_description():
    """Manual (joystick) driving + live lane-detection overlay.

    Drive the car with the joystick on the real track while watching lane
    detection on /lane/debug/compressed (e.g. rqt_image_view / web_video_server).

    - camera_node        publishes /camera/image/compressed
    - control_node       joystick mode (use_joystick_control=True)  <- manual only
    - joystick_node      manual steering/throttle + X-button E-STOP
    - lane_detect_node   PERCEPTION ONLY; publishes overlay, never touches /control

    SAFETY: this launch performs NO autonomous actuation. Steering/throttle come
    solely from the joystick. lane_detect_node does not publish /control.
    """
    vehicle_config_path, bagfile_dir = get_workspace_paths()
    mode = LaunchConfiguration('mode')
    record_dir = LaunchConfiguration('record_dir')

    return LaunchDescription([
        DeclareLaunchArgument('mode', default_value='M2',
                              description='lane_core preset: M1..M6'),
        DeclareLaunchArgument('record_dir', default_value=bagfile_dir,
                              description='where START-button overlay MP4s are saved'),
        Node(
            package='camera', executable='camera_node', name='camera_node',
            output='screen',
            parameters=[{'vehicle_config_file': vehicle_config_path}],
        ),
        Node(
            package='control', executable='control_node', name='control_node',
            output='screen',
            parameters=[{
                'use_joystick_control': True,
                'vehicle_config_file': vehicle_config_path,
            }],
        ),
        Node(
            package='joystick', executable='joystick_node', name='joystick_node',
            output='screen',
            parameters=[{
                'calibration_mode': False,
                'vehicle_config_file': vehicle_config_path,
            }],
        ),
        Node(
            package='opencv', executable='lane_detect_node', name='lane_detect_node',
            output='screen',
            parameters=[{'mode': mode, 'record_dir': record_dir}],
        ),
    ])
