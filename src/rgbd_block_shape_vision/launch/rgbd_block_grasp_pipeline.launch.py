from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    package_share = FindPackageShare('rgbd_block_shape_vision')
    default_camera_topics = PathJoinSubstitution([
        package_share,
        'config',
        'camera_topics.yaml',
    ])
    default_grasp_params = PathJoinSubstitution([
        package_share,
        'config',
        'grasp_params.yaml',
    ])

    camera_topics_arg = DeclareLaunchArgument(
        'camera_topics_file',
        default_value=default_camera_topics,
        description='YAML file containing camera topic and frame parameters.',
    )
    grasp_params_arg = DeclareLaunchArgument(
        'grasp_params_file',
        default_value=default_grasp_params,
        description='YAML file containing grasp pose parameters.',
    )
    hsv_params_arg = DeclareLaunchArgument(
        'hsv_config_path',
        default_value='',
        description='HSV color threshold YAML. Empty uses source config.',
    )
    classifier_params_arg = DeclareLaunchArgument(
        'classifier_config_path',
        default_value='',
        description='RGB-D shape classifier threshold YAML.',
    )
    target_frame_arg = DeclareLaunchArgument(
        'target_frame',
        default_value='world',
        description='Frame used for transformed detections and grasp poses.',
    )
    target_colors_arg = DeclareLaunchArgument(
        'target_colors',
        default_value='',
        description='Comma-separated colors to detect. Empty uses HSV config.',
    )
    debug_view_arg = DeclareLaunchArgument(
        'debug_view',
        default_value='true',
        description='Show OpenCV debug windows.',
    )
    debug_log_interval_arg = DeclareLaunchArgument(
        'debug_log_interval',
        default_value='2.0',
        description='Seconds between detector summary logs.',
    )

    detector_node = Node(
        package='rgbd_block_shape_vision',
        executable='rgbd_block_shape_detector_node',
        name='rgbd_block_shape_detector_node',
        output='screen',
        parameters=[
            LaunchConfiguration('camera_topics_file'),
            {
                'hsv_config_path': LaunchConfiguration('hsv_config_path'),
                'classifier_config_path': LaunchConfiguration(
                    'classifier_config_path'
                ),
                'target_frame_override': LaunchConfiguration('target_frame'),
                'target_colors': LaunchConfiguration('target_colors'),
                'debug_log_interval': ParameterValue(
                    LaunchConfiguration('debug_log_interval'),
                    value_type=float,
                ),
                'debug_view': ParameterValue(
                    LaunchConfiguration('debug_view'),
                    value_type=bool,
                ),
                'publish_markers': True,
            },
        ],
    )

    grasp_node = Node(
        package='rgbd_block_shape_vision',
        executable='rgbd_block_grasp_pose_node',
        name='rgbd_block_grasp_pose_node',
        output='screen',
        parameters=[
            LaunchConfiguration('grasp_params_file'),
            {
                'world_frame': LaunchConfiguration('target_frame'),
            },
        ],
    )

    return LaunchDescription([
        camera_topics_arg,
        grasp_params_arg,
        hsv_params_arg,
        classifier_params_arg,
        target_frame_arg,
        target_colors_arg,
        debug_view_arg,
        debug_log_interval_arg,
        detector_node,
        grasp_node,
    ])
