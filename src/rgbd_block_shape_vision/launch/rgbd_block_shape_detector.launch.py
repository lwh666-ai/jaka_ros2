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
    camera_topics_arg = DeclareLaunchArgument(
        'camera_topics_file',
        default_value=default_camera_topics,
        description='YAML file containing camera topic and frame parameters.',
    )
    hsv_params_arg = DeclareLaunchArgument(
        'hsv_config_path',
        default_value='',
        description=(
            'HSV color threshold YAML. Empty uses the source config when '
            'launched from the workspace, so saved tuner changes take effect.'
        ),
    )
    classifier_params_arg = DeclareLaunchArgument(
        'classifier_config_path',
        default_value='',
        description='RGB-D shape classifier threshold YAML. Empty uses package default.',
    )
    color_image_topic_arg = DeclareLaunchArgument(
        'color_image_topic',
        default_value='',
        description='Override RGB image topic. Empty uses camera_topics_file.',
    )
    aligned_depth_topic_arg = DeclareLaunchArgument(
        'aligned_depth_topic',
        default_value='',
        description='Override aligned depth topic. Empty uses camera_topics_file.',
    )
    camera_info_topic_arg = DeclareLaunchArgument(
        'camera_info_topic',
        default_value='',
        description='Override RGB camera_info topic. Empty uses camera_topics_file.',
    )
    camera_frame_arg = DeclareLaunchArgument(
        'camera_frame',
        default_value='',
        description='Fallback camera frame. Empty uses camera_topics_file.',
    )
    target_frame_arg = DeclareLaunchArgument(
        'target_frame',
        default_value='',
        description='Optional TF output frame. Empty keeps markers in camera frame.',
    )
    target_colors_arg = DeclareLaunchArgument(
        'target_colors',
        default_value='',
        description='Comma-separated colors to detect. Empty uses hsv_config_path.',
    )
    debug_log_interval_arg = DeclareLaunchArgument(
        'debug_log_interval',
        default_value='2.0',
        description='Seconds between detector summary logs.',
    )
    debug_view_arg = DeclareLaunchArgument(
        'debug_view',
        default_value='true',
        description='Show OpenCV debug windows like the stable red_object_vision flow.',
    )
    publish_markers_arg = DeclareLaunchArgument(
        'publish_markers',
        default_value='true',
        description='Publish RViz MarkerArray.',
    )

    node = Node(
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
                'color_image_topic_override': LaunchConfiguration(
                    'color_image_topic'
                ),
                'aligned_depth_topic_override': LaunchConfiguration(
                    'aligned_depth_topic'
                ),
                'camera_info_topic_override': LaunchConfiguration(
                    'camera_info_topic'
                ),
                'camera_frame_override': LaunchConfiguration('camera_frame'),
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
                'publish_markers': ParameterValue(
                    LaunchConfiguration('publish_markers'),
                    value_type=bool,
                ),
            },
        ],
    )

    return LaunchDescription([
        camera_topics_arg,
        hsv_params_arg,
        classifier_params_arg,
        color_image_topic_arg,
        aligned_depth_topic_arg,
        camera_info_topic_arg,
        camera_frame_arg,
        target_frame_arg,
        target_colors_arg,
        debug_log_interval_arg,
        debug_view_arg,
        publish_markers_arg,
        node,
    ])
