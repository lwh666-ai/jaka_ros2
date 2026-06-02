from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    image_topic_arg = DeclareLaunchArgument(
        'image_topic',
        default_value='/camera/camera/color/image_raw',
        description='RGB image topic used by the HSV tuner node.',
    )
    target_color_arg = DeclareLaunchArgument(
        'target_color',
        default_value='red',
        description='Color section in hsv_params.yaml to tune, for example red or green.',
    )
    hsv_config_path_arg = DeclareLaunchArgument(
        'hsv_config_path',
        default_value='',
        description=(
            'HSV YAML path to load and save. Empty uses the source config when '
            'launched from the workspace, like red_object_vision.'
        ),
    )

    hsv_tuner_node = Node(
        package='rgbd_block_shape_vision',
        executable='hsv_tuner_node',
        name='hsv_tuner_node',
        output='screen',
        parameters=[
            {
                'image_topic': LaunchConfiguration('image_topic'),
                'target_color': LaunchConfiguration('target_color'),
                'hsv_config_path': LaunchConfiguration('hsv_config_path'),
            }
        ],
    )

    return LaunchDescription([
        image_topic_arg,
        target_color_arg,
        hsv_config_path_arg,
        hsv_tuner_node,
    ])
