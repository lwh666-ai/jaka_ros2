from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    package_share = FindPackageShare('rgbd_block_shape_vision')
    default_strategy_params = PathJoinSubstitution([
        package_share,
        'config',
        'pick_place_strategy_params.yaml',
    ])

    strategy_params_arg = DeclareLaunchArgument(
        'strategy_params_file',
        default_value=default_strategy_params,
        description='YAML file containing RGB-D block pick/place strategy parameters.',
    )
    target_pose_topic_arg = DeclareLaunchArgument(
        'target_pose_topic',
        default_value='/rgbd_block_shape_vision/strategy_target_pose',
        description='PoseStamped topic published for moveit_target_planner.',
    )
    world_frame_arg = DeclareLaunchArgument(
        'world_frame',
        default_value='world',
        description='Planning and taught place pose frame.',
    )
    tool_frame_arg = DeclareLaunchArgument(
        'tool_frame',
        default_value='Link_6',
        description='Robot tool frame recorded when saving the place pose.',
    )
    execute_plans_arg = DeclareLaunchArgument(
        'execute_plans',
        default_value='true',
        description='When false, only plan each waypoint and skip execution.',
    )
    failure_policy_arg = DeclareLaunchArgument(
        'failure_policy',
        default_value='skip_object',
        description='abort or skip_object for failed pre_grasp/grasp/lift steps.',
    )
    place_failure_policy_arg = DeclareLaunchArgument(
        'place_failure_policy',
        default_value='abort',
        description='abort or skip_object when the taught place step fails.',
    )
    place_orientation_mode_arg = DeclareLaunchArgument(
        'place_orientation_mode',
        default_value='current_tool',
        description='saved, current_tool, or keep_grasp orientation at place.',
    )
    include_pre_grasp_arg = DeclareLaunchArgument(
        'include_pre_grasp',
        default_value='true',
        description='When true, visit pre_grasp before the grasp point.',
    )
    include_lift_after_grasp_arg = DeclareLaunchArgument(
        'include_lift_after_grasp',
        default_value='false',
        description='When true, lift after the grasp dwell before going to place.',
    )
    include_grasp_step_arg = DeclareLaunchArgument(
        'include_grasp_step',
        default_value='false',
        description='When true, descend from pre_grasp to the real grasp point.',
    )
    stop_after_step_arg = DeclareLaunchArgument(
        'stop_after_step',
        default_value='none',
        description='none, pre_grasp, grasp, lift, or place. Stop sequence after this step.',
    )
    pre_grasp_distance_arg = DeclareLaunchArgument(
        'pre_grasp_distance',
        default_value='0.08',
        description='Distance above/back from grasp point for the pre_grasp waypoint.',
    )
    pre_grasp_orientation_mode_arg = DeclareLaunchArgument(
        'pre_grasp_orientation_mode',
        default_value='grasp',
        description='grasp or current_tool orientation for the pre_grasp waypoint.',
    )
    dwell_at_pre_grasp_arg = DeclareLaunchArgument(
        'dwell_at_pre_grasp_sec',
        default_value='1.0',
        description='Seconds to pause at pre_grasp before applying stop_after_step.',
    )
    dwell_at_grasp_arg = DeclareLaunchArgument(
        'dwell_at_grasp_sec',
        default_value='1.0',
        description='Seconds to pause at each grasp pose.',
    )
    dwell_at_place_arg = DeclareLaunchArgument(
        'dwell_at_place_sec',
        default_value='1.0',
        description='Seconds to pause at the taught place pose.',
    )
    target_publish_settle_arg = DeclareLaunchArgument(
        'target_publish_settle_sec',
        default_value='1.0',
        description='Seconds to repeatedly publish a target before calling plan.',
    )
    require_target_subscriber_arg = DeclareLaunchArgument(
        'require_target_subscriber',
        default_value='true',
        description='Wait for a subscriber on strategy_target_pose before planning.',
    )

    node = Node(
        package='rgbd_block_shape_vision',
        executable='rgbd_block_pick_place_strategy_node',
        name='rgbd_block_pick_place_strategy_node',
        output='screen',
        parameters=[
            LaunchConfiguration('strategy_params_file'),
            {
                'target_pose_topic': LaunchConfiguration('target_pose_topic'),
                'world_frame': LaunchConfiguration('world_frame'),
                'tool_frame': LaunchConfiguration('tool_frame'),
                'failure_policy': LaunchConfiguration('failure_policy'),
                'place_failure_policy': LaunchConfiguration('place_failure_policy'),
                'place_orientation_mode': LaunchConfiguration('place_orientation_mode'),
                'include_pre_grasp': ParameterValue(
                    LaunchConfiguration('include_pre_grasp'),
                    value_type=bool,
                ),
                'include_lift_after_grasp': ParameterValue(
                    LaunchConfiguration('include_lift_after_grasp'),
                    value_type=bool,
                ),
                'include_grasp_step': ParameterValue(
                    LaunchConfiguration('include_grasp_step'),
                    value_type=bool,
                ),
                'stop_after_step': LaunchConfiguration('stop_after_step'),
                'pre_grasp_distance': ParameterValue(
                    LaunchConfiguration('pre_grasp_distance'),
                    value_type=float,
                ),
                'pre_grasp_orientation_mode': LaunchConfiguration(
                    'pre_grasp_orientation_mode'
                ),
                'execute_plans': ParameterValue(
                    LaunchConfiguration('execute_plans'),
                    value_type=bool,
                ),
                'dwell_at_pre_grasp_sec': ParameterValue(
                    LaunchConfiguration('dwell_at_pre_grasp_sec'),
                    value_type=float,
                ),
                'dwell_at_grasp_sec': ParameterValue(
                    LaunchConfiguration('dwell_at_grasp_sec'),
                    value_type=float,
                ),
                'dwell_at_place_sec': ParameterValue(
                    LaunchConfiguration('dwell_at_place_sec'),
                    value_type=float,
                ),
                'target_publish_settle_sec': ParameterValue(
                    LaunchConfiguration('target_publish_settle_sec'),
                    value_type=float,
                ),
                'require_target_subscriber': ParameterValue(
                    LaunchConfiguration('require_target_subscriber'),
                    value_type=bool,
                ),
            },
        ],
    )

    return LaunchDescription([
        strategy_params_arg,
        target_pose_topic_arg,
        world_frame_arg,
        tool_frame_arg,
        execute_plans_arg,
        failure_policy_arg,
        place_failure_policy_arg,
        place_orientation_mode_arg,
        include_pre_grasp_arg,
        include_lift_after_grasp_arg,
        include_grasp_step_arg,
        stop_after_step_arg,
        pre_grasp_distance_arg,
        pre_grasp_orientation_mode_arg,
        dwell_at_pre_grasp_arg,
        dwell_at_grasp_arg,
        dwell_at_place_arg,
        target_publish_settle_arg,
        require_target_subscriber_arg,
        node,
    ])
