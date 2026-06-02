import copy
from dataclasses import dataclass
import json
import math
from pathlib import Path

from geometry_msgs.msg import PoseStamped
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray
import yaml

from rgbd_block_shape_vision.rgbd_block_grasp_pose_node import (
    append_candidate,
    extract_xyz_dict,
    first_existing,
    normalize_quaternion_tuple,
    normalize_yaw,
    parse_csv,
    quaternion_angular_distance,
    quaternion_for_vertical_tcp,
    quaternion_for_x_axis_and_z_axis,
    rotate_vector_by_quaternion,
)


PACKAGE_NAME = 'rgbd_block_shape_vision'


@dataclass
class StrategyStep:
    label: str
    pose: PoseStamped
    dwell_after: float
    detection_id: int


class RgbdBlockPickPlaceStrategyNode(Node):
    """Run a simple taught-place pick/place sequence from RGB-D detections."""

    def __init__(self):
        super().__init__('rgbd_block_pick_place_strategy_node')
        self.declare_node_parameters()

        self.detections_topic = self.get_string_parameter('detections_topic')
        self.target_pose_topic = self.get_string_parameter('target_pose_topic')
        self.status_topic = self.get_string_parameter('status_topic')
        self.markers_topic = self.get_string_parameter('markers_topic')
        self.save_place_pose_service_name = self.get_string_parameter(
            'save_place_pose_service'
        )
        self.start_sequence_service_name = self.get_string_parameter(
            'start_sequence_service'
        )
        self.stop_sequence_service_name = self.get_string_parameter(
            'stop_sequence_service'
        )
        self.plan_service_name = self.get_string_parameter('plan_service_name')
        self.execute_service_name = self.get_string_parameter('execute_service_name')

        self.world_frame = self.get_string_parameter('world_frame')
        self.tool_frame = self.get_string_parameter('tool_frame')
        self.position_source = self.get_string_parameter('position_source')
        self.place_pose_config_path = self.resolve_place_pose_path(
            self.get_string_parameter('place_pose_config_path')
        )
        self.min_confidence = self.get_float_parameter('min_confidence')
        self.allowed_shapes = parse_csv(self.get_string_parameter('allowed_shapes'))
        self.sort_policy = self.get_string_parameter('sort_policy')
        self.max_targets = max(0, self.get_int_parameter('max_targets'))

        self.grasp_z_offset = self.get_float_parameter('grasp_z_offset')
        self.pre_grasp_distance = self.get_float_parameter('pre_grasp_distance')
        self.lift_distance = self.get_float_parameter('lift_distance')
        self.tool_tip_offset = self.get_float_parameter('tool_tip_offset')
        self.default_yaw = self.get_float_parameter('default_yaw')
        self.image_angle_to_world_yaw_sign = self.get_float_parameter(
            'image_angle_to_world_yaw_sign'
        )
        self.image_angle_to_world_yaw_offset = self.get_float_parameter(
            'image_angle_to_world_yaw_offset'
        )
        self.cuboid_grasp_short_side = self.get_bool_parameter(
            'cuboid_grasp_short_side'
        )
        self.triangular_grasp_enabled = self.get_bool_parameter(
            'triangular_grasp_enabled'
        )
        self.pre_grasp_orientation_mode = self.get_string_parameter(
            'pre_grasp_orientation_mode'
        )
        self.use_current_tool_orientation = self.get_bool_parameter(
            'use_current_tool_orientation'
        )
        self.standing_cylinder_yaw_samples = max(
            1,
            self.get_int_parameter('standing_cylinder_yaw_samples'),
        )

        self.include_pre_grasp = self.get_bool_parameter('include_pre_grasp')
        self.include_grasp_step = self.get_bool_parameter('include_grasp_step')
        self.include_lift_after_grasp = self.get_bool_parameter(
            'include_lift_after_grasp'
        )
        self.stop_after_step = self.get_string_parameter('stop_after_step')
        self.execute_plans = self.get_bool_parameter('execute_plans')
        self.failure_policy = self.get_string_parameter('failure_policy')
        self.place_failure_policy = self.get_string_parameter('place_failure_policy')
        self.place_orientation_mode = self.get_string_parameter('place_orientation_mode')
        self.dwell_at_pre_grasp_sec = max(
            0.0,
            self.get_float_parameter('dwell_at_pre_grasp_sec'),
        )
        self.dwell_at_grasp_sec = max(
            0.0,
            self.get_float_parameter('dwell_at_grasp_sec'),
        )
        self.dwell_at_place_sec = max(
            0.0,
            self.get_float_parameter('dwell_at_place_sec'),
        )
        self.target_publish_settle_sec = max(
            0.0,
            self.get_float_parameter('target_publish_settle_sec'),
        )
        self.require_target_subscriber = self.get_bool_parameter(
            'require_target_subscriber'
        )
        self.min_target_subscribers = max(
            0,
            self.get_int_parameter('min_target_subscribers'),
        )
        self.service_wait_timeout = max(
            0.1,
            self.get_float_parameter('service_wait_timeout'),
        )
        self.plan_service_timeout = max(
            0.1,
            self.get_float_parameter('plan_service_timeout'),
        )
        self.execute_service_timeout = max(
            0.1,
            self.get_float_parameter('execute_service_timeout'),
        )
        self.tf_timeout = max(0.01, self.get_float_parameter('tf_timeout'))
        self.control_rate = max(1.0, self.get_float_parameter('control_rate'))
        self.status_publish_interval = max(
            0.1,
            self.get_float_parameter('status_publish_interval'),
        )
        self.publish_markers_enabled = self.get_bool_parameter('publish_markers')

        self.validate_parameters()

        self.latest_payload = None
        self.latest_detections = []
        self.place_pose = None
        self.place_pose_saved = False

        self.active = False
        self.phase = 'idle'
        self.current_message = 'idle'
        self.sequence_targets = []
        self.current_target = None
        self.current_target_index = 0
        self.current_object_steps = []
        self.current_step_index = 0
        self.current_step = None
        self.phase_started_time = self.get_clock().now()
        self.pending_future = None
        self.pending_service_kind = ''
        self.last_status_time = self.get_clock().now()
        self.last_service_wait_log_time = self.get_clock().now()

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.detections_subscription = self.create_subscription(
            String,
            self.detections_topic,
            self.detections_callback,
            10,
        )
        self.target_publisher = self.create_publisher(
            PoseStamped,
            self.target_pose_topic,
            10,
        )
        self.status_publisher = self.create_publisher(String, self.status_topic, 10)
        self.marker_publisher = self.create_publisher(
            MarkerArray,
            self.markers_topic,
            10,
        )

        self.save_place_pose_service = self.create_service(
            Trigger,
            self.save_place_pose_service_name,
            self.save_place_pose_callback,
        )
        self.start_sequence_service = self.create_service(
            Trigger,
            self.start_sequence_service_name,
            self.start_sequence_callback,
        )
        self.stop_sequence_service = self.create_service(
            Trigger,
            self.stop_sequence_service_name,
            self.stop_sequence_callback,
        )
        self.plan_client = self.create_client(Trigger, self.plan_service_name)
        self.execute_client = self.create_client(Trigger, self.execute_service_name)
        self.timer = self.create_timer(1.0 / self.control_rate, self.on_timer)

        self.load_place_pose()
        self.log_startup()
        self.publish_status(force=True)

    def declare_node_parameters(self):
        self.declare_parameter('detections_topic', '/rgbd_block_shape_vision/detections')
        self.declare_parameter(
            'target_pose_topic',
            '/rgbd_block_shape_vision/strategy_target_pose',
        )
        self.declare_parameter(
            'status_topic',
            '/rgbd_block_shape_vision/strategy_state',
        )
        self.declare_parameter(
            'markers_topic',
            '/rgbd_block_shape_vision/strategy_markers',
        )
        self.declare_parameter(
            'save_place_pose_service',
            '/rgbd_block_shape_vision/save_place_pose',
        )
        self.declare_parameter(
            'start_sequence_service',
            '/rgbd_block_shape_vision/start_pick_place_sequence',
        )
        self.declare_parameter(
            'stop_sequence_service',
            '/rgbd_block_shape_vision/stop_pick_place_sequence',
        )
        self.declare_parameter(
            'plan_service_name',
            '/moveit_target_planner/plan_latest_target',
        )
        self.declare_parameter(
            'execute_service_name',
            '/moveit_target_planner/execute_last_plan',
        )

        self.declare_parameter('world_frame', 'world')
        self.declare_parameter('tool_frame', 'Link_6')
        self.declare_parameter('position_source', 'target_position')
        self.declare_parameter('place_pose_config_path', '')
        self.declare_parameter('min_confidence', 0.60)
        self.declare_parameter(
            'allowed_shapes',
            (
                'cylinder_standing,cylinder_lying,cuboid_flat,'
                'cuboid_yaw_rotated,cuboid_tilted,triangular_visible'
            ),
        )
        self.declare_parameter('sort_policy', 'id')
        self.declare_parameter('max_targets', 0)

        self.declare_parameter('grasp_z_offset', 0.0)
        self.declare_parameter('pre_grasp_distance', 0.08)
        self.declare_parameter('lift_distance', 0.05)
        self.declare_parameter('tool_tip_offset', 0.046)
        self.declare_parameter('default_yaw', 0.0)
        self.declare_parameter('image_angle_to_world_yaw_sign', 1.0)
        self.declare_parameter('image_angle_to_world_yaw_offset', 0.0)
        self.declare_parameter('cuboid_grasp_short_side', True)
        self.declare_parameter('triangular_grasp_enabled', True)
        self.declare_parameter('pre_grasp_orientation_mode', 'grasp')
        self.declare_parameter('use_current_tool_orientation', True)
        self.declare_parameter('standing_cylinder_yaw_samples', 8)

        self.declare_parameter('include_pre_grasp', True)
        self.declare_parameter('include_grasp_step', False)
        self.declare_parameter('include_lift_after_grasp', False)
        self.declare_parameter('stop_after_step', 'none')
        self.declare_parameter('execute_plans', True)
        self.declare_parameter('failure_policy', 'skip_object')
        self.declare_parameter('place_failure_policy', 'abort')
        self.declare_parameter('place_orientation_mode', 'current_tool')
        self.declare_parameter('dwell_at_pre_grasp_sec', 1.0)
        self.declare_parameter('dwell_at_grasp_sec', 1.0)
        self.declare_parameter('dwell_at_place_sec', 1.0)
        self.declare_parameter('target_publish_settle_sec', 1.00)
        self.declare_parameter('require_target_subscriber', True)
        self.declare_parameter('min_target_subscribers', 1)
        self.declare_parameter('service_wait_timeout', 10.0)
        self.declare_parameter('plan_service_timeout', 30.0)
        self.declare_parameter('execute_service_timeout', 120.0)
        self.declare_parameter('tf_timeout', 0.10)
        self.declare_parameter('control_rate', 10.0)
        self.declare_parameter('status_publish_interval', 0.5)
        self.declare_parameter('publish_markers', True)

    def get_string_parameter(self, name):
        return self.get_parameter(name).get_parameter_value().string_value

    def get_float_parameter(self, name):
        return self.get_parameter(name).get_parameter_value().double_value

    def get_bool_parameter(self, name):
        return self.get_parameter(name).get_parameter_value().bool_value

    def get_int_parameter(self, name):
        return int(self.get_parameter(name).get_parameter_value().integer_value)

    def validate_parameters(self):
        if self.position_source not in ('target_position', 'camera_position'):
            self.get_logger().warn(
                'position_source must be target_position or camera_position; '
                'using target_position.'
            )
            self.position_source = 'target_position'
        if self.sort_policy not in ('id', 'largest_area', 'highest_confidence'):
            self.get_logger().warn(
                'sort_policy must be id, largest_area, or highest_confidence; '
                'using id.'
            )
            self.sort_policy = 'id'
        if self.pre_grasp_orientation_mode not in ('grasp', 'current_tool'):
            self.get_logger().warn(
                'pre_grasp_orientation_mode must be grasp or current_tool; '
                'using grasp.'
            )
            self.pre_grasp_orientation_mode = 'grasp'
        if self.failure_policy not in ('abort', 'skip_object'):
            self.get_logger().warn(
                'failure_policy must be abort or skip_object; using skip_object.'
            )
            self.failure_policy = 'skip_object'
        if self.place_failure_policy not in ('abort', 'skip_object'):
            self.get_logger().warn(
                'place_failure_policy must be abort or skip_object; using abort.'
            )
            self.place_failure_policy = 'abort'
        if self.place_orientation_mode not in ('saved', 'current_tool', 'keep_grasp'):
            self.get_logger().warn(
                'place_orientation_mode must be saved, current_tool, or keep_grasp; '
                'using current_tool.'
            )
            self.place_orientation_mode = 'current_tool'
        if self.stop_after_step not in ('', 'none', 'pre_grasp', 'grasp', 'lift', 'place'):
            self.get_logger().warn(
                'stop_after_step must be none, pre_grasp, grasp, lift, or place; '
                'using pre_grasp.'
            )
            self.stop_after_step = 'pre_grasp'

    def detections_callback(self, msg):
        try:
            payload = json.loads(msg.data)
        except json.JSONDecodeError as error:
            self.get_logger().warn(f'Failed to parse detections JSON: {error}')
            return

        detections = payload.get('detections', [])
        if not isinstance(detections, list):
            detections = []
        self.latest_payload = payload
        self.latest_detections = detections

    def save_place_pose_callback(self, request, response):
        _ = request
        pose = self.lookup_current_tool_pose()
        if pose is None:
            response.success = False
            response.message = (
                f'Cannot lookup {self.world_frame} <- {self.tool_frame}; '
                'move to the taught place pose and make sure TF is running.'
            )
            return response

        self.place_pose = pose
        self.place_pose_saved = True
        try:
            self.write_place_pose(pose)
        except OSError as error:
            response.success = False
            response.message = f'Place pose captured but failed to save YAML: {error}'
            self.publish_status(force=True)
            return response

        position = pose.pose.position
        response.success = True
        response.message = (
            f'Saved place pose in {pose.header.frame_id}: '
            f'({position.x:.3f}, {position.y:.3f}, {position.z:.3f})'
        )
        self.current_message = response.message
        self.publish_status(force=True)
        self.publish_strategy_markers()
        return response

    def start_sequence_callback(self, request, response):
        _ = request
        if self.active:
            response.success = False
            response.message = 'Pick/place sequence is already active.'
            return response
        if not self.place_pose_saved or self.place_pose is None:
            response.success = False
            response.message = (
                'No place pose saved. Teach the robot to the place point and call '
                f'{self.save_place_pose_service_name} first.'
            )
            return response

        targets = self.select_sequence_targets()
        if not targets:
            response.success = False
            response.message = (
                'No valid current detections. Keep detection running in world frame '
                'and avoid unknown or low-confidence objects.'
            )
            return response

        self.sequence_targets = targets
        self.current_target_index = 0
        self.current_object_steps = []
        self.current_step_index = 0
        self.current_step = None
        self.active = True
        self.phase = 'preparing'
        self.current_message = f'started sequence for {len(targets)} detections'
        self.pending_future = None
        self.pending_service_kind = ''

        response.success = True
        response.message = self.current_message
        self.get_logger().info(
            'Sequence targets: '
            + ', '.join(f'id={safe_detection_id(item)}' for item in targets)
        )
        self.publish_status(force=True)
        self.prepare_current_target()
        return response

    def stop_sequence_callback(self, request, response):
        _ = request
        if not self.active:
            response.success = True
            response.message = 'No active pick/place sequence.'
            return response

        self.abort_sequence('stopped by user service request')
        response.success = True
        response.message = 'Stopped active pick/place sequence.'
        return response

    def on_timer(self):
        if not self.active:
            self.publish_status()
            self.publish_strategy_markers()
            return

        if self.phase == 'publishing_target':
            self.publish_current_target()
            if self.elapsed_phase_time() >= self.target_publish_settle_sec:
                self.request_plan_when_ready()
        elif self.phase == 'waiting_plan':
            self.handle_service_future(self.plan_service_timeout)
        elif self.phase == 'waiting_execute_service':
            self.request_execute_when_ready()
        elif self.phase == 'waiting_execute':
            self.handle_service_future(self.execute_service_timeout)
        elif self.phase == 'dwelling':
            self.handle_dwell()

        self.publish_status()
        self.publish_strategy_markers()

    def prepare_current_target(self):
        while self.current_target_index < len(self.sequence_targets):
            target = copy.deepcopy(self.sequence_targets[self.current_target_index])
            tip_poses = self.generate_tip_poses(target)
            if tip_poses is None:
                self.get_logger().warn(
                    f'Skipping detection id={target.get("id")} because no grasp pose '
                    'could be generated.'
                )
                self.current_target_index += 1
                continue

            tcp_poses = {
                name: self.tip_pose_to_link_pose(pose)
                for name, pose in tip_poses.items()
            }
            steps = []
            detection_id = safe_detection_id(target)
            place_orientation_reference = tcp_poses['grasp']
            if self.include_pre_grasp:
                steps.append(
                    StrategyStep(
                        label='pre_grasp',
                        pose=tcp_poses['pre_grasp'],
                        dwell_after=self.dwell_at_pre_grasp_sec,
                        detection_id=detection_id,
                    )
                )
                place_orientation_reference = tcp_poses['pre_grasp']
            if self.include_grasp_step:
                steps.append(
                    StrategyStep(
                        label='grasp',
                        pose=tcp_poses['grasp'],
                        dwell_after=self.dwell_at_grasp_sec,
                        detection_id=detection_id,
                    )
                )
                place_orientation_reference = tcp_poses['grasp']
            if self.include_grasp_step and self.include_lift_after_grasp:
                steps.append(
                    StrategyStep(
                        label='lift',
                        pose=tcp_poses['lift'],
                        dwell_after=0.0,
                        detection_id=detection_id,
                    )
                )
            steps.append(
                StrategyStep(
                    label='place',
                    pose=self.make_place_step_pose(place_orientation_reference),
                    dwell_after=self.dwell_at_place_sec,
                    detection_id=detection_id,
                )
            )

            self.current_target = target
            self.current_object_steps = steps
            self.current_step_index = 0
            self.get_logger().info(
                f'Prepared id={detection_id} steps='
                + ' -> '.join(step.label for step in steps)
            )
            self.enter_current_step()
            return

        self.finish_sequence('pick/place sequence completed')

    def enter_current_step(self):
        if not self.current_object_steps:
            self.prepare_current_target()
            return

        self.current_step = self.current_object_steps[self.current_step_index]
        if self.current_step.label == 'place':
            self.refresh_place_step_orientation()
        self.phase = 'publishing_target'
        self.phase_started_time = self.get_clock().now()
        self.pending_future = None
        self.pending_service_kind = ''
        self.current_message = (
            f'id={self.current_step.detection_id} step={self.current_step.label}: '
            f'publishing target'
        )
        position = self.current_step.pose.pose.position
        self.get_logger().info(
            f'Planning id={self.current_step.detection_id} '
            f'step={self.current_step.label} target='
            f'({position.x:.3f}, {position.y:.3f}, {position.z:.3f})'
        )
        self.publish_current_target()
        self.publish_status(force=True)

    def publish_current_target(self):
        if self.current_step is None:
            return
        pose = copy_pose_stamped(self.current_step.pose)
        pose.header.stamp = self.get_clock().now().to_msg()
        if not pose.header.frame_id:
            pose.header.frame_id = self.world_frame
        self.target_publisher.publish(pose)

    def request_plan_when_ready(self):
        if not self.plan_client.service_is_ready():
            if self.elapsed_phase_time() > self.service_wait_timeout:
                self.abort_sequence(
                    f'plan service not available: {self.plan_service_name}'
                )
                return
            self.throttled_service_wait_log(
                f'Waiting for plan service {self.plan_service_name}'
            )
            return
        if not self.target_has_enough_subscribers():
            if self.elapsed_phase_time() > self.service_wait_timeout:
                self.abort_sequence(
                    f'no subscriber on {self.target_pose_topic}; start '
                    'moveit_target_planner with '
                    f'target_topic:={self.target_pose_topic}'
                )
                return
            self.throttled_service_wait_log(
                f'Waiting for MoveIt planner to subscribe {self.target_pose_topic}; '
                f'current_subscribers={self.target_publisher.get_subscription_count()}'
            )
            return

        self.pending_future = self.plan_client.call_async(Trigger.Request())
        self.pending_service_kind = 'plan'
        self.phase = 'waiting_plan'
        self.phase_started_time = self.get_clock().now()
        self.current_message = (
            f'id={self.current_step.detection_id} step={self.current_step.label}: '
            'planning'
        )
        self.publish_status(force=True)

    def request_execute_when_ready(self):
        if not self.execute_plans:
            self.begin_dwell_or_advance('plan ok, execution disabled')
            return

        self.phase = 'waiting_execute_service'
        if not self.execute_client.service_is_ready():
            if self.elapsed_phase_time() > self.service_wait_timeout:
                self.abort_sequence(
                    f'execute service not available: {self.execute_service_name}'
                )
                return
            self.throttled_service_wait_log(
                f'Waiting for execute service {self.execute_service_name}'
            )
            return

        self.pending_future = self.execute_client.call_async(Trigger.Request())
        self.pending_service_kind = 'execute'
        self.phase = 'waiting_execute'
        self.phase_started_time = self.get_clock().now()
        self.current_message = (
            f'id={self.current_step.detection_id} step={self.current_step.label}: '
            'executing'
        )
        self.publish_status(force=True)

    def handle_service_future(self, timeout_sec):
        if self.pending_future is None:
            self.abort_sequence('internal error: service future is missing')
            return
        if self.elapsed_phase_time() > timeout_sec:
            self.handle_step_failure(
                f'{self.pending_service_kind} service timed out after '
                f'{timeout_sec:.1f}s'
            )
            return
        if not self.pending_future.done():
            return

        try:
            result = self.pending_future.result()
        except Exception as error:  # noqa: BLE001 - ROS future may wrap service errors.
            self.handle_step_failure(
                f'{self.pending_service_kind} service failed: {error}'
            )
            return

        service_kind = self.pending_service_kind
        self.pending_future = None
        self.pending_service_kind = ''
        if not result.success:
            self.handle_step_failure(f'{service_kind} failed: {result.message}')
            return

        if service_kind == 'plan':
            self.current_message = (
                f'id={self.current_step.detection_id} step={self.current_step.label}: '
                'plan ok'
            )
            self.get_logger().info(f'Plan ok: {self.format_current_step_context()}')
            self.phase_started_time = self.get_clock().now()
            self.request_execute_when_ready()
        else:
            self.get_logger().info(
                f'Arrived: {self.format_current_step_context()} ({result.message})'
            )
            self.begin_dwell_or_advance(result.message)

    def handle_step_failure(self, reason):
        context = self.format_current_step_context()
        message = f'{context}; {reason}' if context else reason
        if self.current_step is None:
            self.abort_sequence(message)
            return

        if self.current_step.label == 'place':
            if self.place_failure_policy == 'skip_object':
                self.skip_current_object(message)
                return
            self.abort_sequence(message)
            return

        if self.failure_policy == 'skip_object':
            self.skip_current_object(message)
            return
        self.abort_sequence(message)

    def skip_current_object(self, reason):
        self.get_logger().warn(f'Skipping current object: {reason}')
        self.pending_future = None
        self.pending_service_kind = ''
        self.current_target_index += 1
        self.current_object_steps = []
        self.current_step_index = 0
        self.current_step = None
        self.phase = 'preparing'
        self.current_message = f'skipped object: {reason}'
        self.publish_status(force=True)
        self.prepare_current_target()

    def format_current_step_context(self):
        if self.current_step is None:
            return ''
        position = self.current_step.pose.pose.position
        return (
            f'id={self.current_step.detection_id} step={self.current_step.label} '
            f'target=({position.x:.3f}, {position.y:.3f}, {position.z:.3f})'
        )

    def begin_dwell_or_advance(self, message):
        dwell_after = 0.0
        if self.current_step is not None:
            dwell_after = self.current_step.dwell_after
        if dwell_after > 0.0:
            self.phase = 'dwelling'
            self.phase_started_time = self.get_clock().now()
            self.current_message = (
                f'id={self.current_step.detection_id} step={self.current_step.label}: '
                f'dwell {dwell_after:.1f}s ({message})'
            )
            self.get_logger().info(self.current_message)
            self.publish_status(force=True)
            return

        if self.should_stop_after_current_step():
            self.finish_sequence(
                f'stopped after id={self.current_step.detection_id} '
                f'step={self.current_step.label}'
            )
            return

        self.advance_step()

    def handle_dwell(self):
        if self.current_step is None:
            self.advance_step()
            return
        if self.elapsed_phase_time() >= self.current_step.dwell_after:
            self.get_logger().info(
                f'Dwell done: id={self.current_step.detection_id} '
                f'step={self.current_step.label}'
            )
            if self.should_stop_after_current_step():
                self.finish_sequence(
                    f'stopped after id={self.current_step.detection_id} '
                    f'step={self.current_step.label}'
                )
                return
            self.advance_step()

    def should_stop_after_current_step(self):
        if self.current_step is None:
            return False
        requested_step = str(self.stop_after_step or '').strip().lower()
        if requested_step in ('', 'none'):
            return False
        return self.current_step.label == requested_step

    def advance_step(self):
        if self.current_step_index + 1 < len(self.current_object_steps):
            self.current_step_index += 1
            self.enter_current_step()
            return

        if self.current_step is not None:
            self.get_logger().info(
                f'Finished id={self.current_step.detection_id}, moving to next target.'
            )
        self.current_target_index += 1
        self.current_object_steps = []
        self.current_step_index = 0
        self.current_step = None
        self.prepare_current_target()

    def select_sequence_targets(self):
        valid_targets = []
        for detection in self.latest_detections:
            if not isinstance(detection, dict):
                continue
            target = copy.deepcopy(detection)
            shape = self.normalized_shape(target)
            if shape not in self.allowed_shapes:
                continue
            if shape == 'triangular_visible' and not self.triangular_grasp_enabled:
                continue
            if float(target.get('confidence', 0.0) or 0.0) < self.min_confidence:
                continue
            if self.extract_position(target) is None:
                continue
            valid_targets.append(target)

        if self.sort_policy == 'largest_area':
            valid_targets.sort(
                key=lambda item: float(item.get('area', 0.0) or 0.0),
                reverse=True,
            )
        elif self.sort_policy == 'highest_confidence':
            valid_targets.sort(
                key=lambda item: float(item.get('confidence', 0.0) or 0.0),
                reverse=True,
            )
        else:
            valid_targets.sort(key=safe_detection_id)

        if self.max_targets > 0:
            return valid_targets[:self.max_targets]
        return valid_targets

    @staticmethod
    def normalized_shape(detection):
        shape = detection.get('final_shape', detection.get('shape', 'unknown'))
        return str(shape or 'unknown').strip().lower()

    def extract_position(self, detection):
        position = detection.get(self.position_source)
        if not isinstance(position, dict) and self.position_source == 'target_position':
            position = detection.get('target_position')
        if not isinstance(position, dict):
            return None
        x = first_existing(position, ('x', 'X', 'Xw'))
        y = first_existing(position, ('y', 'Y', 'Yw'))
        z = first_existing(position, ('z', 'Z', 'Zw'))
        if x is None or y is None or z is None:
            return None
        return float(x), float(y), float(z)

    def generate_tip_poses(self, target):
        position = self.extract_position(target)
        if position is None:
            return None
        x, y, z = position
        z += self.grasp_z_offset

        grasp_orientation = self.compute_orientation(target)
        if grasp_orientation is None:
            return None
        pre_grasp_orientation = self.compute_pre_grasp_orientation(grasp_orientation)
        tcp_z_axis = rotate_vector_by_quaternion((0.0, 0.0, 1.0), grasp_orientation)

        grasp_pose = self.create_pose(x, y, z, grasp_orientation)
        pre_grasp_pose = self.create_pose(
            x - tcp_z_axis[0] * self.pre_grasp_distance,
            y - tcp_z_axis[1] * self.pre_grasp_distance,
            z - tcp_z_axis[2] * self.pre_grasp_distance,
            pre_grasp_orientation,
        )
        lift_pose = self.create_pose(
            x,
            y,
            z + self.lift_distance,
            grasp_orientation,
        )
        return {
            'pre_grasp': pre_grasp_pose,
            'grasp': grasp_pose,
            'lift': lift_pose,
        }

    def compute_pre_grasp_orientation(self, grasp_orientation):
        if self.pre_grasp_orientation_mode != 'current_tool':
            return grasp_orientation
        current_orientation = self.lookup_current_tool_orientation()
        if current_orientation is None:
            return grasp_orientation
        return current_orientation

    def compute_orientation(self, target):
        candidates = self.compute_orientation_candidates(target)
        selected = self.select_orientation_candidate(candidates)
        if selected is None:
            return None
        orientation, label, distance = selected
        target['_selected_orientation_label'] = label
        target['_selected_orientation_distance_rad'] = distance
        return orientation

    def compute_orientation_candidates(self, target):
        shape = self.normalized_shape(target)
        yaw = self.compute_world_yaw_from_detection(target)
        candidates = []

        if shape == 'cylinder_lying':
            for yaw_offset, label in (
                (0.0, 'cylinder_axis'),
                (math.pi, 'cylinder_axis_reverse'),
            ):
                candidate_yaw = normalize_yaw(yaw + yaw_offset)
                cylinder_axis = (math.cos(candidate_yaw), math.sin(candidate_yaw), 0.0)
                append_candidate(
                    candidates,
                    quaternion_for_x_axis_and_z_axis(
                        cylinder_axis,
                        (0.0, 0.0, -1.0),
                    ),
                    label,
                )
            return candidates

        if shape == 'triangular_visible':
            base_yaw = yaw + math.pi * 0.5
            append_candidate(
                candidates,
                quaternion_for_vertical_tcp(base_yaw),
                'triangular_visible',
            )
            append_candidate(
                candidates,
                quaternion_for_vertical_tcp(base_yaw + math.pi),
                'triangular_visible_reverse',
            )
            return candidates

        if shape == 'cylinder_standing':
            for index in range(self.standing_cylinder_yaw_samples):
                candidate_yaw = (
                    self.default_yaw
                    + index * 2.0 * math.pi / self.standing_cylinder_yaw_samples
                )
                append_candidate(
                    candidates,
                    quaternion_for_vertical_tcp(candidate_yaw),
                    f'standing_yaw_sample_{index}',
                )
            return candidates

        if shape.startswith('cuboid'):
            if self.cuboid_grasp_short_side:
                yaw += math.pi * 0.5
                label = 'cuboid_short_axis'
            else:
                label = 'cuboid_long_axis'
        else:
            label = 'yaw'

        append_candidate(candidates, quaternion_for_vertical_tcp(yaw), label)
        append_candidate(
            candidates,
            quaternion_for_vertical_tcp(yaw + math.pi),
            f'{label}_reverse',
        )
        return candidates

    def select_orientation_candidate(self, candidates):
        if not candidates:
            return None
        first_orientation, first_label = candidates[0]
        if not self.use_current_tool_orientation:
            return first_orientation, first_label, None

        current_orientation = self.lookup_current_tool_orientation()
        if current_orientation is None:
            return first_orientation, f'{first_label}_fallback_no_tool_tf', None

        best_orientation, best_label = min(
            candidates,
            key=lambda item: quaternion_angular_distance(item[0], current_orientation),
        )
        return (
            best_orientation,
            f'{best_label}_nearest_tool',
            quaternion_angular_distance(best_orientation, current_orientation),
        )

    def compute_world_yaw_from_detection(self, target):
        axis_yaw = self.compute_world_yaw_from_axis(target)
        if axis_yaw is not None:
            target['_yaw_source'] = 'target_long_axis'
            return axis_yaw

        yaw_rad = first_existing(target, ('world_yaw', 'grasp_yaw', 'yaw'))
        if yaw_rad is not None:
            target['_yaw_source'] = 'world_yaw'
            return normalize_yaw(float(yaw_rad))

        yaw_deg = first_existing(
            target,
            ('world_yaw_deg', 'grasp_yaw_deg', 'yaw_deg', 'min_area_rect_angle'),
        )
        if yaw_deg is None:
            target['_yaw_source'] = 'default_yaw'
            return normalize_yaw(self.default_yaw)

        image_yaw = math.radians(float(yaw_deg))
        target['_yaw_source'] = 'image_yaw_fallback'
        return normalize_yaw(
            self.default_yaw
            + self.image_angle_to_world_yaw_offset
            + self.image_angle_to_world_yaw_sign * image_yaw
        )

    @staticmethod
    def compute_world_yaw_from_axis(target):
        axis = extract_xyz_dict(target.get('target_long_axis'))
        if axis is None:
            axis = extract_xyz_dict(target.get('camera_long_axis'))
        if axis is None:
            return None

        horizontal_norm = math.hypot(axis[0], axis[1])
        if horizontal_norm <= 1e-6:
            return None
        return normalize_yaw(math.atan2(axis[1], axis[0]))

    def create_pose(self, x, y, z, orientation):
        pose = PoseStamped()
        pose.header.frame_id = self.world_frame
        pose.pose.position.x = float(x)
        pose.pose.position.y = float(y)
        pose.pose.position.z = float(z)
        qx, qy, qz, qw = orientation
        pose.pose.orientation.x = qx
        pose.pose.orientation.y = qy
        pose.pose.orientation.z = qz
        pose.pose.orientation.w = qw
        return pose

    def tip_pose_to_link_pose(self, tip_pose):
        link_pose = PoseStamped()
        link_pose.header = tip_pose.header
        link_pose.pose.orientation = tip_pose.pose.orientation
        orientation = (
            tip_pose.pose.orientation.x,
            tip_pose.pose.orientation.y,
            tip_pose.pose.orientation.z,
            tip_pose.pose.orientation.w,
        )
        tcp_z_axis = rotate_vector_by_quaternion((0.0, 0.0, 1.0), orientation)
        link_pose.pose.position.x = (
            tip_pose.pose.position.x - tcp_z_axis[0] * self.tool_tip_offset
        )
        link_pose.pose.position.y = (
            tip_pose.pose.position.y - tcp_z_axis[1] * self.tool_tip_offset
        )
        link_pose.pose.position.z = (
            tip_pose.pose.position.z - tcp_z_axis[2] * self.tool_tip_offset
        )
        return link_pose

    def make_place_step_pose(self, grasp_pose):
        place_pose = copy_pose_stamped(self.place_pose)
        place_pose.header.frame_id = self.world_frame
        if self.place_orientation_mode in ('current_tool', 'keep_grasp'):
            place_pose.pose.orientation = copy.deepcopy(grasp_pose.pose.orientation)
        return place_pose

    def refresh_place_step_orientation(self):
        if self.current_step is None or self.current_step.label != 'place':
            return
        if self.place_orientation_mode != 'current_tool':
            return

        current_pose = self.lookup_current_tool_pose()
        if current_pose is None:
            self.get_logger().warn(
                'Cannot refresh place orientation from current tool pose; '
                'using the prepared fallback orientation.'
            )
            return
        self.current_step.pose.pose.orientation = current_pose.pose.orientation

    def lookup_current_tool_pose(self):
        try:
            transform = self.tf_buffer.lookup_transform(
                self.world_frame,
                self.tool_frame,
                Time(),
                timeout=Duration(seconds=self.tf_timeout),
            )
        except TransformException as error:
            self.get_logger().warn(
                f'Cannot lookup {self.world_frame} <- {self.tool_frame}: {error}'
            )
            return None

        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = self.world_frame
        pose.pose.position.x = float(transform.transform.translation.x)
        pose.pose.position.y = float(transform.transform.translation.y)
        pose.pose.position.z = float(transform.transform.translation.z)
        pose.pose.orientation = transform.transform.rotation
        pose.pose.orientation.x, pose.pose.orientation.y, pose.pose.orientation.z, pose.pose.orientation.w = (
            normalize_quaternion_tuple(
                (
                    pose.pose.orientation.x,
                    pose.pose.orientation.y,
                    pose.pose.orientation.z,
                    pose.pose.orientation.w,
                )
            )
        )
        return pose

    def lookup_current_tool_orientation(self):
        pose = self.lookup_current_tool_pose()
        if pose is None:
            return None
        orientation = pose.pose.orientation
        return (
            float(orientation.x),
            float(orientation.y),
            float(orientation.z),
            float(orientation.w),
        )

    def resolve_place_pose_path(self, parameter_value):
        if parameter_value:
            return Path(parameter_value).expanduser()

        source_config_dir = Path.cwd() / 'src' / PACKAGE_NAME / 'config'
        if source_config_dir.exists():
            return source_config_dir / 'place_pose.yaml'

        local_config_dir = Path.home() / '.ros' / PACKAGE_NAME
        local_config_dir.mkdir(parents=True, exist_ok=True)
        return local_config_dir / 'place_pose.yaml'

    def load_place_pose(self):
        if not self.place_pose_config_path.exists():
            return
        try:
            with self.place_pose_config_path.open('r', encoding='utf-8') as config_file:
                data = yaml.safe_load(config_file) or {}
        except OSError as error:
            self.get_logger().warn(f'Failed to load place pose YAML: {error}')
            return

        place_pose_data = data.get('place_pose', {})
        if not bool(place_pose_data.get('saved', False)):
            return
        pose = dict_to_pose_stamped(place_pose_data)
        if pose is None:
            self.get_logger().warn(
                f'Invalid place pose YAML: {self.place_pose_config_path}'
            )
            return
        if pose.header.frame_id != self.world_frame:
            self.get_logger().warn(
                f'Ignoring place pose in frame {pose.header.frame_id}; '
                f'this node expects {self.world_frame}.'
            )
            return

        self.place_pose = pose
        self.place_pose_saved = True

    def write_place_pose(self, pose):
        self.place_pose_config_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            'place_pose': {
                'saved': True,
                'frame_id': pose.header.frame_id,
                'tool_frame': self.tool_frame,
                'position': {
                    'x': float(pose.pose.position.x),
                    'y': float(pose.pose.position.y),
                    'z': float(pose.pose.position.z),
                },
                'orientation': {
                    'x': float(pose.pose.orientation.x),
                    'y': float(pose.pose.orientation.y),
                    'z': float(pose.pose.orientation.z),
                    'w': float(pose.pose.orientation.w),
                },
            }
        }
        with self.place_pose_config_path.open('w', encoding='utf-8') as config_file:
            yaml.safe_dump(data, config_file, default_flow_style=False, sort_keys=False)

    def publish_status(self, force=False):
        now = self.get_clock().now()
        if (
            not force
            and (now - self.last_status_time).nanoseconds / 1e9
            < self.status_publish_interval
        ):
            return

        payload = {
            'active': self.active,
            'phase': self.phase,
            'message': self.current_message,
            'place_pose_saved': self.place_pose_saved,
            'place_pose_config_path': str(self.place_pose_config_path),
            'target_pose_topic': self.target_pose_topic,
            'target_subscribers': self.target_publisher.get_subscription_count(),
            'total_targets': len(self.sequence_targets),
            'current_target_index': self.current_target_index,
            'current_detection_id': None,
            'current_step': None,
        }
        if self.current_step is not None:
            payload['current_detection_id'] = self.current_step.detection_id
            payload['current_step'] = self.current_step.label

        msg = String()
        msg.data = json.dumps(payload, ensure_ascii=True)
        self.status_publisher.publish(msg)
        self.last_status_time = now

    def publish_strategy_markers(self):
        if not self.publish_markers_enabled:
            return
        marker_array = MarkerArray()
        now_msg = self.get_clock().now().to_msg()

        clear_marker = Marker()
        clear_marker.header.stamp = now_msg
        clear_marker.header.frame_id = self.world_frame
        clear_marker.action = Marker.DELETEALL
        marker_array.markers.append(clear_marker)

        if self.place_pose_saved and self.place_pose is not None:
            marker_array.markers.append(
                create_pose_marker(
                    self.place_pose,
                    now_msg,
                    self.world_frame,
                    1,
                    'strategy_place_pose',
                    Marker.SPHERE,
                    (0.15, 0.75, 1.0, 0.9),
                    (0.035, 0.035, 0.035),
                )
            )
            marker_array.markers.append(
                create_pose_marker(
                    self.place_pose,
                    now_msg,
                    self.world_frame,
                    2,
                    'strategy_place_axis',
                    Marker.ARROW,
                    (0.15, 0.75, 1.0, 0.85),
                    (0.12, 0.012, 0.024),
                )
            )

        if self.current_step is not None:
            marker_array.markers.append(
                create_pose_marker(
                    self.current_step.pose,
                    now_msg,
                    self.world_frame,
                    10,
                    f'strategy_target_{self.current_step.label}',
                    Marker.ARROW,
                    (1.0, 0.85, 0.05, 0.9),
                    (0.12, 0.012, 0.024),
                )
            )

        self.marker_publisher.publish(marker_array)

    def finish_sequence(self, message):
        self.active = False
        self.phase = 'idle'
        self.current_message = message
        self.current_target = None
        self.current_step = None
        self.current_object_steps = []
        self.pending_future = None
        self.pending_service_kind = ''
        self.get_logger().info(message)
        self.publish_status(force=True)

    def abort_sequence(self, message):
        self.active = False
        self.phase = 'aborted'
        self.current_message = message
        self.pending_future = None
        self.pending_service_kind = ''
        self.get_logger().warn(f'Pick/place sequence aborted: {message}')
        self.publish_status(force=True)

    def elapsed_phase_time(self):
        return (self.get_clock().now() - self.phase_started_time).nanoseconds / 1e9

    def throttled_service_wait_log(self, message):
        now = self.get_clock().now()
        if (now - self.last_service_wait_log_time).nanoseconds / 1e9 < 1.0:
            return
        self.get_logger().info(message)
        self.last_service_wait_log_time = now

    def target_has_enough_subscribers(self):
        if not self.require_target_subscriber:
            return True
        return self.target_publisher.get_subscription_count() >= self.min_target_subscribers

    def log_startup(self):
        self.get_logger().info(f'Subscribed detections: {self.detections_topic}')
        self.get_logger().info(f'Publishing MoveIt target: {self.target_pose_topic}')
        self.get_logger().info(
            f'Services: {self.save_place_pose_service_name}, '
            f'{self.start_sequence_service_name}, {self.stop_sequence_service_name}'
        )
        self.get_logger().info(
            f'MoveIt services: plan={self.plan_service_name}, '
            f'execute={self.execute_service_name}, execute_plans={self.execute_plans}'
        )
        self.get_logger().info(
            f'Place pose YAML: {self.place_pose_config_path}, '
            f'loaded={self.place_pose_saved}'
        )


def safe_detection_id(detection):
    try:
        return int(detection.get('id', 0))
    except (TypeError, ValueError):
        return 0


def copy_pose_stamped(pose):
    copied = PoseStamped()
    copied.header = copy.deepcopy(pose.header)
    copied.pose = copy.deepcopy(pose.pose)
    return copied


def dict_to_pose_stamped(data):
    if not isinstance(data, dict):
        return None
    frame_id = data.get('frame_id')
    position = data.get('position')
    orientation = data.get('orientation')
    if not frame_id or not isinstance(position, dict) or not isinstance(orientation, dict):
        return None

    try:
        pose = PoseStamped()
        pose.header.frame_id = str(frame_id)
        pose.pose.position.x = float(position['x'])
        pose.pose.position.y = float(position['y'])
        pose.pose.position.z = float(position['z'])
        q = normalize_quaternion_tuple(
            (
                float(orientation['x']),
                float(orientation['y']),
                float(orientation['z']),
                float(orientation['w']),
            )
        )
        pose.pose.orientation.x = q[0]
        pose.pose.orientation.y = q[1]
        pose.pose.orientation.z = q[2]
        pose.pose.orientation.w = q[3]
        return pose
    except (KeyError, TypeError, ValueError):
        return None


def create_pose_marker(
    pose,
    stamp,
    frame_id,
    marker_id,
    namespace,
    marker_type,
    color,
    scale,
):
    marker = Marker()
    marker.header.stamp = stamp
    marker.header.frame_id = frame_id
    marker.ns = namespace
    marker.id = marker_id
    marker.type = marker_type
    marker.action = Marker.ADD
    marker.pose = pose.pose
    marker.scale.x, marker.scale.y, marker.scale.z = scale
    marker.color.r, marker.color.g, marker.color.b, marker.color.a = color
    marker.lifetime.sec = 0
    marker.lifetime.nanosec = int(0.5 * 1e9)
    return marker


def main(args=None):
    rclpy.init(args=args)
    node = RgbdBlockPickPlaceStrategyNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()
        else:
            node.destroy_node()


if __name__ == '__main__':
    main()
