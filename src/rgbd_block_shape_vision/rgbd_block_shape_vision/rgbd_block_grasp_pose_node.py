import json
import math

from geometry_msgs.msg import PoseStamped
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray


class RgbdBlockGraspPoseNode(Node):
    """Generate conservative grasp poses from RGB-D block detections."""

    def __init__(self):
        super().__init__('rgbd_block_grasp_pose_node')
        self.declare_node_parameters()

        self.detections_topic = self.get_string_parameter('detections_topic')
        self.pre_grasp_pose_topic = self.get_string_parameter('pre_grasp_pose_topic')
        self.grasp_pose_topic = self.get_string_parameter('grasp_pose_topic')
        self.lift_pose_topic = self.get_string_parameter('lift_pose_topic')
        self.tcp_pre_grasp_pose_topic = self.get_string_parameter(
            'tcp_pre_grasp_pose_topic'
        )
        self.tcp_grasp_pose_topic = self.get_string_parameter('tcp_grasp_pose_topic')
        self.tcp_lift_pose_topic = self.get_string_parameter('tcp_lift_pose_topic')
        self.markers_topic = self.get_string_parameter('markers_topic')

        self.world_frame = self.get_string_parameter('world_frame')
        self.position_source = self.get_string_parameter('position_source')
        self.selected_target_policy = self.get_string_parameter(
            'selected_target_policy'
        )
        self.min_confidence = self.get_float_parameter('min_confidence')
        self.allowed_shapes = parse_csv(self.get_string_parameter('allowed_shapes'))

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
        self.tool_frame = self.get_string_parameter('tool_frame')
        self.tf_timeout = max(0.01, self.get_float_parameter('tf_timeout'))
        self.standing_cylinder_yaw_samples = max(
            1,
            int(self.get_float_parameter('standing_cylinder_yaw_samples')),
        )
        self.publish_rate = max(0.1, self.get_float_parameter('publish_rate'))

        if self.position_source not in ('target_position', 'camera_position'):
            self.get_logger().warn(
                'position_source must be "target_position" or "camera_position"; '
                'using "target_position".'
            )
            self.position_source = 'target_position'
        if self.selected_target_policy not in ('largest_area', 'highest_confidence', 'first'):
            self.get_logger().warn(
                'selected_target_policy must be largest_area, highest_confidence, '
                'or first; using largest_area.'
            )
            self.selected_target_policy = 'largest_area'
        if self.pre_grasp_orientation_mode not in ('grasp', 'current_tool'):
            self.get_logger().warn(
                'pre_grasp_orientation_mode must be "grasp" or "current_tool"; '
                'using "grasp".'
            )
            self.pre_grasp_orientation_mode = 'grasp'

        self.latest_target = None
        self.latest_tip_poses = None
        self.latest_tcp_poses = None
        self.last_log_time = self.get_clock().now()
        self.last_tf_warn_time = self.get_clock().now()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.subscription = self.create_subscription(
            String,
            self.detections_topic,
            self.detections_callback,
            10,
        )
        self.pre_grasp_publisher = self.create_publisher(
            PoseStamped,
            self.pre_grasp_pose_topic,
            10,
        )
        self.grasp_publisher = self.create_publisher(
            PoseStamped,
            self.grasp_pose_topic,
            10,
        )
        self.lift_publisher = self.create_publisher(
            PoseStamped,
            self.lift_pose_topic,
            10,
        )
        self.tcp_pre_grasp_publisher = self.create_publisher(
            PoseStamped,
            self.tcp_pre_grasp_pose_topic,
            10,
        )
        self.tcp_grasp_publisher = self.create_publisher(
            PoseStamped,
            self.tcp_grasp_pose_topic,
            10,
        )
        self.tcp_lift_publisher = self.create_publisher(
            PoseStamped,
            self.tcp_lift_pose_topic,
            10,
        )
        self.marker_publisher = self.create_publisher(
            MarkerArray,
            self.markers_topic,
            10,
        )
        self.timer = self.create_timer(1.0 / self.publish_rate, self.publish_outputs)

        self.log_startup()

    def declare_node_parameters(self):
        self.declare_parameter('detections_topic', '/rgbd_block_shape_vision/detections')
        self.declare_parameter(
            'pre_grasp_pose_topic',
            '/rgbd_block_shape_vision/pre_grasp_pose',
        )
        self.declare_parameter('grasp_pose_topic', '/rgbd_block_shape_vision/grasp_pose')
        self.declare_parameter('lift_pose_topic', '/rgbd_block_shape_vision/lift_pose')
        self.declare_parameter(
            'tcp_pre_grasp_pose_topic',
            '/rgbd_block_shape_vision/tcp_pre_grasp_pose',
        )
        self.declare_parameter(
            'tcp_grasp_pose_topic',
            '/rgbd_block_shape_vision/tcp_grasp_pose',
        )
        self.declare_parameter(
            'tcp_lift_pose_topic',
            '/rgbd_block_shape_vision/tcp_lift_pose',
        )
        self.declare_parameter('markers_topic', '/rgbd_block_shape_vision/grasp_markers')
        self.declare_parameter('world_frame', 'world')
        self.declare_parameter('position_source', 'target_position')
        self.declare_parameter('selected_target_policy', 'largest_area')
        self.declare_parameter('min_confidence', 0.60)
        self.declare_parameter(
            'allowed_shapes',
            (
                'cylinder_standing,cylinder_lying,cuboid_flat,'
                'cuboid_yaw_rotated,cuboid_tilted,triangular_visible'
            ),
        )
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
        self.declare_parameter('tool_frame', 'Link_6')
        self.declare_parameter('tf_timeout', 0.10)
        self.declare_parameter('standing_cylinder_yaw_samples', 8.0)
        self.declare_parameter('publish_rate', 10.0)

    def get_string_parameter(self, name):
        return self.get_parameter(name).get_parameter_value().string_value

    def get_float_parameter(self, name):
        return self.get_parameter(name).get_parameter_value().double_value

    def get_bool_parameter(self, name):
        return self.get_parameter(name).get_parameter_value().bool_value

    def detections_callback(self, msg):
        try:
            payload = json.loads(msg.data)
        except json.JSONDecodeError as error:
            self.get_logger().warn(f'Failed to parse detections JSON: {error}')
            return

        target = self.select_target(payload.get('detections', []))
        if target is None:
            self.latest_target = None
            self.latest_tip_poses = None
            self.latest_tcp_poses = None
            self.publish_clear_markers()
            self.throttled_info('no valid RGB-D block grasp target')
            return

        tip_poses = self.generate_tip_poses(target)
        if tip_poses is None:
            self.latest_target = None
            self.latest_tip_poses = None
            self.latest_tcp_poses = None
            self.publish_clear_markers()
            self.throttled_info('selected target has no feasible grasp pose')
            return

        self.latest_target = target
        self.latest_tip_poses = tip_poses
        self.latest_tcp_poses = {
            name: self.tip_pose_to_link_pose(pose)
            for name, pose in tip_poses.items()
        }
        self.log_grasp(target, self.latest_tip_poses, self.latest_tcp_poses)

    def select_target(self, detections):
        valid_targets = []
        for detection in detections:
            shape = self.normalized_shape(detection)
            if shape not in self.allowed_shapes:
                continue
            if shape == 'triangular_visible' and not self.triangular_grasp_enabled:
                continue
            if float(detection.get('confidence', 0.0)) < self.min_confidence:
                continue
            if self.extract_position(detection) is None:
                continue
            valid_targets.append(detection)

        if not valid_targets:
            return None
        if self.selected_target_policy == 'first':
            return min(valid_targets, key=lambda item: int(item.get('id', 0)))
        if self.selected_target_policy == 'highest_confidence':
            return max(valid_targets, key=lambda item: float(item.get('confidence', 0.0)))
        return max(valid_targets, key=lambda item: float(item.get('area', 0.0) or 0.0))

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

    def lookup_current_tool_orientation(self):
        if not self.tool_frame:
            return None
        try:
            transform = self.tf_buffer.lookup_transform(
                self.world_frame,
                self.tool_frame,
                Time(),
                timeout=Duration(seconds=self.tf_timeout),
            )
        except TransformException as error:
            self.throttled_tf_warn(
                f'Cannot lookup {self.world_frame} <- {self.tool_frame}: {error}'
            )
            return None

        rotation = transform.transform.rotation
        return normalize_quaternion_tuple((
            float(rotation.x),
            float(rotation.y),
            float(rotation.z),
            float(rotation.w),
        ))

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

    def publish_outputs(self):
        if self.latest_tip_poses is None or self.latest_tcp_poses is None:
            return

        now = self.get_clock().now().to_msg()
        for pose in self.latest_tip_poses.values():
            pose.header.stamp = now
        for pose in self.latest_tcp_poses.values():
            pose.header.stamp = now

        self.pre_grasp_publisher.publish(self.latest_tip_poses['pre_grasp'])
        self.grasp_publisher.publish(self.latest_tip_poses['grasp'])
        self.lift_publisher.publish(self.latest_tip_poses['lift'])
        self.tcp_pre_grasp_publisher.publish(self.latest_tcp_poses['pre_grasp'])
        self.tcp_grasp_publisher.publish(self.latest_tcp_poses['grasp'])
        self.tcp_lift_publisher.publish(self.latest_tcp_poses['lift'])
        self.marker_publisher.publish(
            create_grasp_marker_array(
                self.latest_tip_poses,
                self.latest_tcp_poses,
                now,
                self.world_frame,
            )
        )

    def publish_clear_markers(self):
        marker_array = MarkerArray()
        marker = Marker()
        marker.header.frame_id = self.world_frame
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.action = Marker.DELETEALL
        marker_array.markers.append(marker)
        self.marker_publisher.publish(marker_array)

    def log_startup(self):
        self.get_logger().info(f'Subscribed {self.detections_topic}')
        self.get_logger().info(
            'Publishing tip poses: '
            f'{self.pre_grasp_pose_topic}, {self.grasp_pose_topic}, '
            f'{self.lift_pose_topic}'
        )
        self.get_logger().info(
            'Publishing Link_6/TCP poses: '
            f'{self.tcp_pre_grasp_pose_topic}, {self.tcp_grasp_pose_topic}, '
            f'{self.tcp_lift_pose_topic}'
        )
        self.get_logger().info(
            f'world_frame={self.world_frame}, position_source={self.position_source}, '
            f'policy={self.selected_target_policy}, min_confidence={self.min_confidence:.2f}'
        )
        self.get_logger().info(
            f'tool-aware orientation={self.use_current_tool_orientation}, '
            f'pre_grasp_orientation_mode={self.pre_grasp_orientation_mode}, '
            f'tool_frame={self.tool_frame}, '
            f'standing_yaw_samples={self.standing_cylinder_yaw_samples}'
        )

    def log_grasp(self, target, tip_poses, tcp_poses):
        now = self.get_clock().now()
        elapsed = (now - self.last_log_time).nanoseconds / 1e9
        if elapsed < 1.0:
            return

        tip = tip_poses['grasp'].pose.position
        link = tcp_poses['grasp'].pose.position
        self.get_logger().info(
            f'target id={target.get("id")}, shape={self.normalized_shape(target)}, '
            f'confidence={float(target.get("confidence", 0.0)):.2f}, '
            f'tip=({tip.x:.3f}, {tip.y:.3f}, {tip.z:.3f}), '
            f'link6=({link.x:.3f}, {link.y:.3f}, {link.z:.3f}), '
            f'orientation={target.get("_selected_orientation_label", "unknown")}, '
            f'yaw_source={target.get("_yaw_source", "unknown")}, '
            f'orientation_error={format_optional_float(target.get("_selected_orientation_distance_rad"))}'
        )
        self.last_log_time = now

    def throttled_info(self, message):
        now = self.get_clock().now()
        elapsed = (now - self.last_log_time).nanoseconds / 1e9
        if elapsed < 1.0:
            return
        self.get_logger().info(message)
        self.last_log_time = now

    def throttled_tf_warn(self, message):
        now = self.get_clock().now()
        elapsed = (now - self.last_tf_warn_time).nanoseconds / 1e9
        if elapsed < 2.0:
            return
        self.get_logger().warn(message)
        self.last_tf_warn_time = now


def parse_csv(value):
    return tuple(
        item.strip().lower()
        for item in str(value or '').split(',')
        if item.strip()
    )


def first_existing(mapping, keys):
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def extract_xyz_dict(mapping):
    if not isinstance(mapping, dict):
        return None
    x = first_existing(mapping, ('x', 'X', 'Xw'))
    y = first_existing(mapping, ('y', 'Y', 'Yw'))
    z = first_existing(mapping, ('z', 'Z', 'Zw'))
    if x is None or y is None or z is None:
        return None
    return float(x), float(y), float(z)


def append_candidate(candidates, orientation, label):
    if orientation is None:
        return
    candidates.append((normalize_quaternion_tuple(orientation), label))


def format_optional_float(value):
    if value is None:
        return 'none'
    return f'{float(value):.3f} rad'


def normalize_yaw(yaw):
    while yaw > math.pi:
        yaw -= 2.0 * math.pi
    while yaw < -math.pi:
        yaw += 2.0 * math.pi
    return yaw


def normalize_quaternion_tuple(quaternion):
    qx, qy, qz, qw = quaternion
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm <= 1e-12:
        return 0.0, 0.0, 0.0, 1.0
    return qx / norm, qy / norm, qz / norm, qw / norm


def quaternion_angular_distance(a, b):
    qa = normalize_quaternion_tuple(a)
    qb = normalize_quaternion_tuple(b)
    dot = abs(qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3])
    dot = min(1.0, max(-1.0, dot))
    return 2.0 * math.acos(dot)


def quaternion_for_vertical_tcp(yaw):
    tcp_y_axis = (math.cos(yaw), math.sin(yaw), 0.0)
    tcp_z_axis = (0.0, 0.0, -1.0)
    tcp_x_axis = normalize_vector(cross_product(tcp_y_axis, tcp_z_axis))
    return quaternion_from_axes(tcp_x_axis, tcp_y_axis, tcp_z_axis)


def quaternion_for_x_axis_and_z_axis(x_axis, z_axis):
    tcp_z_axis = normalize_vector(z_axis)
    if tcp_z_axis is None:
        return None
    tcp_x_axis = project_orthogonal(x_axis, tcp_z_axis)
    if tcp_x_axis is None:
        tcp_x_axis = project_orthogonal((1.0, 0.0, 0.0), tcp_z_axis)
    if tcp_x_axis is None:
        return None
    tcp_y_axis = normalize_vector(cross_product(tcp_z_axis, tcp_x_axis))
    if tcp_y_axis is None:
        return None
    tcp_x_axis = normalize_vector(cross_product(tcp_y_axis, tcp_z_axis))
    if tcp_x_axis is None:
        return None
    return quaternion_from_axes(tcp_x_axis, tcp_y_axis, tcp_z_axis)


def cross_product(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def dot_product(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def subtract_vector(a, b):
    return (
        a[0] - b[0],
        a[1] - b[1],
        a[2] - b[2],
    )


def scale_vector(vector, scale):
    return (
        vector[0] * scale,
        vector[1] * scale,
        vector[2] * scale,
    )


def normalize_vector(vector):
    norm = math.sqrt(dot_product(vector, vector))
    if norm <= 1e-9:
        return None
    return vector[0] / norm, vector[1] / norm, vector[2] / norm


def project_orthogonal(vector, normal):
    return normalize_vector(subtract_vector(vector, scale_vector(normal, dot_product(vector, normal))))


def rotate_vector_by_quaternion(vector, quaternion):
    qx, qy, qz, qw = quaternion
    vx, vy, vz = vector
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    )


def quaternion_from_axes(x_axis, y_axis, z_axis):
    r00, r01, r02 = x_axis[0], y_axis[0], z_axis[0]
    r10, r11, r12 = x_axis[1], y_axis[1], z_axis[1]
    r20, r21, r22 = x_axis[2], y_axis[2], z_axis[2]

    trace = r00 + r11 + r22
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (r21 - r12) / s
        qy = (r02 - r20) / s
        qz = (r10 - r01) / s
    elif r00 > r11 and r00 > r22:
        s = math.sqrt(1.0 + r00 - r11 - r22) * 2.0
        qw = (r21 - r12) / s
        qx = 0.25 * s
        qy = (r01 + r10) / s
        qz = (r02 + r20) / s
    elif r11 > r22:
        s = math.sqrt(1.0 + r11 - r00 - r22) * 2.0
        qw = (r02 - r20) / s
        qx = (r01 + r10) / s
        qy = 0.25 * s
        qz = (r12 + r21) / s
    else:
        s = math.sqrt(1.0 + r22 - r00 - r11) * 2.0
        qw = (r10 - r01) / s
        qx = (r02 + r20) / s
        qy = (r12 + r21) / s
        qz = 0.25 * s

    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm <= 1e-9:
        return 0.0, 0.0, 0.0, 1.0
    return qx / norm, qy / norm, qz / norm, qw / norm


def create_grasp_marker_array(tip_poses, tcp_poses, stamp, frame_id):
    marker_array = MarkerArray()

    clear_marker = Marker()
    clear_marker.header.stamp = stamp
    clear_marker.header.frame_id = frame_id
    clear_marker.action = Marker.DELETEALL
    marker_array.markers.append(clear_marker)

    marker_array.markers.append(
        create_pose_sphere(tip_poses['grasp'], stamp, frame_id, 1, 'grasp_tip', (1.0, 0.2, 0.05, 0.9))
    )
    marker_array.markers.append(
        create_pose_sphere(tcp_poses['grasp'], stamp, frame_id, 2, 'grasp_link6', (0.05, 0.45, 1.0, 0.9))
    )
    marker_array.markers.append(
        create_pose_arrow(tcp_poses['pre_grasp'], stamp, frame_id, 3, 'tcp_pre_grasp', (0.05, 0.8, 1.0, 0.85))
    )
    marker_array.markers.append(
        create_pose_arrow(tcp_poses['grasp'], stamp, frame_id, 4, 'tcp_grasp', (1.0, 0.2, 0.05, 0.85))
    )
    return marker_array


def create_pose_sphere(pose_msg, stamp, frame_id, marker_id, namespace, color):
    marker = Marker()
    marker.header.stamp = stamp
    marker.header.frame_id = frame_id
    marker.ns = namespace
    marker.id = marker_id
    marker.type = Marker.SPHERE
    marker.action = Marker.ADD
    marker.pose = pose_msg.pose
    marker.scale.x = 0.025
    marker.scale.y = 0.025
    marker.scale.z = 0.025
    marker.color.r, marker.color.g, marker.color.b, marker.color.a = color
    return marker


def create_pose_arrow(pose_msg, stamp, frame_id, marker_id, namespace, color):
    marker = Marker()
    marker.header.stamp = stamp
    marker.header.frame_id = frame_id
    marker.ns = namespace
    marker.id = marker_id
    marker.type = Marker.ARROW
    marker.action = Marker.ADD
    marker.pose = pose_msg.pose
    marker.scale.x = 0.10
    marker.scale.y = 0.010
    marker.scale.z = 0.020
    marker.color.r, marker.color.g, marker.color.b, marker.color.a = color
    return marker


def main(args=None):
    rclpy.init(args=args)
    node = RgbdBlockGraspPoseNode()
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
