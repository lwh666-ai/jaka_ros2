from pathlib import Path

from ament_index_python.packages import get_package_share_directory
import cv2
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import PointStamped
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
import tf2_geometry_msgs  # noqa: F401
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import MarkerArray
import yaml

from rgbd_block_shape_vision.contour_features import extract_contour_features
from rgbd_block_shape_vision.depth_features import compute_depth_features
from rgbd_block_shape_vision.geometry_utils import parse_color_list
from rgbd_block_shape_vision.hsv_segmenter import HsvSegmenter, load_hsv_config
from rgbd_block_shape_vision.shape_rgbd_classifier import ShapeRgbdClassifier
from rgbd_block_shape_vision.visualization_utils import (
    create_detections_json_msg,
    create_marker_array_msg,
)


PACKAGE_NAME = 'rgbd_block_shape_vision'


class RgbdBlockShapeDetectorNode(Node):
    """ROS2 node for single-view RGB-D local geometry shape recognition."""

    def __init__(self):
        super().__init__('rgbd_block_shape_detector_node')
        self.declare_node_parameters()

        self.color_image_topic = self.select_override(
            self.get_string_parameter('color_image_topic_override'),
            self.get_string_parameter('color_image_topic'),
        )
        self.aligned_depth_topic = self.select_override(
            self.get_string_parameter('aligned_depth_topic_override'),
            self.get_string_parameter('aligned_depth_topic'),
        )
        self.camera_info_topic = self.select_override(
            self.get_string_parameter('camera_info_topic_override'),
            self.get_string_parameter('camera_info_topic'),
        )
        self.camera_frame = self.select_override(
            self.get_string_parameter('camera_frame_override'),
            self.get_string_parameter('camera_frame'),
        )
        self.target_frame = self.select_override(
            self.get_string_parameter('target_frame_override'),
            self.get_string_parameter('target_frame'),
        )
        self.tf_timeout = max(0.01, self.get_float_parameter('tf_timeout'))
        self.detections_topic = self.get_string_parameter('detections_topic')
        self.markers_topic = self.get_string_parameter('markers_topic')
        self.debug_log_interval = max(
            0.2,
            self.get_float_parameter('debug_log_interval'),
        )
        self.debug_view = self.get_bool_parameter('debug_view')
        self.publish_markers = self.get_bool_parameter('publish_markers')
        self.hsv_config_path = self.resolve_config_path(
            self.get_string_parameter('hsv_config_path'),
            'hsv_params.yaml',
        )
        self.classifier_config_path = self.resolve_config_path(
            self.get_string_parameter('classifier_config_path'),
            'classifier_params.yaml',
        )

        self.hsv_config = load_hsv_config(self.hsv_config_path)
        self.classifier_config = self.load_classifier_config(self.classifier_config_path)
        self.segmenter = HsvSegmenter(self.hsv_config)
        self.classifier = ShapeRgbdClassifier(self.classifier_config)
        requested_colors = parse_color_list(self.get_string_parameter('target_colors'))
        self.target_colors = self.segmenter.get_target_colors(requested_colors)

        self.min_area = float(self.classifier_config.get('min_area', 500.0))
        self.max_area = float(self.classifier_config.get('max_area', 1000000.0))
        self.max_objects = max(0, int(self.classifier_config.get('max_objects', 0)))
        self.approx_epsilon_ratio = float(
            self.classifier_config.get('triangle', {}).get(
                'approx_epsilon_ratio',
                0.04,
            )
        )

        self.bridge = CvBridge()
        self.latest_depth_image = None
        self.latest_depth_encoding = ''
        self.latest_segmentation = None
        self.intrinsics = None
        self.camera_info_frame_id = ''
        self.last_log_time = self.get_clock().now()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.color_subscription = self.create_subscription(
            Image,
            self.color_image_topic,
            self.color_image_callback,
            10,
        )
        self.depth_subscription = self.create_subscription(
            Image,
            self.aligned_depth_topic,
            self.depth_image_callback,
            10,
        )
        self.camera_info_subscription = self.create_subscription(
            CameraInfo,
            self.camera_info_topic,
            self.camera_info_callback,
            10,
        )
        self.detections_publisher = self.create_publisher(
            String,
            self.detections_topic,
            10,
        )
        self.marker_publisher = self.create_publisher(
            MarkerArray,
            self.markers_topic,
            10,
        )
        if self.debug_view:
            self.create_debug_windows()

        self.log_startup()

    def declare_node_parameters(self):
        self.declare_parameter('color_image_topic', '/camera/camera/color/image_raw')
        self.declare_parameter(
            'aligned_depth_topic',
            '/camera/camera/aligned_depth_to_color/image_raw',
        )
        self.declare_parameter('camera_info_topic', '/camera/camera/color/camera_info')
        self.declare_parameter('camera_frame', 'camera_color_optical_frame')
        self.declare_parameter('target_frame', '')
        self.declare_parameter('tf_timeout', 0.10)
        self.declare_parameter('detections_topic', '/rgbd_block_shape_vision/detections')
        self.declare_parameter('markers_topic', '/rgbd_block_shape_vision/markers')
        self.declare_parameter('target_colors', '')
        self.declare_parameter('debug_log_interval', 2.0)
        self.declare_parameter('debug_view', True)
        self.declare_parameter('publish_markers', True)
        self.declare_parameter('hsv_config_path', '')
        self.declare_parameter('classifier_config_path', '')
        self.declare_parameter('color_image_topic_override', '')
        self.declare_parameter('aligned_depth_topic_override', '')
        self.declare_parameter('camera_info_topic_override', '')
        self.declare_parameter('camera_frame_override', '')
        self.declare_parameter('target_frame_override', '')

    def get_string_parameter(self, name):
        return self.get_parameter(name).get_parameter_value().string_value

    def get_float_parameter(self, name):
        return self.get_parameter(name).get_parameter_value().double_value

    def get_bool_parameter(self, name):
        return self.get_parameter(name).get_parameter_value().bool_value

    @staticmethod
    def select_override(override_value, fallback_value):
        value = str(override_value or '').strip()
        if value:
            return value
        return str(fallback_value or '').strip()

    def resolve_config_path(self, parameter_value, default_filename):
        if parameter_value:
            return str(Path(parameter_value).expanduser())

        source_path = Path.cwd() / 'src' / PACKAGE_NAME / 'config' / default_filename
        if source_path.exists():
            return str(source_path)

        share_dir = Path(get_package_share_directory(PACKAGE_NAME))
        return str(share_dir / 'config' / default_filename)

    @staticmethod
    def load_classifier_config(config_path):
        with Path(config_path).expanduser().open('r', encoding='utf-8') as config_file:
            data = yaml.safe_load(config_file) or {}
        classifier_config = data.get('shape_classifier')
        if not isinstance(classifier_config, dict):
            raise RuntimeError(
                f'Classifier config has no "shape_classifier" section: {config_path}'
            )
        return classifier_config

    def camera_info_callback(self, msg):
        self.intrinsics = {
            'fx': float(msg.k[0]),
            'fy': float(msg.k[4]),
            'cx': float(msg.k[2]),
            'cy': float(msg.k[5]),
        }
        self.camera_info_frame_id = msg.header.frame_id

    def depth_image_callback(self, msg):
        try:
            self.latest_depth_image = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding='passthrough',
            )
            self.latest_depth_encoding = msg.encoding
        except CvBridgeError as error:
            self.get_logger().error(f'Failed to convert aligned depth image: {error}')

    def color_image_callback(self, msg):
        try:
            bgr_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except CvBridgeError as error:
            self.get_logger().error(f'Failed to convert color image: {error}')
            return

        detections = self.detect_blocks(bgr_image, msg.header.stamp)
        output_frame = self.marker_frame_id()
        self.detections_publisher.publish(
            create_detections_json_msg(detections, output_frame)
        )
        if self.publish_markers:
            self.marker_publisher.publish(
                create_marker_array_msg(detections, msg.header.stamp, output_frame)
            )
        if self.debug_view:
            self.show_debug_windows(bgr_image, detections)
        self.log_detections(detections)

    def detect_blocks(self, bgr_image, stamp):
        segmentation = self.segmenter.segment(bgr_image, self.target_colors)
        self.latest_segmentation = segmentation
        contours = []
        for color_mask in segmentation['color_masks']:
            contours.extend(
                extract_contour_features(
                    color_mask['mask'],
                    bgr_image.shape,
                    self.min_area,
                    self.max_area,
                    self.approx_epsilon_ratio,
                    color_mask['color'],
                )
            )

        contours.sort(key=lambda item: item['area'], reverse=True)
        if self.max_objects > 0:
            contours = contours[:self.max_objects]

        detections = []
        for object_id, contour in enumerate(contours, start=1):
            contour['id'] = object_id
            depth = compute_depth_features(
                self.latest_depth_image,
                self.latest_depth_encoding,
                contour,
                self.intrinsics,
                self.classifier_config,
            )
            classification = self.classifier.classify(contour, depth)
            detections.append(
                self.create_detection_output(contour, depth, classification, stamp)
            )
        return detections

    def create_detection_output(self, contour, depth, classification, stamp):
        camera_point = depth.get('camera_point')
        camera_axis = depth.get('long_axis_camera')
        target_point = self.transform_camera_point(camera_point, stamp)
        target_axis = self.transform_camera_axis(camera_point, camera_axis, stamp)
        marker_point = target_point if target_point is not None else camera_point
        if self.target_frame and target_point is None:
            marker_point = None
        marker_axis = target_axis if target_axis is not None else camera_axis

        return {
            'id': int(contour['id']),
            'color': contour.get('color', 'unknown'),
            'shape': classification.get('shape', 'unknown'),
            'final_shape': classification.get('final_shape', 'unknown'),
            'pose_state': classification.get('pose_state', 'unknown'),
            'confidence': float(classification.get('confidence', 0.0)),
            'reason': classification.get('reason', ''),
            'coarse_shape_2d': classification.get('coarse_shape_2d', 'unknown'),
            'candidate_shape': classification.get('candidate_shape'),
            'center_u': int(contour['center_u']),
            'center_v': int(contour['center_v']),
            'area': float(contour['area']),
            'circularity': float(contour['circularity']),
            'rectangularity': float(contour['rectangularity']),
            'aspect_ratio': float(contour['aspect_ratio']),
            'yaw_deg': float(contour['long_axis_angle_deg']),
            'center_depth': depth.get('center_depth'),
            'center_depth_std': depth.get('center_depth_std'),
            'valid_depth_ratio': depth.get('valid_depth_ratio'),
            'roi_depth_range': depth.get('roi_depth_range'),
            'plane_residual': depth.get('plane_residual'),
            'plane_tilt_deg': depth.get('plane_tilt_deg'),
            'short_axis_arc_score': depth.get('short_axis_arc_score'),
            'short_axis_profile_valid_bins': depth.get(
                'short_axis_profile_valid_bins'
            ),
            'depth_status': depth.get('status'),
            'visible_extent_long': depth.get('visible_extent_long'),
            'visible_extent_short': depth.get('visible_extent_short'),
            'model_match': classification.get('model_match'),
            'camera_point': camera_point,
            'target_point': target_point,
            'camera_axis': camera_axis,
            'target_axis': target_axis,
            'marker_point': marker_point,
            'marker_axis': marker_axis,
            'marker_frame': self.marker_frame_id(),
            'contour': contour.get('contour'),
            'bounding_rect': contour.get('bounding_rect'),
        }

    def transform_camera_point(self, camera_point, stamp):
        if camera_point is None or not self.target_frame:
            return None

        point_msg = PointStamped()
        point_msg.header.stamp = stamp
        point_msg.header.frame_id = self.get_camera_frame_id()
        point_msg.point.x = float(camera_point[0])
        point_msg.point.y = float(camera_point[1])
        point_msg.point.z = float(camera_point[2])
        try:
            transformed = self.tf_buffer.transform(
                point_msg,
                self.target_frame,
                timeout=Duration(seconds=self.tf_timeout),
            )
        except TransformException as error:
            self.get_logger().warn(
                f'Failed to transform detection point to {self.target_frame}: {error}'
            )
            return None
        return (
            float(transformed.point.x),
            float(transformed.point.y),
            float(transformed.point.z),
        )

    def transform_camera_axis(self, camera_point, camera_axis, stamp):
        if camera_axis is None:
            return None
        if not self.target_frame:
            return None
        if self.target_frame == self.get_camera_frame_id():
            return normalize_vector_tuple(camera_axis)
        if camera_point is None:
            return None

        axis = normalize_vector_tuple(camera_axis)
        if axis is None:
            return None

        endpoint = (
            float(camera_point[0]) + axis[0] * 0.10,
            float(camera_point[1]) + axis[1] * 0.10,
            float(camera_point[2]) + axis[2] * 0.10,
        )
        target_origin = self.transform_camera_point(camera_point, stamp)
        target_endpoint = self.transform_camera_point(endpoint, stamp)
        if target_origin is None or target_endpoint is None:
            return None

        return normalize_vector_tuple((
            target_endpoint[0] - target_origin[0],
            target_endpoint[1] - target_origin[1],
            target_endpoint[2] - target_origin[2],
        ))

    def get_camera_frame_id(self):
        if self.camera_info_frame_id:
            return self.camera_info_frame_id
        return self.camera_frame

    def marker_frame_id(self):
        if self.target_frame:
            return self.target_frame
        return self.get_camera_frame_id()

    def log_startup(self):
        self.get_logger().info(f'Subscribed RGB image: {self.color_image_topic}')
        self.get_logger().info(f'Subscribed aligned depth: {self.aligned_depth_topic}')
        self.get_logger().info(f'Subscribed camera info: {self.camera_info_topic}')
        self.get_logger().info(f'Using HSV config: {self.hsv_config_path}')
        self.get_logger().info(f'Using classifier config: {self.classifier_config_path}')
        self.get_logger().info(f'Detecting colors: {", ".join(self.target_colors)}')
        if self.debug_view:
            self.get_logger().info('OpenCV debug windows enabled.')
        if self.target_frame:
            self.get_logger().info(
                f'Optional TF output frame enabled: {self.target_frame}'
            )
        else:
            self.get_logger().info(
                f'Publishing markers in camera frame: {self.get_camera_frame_id()}'
            )
        self.get_logger().info(
            f'Publishing {self.detections_topic} and {self.markers_topic}'
        )

    def log_detections(self, detections):
        now = self.get_clock().now()
        elapsed = (now - self.last_log_time).nanoseconds / 1e9
        if elapsed < self.debug_log_interval:
            return
        self.get_logger().info(f'detections: {len(detections)}')
        for detection in detections:
            depth = detection.get('center_depth')
            depth_text = 'none' if depth is None else f'{float(depth):.3f} m'
            extent_long = detection.get('visible_extent_long')
            extent_short = detection.get('visible_extent_short')
            extent_text = (
                'none'
                if extent_long is None or extent_short is None
                else f'{float(extent_long):.3f}x{float(extent_short):.3f} m'
            )
            model_match = detection.get('model_match')
            if isinstance(model_match, dict):
                model_text = (
                    f'{model_match.get("model")} '
                    f'score={float(model_match.get("score", 0.0)):.2f}'
                )
            else:
                model_text = 'none'
            self.get_logger().info(
                f'id={detection["id"]}, color={detection["color"]}, '
                f'shape={detection["shape"]}, '
                f'confidence={float(detection["confidence"]):.2f}, '
                f'center_depth={depth_text}, '
                f'visible_extent={extent_text}, '
                f'model_match={model_text}, '
                f'valid_depth_ratio={float(detection.get("valid_depth_ratio") or 0.0):.2f}, '
                f'plane_residual={detection.get("plane_residual")}, '
                f'arc_score={float(detection.get("short_axis_arc_score") or 0.0):.2f}, '
                f'reason={detection["reason"]}'
            )
        self.last_log_time = now

    @staticmethod
    def create_debug_windows():
        cv2.namedWindow('rgbd block detections', cv2.WINDOW_NORMAL)
        cv2.namedWindow('raw color mask', cv2.WINDOW_NORMAL)
        cv2.namedWindow('clean color mask', cv2.WINDOW_NORMAL)
        cv2.namedWindow('extracted block result', cv2.WINDOW_NORMAL)

    def show_debug_windows(self, bgr_image, detections):
        segmentation = self.latest_segmentation or {}
        raw_mask = segmentation.get('raw_mask')
        clean_mask = segmentation.get('mask')
        if raw_mask is None or clean_mask is None:
            return

        debug_image = self.draw_detections(bgr_image, detections)
        extracted = cv2.bitwise_and(bgr_image, bgr_image, mask=clean_mask)
        cv2.imshow('rgbd block detections', debug_image)
        cv2.imshow('raw color mask', raw_mask)
        cv2.imshow('clean color mask', clean_mask)
        cv2.imshow('extracted block result', extracted)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            self.get_logger().info('Quit requested from OpenCV window.')
            rclpy.shutdown()

    @staticmethod
    def draw_detections(bgr_image, detections):
        debug_image = bgr_image.copy()
        for detection in detections:
            contour = detection.get('contour')
            bounding_rect = detection.get('bounding_rect')
            if contour is None or bounding_rect is None:
                continue
            x, y, width, height = bounding_rect
            center_u = int(detection.get('center_u', 0))
            center_v = int(detection.get('center_v', 0))
            label = (
                f'id:{detection["id"]} {detection.get("color", "unknown")} '
                f'{detection.get("shape", "unknown")} '
                f'{float(detection.get("confidence", 0.0)):.2f}'
            )
            cv2.drawContours(debug_image, [contour], -1, (0, 255, 0), 2)
            cv2.rectangle(
                debug_image,
                (x, y),
                (x + width, y + height),
                (255, 0, 0),
                2,
            )
            cv2.circle(debug_image, (center_u, center_v), 5, (0, 255, 255), -1)
            cv2.putText(
                debug_image,
                label,
                (x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
        return debug_image

    def destroy_node(self):
        if getattr(self, 'debug_view', False):
            cv2.destroyAllWindows()
        super().destroy_node()


def normalize_vector_tuple(vector):
    if vector is None:
        return None
    norm = (
        float(vector[0]) * float(vector[0])
        + float(vector[1]) * float(vector[1])
        + float(vector[2]) * float(vector[2])
    ) ** 0.5
    if norm <= 1e-9:
        return None
    return (
        float(vector[0]) / norm,
        float(vector[1]) / norm,
        float(vector[2]) / norm,
    )


def main(args=None):
    rclpy.init(args=args)
    node = RgbdBlockShapeDetectorNode()
    try:
        rclpy.spin(node)
    except ExternalShutdownException:
        pass
    except KeyboardInterrupt:
        node.get_logger().info('Keyboard interrupt received.')
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()
        else:
            node.destroy_node()


if __name__ == '__main__':
    main()
