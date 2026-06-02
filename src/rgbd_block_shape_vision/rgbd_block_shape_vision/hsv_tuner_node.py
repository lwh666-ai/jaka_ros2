from pathlib import Path

from ament_index_python.packages import get_package_share_directory
import cv2
from cv_bridge import CvBridge, CvBridgeError
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image
import yaml


PACKAGE_NAME = 'rgbd_block_shape_vision'

WINDOW_ORIGINAL = 'original image'
WINDOW_MASK = 'color mask'
WINDOW_RESULT = 'color extracted result'
WINDOW_TRACKBAR = 'block hsv tuner'

DEFAULT_CONFIG = {
    'hsv_segmenter': {
        'target_colors': ['red', 'green'],
        'blur_kernel_size': 5,
        'morph_kernel_size': 5,
        'morph_open_iterations': 1,
        'morph_close_iterations': 2,
        'morph_dilate_iterations': 1,
    },
    'colors': {
        'red': {
            'ranges': [
                {'lower': [0, 80, 30], 'upper': [12, 255, 255]},
                {'lower': [170, 80, 30], 'upper': [180, 255, 255]},
            ],
        },
        'green': {
            'ranges': [
                {'lower': [35, 50, 30], 'upper': [90, 255, 255]},
            ],
        },
        'blue': {
            'ranges': [
                {'lower': [95, 60, 30], 'upper': [130, 255, 255]},
            ],
        },
        'yellow': {
            'ranges': [
                {'lower': [18, 70, 50], 'upper': [35, 255, 255]},
            ],
        },
    },
}


class HsvTunerNode(Node):
    """Interactive HSV threshold tuner for the block detector package."""

    def __init__(self):
        super().__init__('hsv_tuner_node')

        self.declare_parameter('image_topic', '/camera/camera/color/image_raw')
        self.declare_parameter('target_color', 'red')
        self.declare_parameter('hsv_config_path', '')

        self.image_topic = self.get_string_parameter('image_topic')
        self.target_color = (
            self.get_string_parameter('target_color').strip().lower() or 'red'
        )
        self.hsv_config_path = self.get_string_parameter('hsv_config_path')

        self.bridge = CvBridge()
        self.current_bgr_image = None
        self.hsv_config = self.load_hsv_config()

        self.create_windows()
        self.create_trackbars()

        self.subscription = self.create_subscription(
            Image,
            self.image_topic,
            self.image_callback,
            10,
        )

        self.get_logger().info(f'Subscribed to image topic: {self.image_topic}')
        self.get_logger().info(f'Using HSV config: {self.get_default_config_path()}')
        self.get_logger().info(
            f'Tuning HSV for color: {self.target_color}. '
            'Press "s" to save, "r" to reset defaults, "q" to quit.'
        )

    def get_string_parameter(self, name):
        return self.get_parameter(name).get_parameter_value().string_value

    def load_hsv_config(self):
        config_path = self.get_default_config_path()
        if not config_path.exists():
            self.get_logger().warn(
                f'HSV config not found: {config_path}. Using built-in defaults.'
            )
            return self.copy_default_config()

        with config_path.open('r', encoding='utf-8') as config_file:
            data = yaml.safe_load(config_file) or {}

        return self.sanitize_hsv_config(data)

    def get_default_config_path(self):
        if self.hsv_config_path:
            return Path(self.hsv_config_path).expanduser()

        source_config = Path.cwd() / 'src' / PACKAGE_NAME / 'config' / 'hsv_params.yaml'
        if source_config.exists():
            return source_config

        share_dir = Path(get_package_share_directory(PACKAGE_NAME))
        return share_dir / 'config' / 'hsv_params.yaml'

    def get_save_config_path(self):
        if self.hsv_config_path:
            return Path(self.hsv_config_path).expanduser()

        source_config_dir = Path.cwd() / 'src' / PACKAGE_NAME / 'config'
        if source_config_dir.exists():
            return source_config_dir / 'hsv_params.yaml'

        local_config = Path.cwd() / 'config'
        local_config.mkdir(parents=True, exist_ok=True)
        return local_config / 'hsv_params.yaml'

    def sanitize_hsv_config(self, data):
        sanitized = self.copy_default_config()
        if isinstance(data.get('hsv_segmenter'), dict):
            sanitized['hsv_segmenter'].update(data['hsv_segmenter'])

        colors = data.get('colors', {})
        if isinstance(colors, dict):
            for color_name, color_config in colors.items():
                normalized_color_name = str(color_name).strip().lower()
                ranges = self.sanitize_ranges(color_config)
                if ranges:
                    sanitized['colors'][normalized_color_name] = {'ranges': ranges}

        if self.target_color not in sanitized['colors']:
            self.get_logger().warn(
                f'Color "{self.target_color}" not found. Starting from green defaults.'
            )
            sanitized['colors'][self.target_color] = {
                'ranges': [
                    item.copy()
                    for item in DEFAULT_CONFIG['colors']['green']['ranges']
                ],
            }
        return sanitized

    @staticmethod
    def sanitize_ranges(color_config):
        if not isinstance(color_config, dict):
            return []
        ranges = []
        for item in color_config.get('ranges', []):
            lower = item.get('lower') if isinstance(item, dict) else None
            upper = item.get('upper') if isinstance(item, dict) else None
            if lower is None or upper is None or len(lower) != 3 or len(upper) != 3:
                continue
            ranges.append({
                'lower': [
                    clamp(lower[0], 0, 180),
                    clamp(lower[1], 0, 255),
                    clamp(lower[2], 0, 255),
                ],
                'upper': [
                    clamp(upper[0], 0, 180),
                    clamp(upper[1], 0, 255),
                    clamp(upper[2], 0, 255),
                ],
            })
        return ranges

    @staticmethod
    def copy_default_config():
        return yaml.safe_load(yaml.safe_dump(DEFAULT_CONFIG, sort_keys=False))

    def target_ranges(self):
        return self.hsv_config['colors'][self.target_color]['ranges']

    def create_windows(self):
        cv2.namedWindow(WINDOW_ORIGINAL, cv2.WINDOW_NORMAL)
        cv2.namedWindow(WINDOW_MASK, cv2.WINDOW_NORMAL)
        cv2.namedWindow(WINDOW_RESULT, cv2.WINDOW_NORMAL)
        cv2.namedWindow(WINDOW_TRACKBAR, cv2.WINDOW_NORMAL)

    def create_trackbars(self):
        ranges = self.target_ranges()
        range1 = ranges[0]
        range2 = ranges[1] if len(ranges) > 1 else {
            'lower': [0, range1['lower'][1], range1['lower'][2]],
            'upper': [0, range1['upper'][1], range1['upper'][2]],
        }
        use_second_range = 1 if len(ranges) > 1 else 0

        cv2.createTrackbar('H1_min', WINDOW_TRACKBAR, range1['lower'][0], 180, self.noop)
        cv2.createTrackbar('H1_max', WINDOW_TRACKBAR, range1['upper'][0], 180, self.noop)
        cv2.createTrackbar('H2_min', WINDOW_TRACKBAR, range2['lower'][0], 180, self.noop)
        cv2.createTrackbar('H2_max', WINDOW_TRACKBAR, range2['upper'][0], 180, self.noop)
        cv2.createTrackbar('Use_H2', WINDOW_TRACKBAR, use_second_range, 1, self.noop)
        cv2.createTrackbar('S_min', WINDOW_TRACKBAR, range1['lower'][1], 255, self.noop)
        cv2.createTrackbar('S_max', WINDOW_TRACKBAR, range1['upper'][1], 255, self.noop)
        cv2.createTrackbar('V_min', WINDOW_TRACKBAR, range1['lower'][2], 255, self.noop)
        cv2.createTrackbar('V_max', WINDOW_TRACKBAR, range1['upper'][2], 255, self.noop)

    def reset_trackbars(self):
        default_ranges = DEFAULT_CONFIG['colors'].get(
            self.target_color,
            DEFAULT_CONFIG['colors']['green'],
        )['ranges']
        range1 = default_ranges[0]
        range2 = default_ranges[1] if len(default_ranges) > 1 else {
            'lower': [0, range1['lower'][1], range1['lower'][2]],
            'upper': [0, range1['upper'][1], range1['upper'][2]],
        }
        cv2.setTrackbarPos('H1_min', WINDOW_TRACKBAR, range1['lower'][0])
        cv2.setTrackbarPos('H1_max', WINDOW_TRACKBAR, range1['upper'][0])
        cv2.setTrackbarPos('H2_min', WINDOW_TRACKBAR, range2['lower'][0])
        cv2.setTrackbarPos('H2_max', WINDOW_TRACKBAR, range2['upper'][0])
        cv2.setTrackbarPos('Use_H2', WINDOW_TRACKBAR, 1 if len(default_ranges) > 1 else 0)
        cv2.setTrackbarPos('S_min', WINDOW_TRACKBAR, range1['lower'][1])
        cv2.setTrackbarPos('S_max', WINDOW_TRACKBAR, range1['upper'][1])
        cv2.setTrackbarPos('V_min', WINDOW_TRACKBAR, range1['lower'][2])
        cv2.setTrackbarPos('V_max', WINDOW_TRACKBAR, range1['upper'][2])
        self.get_logger().info(f'Reset HSV trackbars to {self.target_color} defaults.')

    @staticmethod
    def noop(_value):
        pass

    def image_callback(self, msg):
        try:
            self.current_bgr_image = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding='bgr8',
            )
        except CvBridgeError as error:
            self.get_logger().error(f'Failed to convert image: {error}')
            return
        self.update_display()

    def read_thresholds(self):
        h1_min = cv2.getTrackbarPos('H1_min', WINDOW_TRACKBAR)
        h1_max = cv2.getTrackbarPos('H1_max', WINDOW_TRACKBAR)
        h2_min = cv2.getTrackbarPos('H2_min', WINDOW_TRACKBAR)
        h2_max = cv2.getTrackbarPos('H2_max', WINDOW_TRACKBAR)
        use_h2 = cv2.getTrackbarPos('Use_H2', WINDOW_TRACKBAR) > 0
        s_min = cv2.getTrackbarPos('S_min', WINDOW_TRACKBAR)
        s_max = cv2.getTrackbarPos('S_max', WINDOW_TRACKBAR)
        v_min = cv2.getTrackbarPos('V_min', WINDOW_TRACKBAR)
        v_max = cv2.getTrackbarPos('V_max', WINDOW_TRACKBAR)

        ranges = [
            {'lower': [h1_min, s_min, v_min], 'upper': [h1_max, s_max, v_max]},
        ]
        if use_h2:
            ranges.append(
                {'lower': [h2_min, s_min, v_min], 'upper': [h2_max, s_max, v_max]}
            )
        return {'ranges': ranges}

    def update_display(self):
        if self.current_bgr_image is None:
            return

        color_config = self.read_thresholds()
        color_mask = self.create_mask(self.current_bgr_image, color_config['ranges'])
        color_result = cv2.bitwise_and(
            self.current_bgr_image,
            self.current_bgr_image,
            mask=color_mask,
        )

        cv2.imshow(WINDOW_ORIGINAL, self.current_bgr_image)
        cv2.imshow(WINDOW_MASK, color_mask)
        cv2.imshow(WINDOW_RESULT, color_result)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):
            self.save_thresholds(color_config)
        elif key == ord('r'):
            self.reset_trackbars()
        elif key == ord('q'):
            self.get_logger().info('Quit requested from OpenCV window.')
            rclpy.shutdown()

    @staticmethod
    def create_mask(bgr_image, ranges):
        hsv_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
        color_mask = None
        for item in ranges:
            lower = np.array(item['lower'], dtype=np.uint8)
            upper = np.array(item['upper'], dtype=np.uint8)
            range_mask = cv2.inRange(hsv_image, lower, upper)
            color_mask = range_mask if color_mask is None else cv2.bitwise_or(
                color_mask,
                range_mask,
            )
        return color_mask

    def save_thresholds(self, color_config):
        save_path = self.get_save_config_path()
        merged = self.copy_default_config()
        merged.update(self.hsv_config)
        merged.setdefault('colors', {})
        merged['colors'][self.target_color] = color_config

        configured_targets = merged.setdefault('hsv_segmenter', {}).setdefault(
            'target_colors',
            ['red', 'green'],
        )
        if self.target_color not in configured_targets:
            configured_targets.append(self.target_color)

        with save_path.open('w', encoding='utf-8') as config_file:
            yaml.safe_dump(
                merged,
                config_file,
                default_flow_style=False,
                sort_keys=False,
            )

        self.hsv_config = merged
        self.get_logger().info(f'Saved HSV thresholds to: {save_path}')

    def destroy_node(self):
        cv2.destroyAllWindows()
        super().destroy_node()


def clamp(value, minimum, maximum):
    return min(maximum, max(minimum, int(value)))


def main(args=None):
    rclpy.init(args=args)
    node = HsvTunerNode()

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
