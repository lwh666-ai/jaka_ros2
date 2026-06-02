import json
import math

from geometry_msgs.msg import Point
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

from rgbd_block_shape_vision.geometry_utils import marker_color, quaternion_from_yaw


def create_detections_json_msg(detections, frame_id):
    msg = String()
    payload = {
        'frame_id': frame_id,
        'detections': [detection_to_json_dict(item) for item in detections],
    }
    msg.data = json.dumps(payload, ensure_ascii=True)
    return msg


def detection_to_json_dict(detection):
    output = {
        'id': int(detection['id']),
        'color': detection.get('color', 'unknown'),
        'shape': detection.get('shape', 'unknown'),
        'final_shape': detection.get('final_shape', detection.get('shape', 'unknown')),
        'pose_state': detection.get('pose_state', 'unknown'),
        'confidence': float(detection.get('confidence', 0.0)),
        'reason': detection.get('reason', ''),
        'coarse_shape_2d': detection.get('coarse_shape_2d', 'unknown'),
        'center_pixel': [
            int(detection.get('center_u', 0)),
            int(detection.get('center_v', 0)),
        ],
        'center_depth': detection.get('center_depth'),
        'yaw_deg': detection.get('yaw_deg'),
        'area': detection.get('area'),
        'circularity': detection.get('circularity'),
        'rectangularity': detection.get('rectangularity'),
        'aspect_ratio': detection.get('aspect_ratio'),
        'valid_depth_ratio': detection.get('valid_depth_ratio'),
        'center_depth_std': detection.get('center_depth_std'),
        'roi_depth_range': detection.get('roi_depth_range'),
        'plane_residual': detection.get('plane_residual'),
        'plane_tilt_deg': detection.get('plane_tilt_deg'),
        'short_axis_arc_score': detection.get('short_axis_arc_score'),
        'short_axis_profile_valid_bins': detection.get(
            'short_axis_profile_valid_bins'
        ),
        'visible_extent_long': detection.get('visible_extent_long'),
        'visible_extent_short': detection.get('visible_extent_short'),
        'model_match': detection.get('model_match'),
        'depth_status': detection.get('depth_status'),
        'marker_frame': detection.get('marker_frame'),
        'camera_position': point_dict(detection.get('camera_point')),
        'target_position': point_dict(detection.get('target_point')),
        'camera_long_axis': point_dict(detection.get('camera_axis')),
        'target_long_axis': point_dict(detection.get('target_axis')),
    }
    candidate_shape = detection.get('candidate_shape')
    if candidate_shape is not None:
        output['candidate_shape'] = candidate_shape
    return output


def point_dict(point):
    if point is None:
        return None
    return {
        'x': float(point[0]),
        'y': float(point[1]),
        'z': float(point[2]),
    }


def create_marker_array_msg(detections, stamp, frame_id):
    marker_array = MarkerArray()
    clear_marker = Marker()
    clear_marker.header.stamp = stamp
    clear_marker.header.frame_id = frame_id
    clear_marker.action = Marker.DELETEALL
    marker_array.markers.append(clear_marker)

    for detection in detections:
        position = detection.get('marker_point')
        if position is None:
            continue
        marker_array.markers.append(create_center_marker(detection, stamp, frame_id))
        marker_array.markers.append(create_axis_marker(detection, stamp, frame_id))
        marker_array.markers.append(create_label_marker(detection, stamp, frame_id))

    return marker_array


def create_center_marker(detection, stamp, frame_id):
    marker = Marker()
    marker.header.stamp = stamp
    marker.header.frame_id = frame_id
    marker.ns = 'rgbd_block_shape_centers'
    marker.id = int(detection['id'])
    marker.type = Marker.SPHERE
    marker.action = Marker.ADD
    set_marker_position(marker, detection['marker_point'])
    marker.pose.orientation.w = 1.0
    marker.scale.x = 0.025
    marker.scale.y = 0.025
    marker.scale.z = 0.025
    red, green, blue = marker_color(detection.get('color'))
    marker.color.r = red
    marker.color.g = green
    marker.color.b = blue
    marker.color.a = 0.9
    set_marker_lifetime(marker, 0.5)
    return marker


def create_axis_marker(detection, stamp, frame_id):
    marker = Marker()
    marker.header.stamp = stamp
    marker.header.frame_id = frame_id
    marker.ns = 'rgbd_block_shape_axes'
    marker.id = int(detection['id'])
    marker.type = Marker.ARROW
    marker.action = Marker.ADD
    marker.scale.x = 0.012
    marker.scale.y = 0.024
    marker.scale.z = 0.024
    marker.color.r = 1.0
    marker.color.g = 1.0
    marker.color.b = 1.0
    marker.color.a = 0.9
    center = detection['marker_point']
    axis = detection.get('marker_axis')
    if axis is None:
        yaw = math.radians(float(detection.get('yaw_deg') or 0.0))
        axis = (math.cos(yaw), math.sin(yaw), 0.0)
    length = 0.08
    marker.points = [
        Point(x=float(center[0]), y=float(center[1]), z=float(center[2])),
        Point(
            x=float(center[0] + axis[0] * length),
            y=float(center[1] + axis[1] * length),
            z=float(center[2] + axis[2] * length),
        ),
    ]
    set_marker_lifetime(marker, 0.5)
    return marker


def create_label_marker(detection, stamp, frame_id):
    marker = Marker()
    marker.header.stamp = stamp
    marker.header.frame_id = frame_id
    marker.ns = 'rgbd_block_shape_labels'
    marker.id = int(detection['id'])
    marker.type = Marker.TEXT_VIEW_FACING
    marker.action = Marker.ADD
    x, y, z = detection['marker_point']
    marker.pose.position.x = float(x)
    marker.pose.position.y = float(y)
    marker.pose.position.z = float(z) + 0.055
    marker.pose.orientation.w = 1.0
    marker.scale.z = 0.030
    marker.color.r = 1.0
    marker.color.g = 1.0
    marker.color.b = 1.0
    marker.color.a = 1.0
    marker.text = (
        f'{detection.get("shape", "unknown")} '
        f'{float(detection.get("confidence", 0.0)):.2f}'
    )
    set_marker_lifetime(marker, 0.5)
    return marker


def set_marker_position(marker, point):
    marker.pose.position.x = float(point[0])
    marker.pose.position.y = float(point[1])
    marker.pose.position.z = float(point[2])


def set_marker_lifetime(marker, lifetime):
    lifetime = max(0.0, float(lifetime))
    marker.lifetime.sec = int(lifetime)
    marker.lifetime.nanosec = int((lifetime - marker.lifetime.sec) * 1e9)


def set_marker_yaw(marker, yaw):
    qx, qy, qz, qw = quaternion_from_yaw(yaw)
    marker.pose.orientation.x = qx
    marker.pose.orientation.y = qy
    marker.pose.orientation.z = qz
    marker.pose.orientation.w = qw
