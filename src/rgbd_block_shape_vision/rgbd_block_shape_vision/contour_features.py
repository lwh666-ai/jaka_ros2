import math

import cv2
import numpy as np

from rgbd_block_shape_vision.geometry_utils import normalize_angle_deg


def extract_contour_features(
    mask,
    image_shape,
    min_area,
    max_area,
    approx_epsilon_ratio=0.04,
    color_name='unknown',
):
    contours, _hierarchy = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    image_height, image_width = image_shape[:2]
    detections = []

    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area or area > max_area:
            continue

        perimeter = float(cv2.arcLength(contour, True))
        if perimeter <= 1e-6:
            continue

        moments = cv2.moments(contour)
        if moments['m00'] != 0.0:
            center_u = int(moments['m10'] / moments['m00'])
            center_v = int(moments['m01'] / moments['m00'])
        else:
            x, y, width, height = cv2.boundingRect(contour)
            center_u = int(x + width * 0.5)
            center_v = int(y + height * 0.5)

        if not (0 <= center_u < image_width and 0 <= center_v < image_height):
            continue

        x, y, width, height = cv2.boundingRect(contour)
        bounding_area = float(max(1, width * height))
        min_area_rect = cv2.minAreaRect(contour)
        rect_width = float(min_area_rect[1][0] or 0.0)
        rect_height = float(min_area_rect[1][1] or 0.0)
        min_rect_area = max(1e-6, rect_width * rect_height)
        long_side = max(rect_width, rect_height)
        short_side = min(rect_width, rect_height)
        aspect_ratio = long_side / max(short_side, 1e-6)
        normalized_aspect_ratio = short_side / max(long_side, 1e-6)
        rectangularity = area / min_rect_area
        bbox_extent = area / bounding_area
        circularity = 4.0 * math.pi * area / (perimeter * perimeter)

        hull = cv2.convexHull(contour)
        hull_area = max(1e-6, float(cv2.contourArea(hull)))
        solidity = area / hull_area

        approx = cv2.approxPolyDP(
            contour,
            max(1e-6, approx_epsilon_ratio * perimeter),
            True,
        )
        fine_approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)

        raw_angle = float(min_area_rect[2])
        long_axis_angle_deg = raw_angle
        if rect_height > rect_width > 0.0:
            long_axis_angle_deg += 90.0
        long_axis_angle_deg = normalize_angle_deg(long_axis_angle_deg)
        short_axis_angle_deg = normalize_angle_deg(long_axis_angle_deg + 90.0)

        detections.append({
            'id': 0,
            'color': color_name,
            'contour': contour,
            'area': area,
            'perimeter': perimeter,
            'center_u': center_u,
            'center_v': center_v,
            'center': (center_u, center_v),
            'bounding_rect': (int(x), int(y), int(width), int(height)),
            'min_area_rect': min_area_rect,
            'min_area_rect_angle': raw_angle,
            'min_area_rect_width': rect_width,
            'min_area_rect_height': rect_height,
            'box_points': cv2.boxPoints(min_area_rect).astype(np.float32),
            'long_side_px': float(long_side),
            'short_side_px': float(short_side),
            'aspect_ratio': float(aspect_ratio),
            'normalized_aspect_ratio': float(normalized_aspect_ratio),
            'rectangularity': float(rectangularity),
            'bbox_extent': float(bbox_extent),
            'circularity': float(circularity),
            'solidity': float(solidity),
            'approx_polygon': approx.reshape(-1, 2),
            'approx_vertex_count': int(len(approx)),
            'fine_approx_vertex_count': int(len(fine_approx)),
            'long_axis_angle_deg': float(long_axis_angle_deg),
            'short_axis_angle_deg': float(short_axis_angle_deg),
        })

    detections.sort(key=lambda item: item['area'], reverse=True)
    return detections


def coarse_shape_from_contour(features, classifier_config):
    circle = classifier_config.get('circle', {})
    rectangle = classifier_config.get('rectangle', {})
    triangle = classifier_config.get('triangle', {})

    if features['approx_vertex_count'] == int(triangle.get('expected_vertices', 3)):
        return 'triangle_like'
    if (
        features['circularity'] >= float(circle.get('min_circularity', 0.75))
        and features['aspect_ratio'] <= float(circle.get('max_aspect_ratio', 1.25))
    ):
        return 'circle_like'
    if features['rectangularity'] >= float(rectangle.get('min_rectangularity', 0.65)):
        return 'rectangle_like'
    return 'unknown'
