import math

import cv2
import numpy as np

from rgbd_block_shape_vision.geometry_utils import (
    deproject_pixel_to_point,
    normalize_vector_np,
)


def depth_image_to_meters(depth_image, encoding):
    if encoding == '16UC1' or depth_image.dtype == np.uint16:
        return depth_image.astype(np.float32) * 0.001
    return depth_image.astype(np.float32)


def compute_depth_features(depth_image, encoding, contour, intrinsics, config):
    """Extract visible local RGB-D features inside one color contour."""
    depth_config = config.get('depth', {})
    depth_min = float(depth_config.get('depth_min', 0.10))
    depth_max = float(depth_config.get('depth_max', 2.00))
    center_window_size = int(depth_config.get('center_window_size', 25))
    roi_sample_step = max(1, int(depth_config.get('roi_sample_step', 3)))
    min_plane_points = max(3, int(depth_config.get('min_plane_points', 80)))

    result = empty_depth_result()
    if depth_image is None:
        result['status'] = 'invalid_depth_no_image'
        return result
    if not has_intrinsics(intrinsics):
        result['status'] = 'invalid_depth_no_intrinsics'
        return result

    depth_m = depth_image_to_meters(depth_image, encoding)
    image_height, image_width = depth_m.shape[:2]
    center_u = int(contour['center_u'])
    center_v = int(contour['center_v'])
    if not (0 <= center_u < image_width and 0 <= center_v < image_height):
        result['status'] = 'invalid_depth_center_outside_depth_image'
        return result

    center_stats = compute_center_window_stats(
        depth_m,
        center_u,
        center_v,
        center_window_size,
        depth_min,
        depth_max,
    )
    result.update(center_stats)
    if center_stats['center_depth'] is None:
        result['status'] = 'invalid_depth_no_center_samples'
        return result

    roi = extract_depth_roi(depth_m, contour, depth_min, depth_max)
    if roi is None:
        result['status'] = 'invalid_depth_roi_outside_depth_image'
        return result

    valid_depths = roi['depth_m'][roi['valid_mask']]
    contour_pixels = max(1, int(np.count_nonzero(roi['contour_mask'])))
    valid_count = int(valid_depths.size)
    result['valid_depth_count'] = valid_count
    result['valid_depth_ratio'] = float(valid_count / contour_pixels)
    if valid_count == 0:
        result['status'] = 'invalid_depth_no_roi_samples'
        return result

    result['roi_depth_median'] = float(np.median(valid_depths))
    result['roi_depth_range'] = robust_depth_range(valid_depths)
    result['camera_point'] = deproject_pixel_to_point(
        center_u,
        center_v,
        result['center_depth'],
        intrinsics['fx'],
        intrinsics['fy'],
        intrinsics['cx'],
        intrinsics['cy'],
    )

    points = deproject_valid_roi_points(roi, intrinsics, roi_sample_step)
    result['roi_point_count'] = int(points.shape[0])
    plane = fit_plane(points, min_plane_points)
    result.update(plane)

    profile = compute_short_axis_depth_profile(
        roi,
        contour,
        depth_config,
    )
    result.update(profile)
    long_axis_camera = estimate_image_axis_in_camera(
        contour,
        result['center_depth'],
        intrinsics,
        contour['long_axis_angle_deg'],
    )
    result['long_axis_camera'] = long_axis_camera
    result.update(
        compute_visible_axis_extents(
            points,
            long_axis_camera,
            result.get('plane_normal'),
        )
    )
    result['depth_valid'] = True
    result['status'] = 'valid'
    return result


def empty_depth_result():
    return {
        'depth_valid': False,
        'status': 'invalid_depth',
        'center_depth': None,
        'center_depth_std': None,
        'center_depth_valid_count': 0,
        'valid_depth_count': 0,
        'valid_depth_ratio': 0.0,
        'roi_depth_median': None,
        'roi_depth_range': None,
        'plane_residual': None,
        'plane_tilt_deg': None,
        'plane_normal': None,
        'roi_point_count': 0,
        'short_axis_profile_valid_bins': 0,
        'short_axis_depth_span': None,
        'short_axis_arc_score': 0.0,
        'short_axis_arc_curvature': 0.0,
        'short_axis_arc_improvement': 0.0,
        'visible_extent_long': None,
        'visible_extent_short': None,
        'camera_point': None,
        'long_axis_camera': None,
    }


def has_intrinsics(intrinsics):
    return (
        intrinsics is not None
        and float(intrinsics.get('fx', 0.0)) > 0.0
        and float(intrinsics.get('fy', 0.0)) > 0.0
    )


def compute_center_window_stats(depth_m, center_u, center_v, window_size, depth_min, depth_max):
    window_size = max(1, int(window_size))
    if window_size % 2 == 0:
        window_size += 1
    half_size = window_size // 2
    image_height, image_width = depth_m.shape[:2]
    u_min = max(0, center_u - half_size)
    u_max = min(image_width, center_u + half_size + 1)
    v_min = max(0, center_v - half_size)
    v_max = min(image_height, center_v + half_size + 1)
    window = depth_m[v_min:v_max, u_min:u_max]
    valid = np.isfinite(window)
    valid &= window >= depth_min
    valid &= window <= depth_max
    valid_values = window[valid]
    if valid_values.size == 0:
        return {
            'center_depth': None,
            'center_depth_std': None,
            'center_depth_valid_count': 0,
        }
    return {
        'center_depth': float(np.median(valid_values)),
        'center_depth_std': float(np.std(valid_values)),
        'center_depth_valid_count': int(valid_values.size),
    }


def extract_depth_roi(depth_m, contour, depth_min, depth_max):
    image_height, image_width = depth_m.shape[:2]
    x, y, width, height = contour['bounding_rect']
    x0 = max(0, int(x))
    y0 = max(0, int(y))
    x1 = min(image_width, int(x + width))
    y1 = min(image_height, int(y + height))
    if x1 <= x0 or y1 <= y0:
        return None

    contour_mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    shifted_contour = contour['contour'] - np.array([[[x0, y0]]])
    cv2.drawContours(contour_mask, [shifted_contour], -1, 255, thickness=-1)

    roi_depth = depth_m[y0:y1, x0:x1]
    valid = contour_mask > 0
    valid &= np.isfinite(roi_depth)
    valid &= roi_depth >= depth_min
    valid &= roi_depth <= depth_max
    return {
        'x0': x0,
        'y0': y0,
        'depth_m': roi_depth,
        'contour_mask': contour_mask,
        'valid_mask': valid,
    }


def robust_depth_range(depth_values):
    if depth_values.size == 0:
        return None
    p05, p95 = np.percentile(depth_values, [5.0, 95.0])
    return float(max(0.0, p95 - p05))


def deproject_valid_roi_points(roi, intrinsics, sample_step):
    sampled_valid = roi['valid_mask'][::sample_step, ::sample_step]
    rows, cols = np.nonzero(sampled_valid)
    if rows.size == 0:
        return np.zeros((0, 3), dtype=np.float64)

    sampled_depth = roi['depth_m'][::sample_step, ::sample_step]
    z = sampled_depth[rows, cols].astype(np.float64)
    u = roi['x0'] + cols.astype(np.float64) * sample_step
    v = roi['y0'] + rows.astype(np.float64) * sample_step
    x = (u - intrinsics['cx']) * z / intrinsics['fx']
    y = (v - intrinsics['cy']) * z / intrinsics['fy']
    return np.column_stack((x, y, z))


def fit_plane(points, min_plane_points):
    if points.shape[0] < min_plane_points:
        return {
            'plane_residual': None,
            'plane_tilt_deg': None,
            'plane_normal': None,
        }
    centroid = points.mean(axis=0)
    centered = points - centroid
    try:
        _u, _s, vh = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return {
            'plane_residual': None,
            'plane_tilt_deg': None,
            'plane_normal': None,
        }

    normal = normalize_vector_np(vh[-1])
    if normal[2] > 0.0:
        normal = -normal
    distances = np.dot(centered, normal)
    residual = float(np.sqrt(np.mean(distances * distances)))
    tilt_deg = math.degrees(math.acos(min(1.0, max(-1.0, abs(float(normal[2]))))))
    return {
        'plane_residual': residual,
        'plane_tilt_deg': float(tilt_deg),
        'plane_normal': tuple(float(value) for value in normal),
    }


def compute_short_axis_depth_profile(roi, contour, depth_config):
    profile_bins = max(5, int(depth_config.get('profile_bins', 25)))
    min_valid_bins = max(3, int(depth_config.get('min_profile_valid_bins', 9)))
    max_depth_range = max(0.001, float(depth_config.get('max_depth_range', 0.10)))

    rows, cols = np.nonzero(roi['valid_mask'])
    if rows.size == 0:
        return empty_profile()

    u = roi['x0'] + cols.astype(np.float64)
    v = roi['y0'] + rows.astype(np.float64)
    z = roi['depth_m'][rows, cols].astype(np.float64)
    center_u = float(contour['center_u'])
    center_v = float(contour['center_v'])
    angle_rad = math.radians(float(contour['short_axis_angle_deg']))
    axis_u = math.cos(angle_rad)
    axis_v = math.sin(angle_rad)
    coords = (u - center_u) * axis_u + (v - center_v) * axis_v
    half_span = max(1.0, float(contour.get('short_side_px', 1.0)) * 0.5)

    in_span = np.abs(coords) <= half_span
    coords = coords[in_span]
    z = z[in_span]
    if z.size == 0:
        return empty_profile()

    bin_edges = np.linspace(-half_span, half_span, profile_bins + 1)
    profile_x = []
    profile_z = []
    for index in range(profile_bins):
        in_bin = (coords >= bin_edges[index]) & (coords < bin_edges[index + 1])
        if np.count_nonzero(in_bin) < 2:
            continue
        profile_x.append((bin_edges[index] + bin_edges[index + 1]) * 0.5 / half_span)
        profile_z.append(float(np.median(z[in_bin])))

    if len(profile_z) < min_valid_bins:
        profile = empty_profile()
        profile['short_axis_profile_valid_bins'] = int(len(profile_z))
        return profile

    x_values = np.asarray(profile_x, dtype=np.float64)
    z_values = np.asarray(profile_z, dtype=np.float64)
    linear_fit = np.polyfit(x_values, z_values, 1)
    quadratic_fit = np.polyfit(x_values, z_values, 2)
    linear_residual = z_values - np.polyval(linear_fit, x_values)
    quadratic_residual = z_values - np.polyval(quadratic_fit, x_values)
    linear_rmse = float(np.sqrt(np.mean(linear_residual * linear_residual)))
    quadratic_rmse = float(np.sqrt(np.mean(quadratic_residual * quadratic_residual)))
    improvement = 0.0
    if linear_rmse > 1e-6:
        improvement = max(0.0, (linear_rmse - quadratic_rmse) / linear_rmse)

    depth_span = robust_depth_range(z_values)
    curvature = abs(float(quadratic_fit[0]))
    curvature_score = min(1.0, curvature / max(depth_span or 0.0, 0.002))
    span_score = min(1.0, (depth_span or 0.0) / max(max_depth_range * 0.5, 0.005))
    arc_score = min(
        1.0,
        0.50 * curvature_score + 0.30 * improvement + 0.20 * span_score,
    )

    return {
        'short_axis_profile_valid_bins': int(len(profile_z)),
        'short_axis_depth_span': depth_span,
        'short_axis_arc_score': float(arc_score),
        'short_axis_arc_curvature': float(curvature),
        'short_axis_arc_improvement': float(improvement),
    }


def empty_profile():
    return {
        'short_axis_profile_valid_bins': 0,
        'short_axis_depth_span': None,
        'short_axis_arc_score': 0.0,
        'short_axis_arc_curvature': 0.0,
        'short_axis_arc_improvement': 0.0,
    }


def estimate_image_axis_in_camera(contour, center_depth, intrinsics, angle_deg):
    center_u = float(contour['center_u'])
    center_v = float(contour['center_v'])
    angle_rad = math.radians(float(angle_deg))
    pixel_span = max(20.0, min(float(contour.get('long_side_px', 40.0)) * 0.5, 80.0))
    p0 = deproject_pixel_to_point(
        center_u,
        center_v,
        center_depth,
        intrinsics['fx'],
        intrinsics['fy'],
        intrinsics['cx'],
        intrinsics['cy'],
    )
    p1 = deproject_pixel_to_point(
        center_u + math.cos(angle_rad) * pixel_span,
        center_v + math.sin(angle_rad) * pixel_span,
        center_depth,
        intrinsics['fx'],
        intrinsics['fy'],
        intrinsics['cx'],
        intrinsics['cy'],
    )
    axis = np.asarray(p1, dtype=np.float64) - np.asarray(p0, dtype=np.float64)
    axis = normalize_vector_np(axis)
    if float(np.linalg.norm(axis)) <= 1e-9:
        return None
    return tuple(float(value) for value in axis)


def compute_visible_axis_extents(points, long_axis, plane_normal):
    if points.shape[0] < 3 or long_axis is None:
        return {
            'visible_extent_long': None,
            'visible_extent_short': None,
        }

    long_axis = normalize_vector_np(long_axis)
    normal = (
        normalize_vector_np(np.asarray(plane_normal, dtype=np.float64))
        if plane_normal is not None
        else None
    )
    if normal is not None and float(np.linalg.norm(normal)) > 1e-9:
        short_axis = normalize_vector_np(np.cross(normal, long_axis))
        long_axis = normalize_vector_np(np.cross(short_axis, normal))
    else:
        short_axis = normalize_vector_np(
            np.cross(np.array((0.0, 0.0, 1.0), dtype=np.float64), long_axis)
        )

    if float(np.linalg.norm(short_axis)) <= 1e-9:
        return {
            'visible_extent_long': None,
            'visible_extent_short': None,
        }

    centroid = points.mean(axis=0)
    long_extent = point_extent(points, centroid, long_axis)
    short_extent = point_extent(points, centroid, short_axis)
    if short_extent > long_extent:
        long_extent, short_extent = short_extent, long_extent
    return {
        'visible_extent_long': float(long_extent),
        'visible_extent_short': float(short_extent),
    }


def point_extent(points, centroid, axis):
    coordinates = np.dot(points - centroid, axis)
    return float(np.max(coordinates) - np.min(coordinates))
