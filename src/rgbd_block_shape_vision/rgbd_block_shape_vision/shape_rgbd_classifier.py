from rgbd_block_shape_vision.contour_features import coarse_shape_from_contour
from rgbd_block_shape_vision.geometry_utils import deviation_from_axis_aligned_deg


class ShapeRgbdClassifier:
    """Rule-based RGB-D classifier for single-view local block geometry."""

    def __init__(self, config):
        self.config = config or {}
        self.min_valid_depth_ratio = float(
            self.config.get('min_valid_depth_ratio', 0.45)
        )
        self.depth = self.config.get('depth', {})
        self.circle = self.config.get('circle', {})
        self.rectangle = self.config.get('rectangle', {})
        self.cylinder_lying = self.config.get('cylinder_lying', {})
        self.triangle = self.config.get('triangle', {})
        self.decision = self.config.get('decision', {})
        self.object_models = self.config.get('object_models', {})
        self.min_confidence = float(self.decision.get('min_confidence', 0.60))
        self.allow_unknown = bool(self.decision.get('allow_unknown', True))

    def classify(self, contour, depth_features):
        coarse_shape = coarse_shape_from_contour(contour, self.config)
        if not depth_features.get('depth_valid', False):
            return self.unknown(
                coarse_shape,
                0.10,
                depth_features.get('status', 'invalid_depth'),
            )

        valid_ratio = float(depth_features.get('valid_depth_ratio', 0.0))
        if valid_ratio < self.min_valid_depth_ratio:
            return self.unknown(
                coarse_shape,
                0.20 + 0.40 * valid_ratio / max(self.min_valid_depth_ratio, 1e-6),
                'low_valid_depth_ratio',
            )

        if self.is_standing_cylinder(contour, depth_features):
            model_match = self.best_model_match(
                contour.get('color'),
                'cylinder_standing',
                depth_features,
            )
            return self.ensure_confident({
                'shape': 'cylinder_standing',
                'pose_state': 'standing',
                'confidence': self.standing_cylinder_confidence(
                    contour,
                    depth_features,
                    model_match,
                ),
                'reason': 'circle_like_and_center_depth_stable',
                'coarse_shape_2d': coarse_shape,
                'model_match': model_match,
            })

        if self.is_lying_cylinder(contour, depth_features, coarse_shape):
            model_match = self.best_model_match(
                contour.get('color'),
                'cylinder_lying',
                depth_features,
            )
            return self.ensure_confident({
                'shape': 'cylinder_lying',
                'pose_state': 'lying',
                'confidence': self.lying_cylinder_confidence(
                    depth_features,
                    model_match,
                ),
                'reason': 'short_axis_depth_profile_and_rounded_side_match',
                'coarse_shape_2d': coarse_shape,
                'model_match': model_match,
            })

        if self.is_confident_cuboid(contour, depth_features):
            shape, reason = self.classify_cuboid_pose(contour, depth_features)
            model_match = self.best_model_match(
                contour.get('color'),
                'cuboid',
                depth_features,
            )
            return self.ensure_confident({
                'shape': shape,
                'pose_state': shape.replace('cuboid_', ''),
                'confidence': self.cuboid_confidence(
                    contour,
                    depth_features,
                    model_match,
                ),
                'reason': f'{reason}_model_protected',
                'coarse_shape_2d': coarse_shape,
                'model_match': model_match,
            })

        if self.is_visible_triangle(contour):
            return self.ensure_confident({
                'shape': 'triangular_visible',
                'pose_state': 'visible',
                'confidence': self.triangle_confidence(contour, valid_ratio),
                'reason': 'triangle_vertices_visible_and_not_round',
                'coarse_shape_2d': coarse_shape,
            })

        if self.is_cuboid(contour, depth_features, coarse_shape):
            shape, reason = self.classify_cuboid_pose(contour, depth_features)
            model_match = self.best_model_match(
                contour.get('color'),
                'cuboid',
                depth_features,
            )
            return self.ensure_confident({
                'shape': shape,
                'pose_state': shape.replace('cuboid_', ''),
                'confidence': self.cuboid_confidence(
                    contour,
                    depth_features,
                    model_match,
                ),
                'reason': reason,
                'coarse_shape_2d': coarse_shape,
                'model_match': model_match,
            })

        return self.unknown(
            coarse_shape,
            0.35,
            'rgbd_features_not_discriminative',
        )

    def is_visible_triangle(self, contour):
        expected_vertices = int(self.triangle.get('expected_vertices', 3))
        if int(contour.get('approx_vertex_count', 0)) != expected_vertices:
            return False
        max_circularity = float(self.triangle.get('max_circularity', 0.72))
        max_rectangularity = float(self.triangle.get('max_rectangularity', 0.78))
        return (
            float(contour.get('circularity', 0.0)) <= max_circularity
            and float(contour.get('rectangularity', 1.0)) <= max_rectangularity
        )

    def is_standing_cylinder(self, contour, depth_features):
        min_circularity = float(self.circle.get('min_circularity', 0.75))
        max_aspect_ratio = float(self.circle.get('max_aspect_ratio', 1.25))
        max_ellipse_aspect_ratio = float(
            self.circle.get('max_ellipse_aspect_ratio_for_standing', max_aspect_ratio)
        )
        min_ellipse_circularity = float(
            self.circle.get('min_ellipse_circularity_for_standing', min_circularity)
        )
        max_rectangularity = float(
            self.circle.get('max_rectangularity_for_cylinder', 0.88)
        )
        min_vertices = int(self.circle.get('min_fine_vertices_for_cylinder', 6))
        max_center_std = float(self.depth.get('max_center_depth_std', 0.015))
        center_std = depth_features.get('center_depth_std')
        if center_std is None:
            return False
        if (
            int(contour.get('fine_approx_vertex_count', 0)) < min_vertices
            or float(center_std) > max_center_std
            or float(contour.get('rectangularity', 1.0)) > max_rectangularity
        ):
            return False

        circularity = float(contour.get('circularity', 0.0))
        aspect_ratio = float(contour.get('aspect_ratio', 999.0))
        return (
            circularity >= min_circularity
            and aspect_ratio <= max_aspect_ratio
        ) or (
            circularity >= min_ellipse_circularity
            and aspect_ratio <= max_ellipse_aspect_ratio
        )

    def is_lying_cylinder(self, contour, depth_features, coarse_shape):
        if coarse_shape not in ('rectangle_like', 'unknown'):
            return False
        elongated_min = float(
            self.rectangle.get('min_aspect_ratio_for_elongated', 1.4)
        )
        if self.looks_like_standing_cylinder_top(contour, depth_features):
            return False
        if contour['aspect_ratio'] < elongated_min:
            return False

        cylinder_match = self.best_model_match(
            contour.get('color'),
            'cylinder_lying',
            depth_features,
        )
        cuboid_match = self.best_model_match(
            contour.get('color'),
            'cuboid',
            depth_features,
        )
        if not isinstance(cylinder_match, dict):
            return False
        model_score_max = float(self.cylinder_lying.get('model_score_max', 0.55))
        if float(cylinder_match.get('score', 1.0)) > model_score_max:
            return False
        if isinstance(cuboid_match, dict):
            model_margin = float(self.cylinder_lying.get('model_margin', 0.08))
            if (
                float(cuboid_match.get('score', 1.0))
                - float(cylinder_match.get('score', 1.0))
            ) < model_margin:
                if not self.passes_cylinder_tie_break(contour, depth_features):
                    return False

        arc_score = float(depth_features.get('short_axis_arc_score', 0.0))
        arc_min = float(
            self.cylinder_lying.get(
                'min_arc_score',
                self.depth.get('cylinder_arc_score_min', 0.60),
            )
        )
        if arc_score >= arc_min:
            return True

        if self.has_rounded_side_profile(contour) and arc_score >= arc_min * 0.75:
            return True
        return False

    def looks_like_standing_cylinder_top(self, contour, depth_features):
        center_std = depth_features.get('center_depth_std')
        if center_std is None:
            return False
        max_center_std = float(self.depth.get('max_center_depth_std', 0.015))
        max_aspect_ratio = float(
            self.circle.get('max_ellipse_aspect_ratio_for_standing', 1.65)
        )
        min_circularity = float(
            self.circle.get('min_ellipse_circularity_for_standing', 0.78)
        )
        max_rectangularity = float(
            self.circle.get('max_rectangularity_for_cylinder', 0.88)
        )
        return (
            float(center_std) <= max_center_std
            and float(contour.get('aspect_ratio', 999.0)) <= max_aspect_ratio
            and float(contour.get('circularity', 0.0)) >= min_circularity
            and float(contour.get('rectangularity', 1.0)) <= max_rectangularity
        )

    def passes_cylinder_tie_break(self, contour, depth_features):
        """Resolve equal-size cuboid/cylinder models using local side evidence."""
        arc_score = float(depth_features.get('short_axis_arc_score', 0.0))
        arc_min = float(self.cylinder_lying.get('tie_break_arc_score_min', 0.70))
        max_rectangularity = float(
            self.cylinder_lying.get('tie_break_max_rectangularity', 0.92)
        )
        min_circularity = float(
            self.cylinder_lying.get('tie_break_min_circularity', 0.55)
        )
        min_vertices = int(self.cylinder_lying.get('min_fine_vertices', 5))
        return (
            arc_score >= arc_min
            and float(contour.get('rectangularity', 1.0)) <= max_rectangularity
            and float(contour.get('circularity', 0.0)) >= min_circularity
            and int(contour.get('fine_approx_vertex_count', 0)) >= min_vertices
        )

    def has_rounded_side_profile(self, contour):
        min_circularity = float(self.cylinder_lying.get('min_circularity', 0.30))
        min_vertices = int(self.cylinder_lying.get('min_fine_vertices', 6))
        max_rectangularity = float(self.cylinder_lying.get('max_rectangularity', 0.96))
        return (
            float(contour.get('circularity', 0.0)) >= min_circularity
            and int(contour.get('fine_approx_vertex_count', 0)) >= min_vertices
            and float(contour.get('rectangularity', 1.0)) <= max_rectangularity
        )

    def is_cuboid(self, contour, depth_features, coarse_shape):
        if coarse_shape not in ('rectangle_like', 'circle_like'):
            return False
        plane_residual = depth_features.get('plane_residual')
        if plane_residual is None:
            return False
        plane_max = float(self.depth.get('plane_residual_cuboid_max', 0.012))
        return float(plane_residual) <= plane_max

    def is_confident_cuboid(self, contour, depth_features):
        if not self.is_cuboid(contour, depth_features, 'rectangle_like'):
            return False
        strong_rectangularity = float(
            self.rectangle.get('strong_rectangularity', 0.82)
        )
        if float(contour.get('rectangularity', 0.0)) < strong_rectangularity:
            return False

        cuboid_match = self.best_model_match(
            contour.get('color'),
            'cuboid',
            depth_features,
        )
        if not isinstance(cuboid_match, dict):
            return False
        model_score_max = float(self.rectangle.get('model_score_max', 0.60))
        if float(cuboid_match.get('score', 1.0)) > model_score_max:
            return False

        cylinder_match = self.best_model_match(
            contour.get('color'),
            'cylinder_lying',
            depth_features,
        )
        if not isinstance(cylinder_match, dict):
            return True

        arc_score = float(depth_features.get('short_axis_arc_score', 0.0))
        tie_arc_max = float(
            self.rectangle.get('cylinder_tie_arc_score_max', 0.82)
        )
        return (
            float(cuboid_match.get('score', 1.0))
            <= float(cylinder_match.get('score', 1.0)) + 0.05
            and arc_score <= tie_arc_max
        )

    @staticmethod
    def classify_cuboid_pose(contour, depth_features):
        tilt_deg = depth_features.get('plane_tilt_deg')
        if tilt_deg is not None and float(tilt_deg) >= 8.0:
            return 'cuboid_tilted', 'rectangle_like_and_plane_residual_low_tilted'

        axis_deviation = deviation_from_axis_aligned_deg(
            contour.get('long_axis_angle_deg', 0.0)
        )
        if axis_deviation >= 12.0:
            return 'cuboid_yaw_rotated', 'rectangle_like_and_plane_residual_low_yaw_rotated'
        return 'cuboid_flat', 'rectangle_like_and_plane_residual_low'

    def triangle_confidence(self, contour, valid_ratio):
        vertex_score = 1.0 if contour.get('approx_vertex_count') == 3 else 0.0
        solidity_score = min(1.0, float(contour.get('solidity', 0.0)))
        return min(0.95, 0.50 + 0.20 * vertex_score + 0.15 * solidity_score + 0.10 * valid_ratio)

    def standing_cylinder_confidence(self, contour, depth_features, model_match=None):
        min_circularity = max(1e-6, float(self.circle.get('min_circularity', 0.75)))
        circularity_score = min(1.0, contour['circularity'] / min_circularity)
        aspect_score = max(
            0.0,
            1.0 - abs(float(contour['aspect_ratio']) - 1.0)
            / max(float(self.circle.get('max_aspect_ratio', 1.25)) - 1.0, 1e-6),
        )
        center_std = float(depth_features.get('center_depth_std') or 0.0)
        max_center_std = max(1e-6, float(self.depth.get('max_center_depth_std', 0.015)))
        depth_score = max(0.0, 1.0 - center_std / max_center_std)
        model_score = model_confidence(model_match)
        return min(
            0.95,
            0.40
            + 0.25 * circularity_score
            + 0.15 * aspect_score
            + 0.15 * depth_score
            + 0.05 * model_score,
        )

    def lying_cylinder_confidence(self, depth_features, model_match=None):
        arc_score = float(depth_features.get('short_axis_arc_score', 0.0))
        plane_residual = depth_features.get('plane_residual')
        plane_max = max(1e-6, float(self.depth.get('plane_residual_cuboid_max', 0.012)))
        residual_score = 0.5
        if plane_residual is not None:
            residual_score = min(1.0, max(0.0, float(plane_residual) / (plane_max * 2.0)))
        model_score = model_confidence(model_match)
        return min(0.95, 0.30 + 0.45 * arc_score + 0.15 * residual_score + 0.10 * model_score)

    def cuboid_confidence(self, contour, depth_features, model_match=None):
        plane_residual = float(depth_features.get('plane_residual') or 0.0)
        plane_max = max(1e-6, float(self.depth.get('plane_residual_cuboid_max', 0.012)))
        plane_score = max(0.0, 1.0 - plane_residual / plane_max)
        rectangularity_score = min(
            1.0,
            float(contour.get('rectangularity', 0.0))
            / max(float(self.rectangle.get('min_rectangularity', 0.65)), 1e-6),
        )
        model_score = model_confidence(model_match)
        return min(0.95, 0.40 + 0.30 * plane_score + 0.20 * rectangularity_score + 0.10 * model_score)

    def best_model_match(self, color_name, shape_family, depth_features):
        observed_long = depth_features.get('visible_extent_long')
        observed_short = depth_features.get('visible_extent_short')
        if observed_long is None or observed_short is None:
            return None

        color_models = self.object_models.get(str(color_name or '').lower(), {})
        candidates = []
        if shape_family == 'cuboid':
            cuboid = color_models.get('cuboid')
            if cuboid:
                candidates.extend(cuboid_face_candidates('cuboid', cuboid))
            for index, cuboid_variant in enumerate(
                color_models.get('cuboid_variants', [])
            ):
                name = cuboid_variant.get('name', f'cuboid_variant_{index + 1}')
                candidates.extend(cuboid_face_candidates(name, cuboid_variant))
        elif shape_family == 'cylinder_standing':
            cylinder = color_models.get('cylinder')
            if cylinder:
                diameter = float(cylinder.get('diameter', 0.0))
                candidates.append(('cylinder_top_face', diameter, diameter))
        elif shape_family == 'cylinder_lying':
            cylinder = color_models.get('cylinder')
            if cylinder:
                diameter = float(cylinder.get('diameter', 0.0))
                height = float(cylinder.get('height', 0.0))
                candidates.extend([
                    ('cylinder_side_face', height, diameter),
                ])

        usable = [
            {
                'model': model_name,
                'score': score_dimension_pair(
                    observed_long,
                    observed_short,
                    model_long,
                    model_short,
                ),
                'observed_long': float(observed_long),
                'observed_short': float(observed_short),
                'model_long': float(max(model_long, model_short)),
                'model_short': float(min(model_long, model_short)),
            }
            for model_name, model_long, model_short in candidates
            if model_long > 0.0 and model_short > 0.0
        ]
        if not usable:
            return None
        return min(usable, key=lambda item: item['score'])

    def ensure_confident(self, result):
        confidence = float(result.get('confidence', 0.0))
        if self.allow_unknown and confidence < self.min_confidence:
            return self.unknown(
                result.get('coarse_shape_2d', 'unknown'),
                confidence,
                f'low_confidence_{result.get("shape", "candidate")}',
                candidate_shape=result.get('shape'),
            )
        result['confidence'] = confidence
        result['final_shape'] = result['shape']
        return result

    def unknown(self, coarse_shape, confidence, reason, candidate_shape=None):
        return {
            'shape': 'unknown',
            'final_shape': 'unknown',
            'pose_state': 'unknown',
            'confidence': float(max(0.0, min(1.0, confidence))),
            'reason': reason,
            'coarse_shape_2d': coarse_shape,
            'candidate_shape': candidate_shape,
        }


def cuboid_face_candidates(name, cuboid):
    length = float(cuboid.get('length', 0.0))
    width = float(cuboid.get('width', 0.0))
    height = float(cuboid.get('height', 0.0))
    return [
        (f'{name}_length_width_face', length, width),
        (f'{name}_length_height_face', length, height),
        (f'{name}_height_width_face', height, width),
    ]


def score_dimension_pair(observed_long, observed_short, model_long, model_short):
    observed_a = float(observed_long)
    observed_b = float(observed_short)
    model_a = float(model_long)
    model_b = float(model_short)
    observed_long_m = max(observed_a, observed_b, 1e-6)
    observed_short_m = max(min(observed_a, observed_b), 1e-6)
    model_long_m = max(model_a, model_b, 1e-6)
    model_short_m = max(min(model_a, model_b), 1e-6)
    long_error = abs(observed_long_m - model_long_m) / model_long_m
    short_error = abs(observed_short_m - model_short_m) / model_short_m
    ratio_error = abs(
        (observed_short_m / observed_long_m) - (model_short_m / model_long_m)
    )
    return 0.45 * long_error + 0.45 * short_error + 0.10 * ratio_error


def model_confidence(model_match):
    if not isinstance(model_match, dict):
        return 0.0
    score = float(model_match.get('score', 1.0))
    return max(0.0, min(1.0, 1.0 - score))
