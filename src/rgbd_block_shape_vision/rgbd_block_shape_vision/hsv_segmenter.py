from pathlib import Path

import cv2
import numpy as np
import yaml

from rgbd_block_shape_vision.geometry_utils import normalize_odd_kernel_size


def load_hsv_config(config_path):
    with Path(config_path).expanduser().open('r', encoding='utf-8') as config_file:
        data = yaml.safe_load(config_file) or {}
    if 'colors' not in data:
        raise RuntimeError(f'HSV config has no "colors" section: {config_path}')
    return data


class HsvSegmenter:
    """HSV color segmenter with per-color one-range or two-range thresholds."""

    def __init__(self, config):
        self.config = config or {}
        segmenter_config = self.config.get('hsv_segmenter', {})
        self.default_target_colors = tuple(
            str(item).strip().lower()
            for item in segmenter_config.get('target_colors', [])
            if str(item).strip()
        )
        self.blur_kernel_size = int(segmenter_config.get('blur_kernel_size', 0))
        self.morph_kernel_size = normalize_odd_kernel_size(
            segmenter_config.get('morph_kernel_size', 5)
        )
        self.open_iterations = max(
            0,
            int(segmenter_config.get('morph_open_iterations', 1)),
        )
        self.close_iterations = max(
            0,
            int(segmenter_config.get('morph_close_iterations', 2)),
        )
        self.dilate_iterations = max(
            0,
            int(segmenter_config.get('morph_dilate_iterations', 1)),
        )
        self.colors = self.normalize_color_config(self.config.get('colors', {}))

    @staticmethod
    def normalize_color_config(raw_colors):
        colors = {}
        for color_name, color_config in (raw_colors or {}).items():
            normalized_name = str(color_name).strip().lower()
            ranges = color_config.get('ranges', [])
            normalized_ranges = []
            for item in ranges:
                lower = item.get('lower')
                upper = item.get('upper')
                if lower is None or upper is None:
                    continue
                if len(lower) != 3 or len(upper) != 3:
                    continue
                normalized_ranges.append({
                    'lower': np.array(lower, dtype=np.uint8),
                    'upper': np.array(upper, dtype=np.uint8),
                })
            if normalized_name and normalized_ranges:
                colors[normalized_name] = normalized_ranges
        if not colors:
            raise RuntimeError('HSV config does not contain any usable colors.')
        return colors

    def get_target_colors(self, override_colors=()):
        selected = tuple(override_colors or self.default_target_colors)
        if not selected:
            selected = tuple(self.colors.keys())
        usable = tuple(color for color in selected if color in self.colors)
        if not usable:
            raise RuntimeError(
                f'None of the requested colors exist in HSV config: {selected}'
            )
        return usable

    def segment(self, bgr_image, target_colors=()):
        target_colors = self.get_target_colors(target_colors)
        source = bgr_image
        if self.blur_kernel_size > 1:
            blur_kernel = normalize_odd_kernel_size(self.blur_kernel_size)
            source = cv2.GaussianBlur(source, (blur_kernel, blur_kernel), 0)

        hsv_image = cv2.cvtColor(source, cv2.COLOR_BGR2HSV)
        color_masks = []
        combined_raw = None
        combined_clean = None

        for color_name in target_colors:
            raw_mask = self.create_color_mask(hsv_image, color_name)
            clean_mask = self.clean_mask(raw_mask)
            color_masks.append({
                'color': color_name,
                'raw_mask': raw_mask,
                'mask': clean_mask,
            })
            combined_raw = raw_mask if combined_raw is None else cv2.bitwise_or(
                combined_raw,
                raw_mask,
            )
            combined_clean = clean_mask if combined_clean is None else cv2.bitwise_or(
                combined_clean,
                clean_mask,
            )

        return {
            'color_masks': color_masks,
            'raw_mask': combined_raw,
            'mask': combined_clean,
        }

    def create_color_mask(self, hsv_image, color_name):
        mask = None
        for hsv_range in self.colors[color_name]:
            range_mask = cv2.inRange(
                hsv_image,
                hsv_range['lower'],
                hsv_range['upper'],
            )
            mask = range_mask if mask is None else cv2.bitwise_or(mask, range_mask)
        return mask

    def clean_mask(self, raw_mask):
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.morph_kernel_size, self.morph_kernel_size),
        )
        mask = raw_mask
        if self.close_iterations > 0:
            mask = cv2.morphologyEx(
                mask,
                cv2.MORPH_CLOSE,
                kernel,
                iterations=self.close_iterations,
            )
        if self.open_iterations > 0:
            mask = cv2.morphologyEx(
                mask,
                cv2.MORPH_OPEN,
                kernel,
                iterations=self.open_iterations,
            )
        if self.dilate_iterations > 0:
            mask = cv2.dilate(mask, kernel, iterations=self.dilate_iterations)
        return mask
