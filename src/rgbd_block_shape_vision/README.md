# rgbd_block_shape_vision

ROS2 Humble Python package for single-view RGB-D local geometry recognition of colored tabletop blocks.

This package is independent from `red_object_vision`. The old package remains the stable HSV/RGB-D grasping pipeline, while this package is an experimental detector for comparing local RGB-D shape cues.

## Function

Pipeline:

```text
RGB image
-> HSV color segmentation
-> morphology
-> contour extraction
-> 2D coarse shape features
-> aligned depth ROI extraction
-> depth validity checks
-> local geometry features
-> RGB-D final shape classification
-> JSON detections and RViz markers
```

Target classes:

```text
cylinder_standing
cylinder_lying
cuboid_flat
cuboid_yaw_rotated
cuboid_tilted
triangular_visible
unknown
```

The package does not perform full point cloud reconstruction. It only uses the locally visible depth samples inside each color-segmented ROI.

## Important Limitation

A triangular prism whose triangular end face is not visible is not reliably identifiable from a single fixed external RGB-D view. If the visible side is only rectangular and the depth cues are not distinctive, this detector intentionally returns `unknown` or a low-confidence candidate instead of forcing a label.

## Nodes

### `hsv_tuner_node`

Interactive HSV tuner, separated from the RGB-D detector just like the stable `red_object_vision` package.

Subscriptions:

```text
image_topic
```

OpenCV windows:

```text
original image
color mask
color extracted result
block hsv tuner
```

Keys:

```text
s: save thresholds to hsv_params.yaml
r: reset current color to defaults
q: quit
```

Trackbars:

```text
H1_min / H1_max
H2_min / H2_max
Use_H2
S_min / S_max
V_min / V_max
```

Use `Use_H2=1` for red wrap-around hue ranges. For green, normally keep `Use_H2=0`.

### `rgbd_block_shape_detector_node`

Subscriptions:

```text
color_image_topic
aligned_depth_topic
camera_info_topic
```

Default RealSense D435-style topics are configured in `config/camera_topics.yaml`:

```text
/camera/camera/color/image_raw
/camera/camera/aligned_depth_to_color/image_raw
/camera/camera/color/camera_info
```

These are parameters and can be changed for Gemini335 or another RGB-D camera.

By default the detector only enables `red` and `green`, matching the current tabletop block experiment. `blue` and `yellow` HSV sections remain in `hsv_params.yaml` for later use.

Publications:

```text
/rgbd_block_shape_vision/detections  std_msgs/String JSON
/rgbd_block_shape_vision/markers     visualization_msgs/MarkerArray
```

Optional TF:

```text
camera_frame
target_frame
tf_timeout
```

If `target_frame` is empty, markers are published in the camera optical frame. If `target_frame` is set, detected center points are transformed to that frame when TF is available.

### `rgbd_block_grasp_pose_node`

Conservative grasp pose generator for this experimental detector. It subscribes to this package's JSON detections and publishes PoseStamped targets in this package namespace, so it does not affect the stable `red_object_vision` topics.

Subscriptions:

```text
/rgbd_block_shape_vision/detections
```

Publications:

```text
/rgbd_block_shape_vision/pre_grasp_pose      geometry_msgs/PoseStamped
/rgbd_block_shape_vision/grasp_pose          geometry_msgs/PoseStamped
/rgbd_block_shape_vision/lift_pose           geometry_msgs/PoseStamped
/rgbd_block_shape_vision/tcp_pre_grasp_pose  geometry_msgs/PoseStamped
/rgbd_block_shape_vision/tcp_grasp_pose      geometry_msgs/PoseStamped
/rgbd_block_shape_vision/tcp_lift_pose       geometry_msgs/PoseStamped
/rgbd_block_shape_vision/grasp_markers       visualization_msgs/MarkerArray
```

The first three pose topics represent the desired gripper tip pose. The `tcp_*` topics back the pose away by `tool_tip_offset`, matching the old `tcp_grasp_pose_node` idea where MoveIt controls `Link_6`.

By default the grasp node also looks up the current `Link_6` pose in TF and chooses the equivalent grasp orientation closest to the current tool orientation. This reduces unnecessary wrist flips for cases where `yaw` and `yaw+180 deg` are both valid.

By default `tcp_pre_grasp_pose` uses the same grasp orientation as `tcp_grasp_pose`, but backs away by `pre_grasp_distance`. If you only want a loose approach waypoint that preserves the current wrist orientation, set `pre_grasp_orientation_mode:=current_tool` in `grasp_params.yaml` or as a ROS parameter.

Default grasp strategies:

```text
cylinder_standing: vertical top grasp at the detected center
cylinder_lying: TCP X follows the cylinder long axis, TCP Z points downward
cuboid_*: vertical top grasp, default gripper opening follows the cuboid short axis
triangular_visible: conservative vertical top grasp using the detected axis
unknown: skipped
```

For MoveIt planning, use `tcp_pre_grasp_pose` first, then `tcp_grasp_pose` when you are ready to approach.

### `rgbd_block_pick_place_strategy_node`

Simple taught-place strategy node for the current no-gripper experiment. It snapshots the current detections and can run either a safety preview or a simple pick/place imitation.

The default mode is safety preview:

```text
pre_grasp -> taught_place -> next object
```

This moves to the pre-grasp waypoint, pauses for `dwell_at_pre_grasp_sec`, returns to the taught placement point, pauses for `dwell_at_place_sec`, then continues with the next detected id. It does not automatically descend toward the real grasp point.

In this preview mode, the pre-grasp waypoint uses the object-aligned grasp orientation by default. This makes the gripper direction match each detected object even though the robot does not descend to the real grasp point.

To run the simple no-gripper imitation later, launch with `include_grasp_step:=true`. That mode sends each object through:

```text
pre_grasp -> grasp -> taught_place
```

At `grasp` it pauses for `dwell_at_grasp_sec`; at `taught_place` it pauses for `dwell_at_place_sec`. No gripper command or object attachment is used.

By default, if planning fails on one object's `pre_grasp` step, the strategy skips that object and tries the next detected id. If the taught `place` step fails, it aborts because the common placement point probably needs to be re-taught or made easier for MoveIt.

Subscriptions:

```text
/rgbd_block_shape_vision/detections
```

Publications:

```text
/rgbd_block_shape_vision/strategy_target_pose  geometry_msgs/PoseStamped
/rgbd_block_shape_vision/strategy_state        std_msgs/String JSON
/rgbd_block_shape_vision/strategy_markers      visualization_msgs/MarkerArray
```

Services:

```text
/rgbd_block_shape_vision/save_place_pose
/rgbd_block_shape_vision/start_pick_place_sequence
/rgbd_block_shape_vision/stop_pick_place_sequence
```

`save_place_pose` records the current `world <- Link_6` pose as the taught placement pose. The position is the place point; the orientation is simply the demonstrated reachable robot orientation that MoveIt can plan to.

The default strategy uses the saved place position, but refreshes the place orientation from the current tool pose right before moving to place. This matches the no-gripper demo where placement orientation is not important and avoids unnecessary wrist motion.

Before each plan call, the strategy checks that something is subscribed to `/rgbd_block_shape_vision/strategy_target_pose`. This prevents accidental runs where `moveit_target_planner` is still listening to an old topic such as `/rgbd_block_shape_vision/tcp_pre_grasp_pose`.

## JSON Output

Example:

```json
{
  "frame_id": "camera_color_optical_frame",
  "detections": [
    {
      "id": 1,
      "color": "red",
      "shape": "cuboid_tilted",
      "confidence": 0.82,
      "center_pixel": [320, 240],
      "center_depth": 0.56,
      "yaw_deg": 23.5,
      "reason": "rectangle_like_and_plane_residual_low_tilted"
    }
  ]
}
```

Extra debug fields include `valid_depth_ratio`, `plane_residual`, `plane_tilt_deg`, `short_axis_arc_score`, and `depth_status`.
The JSON also includes `visible_extent_long`, `visible_extent_short`, and `model_match` when local 3D size estimation succeeds.

## Parameters

Config files:

```text
config/camera_topics.yaml      camera topics, frames, output topics
config/hsv_params.yaml         red/green/blue/yellow HSV thresholds
config/classifier_params.yaml  contour/depth/classifier thresholds
config/grasp_params.yaml       grasp pose topics, offsets, and policies
config/pick_place_strategy_params.yaml taught-place sequence parameters
config/place_pose.yaml         saved taught placement pose
```

Key classifier parameters:

```yaml
shape_classifier:
  min_area: 500.0
  min_valid_depth_ratio: 0.45
  circle:
    min_circularity: 0.75
    max_aspect_ratio: 1.25
  rectangle:
    min_rectangularity: 0.65
    min_aspect_ratio_for_elongated: 1.4
  depth:
    center_window_size: 25
    max_center_depth_std: 0.015
    max_depth_range: 0.10
    plane_residual_cuboid_max: 0.012
    cylinder_arc_score_min: 0.60
  decision:
    min_confidence: 0.60
    allow_unknown: true
```

Known block dimensions were copied from the stable `red_object_vision/config/detector_params.yaml` into `classifier_params.yaml`:

```text
red cuboid:      0.070 x 0.035 x 0.070 m
red cylinder:    diameter 0.034 m, height 0.141 m
green cuboid:    0.034 x 0.034 x 0.034 m
green cylinder:  diameter 0.034 m, height 0.069 m
triangular prism: leg 0.068 m, thickness 0.0335 m
```

The first version uses these dimensions as a model-match cue, not as the only decision rule.

## Launch

Build:

```bash
cd /home/l/jaka_ros2
colcon build --packages-select rgbd_block_shape_vision
source install/setup.bash
```

### 1. Tune HSV

Tune red:

```bash
ros2 launch rgbd_block_shape_vision hsv_tuner.launch.py target_color:=red
```

Tune green:

```bash
ros2 launch rgbd_block_shape_vision hsv_tuner.launch.py target_color:=green
```

When launched from `/home/l/jaka_ros2`, pressing `s` saves to:

```text
src/rgbd_block_shape_vision/config/hsv_params.yaml
```

### 2. Run Detection

Run with defaults, red and green enabled:

```bash
ros2 launch rgbd_block_shape_vision rgbd_block_shape_detector.launch.py
```

This launch opens OpenCV debug windows by default:

```text
rgbd block detections
raw color mask
clean color mask
extracted block result
```

Press `q` in an OpenCV window to quit. Disable windows on a headless machine:

```bash
ros2 launch rgbd_block_shape_vision rgbd_block_shape_detector.launch.py debug_view:=false
```

Run with Gemini335 or custom topics:

```bash
ros2 launch rgbd_block_shape_vision rgbd_block_shape_detector.launch.py \
  color_image_topic:=/camera/color/image_raw \
  aligned_depth_topic:=/camera/aligned_depth_to_color/image_raw \
  camera_info_topic:=/camera/color/camera_info \
  camera_frame:=camera_color_optical_frame
```

Publish markers in a robot/world frame if TF exists:

```bash
ros2 launch rgbd_block_shape_vision rgbd_block_shape_detector.launch.py \
  target_frame:=world
```

### 3. Run Detection And Grasp Poses

This launch keeps all outputs in the new package namespace and does not change the old stable packages:

```bash
ros2 launch rgbd_block_shape_vision rgbd_block_grasp_pipeline.launch.py \
  target_frame:=world
```

If the detector is already running with `target_frame:=world`, start only the grasp node:

```bash
ros2 launch rgbd_block_shape_vision rgbd_block_grasp_pose.launch.py
```

Plan to the new pre-grasp target with `jaka_vision_bridge`:

```bash
ros2 launch jaka_vision_bridge moveit_target_planner.launch.py \
  target_topic:=/rgbd_block_shape_vision/tcp_pre_grasp_pose \
  expected_frame:=world
```

The stable `red_object_vision` flow continues to use its existing `/vision/...` topics.

### 4. Run Taught-Place Pick/Place Strategy

Start detection in the world frame:

```bash
ros2 launch rgbd_block_shape_vision rgbd_block_shape_detector.launch.py \
  target_frame:=world
```

Start MoveIt planner on the strategy target topic:

```bash
ros2 launch jaka_vision_bridge moveit_target_planner.launch.py \
  target_topic:=/rgbd_block_shape_vision/strategy_target_pose \
  expected_frame:=world \
  prefer_current_state_ik:=true \
  fallback_to_pose_target:=true
```

Start the strategy node:

```bash
ros2 launch rgbd_block_shape_vision rgbd_block_pick_place_strategy.launch.py
```

Teach the placement point manually, then save the current `Link_6` pose:

```bash
ros2 service call /rgbd_block_shape_vision/save_place_pose std_srvs/srv/Trigger {}
```

Run the current snapshot of detected objects in id order:

```bash
ros2 service call /rgbd_block_shape_vision/start_pick_place_sequence std_srvs/srv/Trigger {}
```

Stop an active sequence:

```bash
ros2 service call /rgbd_block_shape_vision/stop_pick_place_sequence std_srvs/srv/Trigger {}
```

Detect selected colors:

```bash
ros2 launch rgbd_block_shape_vision rgbd_block_shape_detector.launch.py \
  target_colors:=green
```

Other examples:

```bash
ros2 launch rgbd_block_shape_vision rgbd_block_shape_detector.launch.py target_colors:=red
ros2 launch rgbd_block_shape_vision rgbd_block_shape_detector.launch.py target_colors:=red,green
```

## Difference From red_object_vision

`red_object_vision` is the stable workflow for HSV detection, RGB-D center localization, TF conversion, RViz visualization, and grasp pose generation.

`rgbd_block_shape_vision` is an experimental package for local RGB-D shape recognition. It publishes under `/rgbd_block_shape_vision/*`, does not modify old topics, and does not call MoveIt or generate grasp trajectories in the first version.

## Future Integration

The simplest bridge to the old grasping flow is a small adapter node that subscribes to:

```text
/rgbd_block_shape_vision/detections
```

and republishes a compatible `/vision/red_objects` JSON message only for high-confidence targets. Keep that adapter separate from both packages so the stable old pipeline and the experimental classifier can be compared side by side.
