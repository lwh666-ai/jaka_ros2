# rgbd_block_shape_vision 启动流程

这份文件记录当前桌面彩色积木 RGB-D 检测、MoveIt 点动规划、以及无夹爪 `pre_grasp -> 放置点` 演示流程。

所有命令默认先进入工作空间并加载环境：

```bash
cd /home/l/jaka_ros2
source install/setup.bash
```

如果刚修改过功能包代码，先重新编译：

```bash
cd /home/l/jaka_ros2
colcon build --packages-select rgbd_block_shape_vision
source install/setup.bash
```

## 1. 启动 RGB-D 相机

当前 RealSense 启动命令：

```bash
ros2 launch realsense2_camera rs_launch.py \
  rgb_camera.profile:=640x480x30 \
  depth_module.profile:=848x480x30 \
  enable_color:=true \
  enable_depth:=true \
  align_depth.enable:=true
```

可选：检查相机话题：

```bash
ros2 topic list | grep camera
```

检测节点默认使用的话题是：

```text
/camera/camera/color/image_raw
/camera/camera/aligned_depth_to_color/image_raw
/camera/camera/color/camera_info
```

如果实际相机话题不同，在启动检测节点时用参数覆盖。

## 2. 可选：HSV 调参

调红色：

```bash
ros2 launch rgbd_block_shape_vision hsv_tuner.launch.py target_color:=red
```

调绿色：

```bash
ros2 launch rgbd_block_shape_vision hsv_tuner.launch.py target_color:=green
```

在 OpenCV 窗口里按 `s` 保存阈值。

## 3. 只启动检测

启动检测，并把检测结果转换到 `world` 坐标系：

```bash
ros2 launch rgbd_block_shape_vision rgbd_block_shape_detector.launch.py \
  target_frame:=world
```

如果需要覆盖相机话题：

```bash
ros2 launch rgbd_block_shape_vision rgbd_block_shape_detector.launch.py \
  target_frame:=world \
  color_image_topic:=/camera/color/image_raw \
  aligned_depth_topic:=/camera/aligned_depth_to_color/image_raw \
  camera_info_topic:=/camera/color/camera_info
```

检查检测 JSON：

```bash
ros2 topic echo --once /rgbd_block_shape_vision/detections
```

## 4. 手动 MoveIt 点动模式

这个模式不使用抓取策略节点。

注意：此时 `moveit_target_planner` 必须订阅抓取位姿节点输出的话题，不是策略节点话题。

终端 A：启动检测和抓取位姿生成：

```bash
ros2 launch rgbd_block_shape_vision rgbd_block_grasp_pipeline.launch.py \
  target_frame:=world
```

如果检测已经启动，只启动抓取位姿节点：

```bash
ros2 launch rgbd_block_shape_vision rgbd_block_grasp_pose.launch.py
```

终端 B：启动 MoveIt planner，订阅预抓取位姿：

```bash
ros2 launch jaka_vision_bridge moveit_target_planner.launch.py \
  target_topic:=/rgbd_block_shape_vision/tcp_pre_grasp_pose \
  expected_frame:=world \
  prefer_current_state_ik:=true \
  fallback_to_pose_target:=true \
  reject_large_joint_motion:=false
```

等待 planner 终端出现类似：

```text
Cached visual target at (...)
```

然后手动规划：

```bash
ros2 service call /moveit_target_planner/plan_latest_target std_srvs/srv/Trigger {}
```

执行最近一次成功规划：

```bash
ros2 service call /moveit_target_planner/execute_last_plan std_srvs/srv/Trigger {}
```

如果服务返回：

```text
No visual target has been received yet
```

说明 planner 还没有收到目标位姿。先检查话题是否有消息：

```bash
ros2 topic echo --once /rgbd_block_shape_vision/tcp_pre_grasp_pose
```

同时确认 MoveIt planner 启动时使用的是：

```text
target_topic:=/rgbd_block_shape_vision/tcp_pre_grasp_pose
```

## 5. 策略节点安全预抓取模式

这个模式用于当前无夹爪演示。

默认策略是：

```text
id=1: pre_grasp -> 停 1 秒 -> 示教放置点 -> 停 1 秒
id=2: pre_grasp -> 停 1 秒 -> 示教放置点 -> 停 1 秒
...
```

默认不会下探到真实 `grasp` 点。

默认 `pre_grasp` 姿态会按当前物体的抓取姿态生成，夹爪方向应当和该物体方向对齐。

终端 A：启动检测：

```bash
ros2 launch rgbd_block_shape_vision rgbd_block_shape_detector.launch.py \
  target_frame:=world
```

终端 B：启动 MoveIt planner，订阅策略节点目标话题：

```bash
ros2 launch jaka_vision_bridge moveit_target_planner.launch.py \
  target_topic:=/rgbd_block_shape_vision/strategy_target_pose \
  expected_frame:=world \
  prefer_current_state_ik:=true \
  fallback_to_pose_target:=true \
  reject_large_joint_motion:=false
```

终端 C：启动策略节点：

```bash
ros2 launch rgbd_block_shape_vision rgbd_block_pick_place_strategy.launch.py
```

如果 `pre_grasp` 点太近，启动策略节点时加大距离：

```bash
ros2 launch rgbd_block_shape_vision rgbd_block_pick_place_strategy.launch.py \
  pre_grasp_distance:=0.12
```

手动示教机器人到你想要的放置点，然后保存当前 `Link_6` 位姿：

```bash
ros2 service call /rgbd_block_shape_vision/save_place_pose std_srvs/srv/Trigger {}
```

开始执行当前检测快照：

```bash
ros2 service call /rgbd_block_shape_vision/start_pick_place_sequence std_srvs/srv/Trigger {}
```

停止正在运行的策略：

```bash
ros2 service call /rgbd_block_shape_vision/stop_pick_place_sequence std_srvs/srv/Trigger {}
```

正常策略日志大概是：

```text
Sequence targets: id=1, id=2
Prepared id=1 steps=pre_grasp -> place
Planning id=1 step=pre_grasp target=(...)
Arrived: id=1 step=pre_grasp target=(...)
Dwell done: id=1 step=pre_grasp
Planning id=1 step=place target=(...)
Dwell done: id=1 step=place
Finished id=1, moving to next target.
Prepared id=2 steps=pre_grasp -> place
```

## 6. 两种 target_topic 不要混用

手动 MoveIt 点动模式使用：

```text
/rgbd_block_shape_vision/tcp_pre_grasp_pose
```

策略节点自动流程使用：

```text
/rgbd_block_shape_vision/strategy_target_pose
```

这个服务：

```bash
ros2 service call /moveit_target_planner/plan_latest_target std_srvs/srv/Trigger {}
```

只会规划 `moveit_target_planner` 最近收到的 `PoseStamped`。

它不会自己生成目标点。

## 7. 常见问题

### `No visual target has been received yet`

说明 `moveit_target_planner` 没有从当前配置的 `target_topic` 收到任何目标位姿。

根据当前模式检查对应话题：

```bash
ros2 topic echo --once /rgbd_block_shape_vision/tcp_pre_grasp_pose
ros2 topic echo --once /rgbd_block_shape_vision/strategy_target_pose
```

如果你是手动点动模式，planner 应该订阅：

```text
/rgbd_block_shape_vision/tcp_pre_grasp_pose
```

如果你是策略节点模式，planner 应该订阅：

```text
/rgbd_block_shape_vision/strategy_target_pose
```

### 策略节点提示 strategy target 没有订阅者

重新启动 MoveIt planner，并确认参数是：

```bash
target_topic:=/rgbd_block_shape_vision/strategy_target_pose
```

### 第一个物体能到，第二个物体 IK 失败

看 MoveIt planner 日志里的失败目标位置。

如果看到类似：

```text
horizontal_radius=0.770
```

说明目标点离机器人基座比较远，已经接近当前可达工作空间边缘，或者姿态约束太强。

可以先尝试加大预抓取距离：

```bash
pre_grasp_distance:=0.12
```

如果仍然失败，把物体摆得离机器人更近一点，或者后续再给策略节点加“向机器人内侧偏移的安全预抓取点”。
