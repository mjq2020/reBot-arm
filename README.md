# 达妙机械臂腕部 RGB 抓取

在 Isaac Sim 6.2 和 Isaac Lab 3.0 中训练 reBot B601-DM，使用夹爪后上方的 Seeed reCamera 2002 HQ PoE 获取 RGB 画面。C1 用单方块验证抓取，C3 在随机日常物体中训练单次抓取，C5 训练清空整桌。C5 的策略负责接近、闭爪、抬起并抓稳，固定程序负责搬运到桌外、释放和复位。端侧部署是后续目标。[训练方案](GRASPING_PLAN.md) · [早期实验记录](docs/early-experiments.md)

## 准备环境

下列命令从仓库根目录执行。本项目使用 Linux x86_64、Python 3.12、支持 RTX 渲染的 NVIDIA GPU，以及 CUDA 12.8 版 PyTorch。先安装 Git 和 uv，并确认 `nvidia-smi` 能识别用于训练的卡。

```bash
git clone --branch v3.0.0 --depth 1 https://github.com/isaac-sim/IsaacLab.git IsaacLab
git -C IsaacLab rev-parse HEAD   # e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4
uv venv --python 3.12 .venv-sim62
uv --native-tls pip install --python .venv-sim62/bin/python --no-deps --prerelease allow \
  --index-url https://pypi.org/simple \
  --extra-index-url https://pypi.nvidia.com \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  --index-strategy unsafe-best-match -r requirements-linux-cu128.lock
```

锁文件记录本项目实际使用的依赖版本，包括本地可编辑安装的 Isaac Lab 模块。原始依赖清单在 `requirements-sim62.in` 和 `requirements-lab30.in`。首次启动 Kit 可能需要联网补齐扩展。

C1 的房间、木桌、机械臂 USD 和腕部相机已随仓库提供。C2–C5 的分段手指碰撞还需要达妙网格，C3–C5 的日常物体还需要 YCB 文件。运行下列命令即可准备完整物体环境。

```bash
git clone https://github.com/Seeed-Projects/reBot-DevArm.git third-party/reBot-DevArm
git -C third-party/reBot-DevArm checkout 0a1b86898cfc2c7a8e21bac87cd3fa5bbd4da9ec
python3 scripts/fetch_ycb.py
.venv-sim62/bin/python scripts/prepare_grasp_objects.py
```

下载脚本会校验每个文件的 SHA-256，重跑时复用校验通过的文件。物体库共 72 个几何模型，60 个用于训练、12 个留出用于测试。机械臂转换源和许可证、相机资料、木材纹理和物体来源均保留在项目中。[机械臂源文件](https://github.com/Seeed-Projects/reBot-DevArm/tree/0a1b86898cfc2c7a8e21bac87cd3fa5bbd4da9ec/Rebot_Arm_description/DM) · [机械臂许可证](assets/tabletop_room/LICENSE-robot) · [相机](assets/recamera_hq_poe/source.json) · [木材](assets/materials/wood_table_worn/source.json) · [YCB](assets/ycb/source.json)

## 用同一基线做对照

C1 的基础配置使用原来的关节姿态，夹爪 TCP 高于桌面约 19 cm。`configs/experiments/c1_20cm.json` 继承 C1，只指定 20 cm 的起始高度。加载时用 URDF 求出保持 TCP 水平位置和腕部朝向的六个关节角。如果目标超出当前工作区或关节极限，启动前会提示。这两个配置使用当前仓库代码，早期 H/I 运行另有当时的代码和场景快照。

以下两条命令使用相同种子、PPO 参数和每卡环境数。显卡索引仅作示例，请换成自己可用的卡。后台启动器为每次调用新建一个目录，并在终端输出其路径。

```bash
.venv-sim62/bin/python scripts/start_grasping_training.py --gpus 0,1 \
  --config configs/grasping_v1.json --seed 42 --num-envs 64 --mini-batches 16
.venv-sim62/bin/python scripts/start_grasping_training.py --gpus 4,5 \
  --config configs/experiments/c1_20cm.json --seed 42 --num-envs 64 --mini-batches 16
```

新实验可以在自己的 JSON 中用 `extends` 指向相对于该文件的父配置，字典逐层合并，数组整体替换。临时调参可重复传入 `--set 字段路径=JSON值`。配置文件、`--set`、同名专用参数按此顺序生效。用 `--print-config` 可在启动仿真前检查实际配置、随机种子和本次更新次数。

```bash
.venv-sim62/bin/python scripts/start_grasping_training.py --print-config \
  --config configs/grasping_v1.json \
  --set implementation.start_height_above_table_m=0.20 \
  --set reward.stable_grasp_terminal=12 --set ppo.learning_rate=0.0002 \
  --set 'ppo.schedule="adaptive"'
```

| 想对照的变量 | 实际使用的配置或参数 |
| --- | --- |
| C1 起始高度和物体分布 | `implementation.start_height_above_table_m`（米）、`object_xy_randomization_half_range_m`、`object_size_xyz_m`、`object_mass_kg`，后三项也在 `implementation` 下 |
| 奖励与惩罚 | C1 的 `reward.stable_grasp_terminal`，C5 的 `reward.stable_grasp`、`confirmed_deposit`、`full_table_clear`，以及两者的 `reward.time_cost_per_s`、`reward.potential.reach_weight` 等 |
| 抓稳判定 | `success.lift_height_m`、`hold_duration_s`、`minimum_normal_contact_force_per_finger_n`，均位于 `success` 下 |
| 训练强度 | `ppo.learning_rate`、`ppo.schedule`、`ppo.num_steps_per_env`、`ppo.num_learning_epochs`、`--num-envs`（每张卡）、`--mini-batches`（每卡每轮）、`--iterations`（本次 PPO 更新次数） |
| 视觉与模型 | `observation.image_history_policy_steps`，有 `image_history_offsets` 时同步修改，偏移从最旧到当前帧并以 0 结尾。图像宽高在 `observation.training_image_size_wh`。CNN 通道数和全连接层宽度在 `model.conv_channels`、`actor_hidden_dims`、`critic_hidden_dims` |
| 整桌难度与随机化 | `household_training.count_curriculum_policy_steps` 是“策略步数、数量上限”对，晋级阈值在同节的 `promotion_success_rate` 和 `promotion_min_episodes`。物体朝向用同节的 `object_yaw_limits_rad`（弧度上下限），边缘采样用 `table_training.edge_table_probability`、`edge_band_fraction`，相机和动力学扰动见含 `household_training.domain_randomization` 的预设 |

选用包含相关功能的基础配置。JSON 中的 `status`、`formula` 和 `planned_randomization` 等文字也记录历史设计意图。奖励整形的折扣在 `reward.potential.gamma`，PPO 的回报折扣在 `ppo.gamma`。对比实验可将两者设为相同值。

### 固定学习率曲线

各抓取任务都可以用 `ppo.schedule` 选择调度方式。`fixed` 全程使用 `ppo.learning_rate`，`cosine` 按全局 PPO 更新轮次从 `ppo.learning_rate` 平滑降至 `ppo.min_learning_rate`，`adaptive` 按策略的 KL 散度调整。余弦周期由 `ppo.initial_max_iterations` 决定，超过周期后保持下限。`--iterations` 指定本次进程运行多少轮。`--resume` 从检查点的下一轮继续，`--init-weights` 开启的新实验从第 0 轮计数。

单方块对照预设 `configs/experiments/c1_cosine.json` 在第 0 轮使用 `2e-4`，第 575 轮达到 `1e-5`。多卡的每个 minibatch 都使用该轮相同的学习率。比较两阶段实验时，两次启动都选同一个预设，并保持周期和端点一致。可以在两次运行的 TensorBoard 中叠加 `Loss/learning_rate` 核对实际曲线。这个预设用于检验固定曲线的抓取效果。原始 C1 成功率对应的是自适应调度。

单阶段预设 `configs/experiments/c1_cosine_64env.json` 从第 0 轮起每卡使用 64 个环境。两张卡每轮共采样 8,192 步，学习率在 576 轮内从 `1.5e-4` 降到 `1e-5`，每 25 轮保存一次检查点并继续训练。

四帧抓取预设 `configs/experiments/c1_cosine_64env_wide_4frame_segmented.json` 使用 `1.3e-4` 余弦峰值。它分别为指尖、中段、后段、滑座、限位件和齿条建立碰撞体，以保留夹指内侧的实际空隙。训练、评测和演示应使用同一份配置；复用旧场景快照时，需要同时更新其中的手指碰撞几何。

单方块随机颜色预设 `configs/experiments/c1_cosine_64env_wide_4frame_segmented_color.json` 在每次重置时为同一个 3 厘米方块抽取新颜色。色相覆盖整圈，饱和度和明度范围由 `implementation.cube_color_randomization` 配置。方块位置和朝向沿用基线范围，每个水平方向偏移最多 5 厘米，绕竖直轴偏转最多 0.25 弧度。

长方体预设 `configs/experiments/c1_cosine_64env_wide_4frame_segmented_rect_view.json` 每回合放一件 52 × 26 × 30 毫米的随机颜色物体。`implementation.camera_visible_spawn` 按复位时腕部相机的内外参投影八个角，要求在训练图像四边各留至少 5 像素。30% 的摆位使物体外缘落在任一画边向内 15% 的带内，70% 位于更靠里的区域。采样范围还受机械臂可达区限制，当前安装姿态主要覆盖画面上边带。

长方体迁移预设 `configs/experiments/c1_segmented_rect_view_sim2real.json` 在同一抓取任务上启用 `implementation.sim_to_real`。每个环境代表一次安装，相机各轴安装误差在 ±2°、±2 毫米内，工具中心点标定偏差在各轴 ±1 毫米内。40 克物体的质量和表面摩擦各浮动 ±8%。每次重置会抽取关节初始偏差、机械臂驱动增益、桌面与墙面色调、曝光及通道增益，并按该环境相机和本次复位姿态重新检查完整入镜。20% 的回合让整组四帧图像相对当前关节状态晚一个控制周期（100 毫秒）。新回合的图像历史用当前首帧填充。以上范围是可调整的初始工程估计。

空桌预设 `configs/experiments/c1_rect_sim2real_visible_or_hold.json` 继承上述随机化。每次复位按 70%、15%、15% 抽取可见单块、空桌、桌上单块完全出画三种情况。`implementation.visibility_control` 控制采样比例、可见像素阈值、等待时长和各项惩罚，可用 `--set` 覆盖。策略仍读取四帧 RGB 与本体状态，第六个输出 `enable_motion` 大于阈值时才执行前五个运动指令，其他时候保持整组关节和夹爪位置。部署控制器也需实现这一保持动作。训练用与输入图像延迟对齐的腕部语义掩码统计可见像素；已经在可见时建立的双指抓持可在遮挡期间继续提起。

在不可见的控制步，每次错误启动扣 0.15，按实测移动幅度另扣最多 0.08。目标可见时选择等待，每步另扣 0.025。碰撞和掉落仍有终止惩罚。空桌和视野外默认各观察 5 秒。TensorBoard 的 `Visibility/visible_grasp_rate` 统计可见起始回合的抓稳率，`Visibility/{empty,offscreen}_false_start_rate` 统计对应回合中至少出现一次盲启动的比例，`mean_peak_tcp_drift_mm` 记录各回合最大末端位移的均值。可用训练入口的 `--mode check-visibility --num-envs 12` 检验三类摆位、保持指令和误启动惩罚。

多物体种类预设 `configs/experiments/c1_cosine_64env_wide_4frame_segmented_ycb.json` 沿用四帧分段夹爪训练。每回合从 `assets/grasp_objects/c1_segmented_library.json` 抽取一件物体，随机化摆位、朝向、颜色和粗糙度。清单记录了各资产的仿真尺寸、缩放和质量。每种入选物体均通过两组种子共八个摆位的脚本抓取测试。复测时可在 `--mode validate` 下传入 `--validation-ids` 和 `--validation-random-layout`，环境数设为物体种数的整数倍。

随机桌面预设 `configs/experiments/c1_visible_or_hold_tabletops.json` 继承空桌任务。每个环境在复位时独立抽取一次视觉材质，原蜂蜜色木桌占 25%，胡桃木、胶合板、水磨石、象牙白层压板和石墨灰层压板各占 15%。三种新增贴图材质使用各自的颜色和粗糙度图，每回合还抽取纹理方向、偏移及缩放。接触物理沿用上一组。可用 `--set implementation.tabletop_appearance.weights.plywood=0` 关闭某种材质，其余权重自动归一化。训练入口的 `--mode check-tabletops` 会保存同一腕部视角下的材质对照图；确定性评估的 `evaluation.json` 中，`per_tabletop` 按桌面列出可见目标抓稳率、空桌与视野外误启动率及其样本数。[贴图来源与许可证](assets/materials/american_walnut_veneer/source.json)

增强误差预设 `configs/experiments/c1_visible_or_hold_tabletops_sim2real_plus.json` 继承六种随机桌面和空桌等待任务。相机各轴安装位置和角度分别在 ±3 毫米和 ±3° 内抽样，工具中心点标定偏差为各轴 ±1.5 毫米。每个控制步的平移指令抖动为各轴 ±0.3 毫米。回合级曝光增益浮动 ±9%，8 位 RGB 的像素噪声标准差为 1.5。25% 的回合将观测延迟一个 100 毫秒控制周期。这组范围用于检验策略对误差的耐受性，实机标定后可以通过 `implementation.sim_to_real` 覆盖具体数值。

中等误差预设 `configs/experiments/c1_visible_or_hold_tabletops_sim2real_moderate.json` 将相机安装偏差设为各轴 ±5 毫米、±4°，工具中心点偏差设为各轴 ±2 毫米，曝光浮动 ±12%。四帧图像相对当前关节状态延迟 0、100、200 毫秒的回合比例分别为 70%、25%、5%。该预设沿用压力测试组的摆位规则，可直接对比两组的抓稳率、空桌误启动率和视野外误启动率。

中等误差下的双倍策略预设 `configs/experiments/c1_visible_or_hold_tabletops_sim2real_moderate_actor2x.json` 加宽视觉卷积、视觉特征向量和动作网络。六动作策略有 1,740,348 个参数，对照组有 870,228 个。两组价值网络均有 44,801 个参数。使用 `--init-weights` 指定同一份六动作小模型检查点时，训练入口读取旁边的 `resolved-config.json`，将已学权重嵌入大网络。新增神经元独立初始化，接入原输出的权重从零开始学习。

320×320 实验沿用双倍策略的完整 Actor 和 Critic 权重。相机以 576×324 渲染原 16:9 视野，将整幅 RGB 按面积重采样到 320×320。实机预处理需使用相同的全图缩放。完整入镜的边距与可见像素阈值按渲染分辨率换算。`c1_actor2x_320_100ms.json` 和 `c1_actor2x_320_300ms.json` 的四帧分别覆盖 300 和 900 毫秒，`observation.image_history_offsets` 按从旧到新填写控制步龄。控制周期均为 100 毫秒，原回合级图像延迟叠加在整组帧上。

224×126 预设以腕部相机原来的 16:9 比例直接渲染并送入策略。每帧 28,224 像素，是 160×90 的 1.96 倍。`c1_actor2x_224x126_100ms.json` 与 `c1_actor2x_224x126_300ms.json` 共用双倍策略、四帧输入和中等误差设置，仅相邻帧间隔不同。入镜边距和可见像素阈值按新分辨率换算。

## 启动、观察与评测

压力测试预设 `configs/experiments/c1_visible_or_hold_tabletops_stress.json` 使用随机桌面策略的六维动作。相机三个局部旋转角独立采样到 ±15°，安装平移各轴到 ±20 毫米，TCP 标定各轴到 ±6 毫米。关节复位偏差为 ±1.5°，指令平移抖动为各轴 ±1.5 毫米，驱动刚度和阻尼各浮动 ±30%。四帧 RGB 整体落后关节读数 0、1、2、3 步的概率分别为 40%、25%、20%、15%。配置项 `transfer_stress.rgb_delay_probabilities` 的下标就是延迟步数，每步 100 毫秒。可见性奖励跟随对应图像的时刻。

测试相机单轴偏转时，将 `sim_to_real.camera_rotation_deg` 设为零，再设置 `transfer_stress.camera_local_x_probe_deg`，偶数和奇数环境分别使用负、正偏角。场景仍要求可抓目标完整入镜。原摆位区域内采不到首选边带时，先接受该区域内其他完整入镜的位置；若仍采不到完整目标，生成视野外等待样本，并在评估文件的 `requested_visible_without_full_view` 中计数。`requested_visible_grasp_rate` 将这些情况也计入原计划抓取回合的分母。`per_installation` 保留各安装姿态的采样值和结果，可分别分析正负偏角。

```bash
# 前台验证单方块环境和腕部 RGB，输出初始及稳定后的画面
ISAAC_GPU=0 ./run-grasping.sh --mode inspect --num-envs 2 \
  --config configs/grasping_v1.json --outdir logs/inspect/c1

# 用逐步增加物体数量的 C5 预设做一组新的双卡整桌实验
.venv-sim62/bin/python scripts/start_grasping_training.py --gpus 0,1 \
  --config configs/grasping_v5_c1_reward_c1lr.json --seed 42 \
  --set table_training.edge_table_probability=0.4

python3 scripts/grasping_status.py
.venv-sim62/bin/tensorboard --logdir logs/grasping --host 127.0.0.1 --port 6007
```

SSH 客户端可用 `ssh -N -L 16007:127.0.0.1:6007 USER@SIM_HOST` 后打开 `http://127.0.0.1:16007`。后台运行默认在 `logs/grasping/<时间戳>/` 写入 `train.log`、TensorBoard 曲线、检查点、代码快照、`input-config.json` 和含实际 runner 参数的 `resolved-config.json`。C1 的成功率按抓稳单件统计，C5 另统计完成整桌的比例。比较不同并行规模时按采样步数对齐。用 `--outdir` 可自定新目录，`--no-update-latest` 可保留当前的 `latest` 指针。

```bash
# 将 RUN 和 CHECKPOINT 换成本次实验实际路径
RUN=logs/grasping/your-run
CHECKPOINT="$RUN/model_100.pt"
ISAAC_GPU=0 ./run-grasping.sh --mode evaluate --config "$RUN/input-config.json" \
  --resume "$CHECKPOINT" --eval-episodes 256 --seed 43 --outdir "$RUN/eval-seed43"
ISAAC_GPU=0 ./run-grasping-demo.sh --stream --realtime --server-ip SIM_HOST_IP \
  --checkpoint "$CHECKPOINT" --outdir logs/webrtc/your-demo
```

从头训练可选择随机初始化的预设并省略检查点。续训使用 `--resume` 指向旧检查点，并新建输出目录；迁移可用 `--init-weights` 初始化兼容的网络，重新建立优化器。前台单卡和多卡入口分别为 `run-grasping.sh`、`run-grasping-multigpu.sh`，后者用 `ISAAC_GPUS=0,1` 选择显卡。两者也接受调度器的 `CUDA_VISIBLE_DEVICES`。通过 `touch "$RUN/STOP"` 请求在下一个完整 PPO 更新后保存并停止训练。

SG2002 真机腕部策略的 10 Hz 流式控制、只读测试命令和近距离失焦训练参数见[真机控制与近焦增强](docs/wrist-servo.md)。

## 仓库内容

- `grasping/` 包含环境、控制、物体采样、策略网络与奖励计算。
- `configs/` 保存各代完整预设，`configs/experiments/` 保存只列出差异的派生实验。
- `scripts/` 提供训练、物体验证、评测、WebRTC 演示和场景生成入口。
- `assets/` 保存可迁移场景、模型、纹理和外部资源来源。重新生成房间用 `run-tabletop.sh`，需要上述达妙源文件。
- `tests/` 的回归测试可用 `.venv-sim62/bin/python -m unittest discover -s tests` 运行。

Git 忽略训练日志、检查点、虚拟环境、外部仓库、原始 YCB 文件和可重建的 YCB 模型。实验之间需要共享模型时，单独提供检查点及同目录的运行配置。
