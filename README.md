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

选用包含相关功能的基础配置。JSON 中的 `status`、`formula` 和 `planned_randomization` 等文字也记录历史设计意图。奖励整形的折扣在 `reward.potential.gamma`，PPO 的回报折扣在 `ppo.gamma`。对比实验可将两者设为相同值。C5 的余弦学习率周期使用 `ppo.initial_max_iterations`，可以另用 `--iterations` 缩短本次运行。

## 启动、观察与评测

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

## 仓库内容

- `grasping/` 包含环境、控制、物体采样、策略网络与奖励计算。
- `configs/` 保存各代完整预设，`configs/experiments/` 保存只列出差异的派生实验。
- `scripts/` 提供训练、物体验证、评测、WebRTC 演示和场景生成入口。
- `assets/` 保存可迁移场景、模型、纹理和外部资源来源。重新生成房间用 `run-tabletop.sh`，需要上述达妙源文件。
- `tests/` 的回归测试可用 `.venv-sim62/bin/python -m unittest discover -s tests` 运行。

Git 忽略训练日志、检查点、虚拟环境、外部仓库、原始 YCB 文件和可重建的 YCB 模型。实验之间需要共享模型时，单独提供检查点及同目录的运行配置。
