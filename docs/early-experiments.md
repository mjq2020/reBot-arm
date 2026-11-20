# 早期实验与操作记录

以下记录对应原实验主机和当时的运行状态。文中的日志、检查点和服务地址由各次运行在本地生成。新实验请使用[仓库入口](../README.md)。

使用 Isaac Sim 6.2 和 Isaac Lab，为 reBot B601-DM 机械臂与腕部 reCamera 2002 HQ PoE 开发桌面抓取策略，最终目标是在相机设备上部署小模型。模型负责抓起物体，固定程序负责移到桌外释放并返回观察位，循环清理桌面。

**接手项目请先阅读 [抓取训练方案](../GRASPING_PLAN.md)。** 文档包含已确定的需求、两条核心路线、对照实验、训练阶段、评测标准、当前验证范围和下一步任务。

当前默认实验 C5 从随机权重学习整桌清空，C4 两帧和四帧训练已于 2026-11-19 停止。每次抓稳后物理搬运、释放到桌外接收箱并回到观察位，保留同桌剩余物体。训练首轮即可遇到 1–8 件和工作区边缘物体。[C5 配置](../configs/grasping_v5.json) · [整桌环境](../grasping/table.py)

物体库共 **72 个几何模型**，其中 **60 个用于训练、12 个留出测试**。每个训练环境在重置时独立重新抽取身份、颜色、粗糙度、XY 和朝向。C3、C4 的历史课程从单物体开始，最早在第 500/1000/1500 次 PPO 更新后将数量上限增至 2/4/8；还需本卡最近抓取成功率达到 70%，并在上次升级后积累至少 500 次尝试。升级后数量在 1 至当前上限间均匀随机，未达标不会仅因时间推移而增加难度。72 个几何身份包含 12 个带纹理 YCB 和 60 个程序生成变体；颜色副本不计数，程序生成留出集仍属于同类形状的新尺寸，不代表实物泛化。

机械臂使用已确认的高位观察姿态：TCP 距桌面约 **32 cm**，腕部相机安装倾角 24°，C5 使用四帧 160×90 RGB。采用分段手指碰撞、真实刚体接触；不在抓取中吸附或瞬移物体。有效抓取参考来自各凸碰撞部件内部，避免香蕉等弯曲物体的整体中心落在空处。成功要求同一物体双指接触、抬高至少 5 cm、无外部支撑并稳定保持 1 s。

历史 C3、C4 的 PPO 回合是**随机桌面中的一次抓取尝试**，结束后重新抽取场景；它不统计整桌清空成功率。执行系统仍按“抓取 → 固定搬运到桌外 → 返回观察位 → 抓下一件”工作，并保留剩余物体。新库已接入连续清桌演示。大量随机桌面的完整清空率、留出物体和真实设备表现仍待评测。训练前四类物体（香蕉、瓶子、长方体、圆柱）通过脚本物理抓取；另通过 500 组八物体无初始重叠布局检查，以及 4 环境 × 1–8 件物体的重置、停放和悬空不误报检查。这些是环境诊断，不能当作学习策略成功率。

已确认旧手指的整指凸包会向夹持区域伸出约 3.6–8 mm，造成可见间隙。候选场景改用分段碰撞模型；旧训练与评测成绩仅属于旧碰撞模型。日常物体使用 [NVIDIA 官方示例中的 YCB 资产](https://docs.isaacsim.omniverse.nvidia.com/latest/replicator_tutorials/tutorial_replicator_object_based_sdg.html)，本地来源与校验值见 `assets/ycb/source.json`。新库仅四类代表物体完成上述物理诊断，完整库和策略泛化仍需独立评测。

当前已实现 Isaac Lab 单物体 RGB 抓取环境、小型视觉策略和 PPO 训练。首轮正式训练已完成，检查点为 `logs/grasping/20261117T091729Z/model_575.pt`。新随机种子、确定性策略的独立单方块评测完成 256 回合，成功 255 次（99.61%），见 [评测结果](../logs/grasping/eval-575-seed20261117/evaluation.json)。该结果只覆盖训练分布中的单个方块，不代表任意物体或整张桌面的清理能力。

首轮正式实验为 `C1_RGB_single_cube`：腕部 RGB 两帧（160×90）加机器人状态，约 23 万参数的 actor；物体真值只进入 critic、奖励和验证脚本。经性能测试，显卡 5、7 从各 16 个环境扩展为各 **64 个环境，总计 128 个**。训练以独立后台进程运行，SSH 断开后继续；本轮已正常结束。

本轮从原实验的 `model_100.pt` 续训，保留此前 206,848 条样本对应的模型与优化器状态，完成追加 475 次更新，每 25 次保存，总计 4,098,048 条样本。每次全局采样量由 2048 增至 8192；每卡每轮 PPO 的小批次数由 4 增至 16，单个小批次仍为 256。更新序号不能直接用于比较优化前后的训练量；查看 `cumulative_transitions`。初始正式运行约 165 样本/秒，优化后约 640 样本/秒，约 3.9 倍。

优化启用 Fabric、缓存控制常量与索引、使用无需逐次 CPU 同步检查的阻尼 IK 求解。物理仍为 120 Hz，策略和相机观测为 10 Hz，RGB 分辨率与成功标准保留。当前 Lab 相机在读取时触发渲染，不能把原 `render_hz=30` 当成实际生成了三倍 RGB 图像。优化版 64/64 环境通过了脚本物理抓取验证。完整短测数据见 [性能对照](../logs/grasping/performance-comparison.json)。

读取当前训练状态和日志：

```bash
python3 scripts/grasping_status.py
tail -f logs/grasping/latest/train.log
```

历史 C3 实验的 TensorBoard 已在服务器 `127.0.0.1:6007` 后台启动，服务记录位于 `logs/grasping/20261117T145310Z/tensorboard/`。在客户端电脑建立 SSH 转发并保持终端打开：

```bash
ssh -N -L 16007:127.0.0.1:6007 USER@SIM_HOST
```

然后在客户端浏览器打开 `http://127.0.0.1:16007`。如果平时使用其他 SSH 地址或端口，沿用原来的连接参数。重点查看 `Episode/success_rate`（训练回合成功率）、`Train/mean_reward`（平均回报）、`Grasp/tcp_object_distance_m`（接近目标的距离）、`Grasp/lift_m`（抬升高度）和 `Perf/total_fps`（全局采样速度）。曲线按 PPO 更新记录；当前每次更新包含 8192 条样本。成功率曲线来自 rank 0 的训练环境，不能代替独立评测；完整双卡计数见状态脚本。

当前 C3 清桌演示使用第 2400 轮检查点，在 GPU 2 后台循环运行。客户端连接 `SIM_HOST`，信令端口 TCP 49100，视频端口 UDP 47998。第一桌 3 件，此后随机 1–8 件；物体落入桌外接收盒才计为移除，放置后机械臂返回观察位。每桌的物体身份、抓取重试、搬运异常和结果见 [本次演示记录](../logs/webrtc/household-clear-20261118T072318Z/events.jsonl)。

历史 C1 WebRTC 曾接入学习策略的连续清桌测试，旧客户端地址为 `SIM_HOST`（信令 TCP 49100、视频 UDP 47998）。显示桌面全景、模型实际收到的 160×90 RGB 和当前阶段。三个同尺寸红色方块放在原训练局部工作区域内；模型负责接近、夹持、抬升，固定程序负责搬到左侧接收盘、释放、返回。每次抓取后保留剩余物体，整轮结束后才重置布局并循环。`logs/webrtc/grasp-demo-20261117-05/launch.json` 记录旧服务（已退出）；`logs/webrtc/latest` 指向最近启动的 C3 清桌演示，TensorBoard 已切换到 C3。

完整三方块串流循环已在 [演示验证结果](../logs/webrtc/grasp-demo-20261117-04/demo-results.json) 中验证。单物体策略在多物体场景仍可能抓空、推移物体或重试；这不是随机多物体或全桌面泛化的成功率。连续三次抓取失败显示 `cycle_incomplete`，成功移除全部物体才显示 `table_cleared`。

独立运行清桌测试（默认不启动串流；加 `--stream --realtime --cycles 0` 可循环展示）：

```bash
./run-grasping-demo.sh --checkpoint logs/grasping/20261117T091729Z/model_575.pt \
  --objects 3 --cycles 1 --outdir logs/grasping/new-clearing-test
```

运行目录中的 `launch.json` 记录 PID、进程组、GPU UUID 和完整命令；`resolved-config.json` 记录实际参数（覆盖基础 JSON 中的初始默认值）；`rank_*/progress.json` 记录迭代、本次/累计样本数、损失、成功次数和参数校验值；`model_*.pt` 为检查点，`events.out.tfevents.*` 可由 TensorBoard 读取。`source/` 保存启动时的项目代码与配置，`rank_*/training_scene.usda` 保存实际场景副本。

正式 C5 训练按下列命令创建新的时间戳目录。每张卡默认 64 个环境。

```bash
# C5 后台双卡训练，从头初始化，3500 次 PPO 更新
python3 scripts/start_grasping_training.py --config configs/grasping_v5.json --num-envs 64

# 双环境物理回归，一桌依次抓两件，另一桌用尽三次尝试
./run-grasping.sh --config configs/grasping_v5.json --mode validate-clear \
  --fabric --fast-control --render-hz 10 --outdir logs/grasping/new-table-validation

# 单卡物理抓取验证，默认 GPU 5；可用 ISAAC_GPU 指定其他 GPU UUID
./run-grasping.sh --config configs/grasping_v3.json --mode validate --num-envs 4 \
  --validation-ids banana,bottle,proc_cuboid_00,proc_cylinder_00 \
  --fabric --fast-control --render-hz 10 --outdir logs/grasping/new-validation

# 历史 C1 单方块策略的独立评测，不更新模型参数
./run-grasping.sh --config configs/grasping_v1.json --mode evaluate --num-envs 32 --eval-episodes 256 --seed 20261117 \
  --fabric --fast-control --render-hz 10 \
  --resume logs/grasping/20261117T091729Z/model_575.pt --outdir logs/grasping/new-evaluation

# 优化配置的独立吞吐测试
./run-grasping.sh --config configs/grasping_v3.json --mode benchmark --num-envs 64 --fabric --render-hz 10 --fast-control \
  --outdir logs/grasping/new-benchmark
```

双卡入口可通过 `ISAAC_GPUS=UUID1,UUID2` 改用其他卡。每个进程的物理、RGB 渲染和模型计算使用对应 GPU，PPO 同步梯度更新同一个策略。新训练入口支持在指定实验目录创建 `STOP` 文件：完成当前更新后同步保存检查点并退出。重启应使用新实验目录并传 `--resume`，避免旧 STOP 文件再次触发退出。

C1 训练只覆盖随机位置的单个 3 cm、40 g 方块，起点 TCP 在桌面上方约 19 cm；关节驱动、接触模型和相机仍未做实机标定，自碰撞关闭。C3、C4 的训练回合在单次抓取后重置。C5 将完整清桌纳入训练。C5 策略性能、A/B 深度路线、安装扰动与 sim-to-real 仍待评测。

- [场景启动脚本](run-tabletop.sh)与[场景实现](../scripts/tabletop_room.py)
- [相机配置](../assets/recamera_hq_poe/config.json)与[相机实现](../scripts/recamera_hq_poe.py)
- [Isaac Lab 环境入口](run-lab.sh)
- [当前 C5 训练配置](../configs/grasping_v5.json) · [C3 配置](../configs/grasping_v3.json) · [C1 配置](../configs/grasping_v1.json)
- [训练环境](../grasping/env.py)、[场景副本生成](../grasping/scene.py)与[策略/PPO](../grasping/model.py)
- [并行物理抓取验证结果](../logs/grasping/physical-06/validation.json)
- [双卡参数同步验证结果](../logs/grasping/smoke-dual-01/verification.json)
- [最近训练记录](../logs/grasping/latest)
- [最近的 WebRTC 运行记录](../logs/webrtc/latest)

后续方案比较与清桌流程的任务边界见方案文档。
