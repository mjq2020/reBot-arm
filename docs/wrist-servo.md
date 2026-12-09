# SG2002 腕部相机抓取

## 运动中更新目标

上位机运行 `deployment/sg2002/wrist_servo.py`，reCamera 本地采集图像并在 TPU 运行策略。当前 V8 策略每 100 ms 结合关节反馈、上一步动作和四帧 RGB 做一次决策。相邻输入帧的目标间隔是 300 ms。上位机通过 Seeed SDK 以 50 Hz 插值发送七个电机的位置目标，策略可以在运动途中替换目标。

相机按采集时间戳选择四帧。如果视频只有 7 fps，两次决策可能使用相同图像，策略仍使用最新关节反馈重新推理。缺帧或输入超过 `--max-age-ms` 时保持位置，持续 400 ms 没有有效决策则结束本轮。JSONL 逐步记录四帧时间、图像年龄、策略输出、实测关节和下发目标。图像年龄从采集时刻开始计算。

### 在当前设备上运行

上位机依赖仓库训练虚拟环境及 [rebot-companion](https://github.com/Seeed-Solution/rebot-companion/tree/52fcf4fa02123ec777c1f7fa14308f0821ffe9ea)。首次配置上位机时可运行：

```bash
uv pip install --python .venv-sim62/bin/python 'rebot-companion @ git+https://github.com/Seeed-Solution/rebot-companion.git@52fcf4fa02123ec777c1f7fa14308f0821ffe9ea'
```

示例沿用本机到同一台 reCamera 的 29876 端口转发。如需新建转发，在独立终端运行 `ssh -NT -p 22022 -L 127.0.0.1:29876:127.0.0.1:8765 root@192.168.66.14`。以下命令只读相机与关节反馈，计算拟下发的动作；每次运行写入新文件。

```bash
mkdir -p logs/deployment
OPENBLAS_NUM_THREADS=1 .venv-sim62/bin/python deployment/sg2002/wrist_servo.py \
  --spec logs/grasping/20261123T083553Z_actor2x_v8_34cm_300ms/train/input-config.json \
  --arm-url http://127.0.0.1:29876 --board root@192.168.66.14 --ssh-port 22022 \
  --actor-dir /userdata/rebot-grasp/servo-v8.UyeEa7 \
  --model /userdata/rebot-grasp/v8-34cm-iter350-20261123T103118Z/wrist_v8.cvimodel \
  --steps 100 --log "logs/deployment/wrist-$(date -u +%Y%m%dT%H%M%SZ).jsonl"
```

另一台 SG2002 的 `--actor-dir` 需要包含本仓库的 `local_actor.py`、`local_camera.py`、`policy_observation.py`、`infer.py`、同版 SDK 的 `rebot/_ws.py`（存成 `_ws.py`）和由 `planar_rgb.c` 编译的板端 `libplanar_rgb.so`。模型同目录需有匹配的 `policy.json`。默认使用训练中的时序，即历史 RGB 配当前关节状态。做时序对照时可用 `--state-time image` 改为使用最新图像采集时的关节状态。

实际试抓需现场看护、机械臂已使能并保持训练观察位。将上述命令的 `--steps 100` 换为 `--execute --duration-s 240` 可观察四分钟，也可以指定其他时长。真机执行默认使用 240 秒。`--max-arm-observation-age-ms` 默认为 150 ms，按上位机最近一次收到 armd 状态包的时间计算。程序单独检查包内每个电机的反馈年龄。模型的时间进度按训练步数递增，达到 100% 后保持该值并继续决策。每次试抓可从日志区分因画面过期而保持位置、模型主动选择静止，以及模型请求运动三种情况。结束后可从 armd 的反馈确认机械臂实际姿态及使能状态。

## 真机夹爪限力和放回

使用 `--preclose-descent-mm` 时，模型发出抓取请求后会先保持夹爪张开并下降指定距离。交接后上位机按 10 Hz 从 armd 读取关节反馈、计算动作，SDK 以 50 Hz 插值发送目标。相机推理在交接时结束。下降与抬升使用起止速度和加速度为零的五次曲线生成竖直参考位置，沿途仍执行关节和工作空间检查。预下降连续 0.30 秒处于目标 1 mm 范围内才开始闭爪。

闭爪时每个控制步都在 `--log` 指定的 JSONL 中记录 J7 有符号反馈 `gripper_torque_nm`、实测开口 `jaw_opening_m`、目标开口 `jaw_target_m` 和接触估计 `contact_state`。程序依据夹爪标定换算闭合方向。在持续请求闭合时，闭合方向力矩达到 `--contact-torque-nm`（默认 0.32 N·m）至少 0.20 秒，或收到设备堵转反馈，即进入 `checking_contact` 并保持上一步已发出的夹爪目标。重复的反馈样本不累计时间。

保持目标后，连续 0.30 秒内开口与窗口起点相差不超过 0.25 mm、且闭合方向力矩持续达到保持阈值，记录 `contact_estimated` 并开始抬升。保持阈值取触发值的一半与设备 `holding_torque_nm` 的较大值。抬升期间沿用锁定的开口目标。若到达空爪闭合区，记录 `empty_close`。闭爪连续 1.3 秒没有可测进展、固定目标后开口越出预期行程 0.5 mm、或持续 0.30 秒失去负载，均记录 `contact_unconfirmed` 并停在原位。以上数值是 B601-DM 的工程初值。夹爪摩擦、卡滞和柔软物体都会影响估计，抓牢与否仍需用抬升时的实际物体运动来验证。

当前 B601-DM 的空爪张开记录中，J7 峰值达到 0.276 N·m。该机的 `gripper_policy.closing_guard` 使用以下配置。上位机和设备均读取同一配置，单次超过 0.23 N·m 时允许夹爪继续运动。部署后可从 `GET /api/v1/observation/schema` 核对 `limit_closing_on_torque` 是否为 `false`。旧配置省略该字段时继续使用原有的瞬时限矩。[armd 设备端补丁](../deployment/sg2002/armd-v1.4.0-gripper-guard.patch)

```json
{
  "limit_closing_on_torque": false,
  "trip_torque_nm": 0.23,
  "release_opening_m": 0.063
}
```

armd 仍通过电机过载反馈以及力矩、速度和持续时间检测堵转。确认闭爪方向堵转或反馈过期时，设备按实测位置限制继续闭合，允许反向张开。夹持中丢失控制权时，看门狗锁存故障并保持位置。显式收臂仍要求反馈新鲜、开口至少 63 mm 且 J7 绝对力矩低于 0.23 N·m。这里的力矩来自 J7 电机，指尖夹持力和机械允许载荷需要独立标定。

放回程序用关节反馈确认末端到达放置位置，再张爪，连续 250 ms 确认开口和低负载后才允许撤离。如果放置位置或张爪反馈无法确认，保留故障记录并停止流程。软件估算开口和电机力矩均不能独立证明物体已经由桌面支撑。

## 训练中模拟近处失焦

使用 `configs/experiments/c1_v8_224x126_300ms_near_focus.json` 可在 V8 的四帧策略上单独启用近焦增强。默认随机选取 50% 回合，在策略输入分辨率对距离相机成像平面 8 cm 以内的像素施加标准差为 1.2 像素的高斯模糊，8–18 cm 之间线性减弱模糊图的混合比例。每回合的镜头条件固定，单帧的模糊随物体接近而变化。仿真深度只参与训练端图像处理，策略导出和板端输入仍使用 RGB。

上述距离、强度和回合比例都是实验初值。可在训练命令中用 `--set observation.near_focus_blur.clear_distance_m=0.16` 等参数调整。将 `episode_probability` 设为 0 可以关闭该项增强及相应的深度渲染。对照实验可沿用相同初始检查点、种子、训练步数和评测桌面。

## 回放 reCamera 的采集时序

`configs/experiments/c1_v8_224x126_300ms_near_focus_recamera_timing.json` 在近焦增强上叠加了一段实测相机时序。来源是第 350 轮策略在 reCamera 上的 100 次连续推理，记录在 `logs/deployment/servo-v8-validation-20261123T131730Z/combined.jsonl`。该段数据用了真实 RGB 和 TPU，机械臂状态取自录制数据。预设只保存时间索引，训练仍渲染每个环境自己的场景。

每个策略步对应一个四帧时间窗口。`frame_ages_steps` 每行按从旧到新的顺序记录四帧距当前决策的步数，每步 100 ms。生成表格时，对每个原始采集时间戳，先从决策时间扣除日志中的图像年龄上界和该帧相对最新帧的时间差，再将同一帧的多次估算取平均、四舍五入到仿真步。这样相邻决策重复使用同一实拍帧时，也会重复使用同一张已增强的仿真画面。

每个回合随机选择回放的起点，图像以外的关节和动作历史仍按 10 Hz 更新。可见性奖励查询最新输入图像对应的历史掩码。复位时，各环境以自己的首帧填充历史。这段时序已包含采集和传输延迟，预设将原来的逐回合附加延迟设为零。

## 单物体跨外形训练

`configs/experiments/c1_v8_recamera_single_objects.json` 在同一策略上使用 18 件训练物体，每次复位抽取一个身份并改变位置、朝向和颜色。约 70% 的回合请求物体完整入镜，其余回合把同一件目标放在桌上、相机视野外。碰撞几何用于确定物体的落桌高度、相机取景范围和抓持点。换物只发生在复位时，模拟器随后在同一物理姿态渲染 6 帧，再初始化策略图像历史。

训练和留出物体列于 `assets/grasp_objects/v8_single_objects.json`。在评测命令中加入 `--set 'household_training.split="holdout"'` 可切换到 12 件未参与训练的资产。评测文件中的 `per_object` 给出各物体可见时的抓取率及视野外的误动率，便于分辨哪些外形仍需改进。

## B601DM 运动响应与腕部视野覆盖实验

实验预设为 `configs/experiments/c1_v8_f_hardware_servo_fov.json`，从 B 组第 575 次迭代的 actor 和 critic 开始，重新初始化 PPO 优化器。模型每 100 ms 输出六个数。前三项指定仿真工作空间坐标系的 XYZ 位移，向量长度上限为 10 mm。第四项指定绕竖直轴的增量，单步上限为 5°。第五项指定 0–80 mm 的期望夹爪开口，第六项大于零时允许运动。模拟器和真机控制程序都依据当前反馈计算电机目标。

`implementation.hardware_servo` 按 10 Hz 更新逆运动学解，每个臂关节的目标最多领先当前反馈 0.025 rad，夹爪总开口目标最多领先约 0.82 mm。控制器沿候选关节路径取五个姿态，检查末端原点和工具包络的八个角点。任一点低于底座坐标系 z = 8 mm 时，本次抓取以保护终止。该高度使用机械臂底座坐标系；当前仿真底座原点比桌面高 12 mm。

`tracking_gains` 的七行分别对应六个臂关节和夹爪总开口，每行四项按当前到前三个策略步排列，用录制的目标和反馈估计空载跟踪响应。模拟器在物理步内分五次更新驱动参考位置，手指与方块之间仍通过 PhysX 碰撞和摩擦传力。`finger_stiffness_n_m` 取 1600 N/m，是用 40 g 方块做夹持可行性验证后选定的仿真参数。真机夹持力及带载滑移仍需独立测量。

`implementation.image_spawn_grid` 把画面划成四列三行，每次复位根据该机位将候选桌面位置投影到图像，再从可达的分区随机选位。可见回合中，20% 优先选择中心入画、边缘被裁切的目标。空桌和完全出画各占 15%。分割掩码用于可见性奖励和评估，策略的图像输入始终是四帧 RGB。最终评估输出各初始画面分区的回合数和成功数。考虑到实测运动速度，单次可见回合上限为 120 秒，空桌和出画的等待回合为 5 秒。

`scripts/train_grasping.py --mode replay-hardware` 接受 `--replay-traces` 后的一组 `actions.jsonl` 路径，每条记录占用一个仿真环境，需在其父目录链中保留对应的 `encoder-profile.json`。默认比较前 5.5 秒的运动，可用 `--replay-seconds` 调整。回放只在仿真中执行。`--mode check-spawn-grid` 则通过实际渲染的目标掩码核对复位分布。

## SG2002 板端连续抓取

B601-DM 张爪停放后重新上电，J7 原始读数可能相差一整圈。定制版 armd 在驱动器静止时读取反馈。冷启动时，如果 J7 力矩低于夹爪接触阈值、读数与标定张爪参考相差同一个整圈（误差小于 0.02 rad），且只有一种圈数落入标定范围，三个独立的新鲜样本即可确认圈数。这一步只更新坐标换算。若运行中出现编码器跳变，原有的支撑位复核仍适用。REST 反馈 `gripper_zero.encoder_turns` 显示当前换算，关节指令和反馈使用相同的圈数。

从已修正圈数的失能姿态启动时，抓取程序先检查实测姿态到支撑位、再到观察位的两段路径。使能后，前六轴自动移到支撑位，J7 保持当前开口。确认实测到位后，程序用空行程验证实际开口。通常从 65 mm 张到 68 mm，再回到 65 mm；从已确认的空爪闭合参考附近启动时，先张开到 10 mm，再到 65 mm。两种情况都避开机械止挡。程序监测方向、开口、堵转和 J7 力矩。事件 `gripper_reference_verified` 记录圈数、中间目标和最终实测开口。验证出错时在支撑位请求失能并停止抓取。恢复不写电机零点。

在 B601-DM 的终端执行 `grasp` 即可从当前姿态自动复位，并在后台循环抓取。程序的固定路径为 `/userdata/rebot-grasp/grasp`，退出 SSH 后抓取进程继续运行。下面各行是独立用法。

```sh
grasp
grasp preview --model i-1200 --handoff-threshold -0.10
grasp --model-path /userdata/rebot-grasp/continuous/wrist.cvimodel --handoff-threshold -0.10 --handoff-steps 2 --descent-mm 5
grasp status
grasp watch
grasp stop
grasp park
```

`--model-path` 接受设备上的 CV181x 腕部策略模型，文件名可自定。同目录放置该次导出的 `policy.json`，程序从中读取状态归一化参数。传目录时默认使用其中的 `wrist.cvimodel`。相对路径从板端终端的当前目录解析。`--model` 可按已安装的模型名选择，和 `--model-path` 二选一。

在上位机项目根目录运行以下命令，`grasp-loop` 会通过 SSH 连接当前设备。

```sh
./deployment/sg2002/grasp-loop models
./deployment/sg2002/grasp-loop preview --model i-1200 --handoff-threshold -0.10
./deployment/sg2002/grasp-loop start --model i-1200 --handoff-threshold -0.10 --handoff-steps 2 --descent-mm 5
./deployment/sg2002/grasp-loop status
```

`models` 列出已安装的模型及默认项。当前设备上的 `i-1200`、`i-4300` 分别对应 C1-V8-I-demo-guided-handoff-10000 的第 1200 和 4300 轮，`k-b-2300` 对应 C1-V8-K-B-scratch-10000 的第 2300 轮。`preview` 可在抓取过程中校验权重与归一化文件并查看参数。空闲时可用相同参数运行 `check`，用相机、编码器和 TPU 做只读预检。

省略参数会使用当前部署包的默认值，可通过 `grasp-loop preview` 查看。I 模型的打包配置为 `i-1200`、阈值 `-0.10`、连续 2 步、下降 5 mm。`--handoff-threshold` 接受 −1 到 1，分数严格小于阈值才命中。例如，`-0.11` 命中，`-0.10` 未命中。`--handoff-steps` 为正整数，任一无效步或未命中都会清零。`--descent-mm 0` 表示交接后原地闭爪。命令行参数只对本次启动生效。已有服务运行时，重复 `start` 会显示 PID 和阶段。进程独立于 SSH 连接。

`status` 的 `running` 表示进程存活，`last.phase` 表示当前阶段。由新版入口启动的进程还会显示实际使用的 `profile`。`operator_required` 表示运动已停止，须先按现场流程处理记录的原因。`grasp stop` 结束当前抓取，使用原控制租约停住动作。若正在夹持，程序依据本轮记录的放置点先放回物体、张开夹爪，再回支撑位。命令等待七轴失能、控制权释放和进程退出，成功时返回 `parked: true`。保护停机、载荷或回位路径无法确认时，命令报告原因；可用 `grasp status` 查看反馈。

`grasp park` 可单独执行同样的停放。若进程正在抓取，请求由该进程处理；若机械臂已在支撑位且失能，命令只核对反馈。抓取进程未运行、机械臂偏离支撑位且反馈满足现有启动条件时，程序按编码器姿态回支撑位并失能。需要立即取消运动并在当前位置释放控制权时，可执行 `grasp stop --hold`，此时电机可能继续出力。升级前已经运行的进程支持原地停止，复位停机从新版进程启动后生效。

执行 `start` 时，抓取进程会启动缺失的 armd。机械臂用编码器完成复位并到达观察位后，程序检查腕部视频服务，按需启动相机，再进入模型推理。若板端断电期间电机一直保持，新启动的 armd 会先报告 `Idle/Unknown`。抓取进程要求空爪已张开、七轴反馈更新并持续静止，然后用当前控制租约请求接管。armd 核实七路均已使能、位置速度模式和量程均与标定相符，再以七个编码器的实测值建立保持。事件 `powered_hold_adopted` 表示接管成功。夹持状态不明或断电前仍有待放置的物体时，程序报告原因并保留现场。

每次启动抓取进程，前六轴先回支撑位，夹爪保持原开口。已在支撑位时直接核实到位。若空爪停在桌面附近，程序先检查垂直撤高路径，测量撤高后的姿态，再规划回支撑位。关节转移会检查关节限位、工作空间、禁入区和 40 mm 离地净空。事件 `startup_route` 记录 `via_support` 或 `vertical_retreat`，`startup_at_support` 记录到位误差。随后程序确认张爪并到观察位。正常连续抓取只在进程启动时经过支撑位。

到达训练观察位并确认开口后开始模型推理。板端 VPSS 的独立通道提供 224 × 126 RGB 图像，TPU 用最近约 900 ms 的四帧图像和关节反馈推理。程序使用 armd 的单调时钟时间戳和七轴反馈年龄，在推理返回时记录关节采样年龄（`state_age_ms`）。运动目标使用发送线程最新的有效反馈计算，目标发布时仍检查相机帧的 350 ms 有效期。可见性输出大于零且连续命中设定步数时交接。随后程序按设定距离张爪下降，按 J7 力矩及开口确认接触，抬升 65 mm，回到记录的放置位置，确认张爪后返回观察位，开始新一轮。空抓时在原处张爪并撤回。

每轮到达观察位后启动推理工作进程，预热四帧图像历史。预热输出只用于确认相机已就绪。交接完成后退出推理和图像采集子进程，闭爪及抬放期间由控制程序使用板端算力。常驻视频服务继续运行。下探、抬升、放回和低位空爪上撤分别由 armd 执行连续的笛卡尔直线轨迹。低位空爪上撤前会核对夹爪开口和力矩，以 5 mm/s 上升，末端实测横向偏移超过 5 mm 时停止。其他垂直动作的横向偏移保护为 8 mm。程序核对轨迹完成反馈和实测位置，再开始下一阶段。放置后的张爪和返回观察位分别使用一条关节轨迹。

模型接近目标时，逆运动学每步只追赶一个策略步允许的姿态角差。程序根据夹爪处的雅可比矩阵，在关节速度与位置限幅后，利用各轴剩余行程修正平移误差，同时抑制额外的转动。板端可用原生库计算同一阻尼逆解和有界平移修正。最终目标经过关节路径和地面间隙检查后才发送。发送线程以 50 Hz 为目标，从上一帧关节指令向新目标插值，插值时长满足每个关节的速度上限。短暂缺帧或候选目标过期时，发送线程最多走完上一段已校验的有限位移。连续 400 ms 没有有效目标时，反馈仍新鲜则发送一次实测位置保持，随后停止续发。控制器快照本身过期时直接停止续发。图像与状态连续 5 秒无法配对会进入重试。模型明确要求静止时立即进入保持。

接近阶段用板端常连接向 armd 读取当前七轴快照。反馈线程按 60 ms 周期发起请求，每次收到回复后才允许下一次请求。它检查控制权、控制代次、七轴驱动错误、反馈有效性、温度和开爪状态。程序用控制器生成快照的时刻配对相机图像。命令、回执及其他阶段的遥测继续走 SDK WebSocket，连接请求 16 Hz 遥测。每条经过检查的快照最多用于两帧伺服发送。SDK 使用已校验的快照作为关节位置参考。同一租约和控制代次内，已被该快照覆盖的健康位置包可以跳过重复解析，回执、拒绝、故障与控制权变化仍按协议处理。交接时先结束反馈和发送线程，停止伺服，再用晚于最后一次接近快照的遥测进入后续动作。

armd 对伺服流执行 200 ms 断流保护。`active_send_hz` 是主动发送运动目标时的实测频率，`servo_gaps_over_200ms` 也计入图像历史预热等保持阶段的间隔。`feedback_transport_ms` 是从控制器生成快照到板端接收的估计耗时，`feedback_read_mean_ms` 记录获取并校验快照所用时间，`socket_send_mean_ms` 记录主动伺服帧交给 SDK 发送所用时间。

在上位机项目根目录运行以下命令可实时查看当前任务的输出。也可以在设备上直接运行 `/userdata/rebot-grasp/continuous/grasp-loop watch`。按 Ctrl+C 退出监看，抓取服务独立运行。监看器最后一列记录每步决策。`published` 表示目标已交给伺服线程，`expired` 表示发布时图像过期，`image_wait` 表示图像未通过校验，`model_hold` 表示模型要求保持，`handoff` 表示请求程序接管。监看脚本默认使用当前设备的 SSH 地址，可用 `GRASP_SSH_HOST` 和 `GRASP_SSH_PORT` 指定其他连接。

```sh
./deployment/sg2002/watch-grasp.sh
```

每行的 `delta_x/y/z`、`delta_yaw`、`handoff`、`enable` 是同一次推理的六个原始输出。`handoff` 越低越倾向于交接，`valid`、`enable > 0` 且 `handoff < limit` 才累计一次命中。`hits` 达到所设步数（默认 `2/2`）后，下一条 `handoff` 事件表示程序已接管。`x_mm`、`y_mm`、`z_mm` 是决策时反馈的末端坐标（基座坐标系，mm）。监看从连接时开始，慢速终端可能漏行，程序接管期间仅显示阶段事件。

控制断线或推理超时会停止当前动作，等 5 秒后用新反馈重试。第二次失败时先复位到观察位，再等 60 秒开始新一轮。夹爪开始闭合前，程序把放置位置写入设备。恢复时若可能带载，只在实测姿态仍处于记录的竖直路径内时回到放置位置释放。急停、碰撞、驱动故障和无法核实的负载状态进入现场处理状态。

本进程发出的垂直动作在运行中触发横向偏移保护时，会立即请求停止并保持，记录 `vertical_retry_wait`。程序在暂停期间持续读取反馈。至少 5 秒后，若原动作已结束、控制权有效，且机械臂在原路径允许范围内连续停稳 0.25 秒，便向原目标重新发一次运动指令，记录 `vertical_retry`。空爪动作要求开口正常。带载动作要核对放置点和夹爪开口，继续抬升还要有夹持力矩反馈。8 秒内无法确认恢复条件，或同一段重试再次偏移，均进入 `operator_required`。热保护停放期间的偏移交由现场处理。

任务调度层负责启动、循环、重试和冷却。模型层用腕部图像和关节反馈生成接近动作及交接请求。抓取动作层判断何时接管，执行下探、闭爪、抬放、撤回，并监测偏移和处理本段重试。运动控制与驱动层由 `armd` 规划和执行轨迹，经 CAN 控制电机并回传编码器和故障状态。

J1–J7 任一路反馈温度达到 **60°C** 会触发热保护。程序结束当前抓取，处理可能的负载，回支撑位失能并释放租约。**至少 180 秒且全部七路低于 55°C** 才允许恢复。冷却从设备确认支撑位和失能反馈后开始，55°C 整仍继续等待。冷却记录保存在 `/userdata/rebot-grasp/loop-state/duty.json`，控制进程重启会继续已记录的冷却，设备重新上电时会重新核实时长。固件急停和驱动热故障仍由现场处理。阶段、重试原因及触发电机见同目录的 `events.log`，日志会滚动。

更换权重时，用 `deployment/sg2002/export_actor.py` 导出 actor 及该检查点的状态归一化参数，然后将 ONNX 编译为板端 CV181x BF16 模型。在上位机运行 `deployment/sg2002/package_loop.py` 打包。`--checkpoint` 指向原始 `.pt`，`--model` 指向编译好的 `.cvimodel`，其旁须有配套的 `policy.json`。当前 I 模型的 `--spec` 使用 `deployment/sg2002/i_guided_handoff.json`，打包时会核对检查点哈希、训练阶段、图像历史及动作定义。`--rgb-lib` 指向 SG2002 版 `libplanar_rgb.so`，`--output` 指定新建的 `.tgz`。

生成可执行入口时，在上位机交叉编译启动器，将生成的文件作为 `package_loop.py --launcher` 的参数。然后在板端解包目录执行编译命令。生成的 `grasp` 包含 RISC-V 启动器和板端 Python 版本的抓取控制字节码，使用同目录的模型、SDK、工作进程和原生库。

```sh
# 上位机项目根目录
CGO_ENABLED=0 GOOS=linux GOARCH=riscv64 go build -trimpath -ldflags="-s -w" -o /tmp/grasp-launcher deployment/sg2002/grasp_main.go
# 板端解包目录
python3 build_grasp.py grasp-launcher grasp
```

把新包解到设备上的独立目录。上一版回支撑位失能后，用新目录里的 `grasp-loop check` 核对模型、相机和编码器标定，再切换 `continuous` 入口并启动。启动事件 `starting` 记录训练阶段、检查点迭代和实际模型 SHA-256，可在 `events.log` 中核对当前权重。

板端的快速路径检查使用同一组关节标定、工具检查点和采样位置。使用与设备匹配的 C 编译器执行 `$CC -O2 -fPIC -shared deployment/sg2002/grasp_path.c -lm -o libgrasp_path.so`，打包时传入 `--path-lib libgrasp_path.so`。旧部署包可继续使用 Python 路径检查。
