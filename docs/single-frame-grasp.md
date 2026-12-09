# 单目桌面抓取定位

一次推理使用一张腕部 RGB、曝光时刻六个 URDF 关节角（弧度）和夹爪实际总开口（米）。机械臂底座是输出坐标系。相机采用 OpenCV 光轴向前、图像右方为 x、下方为 y 的约定。渲染和推理都把完整 16:9 图像缩放为 640×640，内参的两个轴同步缩放。S1 的 Isaac 源图为 1152×648。

## 模型和标签

ImageNet 预训练的 MobileNetV2 特征与关节状态融合，预测抓取中心热图、格内像素偏移、闭合方向的二倍角、短边宽度和顶面离桌高度。取最高分位置后，利用标定的桌面高度、手眼变换和拍摄姿态，将估计的顶面高度与像素射线相交，得到相机光轴深度和底座 XYZ。训练对光轴深度施加回归损失。预测时使用的桌面高度来自安装标定；物体高度由网络估计。桌面或支架重装后应使用对应标定。

S1 从单个平放的可夹矩形块开始。位置、朝向、颜色、桌面和腕部观察姿态在采样时变化，每个渲染环境使用独立尺寸。训练和验证使用独立种子，两个集合都含有原始 52×26×30 mm 方块。候选中心覆盖图像网格，语义掩码核对目标是否可见以及渲染边界是否与投影相符。空桌图只参与热图损失。尺寸、方向和抓点标签来自仿真几何，逐张样本的夹持力和抬升结果未经物理验抓。

程序按两指跨过短边的握法，把顶面中心变换为 TCP 目标。对于已做过定点升举验证的 30 mm 高参考方块，TCP 初值在顶面上方 5 mm，指垫的有效接触面低于该 TCP。`tcp_above_top_m` 与 `preopen_margin_m` 可在配置中调整。未知物体的形状覆盖及带载滑移需要另行验证。

## 运行

在项目根目录使用新的实验目录。以下命令顺序运行也可使用一张 GPU。不同物理 GPU 上可同时运行这三个进程；训练会等待完整验证集和各阶段所需的训练样本。配置文件提供分辨率、姿态范围、随机种子、样本量、置信度阈值和训练参数。

```bash
run_dir=$(mktemp -d "$PWD/logs/grasping/S1-XXXXXX")
cfg=configs/experiments/s1_monocular_grasp_640.json
export OMNI_KIT_ACCEPT_EULA=YES OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv-sim62/bin/python scripts/render_grasp_pose.py --config "$cfg" --outdir "$run_dir" --split val
.venv-sim62/bin/python scripts/render_grasp_pose.py --config "$cfg" --outdir "$run_dir" --split train
.venv-sim62/bin/python scripts/train_grasp_pose.py --config "$cfg" --outdir "$run_dir"
```

使用 `scripts/predict_grasp_pose.py --checkpoint "$run_dir/train/best.pt" --image wrist.jpg --state state.json` 读取一张完整腕部图和同一时刻的机械臂状态。例如，`state.json` 可包含 `{"joints_rad":[0,-1.84,-1.73,1.20,0,0],"jaw_m":0.044}`。电机编码器原始角须先按设备的符号和零位换算成 URDF 关节角。默认使用检查点内的标定，`--calibration` 可指定相同结构的实测标定 JSON。

高分候选输出像素中心、光轴深度、顶面位置、TCP 位置、工具角和预张开口；低于阈值返回 `has_target=false`。接口只计算目标。TensorBoard 的距离和角度指标统计所有可见样本最高分候选，另列阈值下的可见目标召回率与空桌误报率。联合指标要求检测通过阈值、平面误差小于 5 mm、高度误差小于 3 mm、方向误差小于 10°、宽度误差小于 5 mm。该指标衡量预测精度，实际抓取成功率需用执行试验测量。

## S2 多物体与腕部成像

配置文件为 `configs/experiments/s2_monocular_household_640.json`。使用上面的三个入口即可运行，输出应指向新的目录。可以同时启动训练集渲染、验证集渲染和监督训练。训练等到固定的 768 张验证图和前 1,152 张训练图发布后启动，之后每轮最多增加 1,152 张，直到用上 18,432 张。缓存图像和几何标签可以复用，训练端每次读取时重新采样增强。

- 训练使用 13 个资产类别的 45 个独立模型，包括 10 个 YCB 家用物品和 35 个程序网格。每张正样本只有一件物体，约 12% 的采样为空桌。渲染按随机排列的资产分组，每次最多加载 12 个，资产尺度在入组时采样，颜色、腕部姿态、物体位置和朝向随场景采样。
- 候选点由可见网格中央截面和顶面的交点确定，宽度由对应截面的外沿计算。圆柱及圆罐只监督位置、高度、宽度和可见性。其余物体还监督两指闭合方向。语义掩码核对候选点及轮廓。该数据集没有空心胶带卷，网格宽度筛选也不能证明机械臂能够稳定抬升每种物体。
- 仿真中改变天花板灯和窗光的强度与色调、桌面材质、目标颜色和粗糙度。YCB 资产按 50% 概率使用原始彩色纹理，其余可改变色调。训练端随机改变曝光、白平衡、饱和度、对比度和 gamma，并按概率增加传感器噪声、压缩、轻微模糊与近处失焦。近处失焦按桌面和腕部姿态估算各像素距离，其参数是工程近似值。20% 的读取直接使用缓存原图。固定验证集始终读取原图。图像坐标系、腕部标定和标签保持配准。
- 12 个验证几何都未进入训练。`Validation/new_identity` 统计已训练类别中的新物体，`Validation/new_family` 统计整类留出的 T 形块和哑铃形物体。两组分别记录底座 XYZ 误差、目标召回及联合容差通过率。空桌误报率单独记录。检验真实迁移时还需要腕部实拍和实测抓点作为参照。

## S3 实物扫描资产与视觉骨干对照

S3-A 和 S3-B 当前配置均训练 300 轮。AdamW 使用初始学习率 0.0001、权重衰减 0.0001，学习率按轮余弦衰减，调度下限为 0.000004。batch size 为 24，第 24 至 300 轮均使用完整训练集，每轮更新 1,920 次。

训练集沿用 S2 的 45 个物体及 18,432 张图，加入 105 个 Google Scanned Objects 扫描物和 10 个参数化圆环。新渲染的 27,648 张图与 S2 样本在每轮按固定种子混合。每张正样本仍只有一个目标。原始扫描按比例缩放以适应夹爪，真实物体的尺寸、质量和摩擦仍需现场测量。固定验证集包括 1,344 张新图及 S2 的 768 张原图。两组训练使用相同的样本、增强、抓取头、优化器和训练计划。

- S3-A 使用 ImageNet 预训练的 MobileNetV2。S3-B 使用 COCO 预训练的 YOLO26n 骨干网络前 11 个模块，在步长 4、8、16、32 处取特征，接项目的关节状态融合与抓取头。对应参数量为 1,915,767 和 1,474,519。两者视觉预训练来源不同，比较结果涵盖骨干与预训练的共同影响。[YOLO26 官方网络配置](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/26/yolo26.yaml)
- 新验证集中的鼠标和玩偶屋家具均为整类留出。实物扫描胶带卷也只用于验证，训练包含不同孔径、壁厚、高度的圆环。胶带卷按靠近腕部的一段环壁标注夹点，夹指分别从孔内和外侧下降。对新增的固体网格检查候选宽度、接触截面和两个夹指下降时的几何间隙。对截面圆对称的瓶罐屏蔽方向损失。当前监督标签的物理夹持与抬升能力需要单独验证。
- `Validation` 统计新增固定验证集，`ReferenceS2` 统计原 S2 验证集。两个实验均按新增验证集的联合容差通过率选取最佳权重。比较网络优先看同一轮的 `new_family/recall`、`new_family/xyz_mm_p90`、`pose_within_tolerance_rate` 和空桌误报率。
- 资产清单 `assets/grasp_objects/s3_scans.json` 保存来源、原始归档 SHA-256、许可、缩放和几何候选点。转换器根据 Kubric 提供的 Google Scanned Objects 资产生成带纹理 USD，并复用其凸碰撞分解。[Kubric 资产说明](https://github.com/google-research/kubric/blob/main/docs/source/X_assets.rst)

在项目根目录使用已有 Isaac 环境和已完成渲染的 S2 数据目录。S3-B 的可选依赖为 `ultralytics==8.4.121`。首次预训练初始化从官方 release 获取 YOLO26n 权重并核验 SHA-256。推理从抓取检查点恢复全部参数。下面的命令按顺序可在一张卡上运行，也可在不同卡上同时运行两个渲染进程和两个训练进程。

```bash
s3_dir=$(mktemp -d "$PWD/logs/grasping/S3-XXXXXX")
s2_dir=$(cat /tmp/isaac-s2-pose-active)
cfg=configs/experiments/s3_scanned_mobilenet_v2_640.json
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
.venv-sim62/bin/python scripts/prepare_scanned_grasps.py
cp "$cfg" "$s3_dir/config.json"
.venv-sim62/bin/python scripts/render_grasp_pose.py --config "$cfg" --outdir "$s3_dir" --split val
.venv-sim62/bin/python scripts/render_grasp_pose.py --config "$cfg" --outdir "$s3_dir" --split train
for backbone in mobilenet_v2 yolo26n; do
  .venv-sim62/bin/python scripts/train_grasp_pose.py \
    --config "configs/experiments/s3_scanned_${backbone}_640.json" \
    --outdir "$s3_dir/$backbone" --data-root "$s3_dir" --base-data-root "$s2_dir"
done
```
