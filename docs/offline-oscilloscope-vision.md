# 第一步：不付 API 费用的示波器照片识别

目标：用真实照片回答“能否认出示波器、容易把什么认错、每张图需要多久”。
当前只做离线验证，尚未决定树莓派与服务器怎样交换实时画面。
本入口不调用相机、不连接机器人、不生成路线或动作命令。

## 本次改动

`detect_instruments.py`：复用 Hugging Face Transformers 的 Grounding DINO，
默认提示 `oscilloscope.`，也可用 `--target table` 评估 `table.` 桌子候选；一批照片只加载一次模型。与聊天调度分开，不为每张照片
请求大模型规划。只从指定的本地目录加载模型，禁止自动下载、远程自定义代码，
要求 safetensors 权重；失败不回退到付费 API。

复用此前个人副本的 `import_labelme.py`、`evaluate_detections.py` 和相关检查，
建立“照片 → 模型框 → 人工答案 → 评分”的完整文件接口；没有把人工框充当模型预测。
旧聊天/控制入口保持原样，因此运行旧入口仍可能调用它原来的付费 API。

Grounding DINO Tiny 是候选基线，**并不是已证明最准确或最快的最终方案**。
本地推理没有按次 API 费用，但仍消耗已有电脑的算力、电力和维护时间。
官方模型卡标注 Apache-2.0；项目没有复制检测算法，也没有随仓库分发模型权重。

- [官方模型及权重](https://huggingface.co/IDEA-Research/grounding-dino-tiny)
- [官方使用说明](https://huggingface.co/docs/transformers/model_doc/grounding-dino)
- [本适配器对应的 Transformers 4.57.1 后处理接口](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/grounding_dino/processing_grounding_dino.py)

## 你先准备什么

先用 4～6 张图打通流程：正面、侧面、远处、部分遮挡，以及没有示波器但有显示器、
电源等相似设备的实验台。优先用机器人实际摄像头画面；手机照片只能作为初步测试。
保持设备不运动也能完成第一步，摄像头启动/抓帧方式需核实现场程序后再执行。

正式比较再收集不同实验台、距离、光照和视角的照片。调阈值用验证集，最终报告用
未参与调参的测试集；连续拍摄的几乎相同画面应放在同一组，避免把重复照片当新场景。
文件名不能重复，同一图片内容不能重复计数。固定照片方向后再标注；程序拒绝带旋转
EXIF 的图片，防止人工框与模型框错位。

## 在个人环境运行

在自己的仓库目录中执行以下命令。不要在正在运行机器人的环境中直接升级依赖。
这套代码尚未完成真实权重加载/推理验证；下面是准备及运行步骤，安装兼容性需要验证。

```bash
python -m venv .venv-vision
```

Windows PowerShell 激活：`.\.venv-vision\Scripts\Activate.ps1`。
Linux 激活：`source .venv-vision/bin/activate`。

只做预检/标注导入时，无需 PyTorch 或模型：

```bash
python -m pip install -r requirements-photo-evaluation.txt
python -X utf8 detect_instruments.py photos --output preflight.json
```

`photos` 是单层 JPEG/PNG 照片目录。预检记录只有摘要和尺寸，不生成伪识别结果。
执行实际识别前，在隔离环境安装可选依赖；CUDA 版 torch/torchvision 要按机器匹配：

```bash
python -m pip install -r requirements-offline-vision.txt
```

通过上面的官方模型页单独下载完整 Transformers 模型目录（配置、分词器、预处理
配置和 `model.safetensors`）。记录具体模型修订号；不要只下载一个权重文件，也不要
把模型加入 Git。下载是一次单独的联网准备步骤，识别程序本身不会自动下载。

```bash
python -X utf8 detect_instruments.py photos --model-dir /path/to/grounding-dino-tiny --run --output predictions.json --preview-dir previews
```

把 `/path/to/grounding-dino-tiny` 换成实际目录。默认 CPU；确认 CUDA 环境后才加
`--device cuda`。`previews` 是新建目录，最高分框为红色，其余框为橙色，原图不变。
分数和错误状态查看 JSON；没有框的预览可能是未检出或推理出错，不能只看图片判断。
`predictions.json` 记录每张图的结果、耗时，以及模型加载耗时；重复运行用新输出名。

## 怎么判断效果

手机导出照片的 EXIF 方向值如果为 `0`（未指定），按文件中原始像素方向读取，
与缺少方向标记或值为 `1` 一致，不自动旋转、不改写原图。标注也使用同一坐标规则。
方向值 `2`～`8` 仍需先固定方向再标注；其他未知值拒绝。开始标注前应确认预览方向正确。

使用 [LabelMe 导入说明](labelme-import.md) 对同一组原图画人工框。标注文件与图片
使用相同文件名主体，例如 `photo-01.json` 对应 `photo-01.png`。

```bash
python -X utf8 import_labelme.py annotations --output labels.json --sample-kind lab_photos
python -X utf8 evaluate_detections.py labels.json predictions.json --confidence-min 0.3 --iou-min 0.5
```

评估桌子候选时，用同一批照片独立标注桌子矩形框及无桌子样本，再分别运行：

```bash
python -X utf8 detect_instruments.py photos --model-dir /path/to/grounding-dino-tiny --run --target table --output table-predictions.json
python -X utf8 import_labelme.py annotations --target 桌子 --sample-kind lab_photos --output table-labels.json
python -X utf8 evaluate_detections.py table-labels.json table-predictions.json --confidence-min 0.3 --iou-min 0.5
```

模型输出中 `target` 为“桌子”，与标注导入的 `--target 桌子` 一致。阈值 `0.3` 仅为示例起点；按场景留出数据评估后再决定阈值。

`0.3` 只是起始候选阈值，不代表 30% 准确率；应通过验证集调整，并记录阈值。
识别入口的 `--threshold` 不能高于想评估的候选阈值，否则低分框已经被滤掉。
不同模型的分数尺度不同，不应仅比较谁的分数大。

评分区分：正确定位、漏检、误报、框错位置、正确判断无目标、程序错误、缺失结果。
程序错误不会算作正确的“没有示波器”。目前评分器只检查每张图最高分候选能否
匹配任意一个人工框，**不是多目标 AP 测评，也不确认是哪一台示波器**。
全部候选框同时保留；多个框可能是重复提议，不等于多台仪器。

每轮反馈建议记录：模型修订号、设备、依赖版本、图片集合、阈值、各类错误数量，
以及加载耗时、第一张图耗时、后续图耗时中位数。计时包含失败样本，需结合 error
查看，不能把快速失败当成速度提升。几张调试照片不能据此宣称真实准确率。

## 后面的优化顺序（尚未实现）

1. 确认识别错误来自模型、模糊图像还是目标太小，再选择采集/训练轻量专用检测器。
2. 经过验证后，用便宜的连续跟踪辅助定位；相机运动、遮挡、目标丢失后必须重新确认。
3. 环顾采用有限观察位，先看可用视角、避免重复调姿；依据实测比较检测和运动分别耗时。
   不通过缩短电机稳定等待来盲目提速，不让模型猜测的仪器位置直接驱动底盘。
4. 与导航组约定目标位置、坐标系、到达/停稳通知。像素框不能直接当地图坐标。
5. 到达后用新画面确认目标，再由现场人员验证非接触指出。当前输出始终
   `actionable=false`，没有接入机械臂或底盘。

桌子类别模式仍是**离线候选框评估**，不是安全停车功能；未经桌沿/桌腿、遮挡、不同桌型和空场景的留出数据评估，不得接入底盘。视觉框也不能替代经验证的近距测距、急停或制动链路。

这次代码和说明由 Codex 协助编写；需要结合实拍测试和组内复核后再考虑接入实机。

## 2026-11-22 实际照片推理更新

离线识别入口现已在隔离 Windows Python 3.13 CPU 环境加载固定官方 Grounding DINO Tiny 权重并完成真实照片推理（torch 2.15.0+cpu、transformers 4.57.1）。现场当前胸前相机帧能够检出示波器，confidence=0.474；另两张历史示波器照片为 0.564/0.660。门口负样本误报 confidence=0.348。四张探索样本不构成精度指标；0.4 仅能分开这批样本，不能作为已验证阈值。CPU 模型加载约 44.3 秒、后续中位推理约 7.5 秒，不适合实时导航。详情及 JSON：`outputs/2026-11-22-field-recheck/`。全部结果仍 `actionable=false`。下一阶段应采独立距离/视角正样本和相似设备/空场景负样本，确认导航 map 坐标/停止接口；安全接近仍受底盘方向、度量距离和实测制动条件阻塞。

2026-11-22 桌面候选的同组探索显示，提示 `table.` 得到的框几乎覆盖示波器场景全图，且在门口负样本上仍误检桌子，无法定位桌沿（原始结果 `outputs/2026-11-22-field-recheck/table-candidates.json`）。因此通用 Grounding DINO 框不适合提供边缘/距离。用户随后确认最终示波器要放实验桌上、当前胸前相机太低而看不到桌面目标；本行先前提议的静态地面距离标定已被最终安装优先级取代。应先升高并固定最终相机姿态，再采新场景正/负样本并确定桌沿/近地感知；之后才开展距离标定与独立样本核验，不继续在这 4 张旧姿态图片上调提示词。

### 树莓派模型运行时清点（2026-11-22）

只读检查 LeRobot `.venv`：PyTorch 与 OpenCV 已安装，`torch.cuda.is_available()` 为 False；未发现 `ultralytics`、`transformers`、`onnxruntime`。本机 Windows 默认 Python 3.14 alpha 也没有这些 ML 包或可用 GPU，不能拿该默认解释器做边缘模型部署。当前离线 Grounding DINO 结果来自隔离的 Windows Python 3.13 CPU 环境；Pi 上尚不能直接复现，且其 CPU 性能未测。最终相机姿态固定前不据旧视角挑选/部署检测器；后续应在最终视角采新样本，再比较 Pi 端运行时与模型效果。
