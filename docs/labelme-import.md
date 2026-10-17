# 用 LabelMe 准备示波器的人工答案

我们复用 [LabelMe](https://github.com/wkentaro/labelme) 的照片标注界面：你用鼠标框出示波器，保存 JSON；`import_labelme.py` 读取它，生成现有 `evaluate_detections.py` 使用的人工答案文件。图片解码复用 [Pillow](https://pillow.readthedocs.io/en/stable/reference/Image.html)，无需手写 JPEG/PNG 解析器。

这一步能减少手抄坐标、尺寸和照片摘要的错误。人工答案仍需要人确认，模型的识别结果需要另行保存；本工具不会把人工框当成模型预测，也不会启动相机、调用视觉模型或控制机器人。

## 使用流程

以下命令均在自己的本地工具环境/个人源码副本中运行。LabelMe 是单独的桌面应用；本轮没有安装或启动它。导入程序仅需 `requirements-photo-evaluation.txt` 中的 Pillow，已用本地 Pillow 12.2.0 验证。

1. 在准备做标注的本机环境安装并启动开源 Python 版 LabelMe。此命令遵循核对时的官方 CLI；不同版本先检查 `labelme --help`。

```powershell
python -m pip install labelme
labelme photos --output annotations --labels 示波器 --flags target_absent
```

`photos` 是照片目录，`annotations` 是保存标注的目录。选择 **Create Rectangle / 创建矩形**，框住整个示波器，标签统一填“示波器”。同一照片里有多台时，分别框出。不要用旋钮框代替整台仪器。

2. 对确认没有示波器的照片，勾选图片级标志 `target_absent` 并保存。不确定的照片先不放进评估集。程序会拒绝“没画框、也没确认无目标”的记录，避免把漏标误当成负样本。

3. 在个人源码副本中导入。下面的 `annotations` 必须是实际标注目录；输出文件放在其外面，且使用尚不存在的文件名。

```powershell
python -m pip install -r requirements-photo-evaluation.txt
python -X utf8 import_labelme.py annotations --output lab-labels.json --sample-kind lab_photos
```

程序会读取每份标注关联的实际图像，检查解码后的尺寸，计算 SHA-256，并转换矩形。输入目录只扫描当前层的 `*.json`；请只放 LabelMe 标注文件。样本 ID 是标注文件名去掉 `.json`。

4. 获得同一批照片的真实识别结果后，按已有格式保存为 `predictions.json`，再核对：

```powershell
python -X utf8 evaluate_detections.py lab-labels.json predictions.json --confidence-min 0.3
```

预测记录的 `case_id` 应使用生成的样本 ID，摘要必须来自识别实际使用的同一组图像字节。不要把坐标或摘要从另一张缩放/旋转/重新压缩的图片抄过来。现在可用 [离线识别入口](offline-oscilloscope-vision.md) 生成预测；模型、依赖和实拍照片需另行准备。上面的 0.3 仅为新入口的起始候选阈值，应按验证集调整，不代表准确率。

## 导入时会检查什么

- 支持单帧 JPEG/PNG。标注里的 `imageWidth`、`imageHeight` 必须与解码图片一致。
- 支持 `imageData` 中的内嵌图片，或相对于 JSON 所在目录的 `imagePath`。内嵌图和同时存在的外部文件字节不同，会拒绝导入，要求先确定标注对应哪张图。
- 只接收目标的矩形标注。反向拖出的两个角点会整理成左上/右下；越界、零面积、非有限坐标都会被拒绝。其他标签的形状不参与本目标评估。
- 图片带 EXIF 旋转/翻转时拒绝导入，先把方向固定后重新标注，以免框的坐标系与像素方向不一致。
- 重复样本名、重复图片内容，以及“有框但又标记无目标”都会报错。
- 所有输入都检查通过后才新建输出文件；不会覆盖已有结果。`--sample-kind` 必须明确填写，测试图片用 `synthetic_fixture`，不能用来声称实验室识别效果。

## 复用依据与验证边界

2026-10-14 核对了 LabelMe 官方 [矩形样例格式](https://github.com/wkentaro/labelme/blob/main/examples/primitives/primitives.json) 和 [CLI 源码](https://github.com/wkentaro/labelme/blob/main/labelme/__main__.py)。其项目当前标注为 [GPL-3.0](https://github.com/wkentaro/labelme/blob/main/LICENSE)。本次自行编写文件转换代码，通过 JSON 格式对接，没有复制 LabelMe 源码或导入其内部模块；没有安装其付费独立客户端。

自动检查使用 Pillow 生成的小型测试图片，以及按官方字段构造的标注，覆盖导入到现有评分器的完整数据路径。尚未进行 LabelMe GUI 操作验收，也没有实验室实拍样本。代码与说明由 AI 协助编写，待项目成员理解后审阅。
