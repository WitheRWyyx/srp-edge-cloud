# 基于昇腾AI处理器的端-云协同视频检测系统

> SRP 项目 · Atlas 200I DK A2 · 可见光 + 红外双模态 · 端云协同

## 一、项目概述

面向窄巷、弱光、弱网等复杂环境，构建端-云协同视频检测系统。端侧（Atlas 200I DK A2）完成双路视频采集与昇腾 NPU 目标检测、事件判定、断网缓存与异步回传；云端完成事件接收与日志展示。

**核心能力（必做）**
- 可见光（海康 DS-E15a）+ 红外热成像（迈瑞迪 MI1602）双路同步采集
- YOLOv5s 目标检测（人体/车辆，昇腾 NPU 推理，约 18fps）
- 双模态**结果级融合**：可见光目标测温、红外热点关联、夜间互补、火灾预警增强
- 事件检测：人体/车辆、聚集、倒地（规则）、红外火灾隐患预警
- 端侧离线业务：推理 + 事件判定 + 断网缓存 + 异步回传
- 简易云端：事件接收 + 日志查看页面

## 二、硬件清单与连接

| 设备 | 型号 | 接口 | 分辨率/参数 | Linux 节点 |
|------|------|------|-------------|-----------|
| 可见光摄像头 | 海康 DS-E15a | USB UVC | 最高 2560×1440 | /dev/video0 |
| 热成像模组 | 迈瑞迪 MI1602 (MI48 Panther) | USB 串口(CDC ACM) | 160×120, 温度 dK | 自动发现(VID=0x0416) |
| 开发板 | Atlas 200I DK A2 | — | 昇腾 310B4, 8 TOPS | — |

> MI1602 的 USB VID=0x0416。可见光 DS-E15a 是复合设备（UVC /dev/video0 + 一个串口）。**热成像端口务必用 VID 自动发现**（`mi1602_reader.discover_mi1602()`），不要写死 `/dev/ttyACM*`——重启后 USB 枚举顺序会反转（实测重启后热成像从 ttyACM1 变到 ttyACM0）。

## 三、软件环境

- 系统：Ubuntu（aarch64），内核 5.10
- Python：`/usr/local/miniconda3/bin/python3`（3.9.2）
- 依赖：numpy 1.22、opencv-python-headless 4.7、pyserial 3.5、torch 1.13、ais-bench
- CANN：Ascend Toolkit 7.0.RC1（含 atc、pyACL、aclruntime）
- 运行 AI 推理前需加载环境：`source /usr/local/Ascend/ascend-toolkit/set_env.sh`

## 四、文件说明

| 文件 | 说明 |
|------|------|
| `mi1602_reader.py` | MI1602 热成像 USB 读取器（自实现官方 RREG/WREG 寄存器协议 + GFRA 帧解析） |
| `dual_capture.py` | 双路同步采集（保存成对 ir/vis 帧 + 温度 .npy） |
| `yolo_detector.py` | YOLOv5s 检测器封装（ais_bench InferSession + NMS 后处理） |
| `fusion.py` | 双模态**结果级融合**（三准则匹配 IoU/中心距/热轮廓包含 + 增益式置信度合成 + 三色可视化） |
| `events.py` | 事件检测模块（目标跟踪 + 倒地几何/时序 + 聚集自适应/持续/冷却 + 火灾分级/冷却） |
| `metrics.py` | 运行时量化统计（匹配率、检出数、事件分布） |
| `srp_main.py` | 端侧主程序（双路采集 + 检测 + 融合 + 事件判定 + 量化统计 + 本地日志 + 云端回传） |
| `cloud_uploader.py` | 端侧事件异步回传模块（断网缓存、网络恢复自动补传） |
| `cloud_server.py` | 简易云端服务（事件接收 + HTML 日志页，零依赖） |
| `det_utils.py` | YOLO 前后处理工具（letterbox/scale_coords/nms，来自昇腾样例） |
| `coco_names.txt` | COCO 类别名 |
| `mi1602_test.py` | 热成像独立测试（生成热图 + 温度数据） |
| `mi1602_probe.py` | 热成像原始字节探针（诊断设备是否出流） |
| `yolo_test.py` | 目标检测单图测试 |

模型文件（板载已有）：`/home/HwHiAiUser/samples/notebooks/01-yolov5/yolo.om`（YOLOv5s，已转换）。

## 五、运行方式

### 1. 双路采集（硬件原型）

```bash
python3 dual_capture.py --duration 30 --interval 2 --outdir ./dual_output
```
输出：`ir_<ts>.png`（热图）、`ir_<ts>.npy`（温度数组）、`vis_<ts>.png`（可见光）。

### 2. 目标检测单图

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 yolo_test.py
```

### 3. 端云协同完整流程

```bash
# 云端（在 PC 或另一台机器上）
python3 cloud_server.py --port 8000

# 端侧（Atlas 板）
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 srp_main.py --duration 60 --cloud http://<云端IP>:8000
```
云端日志页：浏览器打开 `http://<云端IP>:8000/`。

## 六、数据与接口格式

### 事件（结构化数据，JSON）

端侧事件写入 `events.jsonl`（每行一个 JSON），并异步上传云端：

```json
{"ts": 1649361464.2, "time": "2022-04-08 03:57:44", "type": "person",
 "details": {"conf": 0.47, "bbox": [2.0, 0.0, 253.0, 440.0]}}
```

事件类型：`person`（人体）、`vehicle`（车辆）、`crowd`（聚集）、`fall`（倒地）、`thermal_person`（红外发现漏检人体）、`fire_risk`（火灾隐患）。

### 云端 HTTP 接口

- `POST /api/events`：接收事件（单条或批量 JSON）
- `GET /api/events`：返回全部事件 JSON
- `GET /`：日志查看 HTML 页面

### 温度数据

MI1602 输出已补偿温度（deciKelvin），`T(℃) = 值/10 - 273.15`。`mi1602_reader.read_frame()` 返回 `(温度数组 float32 [120,160], 帧头 dict)`。

## 七、关键实现说明

1. **MI1602 不会上电自动出流**，必须通过 USB 寄存器协议（RREG/WREG）初始化：写 FRAME_MODE(0xB1)=0x00 停止残留流 → 读 STATUS(0xB6) 等 boot → 写 FRAME_MODE=0x02 进入连续流。旧代码只开串口干等，所以掉电后收不到帧。
2. **像素偏移**：MI1602 用 Nuvoton MCU，USB 头 960 字节（非老款 MI48 的 320 字节）。正确做法是取"最后 19360 word（160 帧头 + 19200 像素）"再切分，不依赖 USB 头大小。
3. **目标检测**：复用板载 `yolo.om`（YOLOv5s，已 ATC 转换），`ais_bench.InferSession` 推理，约 56ms/帧。
4. **结果级融合**（`fusion.py`）：可见光、红外两路分别推理后，对检测结果做后处理融合——归一化坐标把可见光目标映射到红外图提取温度，红外热点反向映射关联可见光目标。空间对齐为归一化近似（两路均 4:3 视场），精确相机标定列为拓展。

## 八、故障排查

| 现象 | 处理 |
|------|------|
| 热成像 0.0fps / 收不到帧 | ① 先确认设备是否出流：`python3 mi1602_probe.py`（3 秒应收到 >30 万字节）② 确认端口：`python3 -c "from mi1602_reader import discover_mi1602; print(discover_mi1602())"`（用 VID 自动发现，重启后枚举顺序会变，不要写死）③ 确认没有别的程序占用：`fuser -v /dev/ttyACM*` ④ 若 probe 也收不到，重新插拔热成像 USB 或换供电口 ⑤ 新版 `mi1602_reader.start_stream()` 会自动验证并重试 3 次 |
| 可见光打不开 | ① `ls /dev/video*` ② 尝试 index 0/1 ③ 关掉占用摄像头的进程 |
| AI 推理报 libascendcl.so 找不到 | `source /usr/local/Ascend/ascend-toolkit/set_env.sh` |
| 云端连不上 | ① 确认云端已启动 ② 检查 IP 端口 ③ 防火墙放行 8000 端口 |

## 九、已实现 vs 拓展

- ✅ 已实现：双路采集、目标检测、**结果级融合**、人体/车辆/聚集/倒地（规则）/火灾预警、断网缓存、异步回传、云端日志
- ⏳ 拓展（时间允许再做）：YOLOv8 自训练 + INT8 量化、YOLO-Pose 关键点倒地检测、可见光-红外**特征级/图像级融合**、打架识别、云端模型下发、精确相机标定
