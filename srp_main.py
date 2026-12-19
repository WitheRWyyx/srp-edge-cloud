# -*- coding: utf-8 -*-
"""
srp_main.py — SRP 端侧主程序（Atlas 200I DK A2）

功能（必做核心）：
    1. 双路同步采集：可见光 DS-E15a + 热成像 MI1602
    2. 可见光 YOLO 目标检测（人体/车辆，昇腾 NPU）
    3. 双模态结果级融合（三准则匹配 + 增益式置信度合成 + 三色可视化）
    4. 事件检测：人体/车辆、倒地（几何+时序）、聚集（自适应+持续+冷却）、火灾（分级+冷却）
    5. 事件生成 + 本地 JSONL 日志 + 云端回传

用法：
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    python3 srp_main.py --duration 30
    python3 srp_main.py --no-thermal   # 仅可见光+检测（调试用）
"""
import os
import sys
import time
import json
import signal
import argparse
import numpy as np
import cv2

from mi1602_reader import MI1602, discover_mi1602
from yolo_detector import YOLODetector
from cloud_uploader import CloudUploader
from fusion import fuse, annotate_fusion, annotate_thermal
from events import PersonTracker, FallDetector, CrowdDetector, FireDetector
from metrics import Metrics

# 关心的人/车类别（COCO id）
PERSON_CLS = 0
VEHICLE_CLS = {1, 2, 3, 5, 7}  # bicycle, car, motorcycle, bus, truck


def open_webcam(index, width=None, height=None):
    backends = [cv2.CAP_V4L2, cv2.CAP_ANY] if sys.platform.startswith('linux') \
        else [cv2.CAP_DSHOW, cv2.CAP_ANY]
    for b in backends:
        cap = cv2.VideoCapture(index, b)
        if cap.isOpened():
            if width and height:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print('[可见光] index=%d backend=%d %dx%d' % (index, b, w, h))
            return cap
        cap.release()
    return None


def thermal_to_bgr(frame_c, vmin=None, vmax=None):
    if vmin is None:
        vmin = np.percentile(frame_c, 2)
    if vmax is None:
        vmax = np.percentile(frame_c, 98)
    span = max(vmax - vmin, 0.1)
    norm = np.clip((frame_c - vmin) / span * 255.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(norm, cv2.COLORMAP_JET)


class EventLogger:
    """事件日志：写入本地 JSONL（每行一个 JSON），供断网缓存/回传"""

    def __init__(self, path):
        self.path = path
        self.count = 0
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)

    @staticmethod
    def _clean(obj):
        """递归把 numpy 标量/数组转成 Python 原生类型，避免 json.dumps 报错"""
        if isinstance(obj, dict):
            return {k: EventLogger._clean(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [EventLogger._clean(v) for v in obj]
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        return obj

    def log(self, event_type, details):
        ev = {
            'ts': time.time(),
            'time': time.strftime('%Y-%m-%d %H:%M:%S'),
            'type': event_type,
            'details': self._clean(details),
        }
        with open(self.path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(ev, ensure_ascii=False) + '\n')
        self.count += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--thermal', default=None)
    ap.add_argument('--webcam', type=int, default=0)
    ap.add_argument('--no-thermal', action='store_true')
    ap.add_argument('--duration', type=float, default=0)
    ap.add_argument('--save-interval', type=float, default=3.0)
    ap.add_argument('--outdir', default='/root/srp_output')
    ap.add_argument('--fire-threshold', type=float, default=60.0)
    ap.add_argument('--model', default='/home/HwHiAiUser/samples/notebooks/01-yolov5/yolo.om')
    ap.add_argument('--names', default='/root/coco_names.txt')
    ap.add_argument('--cloud', default=None, help='云端地址，如 http://192.168.1.100:8000（不填则不上传）')
    ap.add_argument('--event-throttle', type=float, default=5.0, help='同类事件最少间隔（秒）')
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    logger = EventLogger(os.path.join(args.outdir, 'events.jsonl'))

    # ---- 云端回传 ----
    uploader = None
    if args.cloud:
        uploader = CloudUploader(args.cloud, os.path.join(args.outdir, 'events.jsonl'))
        uploader.start()

    # ---- YOLO ----
    print('[初始化] 加载 YOLO 模型...')
    yolo = YOLODetector(args.model, args.names, conf_thres=0.4, iou_thres=0.5)

    # ---- 事件检测器 ----
    tracker = PersonTracker(iou_thresh=0.3, history_len=10)
    fall_detector = FallDetector(ar_thresh=1.5, bottom_ratio=0.6, drop_ratio=0.6)
    crowd_detector = CrowdDetector(min_count=5, duration_ms=2000, cooldown_ms=15000, dist_multiplier=2.0)
    fire_detector = FireDetector(fire_temp=args.fire_threshold, critical_temp=80.0,
                                 confirm_frames=3, cooldown=10.0)
    metrics = Metrics()

    # ---- 热成像 ----
    cam = None
    if not args.no_thermal:
        port = args.thermal
        if port is None:
            ports = discover_mi1602()
            if ports:
                port = ports[0]
        if port:
            cam = MI1602(port)
            cam.boot()
            cam.start_stream()
            print('[热成像] 已启动 @ %s' % port)
        else:
            print('[WARN] 未发现热成像，仅可见光')

    # ---- 可见光 ----
    cap = open_webcam(args.webcam)
    if cap is None:
        print('[ERR] 可见光未打开')
        sys.exit(1)
    for _ in range(5):
        cap.read()

    running = [True]

    def stop(sig, frame):
        running[0] = False
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    t0 = time.time()
    last_save = 0.0
    last_stat = t0
    n_vis = 0
    n_th = 0
    n_det = 0
    last_log = {}  # 事件节流：{事件key: 上次记录时间}

    print('\n=== SRP 端侧主程序运行中 (Ctrl+C 停止) ===')
    while running[0]:
        if args.duration > 0 and (time.time() - t0) >= args.duration:
            break

        now = time.time()
        now_ms = int(now * 1000)
        vis_frame = None
        pred = np.empty((0, 6))

        # 1) 可见光 + 检测
        ret, vis_frame = cap.read()
        if ret:
            n_vis += 1
            pred = yolo.detect(vis_frame)
            n_det += 1
            metrics.frames += 1
            metrics.update_detection(pred)

            # 分类：person / vehicle
            persons = []
            for row in pred:
                x1, y1, x2, y2, conf, cls = row
                if cls == PERSON_CLS:
                    persons.append([float(x1), float(y1), float(x2), float(y2)])
                    if now - last_log.get('person', 0) >= args.event_throttle:
                        last_log['person'] = now
                        logger.log('person', {'conf': float(conf),
                                              'bbox': [float(x1), float(y1), float(x2), float(y2)]})
                        metrics.record_event('person')
                elif int(cls) in VEHICLE_CLS:
                    key = 'vehicle_' + yolo.names[int(cls)]
                    if now - last_log.get(key, 0) >= args.event_throttle:
                        last_log[key] = now
                        logger.log('vehicle', {'class': yolo.names[int(cls)], 'conf': float(conf),
                                               'bbox': [float(x1), float(y1), float(x2), float(y2)]})
                        metrics.record_event('vehicle')

            # 目标跟踪 + 倒地（几何 + 时序）
            tracks = tracker.update(persons)
            for f in fall_detector.detect(tracks, vis_frame.shape[:2]):
                if now - last_log.get('fall', 0) >= args.event_throttle:
                    last_log['fall'] = now
                    logger.log('fall', f)
                    metrics.record_event('fall')

            # 聚集（自适应半径 + 持续 + 冷却）
            crowd = crowd_detector.detect(persons, now_ms)
            if crowd:
                logger.log('crowd', crowd)
                metrics.record_event('crowd')

        # 2) 热成像
        th_frame = None
        th_bgr = None
        if cam is not None:
            th_frame, _ = cam.read_frame()
            if th_frame is not None:
                n_th += 1
                th_bgr = thermal_to_bgr(th_frame)

        # 3) 结果级融合（三准则匹配 + 增益合成 + 三色可视化）
        if vis_frame is not None and th_frame is not None:
            vis_dets = yolo.format_detections(pred)
            fusion = fuse(vis_dets, th_frame, vis_frame.shape[:2])
            annotate_fusion(vis_frame, fusion)
            annotate_thermal(th_bgr, fusion)
            metrics.update_fusion(fusion['stats'])
            # 红外发现、可见光漏检的热人体（夜间互补）
            for t in fusion['thermal_only_targets']:
                if now - last_log.get('thermal_person', 0) >= args.event_throttle:
                    last_log['thermal_person'] = now
                    logger.log('thermal_person', t)
                    metrics.record_event('thermal_person')
            # 火灾（连续帧确认 + 分级 + 冷却）
            fire = fire_detector.detect(fusion['fire_alerts'], now)
            if fire:
                logger.log('fire_risk', fire)
                metrics.record_event('fire_risk')
        elif vis_frame is not None:
            # 无热成像：仅画可见光检测框
            yolo.draw(vis_frame, pred)

        # 4) 定期保存
        if now - last_save >= args.save_interval:
            last_save = now
            ts = int(now * 1000)
            if vis_frame is not None:
                cv2.imwrite(os.path.join(args.outdir, 'vis_%d.jpg' % ts), vis_frame)
            if th_bgr is not None:
                th_img = cv2.resize(th_bgr, (640, 480), interpolation=cv2.INTER_NEAREST)
                cv2.imwrite(os.path.join(args.outdir, 'ir_%d.jpg' % ts), th_img)
                np.save(os.path.join(args.outdir, 'ir_%d.npy' % ts), th_frame)
            if vis_frame is not None and th_bgr is not None:
                th_resized = cv2.resize(th_bgr, (vis_frame.shape[1], vis_frame.shape[0]))
                fused_view = np.hstack([vis_frame, th_resized])
                cv2.imwrite(os.path.join(args.outdir, 'fused_%d.jpg' % ts), fused_view)

        # 5) 统计
        if now - last_stat >= 3.0:
            fps_vis = n_vis / max(now - t0, 1e-6)
            fps_det = n_det / max(now - t0, 1e-6)
            print('[统计] 检测%.1ffps 可见光%.1ffps 热成像%d帧 事件%d条' % (
                fps_det, fps_vis, n_th, logger.count))
            last_stat = now

        time.sleep(0.005)

    if cam is not None:
        cam.close()
    if cap is not None:
        cap.release()
    if uploader is not None:
        uploader.stop()
    dt = time.time() - t0
    print('\n[完成] 运行 %.1f 秒，检测 %d 帧，事件 %d 条 -> %s' % (
        dt, n_det, logger.count, logger.path))
    print(metrics.report())


if __name__ == '__main__':
    main()
