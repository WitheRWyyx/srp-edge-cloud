# -*- coding: utf-8 -*-
"""
srp_main.py — SRP 端侧主程序（Atlas 200I DK A2）

功能（必做核心）：
    1. 双路同步采集：可见光 DS-E15a + 热成像 MI1602
    2. 可见光 YOLOv5s 目标检测（人体/车辆，昇腾 NPU）
    3. 红外火灾隐患预警（温度阈值）
    4. 聚集事件检测（多人靠近，基于人体框）
    5. 事件生成 + 本地 JSONL 日志（供断网缓存/云端回传）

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
from fusion import fuse, FIRE_TEMP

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


def detect_fire(tframe, threshold=60.0, min_area=5):
    """红外火灾隐患：温度超过阈值的像素成片即告警"""
    hot = tframe > threshold
    area = int(hot.sum())
    if area >= min_area:
        return {
            'max_temp': float(tframe.max()),
            'mean_hot_temp': float(tframe[hot].mean()) if area else 0.0,
            'hot_pixels': area,
            'threshold': threshold,
        }
    return None


def detect_crowd(persons, crowd_dist=120, min_count=3):
    """聚集检测：人与人框中心距离小于 crowd_dist 的数量 >= min_count"""
    if len(persons) < min_count:
        return None
    centers = []
    for x1, y1, x2, y2 in persons:
        centers.append(((x1 + x2) / 2, (y1 + y2) / 2))
    # 连通分量：距离小于阈值的算"相邻"
    n = len(centers)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            dx = centers[i][0] - centers[j][0]
            dy = centers[i][1] - centers[j][1]
            if (dx * dx + dy * dy) ** 0.5 < crowd_dist:
                union(i, j)
    # 统计最大连通组
    from collections import Counter
    cnt = Counter(find(i) for i in range(n))
    max_group = max(cnt.values())
    if max_group >= min_count:
        return {'person_count': len(persons), 'crowd_size': max_group}
    return None


def annotate_fusion(vis_frame, fusion):
    """在可见光画面上叠加融合结果：目标温度标注 + 红外热点/火源/漏检人体"""
    # 可见光目标：框 + 温度（黄色=双模态确认，绿色=仅可见光）
    for t in fusion['targets']:
        x1, y1, x2, y2 = [int(v) for v in t['bbox']]
        color = (0, 255, 255) if t.get('thermal_confirmed') else (0, 255, 0)
        cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)
        label = '%s %.2f T%.1fC' % (t['class'], t['conf'], t['ir_temp']['max'])
        cv2.putText(vis_frame, label, (x1, max(y1 - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    # 红外发现、可见光漏检的热人体（夜间互补）
    for t in fusion['thermal_only_targets']:
        vx, vy = int(t['vis_center'][0]), int(t['vis_center'][1])
        cv2.circle(vis_frame, (vx, vy), 14, (0, 165, 255), 2)
        cv2.putText(vis_frame, 'IR-person %.1fC' % t['max_temp'],
                    (vx + 12, vy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
    # 火源
    for f in fusion['fire_alerts']:
        vx, vy = int(f['vis_center'][0]), int(f['vis_center'][1])
        cv2.circle(vis_frame, (vx, vy), 20, (0, 0, 255), 3)
        cv2.putText(vis_frame, 'FIRE %.1fC' % f['max_temp'],
                    (vx + 14, vy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return vis_frame


def annotate_thermal(th_bgr, fusion):
    """在红外热图（160x120）上标注热点：绿=匹配目标，红=火源，橙=漏检热人体"""
    for h in fusion['hotspots']:
        ix, iy = int(h['center_ir'][0]), int(h['center_ir'][1])
        if h['matched_target'] is not None:
            color = (0, 255, 0)
        elif h['max_temp'] >= FIRE_TEMP:
            color = (0, 0, 255)
        else:
            color = (0, 165, 255)
        cv2.circle(th_bgr, (ix, iy), 4, color, 2)
    return th_bgr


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
    print('[初始化] 加载 YOLOv5s 模型...')
    yolo = YOLODetector(args.model, args.names, conf_thres=0.4, iou_thres=0.5)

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
        vis_frame = None
        pred = np.empty((0, 6))
        # 1) 可见光 + 检测
        ret, vis_frame = cap.read()
        if ret:
            n_vis += 1
            pred = yolo.detect(vis_frame)
            n_det += 1

            # 生成检测事件（带节流，避免同类事件每帧刷屏）
            persons = []
            vehicles = 0
            for row in pred:
                x1, y1, x2, y2, conf, cls = row
                if cls == PERSON_CLS:
                    persons.append((x1, y1, x2, y2))
                    key = 'person'
                    if now - last_log.get(key, 0) >= args.event_throttle:
                        last_log[key] = now
                        logger.log('person', {'conf': float(conf),
                                              'bbox': [float(x1), float(y1), float(x2), float(y2)]})
                    # 简易倒地检测：人体框宽高比过大（横躺）判定为倒地
                    pw, ph = x2 - x1, y2 - y1
                    if ph > 0 and pw / ph > 1.3:
                        if now - last_log.get('fall', 0) >= args.event_throttle:
                            last_log['fall'] = now
                            logger.log('fall', {'conf': float(conf), 'wh_ratio': round(float(pw) / float(ph), 2),
                                                'bbox': [float(x1), float(y1), float(x2), float(y2)]})
                elif int(cls) in VEHICLE_CLS:
                    vehicles += 1
                    key = 'vehicle_' + yolo.names[int(cls)]
                    if now - last_log.get(key, 0) >= args.event_throttle:
                        last_log[key] = now
                        logger.log('vehicle', {'class': yolo.names[int(cls)], 'conf': float(conf),
                                               'bbox': [float(x1), float(y1), float(x2), float(y2)]})
            # 聚集检测
            crowd = detect_crowd(persons)
            if crowd:
                if now - last_log.get('crowd', 0) >= args.event_throttle:
                    last_log['crowd'] = now
                    logger.log('crowd', crowd)

        # 2) 热成像
        th_frame = None
        th_bgr = None
        if cam is not None:
            th_frame, _ = cam.read_frame()
            if th_frame is not None:
                n_th += 1
                th_bgr = thermal_to_bgr(th_frame)

        # 3) 结果级融合（两路结果都可用时做空间对齐 + 关联）
        if vis_frame is not None and th_frame is not None:
            vis_dets = yolo.format_detections(pred)
            fusion = fuse(vis_dets, th_frame, vis_frame.shape[:2])
            annotate_fusion(vis_frame, fusion)
            annotate_thermal(th_bgr, fusion)
            # 融合事件：红外发现但可见光漏检的人（夜间互补）
            for t in fusion['thermal_only_targets']:
                if now - last_log.get('thermal_person', 0) >= args.event_throttle:
                    last_log['thermal_person'] = now
                    logger.log('thermal_person', t)
            # 融合事件：火灾预警（高温热点且无可见光目标）
            for f in fusion['fire_alerts']:
                if now - last_log.get('fire_risk', 0) >= args.event_throttle:
                    last_log['fire_risk'] = now
                    logger.log('fire_risk', f)
        elif vis_frame is not None:
            # 无热成像：仅画可见光检测框
            yolo.draw(vis_frame, pred)

        # 3) 定期保存
        if now - last_save >= args.save_interval:
            last_save = now
            ts = int(now * 1000)
            if vis_frame is not None:
                cv2.imwrite(os.path.join(args.outdir, 'vis_%d.jpg' % ts), vis_frame)
            if th_bgr is not None:
                th_img = cv2.resize(th_bgr, (640, 480), interpolation=cv2.INTER_NEAREST)
                cv2.imwrite(os.path.join(args.outdir, 'ir_%d.jpg' % ts), th_img)
                np.save(os.path.join(args.outdir, 'ir_%d.npy' % ts), th_frame)
            # 融合拼接视图：左可见光(带温度标注) | 右红外(带热点标注)
            if vis_frame is not None and th_bgr is not None:
                th_resized = cv2.resize(th_bgr, (vis_frame.shape[1], vis_frame.shape[0]))
                fused_view = np.hstack([vis_frame, th_resized])
                cv2.imwrite(os.path.join(args.outdir, 'fused_%d.jpg' % ts), fused_view)

        # 4) 统计
        if now - last_stat >= 3.0:
            dt = now - last_stat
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


if __name__ == '__main__':
    main()
