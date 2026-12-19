# -*- coding: utf-8 -*-
"""
events.py — 事件检测模块（目标跟踪 / 倒地 / 聚集 / 火灾）

各事件检测器维护跨帧状态，用于：
    - 倒地：时序判据（人体框高度突降）+ 几何判据（横躺宽高比 + 底部位置）
    - 聚集：自适应半径（2×中位人宽）+ 持续时长 + 冷却
    - 火灾：连续帧确认 + 分级（warning/critical）+ 冷却
"""
import time
import numpy as np
from collections import deque, Counter


# ---------------- 目标跟踪 ----------------

def box_iou(a, b):
    """两框交并比"""
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class PersonTracker:
    """简单 IoU 关联的目标跟踪，维护每个目标最近 N 帧的框高度历史"""

    def __init__(self, iou_thresh=0.3, history_len=10):
        self.iou_thresh = iou_thresh
        self.history_len = history_len
        self.tracks = {}
        self.next_id = 0

    def update(self, person_boxes):
        """输入本帧所有人体框，返回更新后的 track 列表"""
        matched_ids = set()
        new_tracks = {}
        for box in person_boxes:
            best_id, best_iou = None, 0.0
            for tid, t in self.tracks.items():
                if tid in matched_ids:
                    continue
                iou = box_iou(box, t['box'])
                if iou > best_iou:
                    best_iou, best_id = iou, tid
            if best_id is not None and best_iou >= self.iou_thresh:
                t = self.tracks[best_id]
                t['box'] = box
                t['heights'].append(box[3] - box[1])
                t['last_seen'] = time.time()
                new_tracks[best_id] = t
                matched_ids.add(best_id)
            else:
                tid = self.next_id
                self.next_id += 1
                new_tracks[tid] = {
                    'id': tid,
                    'box': box,
                    'heights': deque([box[3] - box[1]], maxlen=self.history_len),
                    'last_seen': time.time(),
                }
        self.tracks = new_tracks
        return list(self.tracks.values())


# ---------------- 倒地检测 ----------------

class FallDetector:
    """倒地：几何判据（横躺宽高比 + 底部位置）+ 时序判据（框高度突降），两者都满足才报"""

    def __init__(self, ar_thresh=1.5, bottom_ratio=0.6, drop_ratio=0.6):
        self.ar_thresh = ar_thresh
        self.bottom_ratio = bottom_ratio
        self.drop_ratio = drop_ratio

    def detect(self, tracks, frame_shape):
        falls = []
        for t in tracks:
            box = t['box']
            x1, y1, x2, y2 = box
            w, h = x2 - x1, y2 - y1
            if h <= 0:
                continue
            ar = w / h
            # 几何：横躺（宽高比大）且框底边在画面下部（贴地）
            lying = ar > self.ar_thresh and (y2 / frame_shape[0]) > self.bottom_ratio
            # 时序：最近几帧框高度突降（正在倒下）
            hs = list(t['heights'])
            falling = False
            if len(hs) >= 3:
                prev = float(np.mean(hs[:-1]))
                cur = float(hs[-1])
                falling = prev > 0 and cur / prev < self.drop_ratio
            if falling and lying:
                falls.append({
                    'track_id': t['id'],
                    'bbox': [float(x1), float(y1), float(x2), float(y2)],
                    'wh_ratio': round(float(ar), 2),
                    'height_drop': round(float(hs[-2] / hs[-1]) if len(hs) >= 2 else 0.0, 2),
                })
        return falls


# ---------------- 聚集检测 ----------------

class CrowdDetector:
    """聚集：空间聚类，半径=2×中位人宽，人数≥min_count，持续≥duration_ms，冷却 cooldown_ms"""

    def __init__(self, min_count=5, duration_ms=2000, cooldown_ms=15000, dist_multiplier=2.0):
        self.min_count = min_count
        self.duration_ms = duration_ms
        self.cooldown_ms = cooldown_ms
        self.dist_multiplier = dist_multiplier
        self.crowd_start_ms = None
        self.last_report_ms = -cooldown_ms  # 初始允许立即报（冷却从首次报出才开始）

    def _cluster_size(self, boxes, radius):
        n = len(boxes)
        centers = [((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0) for b in boxes]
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
                d = float(np.hypot(centers[i][0] - centers[j][0], centers[i][1] - centers[j][1]))
                if d < radius:
                    union(i, j)
        return max(Counter(find(i) for i in range(n)).values())

    def detect(self, person_boxes, now_ms):
        if len(person_boxes) < self.min_count:
            self.crowd_start_ms = None
            return None
        widths = [b[2] - b[0] for b in person_boxes]
        median_w = float(np.median(widths))
        radius = self.dist_multiplier * max(median_w, 1e-6)
        max_cluster = self._cluster_size(person_boxes, radius)
        if max_cluster >= self.min_count:
            if self.crowd_start_ms is None:
                self.crowd_start_ms = now_ms
            if (now_ms - self.crowd_start_ms) >= self.duration_ms:
                if (now_ms - self.last_report_ms) >= self.cooldown_ms:
                    self.last_report_ms = now_ms
                    return {
                        'person_count': len(person_boxes),
                        'crowd_size': int(max_cluster),
                        'radius': round(radius, 1),
                        'median_width': round(median_w, 1),
                    }
        else:
            self.crowd_start_ms = None
        return None


# ---------------- 火灾检测 ----------------

class FireDetector:
    """火灾：连续帧确认 + 分级（warning ≥60℃ / critical ≥80℃）+ 冷却"""

    def __init__(self, fire_temp=60.0, critical_temp=80.0, confirm_frames=3, cooldown=10.0):
        self.fire_temp = fire_temp
        self.critical_temp = critical_temp
        self.confirm_frames = confirm_frames
        self.cooldown = cooldown
        self.confirm_count = 0
        self.last_report = -cooldown  # 初始允许立即报（冷却从首次报出才开始）

    def detect(self, fire_alerts, now):
        """fire_alerts: 融合输出的火源列表（含 max_temp）"""
        if fire_alerts:
            max_temp = max(f['max_temp'] for f in fire_alerts)
            self.confirm_count += 1
        else:
            self.confirm_count = 0
            return None
        if self.confirm_count >= self.confirm_frames:
            if now - self.last_report >= self.cooldown:
                self.last_report = now
                level = 'critical' if max_temp >= self.critical_temp else 'warning'
                return {
                    'level': level,
                    'max_temp': round(float(max_temp), 1),
                    'confirm_frames': self.confirm_count,
                }
        return None
