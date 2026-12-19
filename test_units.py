# -*- coding: utf-8 -*-
"""
test_units.py — 融合 / 事件检测 单元测试（本地模拟数据，无需硬件）

运行：python3 test_units.py
覆盖：
    1. 三准则判定（IoU / 中心距 / 热轮廓包含）
    2. 增益式置信度合成
    3. 完整融合流程（模拟热人体）
    4. 倒地（几何 + 时序）
    5. 聚集（自适应半径 + 持续 + 冷却）
    6. 火灾（连续帧确认 + 分级）
"""
import sys
import os
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from fusion import is_same_target, fuse_confidence, fuse
from events import FallDetector, CrowdDetector, FireDetector

passed = 0
failed = 0


def check(name, cond):
    global passed, failed
    if cond:
        passed += 1
        print("  [PASS] " + name)
    else:
        failed += 1
        print("  [FAIL] " + name)


# ============ 1. 三准则 ============
print("== 1. 三准则判定 is_same_target ==")
diag = 200.0  # 红外 160x120 对角线
box_a = [50, 40, 80, 80]
check("准则一 IoU≥0.5（完全重叠）", is_same_target(box_a, [50, 40, 80, 80], diag))
check("准则二 中心距≤50", is_same_target(box_a, [60, 50, 90, 90], diag))
check("准则三 热轮廓包含", is_same_target(box_a, [55, 45, 75, 75], diag))
check("远离框不匹配", not is_same_target(box_a, [110, 90, 150, 130], diag))

# ============ 2. 增益合成 ============
print("== 2. 增益式置信度合成 ==")
c = fuse_confidence(0.8, 0.6)  # 0.8 + 0.15*(1-0.8)*0.6 = 0.818
check("合成值≈0.818", abs(c - 0.818) < 1e-6)
check("上限不超过 0.995", fuse_confidence(0.999, 0.9) <= 0.995)

# ============ 3. 完整融合 ============
print("== 3. 完整融合流程（模拟 36℃ 热人体）==")
thermal = np.full((120, 160), 25.0, dtype=np.float32)
thermal[50:70, 60:80] = 36.0  # 20x20 热人体
vis_shape = (480, 640)
vis_dets = [{'class': 'person', 'class_id': 0, 'conf': 0.7, 'bbox': [240, 200, 320, 280]}]
res = fuse(vis_dets, thermal, vis_shape)
check("成功配对 1 对", res['stats']['matched_count'] == 1)
check("目标 status=both", res['targets'][0]['status'] == 'both')
check("融合置信度提升(>0.7)", res['targets'][0]['fused_conf'] > 0.7)
check("匹配率=1.0", abs(res['stats']['match_rate'] - 1.0) < 1e-6)

# ============ 4. 倒地 ============
print("== 4. 倒地检测（几何 + 时序）==")
fd = FallDetector(ar_thresh=1.5, bottom_ratio=0.6, drop_ratio=0.6)
frame_shape = (480, 640)
# 高度突降 + 躺姿
track_fall = {'id': 0, 'box': [100, 370, 300, 470], 'heights': deque([200, 200, 200, 100], maxlen=10)}
check("高度突降+躺姿 → 报倒地", len(fd.detect([track_fall], frame_shape)) == 1)
# 站立的宽框（宽高比1.3，无高度突降）—— 修复旧版误判
track_stand = {'id': 1, 'box': [200, 100, 460, 300], 'heights': deque([200, 200, 200, 200], maxlen=10)}
check("站立宽框不报倒地", len(fd.detect([track_stand], frame_shape)) == 0)

# ============ 5. 聚集 ============
print("== 5. 聚集检测（自适应半径 + 持续 + 冷却）==")
cd = CrowdDetector(min_count=5, duration_ms=2000, cooldown_ms=15000, dist_multiplier=2.0)
persons = [[200 + i * 30, 100, 240 + i * 30, 200] for i in range(5)]
check("聚集未满时长不报", cd.detect(persons, 0) is None)
r = cd.detect(persons, 2100)
check("聚集持续后报出(≥5人)", r is not None and r['crowd_size'] >= 5)
# 冷却期内不重复报
check("冷却期内不重复报", cd.detect(persons, 5000) is None)
# 人数不足
cd2 = CrowdDetector(min_count=5, duration_ms=2000, cooldown_ms=15000)
persons2 = [[0, 0, 40, 100], [300, 0, 340, 100], [600, 0, 640, 100]]
check("不足5人不报", cd2.detect(persons2, 0) is None)

# ============ 6. 火灾 ============
print("== 6. 火灾检测（连续帧 + 分级 + 冷却）==")
fired = FireDetector(fire_temp=60, critical_temp=80, confirm_frames=3, cooldown=10)
r = None
for _ in range(3):
    r = fired.detect([{'max_temp': 75.0}], 0.0)
check("连续3帧报 warning(75℃)", r is not None and r['level'] == 'warning')
fired2 = FireDetector(fire_temp=60, critical_temp=80, confirm_frames=3, cooldown=10)
r2 = None
for _ in range(3):
    r2 = fired2.detect([{'max_temp': 95.0}], 0.0)
check("高温报 critical(95℃)", r2 is not None and r2['level'] == 'critical')
fired3 = FireDetector(fire_temp=60, critical_temp=80, confirm_frames=3, cooldown=10)
fired3.detect([{'max_temp': 75.0}], 0.0)
fired3.detect([{'max_temp': 75.0}], 0.0)
r3 = fired3.detect([], 0.0)
check("中断后不报", r3 is None)

print("\n===== 结果：%d 通过，%d 失败 =====" % (passed, failed))
sys.exit(1 if failed else 0)
