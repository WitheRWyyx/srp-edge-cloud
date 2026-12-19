# -*- coding: utf-8 -*-
"""
fusion.py — 可见光 + 红外「结果级多模态融合」（升级版）

计划书要求（必做）：可见光、红外两路分别推理，对检测结果做后处理融合。

融合流程：
    可见光 YOLO 检测（人/车框+置信度）   +   红外温度帧（160x120 温度数组）
        ↓ 可见光框映射到红外图空间（归一化等比对齐，两路均 4:3 视场）
        ↓ 红外连通域提取热轮廓框（bounding box + 温度）
        ↓ 三准则判定「同一目标」（满足其一即配对）：
              准则一 IoU ≥ 0.5
              准则二 中心距 ≤ 0.25 × 红外画面对角线
              准则三 热轮廓包含（小框基本被包含 且 面积比 ∈ [0.10, 1.20]）
        ↓ 增益式置信度合成：conf = min(0.995, hi + α·(1-hi)·lo)，α=0.15，
             红外命中 person 额外 +0.10
        ↓ 三色状态：绿=双路一致 / 青=仅可见光 / 橙=仅红外
        ↓ 仅红外的热点按温度分类：≥60℃ 火源 / 30-42℃ 漏检人体

空间对齐说明：两路相机并排摆放、视场大致重叠、宽高比均 4:3，采用「中心归一化 +
等比映射」近似对齐；中心距/包含准则对轻微平移鲁棒。精确相机标定列为拓展项。
"""
import numpy as np
import cv2

# 人体/发热目标的温度区间（℃）
BODY_TEMP = (30.0, 42.0)
# 明显热源（热点）阈值：需高于背景(约25℃)又能捕获人体(36℃)与火源(60℃+)；
# 取 33℃ 过滤 25℃ 背景及 30~32℃ 微热噪声，避免产生海量假热点
HOTSPOT_TEMP = 33.0
# 火灾隐患阈值
FIRE_TEMP = 60.0
# 增益式融合系数
ALPHA = 0.15
# 红外命中 person 的额外增益
PERSON_GAIN = 0.10


# ---------------- 几何基础 ----------------

def _box_area(box):
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _box_inter(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def box_iou(box_a, box_b):
    inter = _box_inter(box_a, box_b)
    union = _box_area(box_a) + _box_area(box_b) - inter
    return inter / union if union > 0 else 0.0


def box_center(box):
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def box_center_dist(box_a, box_b):
    ca, cb = box_center(box_a), box_center(box_b)
    return float(np.hypot(ca[0] - cb[0], ca[1] - cb[1]))


def is_same_target(box_a, box_b, diag):
    """三准则判定两框是否指向同一目标（满足其一即 True）"""
    # 准则一：IoU ≥ 0.5
    if box_iou(box_a, box_b) >= 0.5:
        return True
    # 准则二：中心距 ≤ 0.25 × 画面对角线
    if box_center_dist(box_a, box_b) <= 0.25 * diag:
        return True
    # 准则三：热轮廓包含（小框基本被包含，且面积比 ∈ [0.10, 1.20]）
    area_a, area_b = _box_area(box_a), _box_area(box_b)
    small, large = min(area_a, area_b), max(area_a, area_b)
    inter = _box_inter(box_a, box_b)
    if small > 0 and inter / small >= 0.8 and 0.10 <= small / large <= 1.20:
        return True
    return False


# ---------------- 坐标映射 ----------------

def vis_to_ir(vis_pt, vis_shape, ir_shape):
    """可见光像素坐标 -> 红外像素坐标（归一化等比映射）"""
    vx, vy = vis_pt
    ir_x = vx / vis_shape[1] * ir_shape[1]
    ir_y = vy / vis_shape[0] * ir_shape[0]
    return ir_x, ir_y


def ir_to_vis(ir_pt, vis_shape, ir_shape):
    """红外像素坐标 -> 可见光像素坐标（归一化等比映射）"""
    ix, iy = ir_pt
    vx = ix / ir_shape[1] * vis_shape[1]
    vy = iy / ir_shape[0] * vis_shape[0]
    return vx, vy


def vis_box_to_ir_box(box, vis_shape, ir_shape):
    """可见光框 -> 红外空间框（中心映射 + 尺寸等比缩放）"""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    w, h = x2 - x1, y2 - y1
    ir_cx, ir_cy = vis_to_ir((cx, cy), vis_shape, ir_shape)
    ir_w = w * ir_shape[1] / vis_shape[1]
    ir_h = h * ir_shape[0] / vis_shape[0]
    return [ir_cx - ir_w / 2, ir_cy - ir_h / 2, ir_cx + ir_w / 2, ir_cy + ir_h / 2]


# ---------------- 置信度 ----------------

def ir_confidence(max_temp):
    """红外热点置信度：人体温度区间内温度越高越可信"""
    if BODY_TEMP[0] <= max_temp <= BODY_TEMP[1]:
        return 0.5 + (max_temp - BODY_TEMP[0]) / (BODY_TEMP[1] - BODY_TEMP[0]) * 0.4
    if max_temp > BODY_TEMP[1]:
        return 0.9
    return 0.4


def fuse_confidence(conf_vis, conf_ir, alpha=ALPHA):
    """增益式置信度合成：conf = min(0.995, hi + α·(1-hi)·lo)"""
    hi = max(conf_vis, conf_ir)
    lo = min(conf_vis, conf_ir)
    return min(0.995, hi + alpha * (1.0 - hi) * lo)


# ---------------- 红外热点 ----------------

def region_temp(thermal, ir_x, ir_y, r=3):
    """提取红外图 (ir_x, ir_y) 附近 r 邻域的温度统计"""
    x0, x1 = max(ir_x - r, 0), min(ir_x + r + 1, thermal.shape[1])
    y0, y1 = max(ir_y - r, 0), min(ir_y + r + 1, thermal.shape[0])
    region = thermal[y0:y1, x0:x1]
    return {
        'mean': float(region.mean()),
        'max': float(region.max()),
        'min': float(region.min()),
    }


def find_hotspots(thermal, threshold=None, min_area=8):
    """检测红外高温区域（热点），返回热点列表（含热轮廓框）。

    threshold 为 None 时自适应：取画面温度中位数 + 5℃（人体比背景约热 10℃，
    加 5℃ 余量既能捕获人体/火源，又能滤除背景波动噪声）。
    """
    if threshold is None:
        threshold = float(np.median(thermal)) + 5.0
    mask = (thermal > threshold).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    spots = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        M = cv2.moments(c)
        if M['m00'] == 0:
            continue
        cx, cy = M['m10'] / M['m00'], M['m01'] / M['m00']
        cmask = np.zeros_like(mask)
        cv2.drawContours(cmask, [c], -1, 1, -1)
        temps = thermal[cmask == 1]
        bx, by, bw, bh = cv2.boundingRect(c)   # 热轮廓框
        spots.append({
            'center_ir': (cx, cy),
            'area': float(area),
            'max_temp': float(temps.max()),
            'mean_temp': float(temps.mean()),
            'box_ir': [float(bx), float(by), float(bx + bw), float(by + bh)],
            'conf_ir': ir_confidence(float(temps.max())),
            'matched': False,
        })
    return spots


# ---------------- 融合主函数 ----------------

def fuse(vis_dets, thermal, vis_shape):
    """结果级融合（三准则匹配 + 增益式置信度合成）。

    vis_dets: list[dict]，每项含 {'class','class_id','conf','bbox':[x1,y1,x2,y2]}
    thermal : (120,160) float32 温度数组（℃）
    vis_shape: (H, W) 可见光画面尺寸

    返回 dict:
        targets             : 融合目标（status: 'both'/'vis_only'，含 fused_conf/ir_temp）
        hotspots            : 全部红外热点
        thermal_only_targets: 仅红外（可见光漏检的热人体）
        fire_alerts         : 仅红外且高温（潜在火源）
        matched_pairs       : [(vis_idx, ir_idx), ...]
        stats               : {vis_count, ir_count, matched_count, match_rate}
    """
    ir_shape = thermal.shape
    # 红外画面对角线（三准则的"画面对角线"）
    diag = float(np.hypot(ir_shape[1], ir_shape[0]))

    # 1) 可见光目标 -> 红外空间框 + 温度
    targets = []
    for det in vis_dets:
        ir_box = vis_box_to_ir_box(det['bbox'], vis_shape, ir_shape)
        cx, cy = box_center(ir_box)
        t = {
            'class': det['class'],
            'class_id': det['class_id'],
            'conf': float(det['conf']),
            'bbox': list(det['bbox']),
            'ir_box': ir_box,
            'ir_temp': region_temp(thermal, int(cx), int(cy), r=3),
            'status': 'vis_only',      # 匹配后改为 'both'
            'fused_conf': float(det['conf']),
        }
        targets.append(t)

    # 2) 红外热点（热轮廓框，自适应阈值）
    spots = find_hotspots(thermal)

    # 3) 三准则匹配 + 增益合成
    matched_pairs = []
    ir_matched = set()
    for i, t in enumerate(targets):
        for j, s in enumerate(spots):
            if j in ir_matched:
                continue
            if is_same_target(t['ir_box'], s['box_ir'], diag):
                t['status'] = 'both'
                t['thermal_confirmed'] = True
                t['matched_hotspot'] = s
                t['ir_conf'] = s['conf_ir']
                fused = fuse_confidence(t['conf'], s['conf_ir'])
                if t['class'] == 'person':
                    fused = min(0.995, fused + PERSON_GAIN)
                t['fused_conf'] = fused
                s['matched'] = True
                matched_pairs.append((i, j))
                ir_matched.add(j)
                break

    # 4) 未匹配的红外热点 -> 仅红外（漏检人体 / 火源）
    thermal_only_targets = []
    fire_alerts = []
    for j, s in enumerate(spots):
        if j in ir_matched:
            continue
        vx, vy = ir_to_vis(s['center_ir'], vis_shape, ir_shape)
        s2 = dict(s)
        s2['vis_center'] = (float(vx), float(vy))
        if s['max_temp'] >= FIRE_TEMP:
            s2['kind'] = 'fire'
            fire_alerts.append(s2)
        elif BODY_TEMP[0] <= s['max_temp'] <= BODY_TEMP[1]:
            s2['kind'] = 'person'
            thermal_only_targets.append(s2)

    # 5) 匹配统计
    ir_count = len(spots)
    matched_count = len(matched_pairs)
    stats = {
        'vis_count': len(targets),
        'ir_count': ir_count,
        'matched_count': matched_count,
        'match_rate': (matched_count / ir_count) if ir_count > 0 else 0.0,
    }

    return {
        'targets': targets,
        'hotspots': spots,
        'thermal_only_targets': thermal_only_targets,
        'fire_alerts': fire_alerts,
        'matched_pairs': matched_pairs,
        'stats': stats,
    }


# ---------------- 可视化 ----------------

# 三色语义：绿=双路一致，青=仅可见光，橙=仅红外
COLOR_BOTH = (0, 255, 0)       # 绿
COLOR_VIS_ONLY = (255, 255, 0)  # 青（BGR 下黄色偏青，用黄更醒目）
COLOR_IR_ONLY = (0, 165, 255)  # 橙
COLOR_FIRE = (0, 0, 255)        # 红


def annotate_fusion(vis_frame, fusion):
    """在可见光画面叠加融合结果（三色框 + 融合置信度 + 温度 + 热点）"""
    for t in fusion['targets']:
        x1, y1, x2, y2 = [int(v) for v in t['bbox']]
        color = COLOR_BOTH if t['status'] == 'both' else COLOR_VIS_ONLY
        cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)
        label = '%s %.2f T%.1fC' % (t['class'], t['fused_conf'], t['ir_temp']['max'])
        cv2.putText(vis_frame, label, (x1, max(y1 - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    for t in fusion['thermal_only_targets']:
        vx, vy = int(t['vis_center'][0]), int(t['vis_center'][1])
        cv2.circle(vis_frame, (vx, vy), 14, COLOR_IR_ONLY, 2)
        cv2.putText(vis_frame, 'IR-person %.1fC' % t['max_temp'],
                    (vx + 12, vy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_IR_ONLY, 1)
    for f in fusion['fire_alerts']:
        vx, vy = int(f['vis_center'][0]), int(f['vis_center'][1])
        cv2.circle(vis_frame, (vx, vy), 20, COLOR_FIRE, 3)
        cv2.putText(vis_frame, 'FIRE %.1fC' % f['max_temp'],
                    (vx + 14, vy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_FIRE, 2)
    return vis_frame


def annotate_thermal(th_bgr, fusion):
    """在红外热图（160x120）上标注热点：绿=匹配目标，红=火源，橙=漏检人体"""
    for h in fusion['hotspots']:
        ix, iy = int(h['center_ir'][0]), int(h['center_ir'][1])
        if h.get('matched'):
            color = COLOR_BOTH
        elif h['max_temp'] >= FIRE_TEMP:
            color = COLOR_FIRE
        else:
            color = COLOR_IR_ONLY
        cv2.circle(th_bgr, (ix, iy), 4, color, 2)
    return th_bgr
