# -*- coding: utf-8 -*-
"""
fusion.py — 可见光 + 红外「结果级多模态融合」

计划书要求（必做）：可见光、红外两路分别推理，对检测结果做后处理融合。
本模块不做图像级/特征级融合（那是拓展项），只做「结果级」融合：

    可见光 YOLO 检测结果（人/车框）  +  红外温度帧（160x120 温度数组）
        ↓ 空间对齐（归一化近似，两路均为 4:3 视场）
        ↓ 结果关联
    融合输出：
        1) 每个可见光目标附加其红外温度（人体/热源测温）
        2) 红外高温热点关联可见光目标（区分「热人体」vs「火源」）
        3) 夜间互补：红外发现的热人体（可见光漏检时补足）
        4) 火灾预警增强：高温热点且可见光无目标 → 潜在火源

空间对齐说明：两路相机并排摆放、视场大致重叠、画面宽高比均为 4:3，
故采用「中心归一化 + 等比映射」近似对齐（未做精确相机内外参标定，列为可拓展优化点）。
"""
import numpy as np
import cv2

# 人体/发热目标的温度区间（℃）
BODY_TEMP = (30.0, 42.0)
# 明显热源（热点）阈值
HOTSPOT_TEMP = 40.0
# 火灾隐患阈值
FIRE_TEMP = 60.0


def vis_to_ir(vis_pt, vis_shape, ir_shape):
    """可见光像素坐标 -> 红外像素坐标（归一化等比映射）"""
    vx, vy = vis_pt
    ir_x = vx / vis_shape[1] * ir_shape[1]
    ir_y = vy / vis_shape[0] * ir_shape[0]
    ir_x = int(np.clip(ir_x, 0, ir_shape[1] - 1))
    ir_y = int(np.clip(ir_y, 0, ir_shape[0] - 1))
    return ir_x, ir_y


def ir_to_vis(ir_pt, vis_shape, ir_shape):
    """红外像素坐标 -> 可见光像素坐标（归一化等比映射）"""
    ix, iy = ir_pt
    vx = ix / ir_shape[1] * vis_shape[1]
    vy = iy / ir_shape[0] * vis_shape[0]
    return vx, vy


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


def find_hotspots(thermal, threshold=HOTSPOT_TEMP, min_area=3):
    """检测红外高温区域（热点），返回热点列表"""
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
        spots.append({
            'center_ir': (cx, cy),
            'area': float(area),
            'max_temp': float(temps.max()),
            'mean_temp': float(temps.mean()),
        })
    return spots


def fuse(vis_dets, thermal, vis_shape):
    """结果级融合。

    vis_dets: list[dict]，每项含 {'class','class_id','conf','bbox':[x1,y1,x2,y2]}
    thermal : (120,160) float32 温度数组（℃）
    vis_shape: (H, W) 可见光画面尺寸

    返回 dict:
        targets            : 可见光目标 + ir_temp / is_hot / thermal_confirmed
        hotspots           : 红外热点 + vis_center / matched_target
        thermal_only_targets: 红外发现但可见光漏检的热人体（夜间互补）
        fire_alerts        : 高温且无可见光目标的潜在火源
    """
    ir_shape = thermal.shape

    # 1) 每个可见光目标 -> 关联红外温度
    targets = []
    for det in vis_dets:
        x1, y1, x2, y2 = det['bbox']
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        ir_x, ir_y = vis_to_ir((cx, cy), vis_shape, ir_shape)
        t = region_temp(thermal, ir_x, ir_y, r=3)
        d = dict(det)
        d['ir_center'] = (ir_x, ir_y)
        d['ir_temp'] = t
        d['is_hot'] = t['max'] >= BODY_TEMP[0]
        targets.append(d)

    # 2) 红外热点 + 关联可见光目标
    spots = find_hotspots(thermal, threshold=HOTSPOT_TEMP)
    hotspots = []
    thermal_only_targets = []
    fire_alerts = []
    for s in spots:
        vx, vy = ir_to_vis(s['center_ir'], vis_shape, ir_shape)
        s2 = dict(s)
        s2['vis_center'] = (vx, vy)
        # 找落在该热点中心附近的可见光目标
        matched = None
        for det in targets:
            x1, y1, x2, y2 = det['bbox']
            if x1 <= vx <= x2 and y1 <= vy <= y2:
                matched = det['class']
                break
        s2['matched_target'] = matched
        hotspots.append(s2)

        if matched is not None:
            # 热点对应可见光目标：双模态确认，标记该目标 thermal_confirmed
            for det in targets:
                if det['class'] == matched:
                    det.setdefault('thermal_confirmed', True)
        else:
            # 热点无可见光目标
            if s['max_temp'] >= FIRE_TEMP:
                fire_alerts.append(s2)                 # 高温 -> 潜在火源
            elif BODY_TEMP[0] <= s['max_temp'] <= BODY_TEMP[1]:
                thermal_only_targets.append(s2)        # 人体温度 -> 可见光漏检的人

    return {
        'targets': targets,
        'hotspots': hotspots,
        'thermal_only_targets': thermal_only_targets,
        'fire_alerts': fire_alerts,
    }
