# -*- coding: utf-8 -*-
"""
metrics.py — 运行时量化统计（匹配率 / 检出数 / 事件分布）

用于对融合与事件检测做量化记录，运行结束时输出汇总指标，
支撑报告中「验证结果」一节的量化数据（对标：匹配率、检出数、事件频次）。
"""
from collections import Counter


class Metrics:
    def __init__(self):
        self.frames = 0
        self.vis_persons = 0     # 可见光检出 person 总数（累计）
        self.vis_vehicles = 0    # 可见光检出 vehicle 总数（累计）
        self.ir_hotspots = 0     # 红外热点总数（累计）
        self.matched = 0         # 融合成功配对数（累计）
        self.events = Counter()  # 各事件类型 -> 次数

    def update_detection(self, pred, person_cls=0, vehicle_cls=(1, 2, 3, 5, 7)):
        """累计一帧的可见光检出数"""
        for row in pred:
            cls = int(row[5])
            if cls == person_cls:
                self.vis_persons += 1
            elif cls in vehicle_cls:
                self.vis_vehicles += 1

    def update_fusion(self, stats):
        """累计一帧的融合统计（stats 来自 fusion.fuse 返回的 stats）"""
        self.ir_hotspots += stats.get('ir_count', 0)
        self.matched += stats.get('matched_count', 0)

    def record_event(self, event_type):
        self.events[event_type] += 1

    def summary(self):
        return {
            'frames': self.frames,
            'vis_persons': self.vis_persons,
            'vis_vehicles': self.vis_vehicles,
            'ir_hotspots': self.ir_hotspots,
            'matched': self.matched,
            'match_rate': round(self.matched / self.ir_hotspots, 4) if self.ir_hotspots else 0.0,
            'events': dict(self.events),
        }

    def report(self):
        s = self.summary()
        lines = [
            '========== 量化统计汇总 ==========',
            '累计帧数          : %d' % s['frames'],
            '可见光检出 person : %d' % s['vis_persons'],
            '可见光检出 vehicle: %d' % s['vis_vehicles'],
            '红外热点数        : %d' % s['ir_hotspots'],
            '融合成功配对数    : %d' % s['matched'],
            '融合匹配率        : %.2f%%' % (s['match_rate'] * 100),
            '-----------------------------------',
        ]
        for ev, cnt in sorted(s['events'].items()):
            lines.append('事件[%-16s]: %d' % (ev, cnt))
        lines.append('===================================')
        return '\n'.join(lines)
