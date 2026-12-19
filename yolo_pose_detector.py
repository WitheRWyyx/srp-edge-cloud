# -*- coding: utf-8 -*-
"""
yolo_pose_detector.py — YOLOv8-pose 人体关键点检测器（Atlas NPU）

输出解码：YOLOv8-pose 的 om 输出 (1, 56, 8400)，其中
    56 = 4(框 xywh，已做 DFL 积分) + 1(objectness) + 51(17 关键点 × x,y,conf)
    8400 = 3 个尺度的 anchor 数（80×80 + 40×40 + 20×20）

依赖：det_utils.py 的 letterbox/scale_coords；ais_bench InferSession
运行前 source /usr/local/Ascend/ascend-toolkit/set_env.sh
"""
import numpy as np
import cv2
from ais_bench.infer.interface import InferSession
from det_utils import letterbox, scale_coords

# COCO 17 关键点骨架连接（用于画骨架）
SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),          # 头-肩-手
    (5, 6),                                   # 左右肩
    (5, 7), (7, 9), (6, 8), (8, 10),          # 手臂
    (5, 11), (6, 12), (11, 12),               # 躯干
    (11, 13), (13, 15), (12, 14), (14, 16),   # 腿
]
KP_NAMES = ['nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
            'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
            'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
            'left_knee', 'right_knee', 'left_ankle', 'right_ankle']


class YOLOv8PoseDetector:
    def __init__(self, model_path, conf_thres=0.4, iou_thres=0.5,
                 input_shape=(640, 640), device_id=0):
        self.model = InferSession(device_id, model_path)
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.input_shape = tuple(input_shape)

    def preprocess(self, image_bgr):
        img, ratio, pad = letterbox(image_bgr, new_shape=self.input_shape)
        img = img[:, :, ::-1]            # BGR -> RGB
        img = img.transpose(2, 0, 1)     # HWC -> CHW
        img = np.ascontiguousarray(img, dtype=np.float32)
        return img, ratio, pad

    def detect(self, image_bgr):
        """检测人体关键点，返回 list[dict]，每项含 bbox/conf/kpts"""
        img, ratio, pad = self.preprocess(image_bgr)
        out = self.model.infer([img])[0]           # (1, 56, 8400)
        return self._postprocess(out, image_bgr.shape, ratio, pad)

    def _postprocess(self, out, orig_shape, ratio, pad):
        pred = out[0].T                                 # (8400, 56)
        boxes = pred[:, :4]                             # cx,cy,w,h
        obj_conf = pred[:, 4]                           # objectness
        kpts = pred[:, 5:].reshape(-1, 17, 3)           # (8400, 17, 3)

        # 1) 按 objectness 筛选
        mask = obj_conf > self.conf_thres
        boxes, obj_conf, kpts = boxes[mask], obj_conf[mask], kpts[mask]
        if len(boxes) == 0:
            return []

        # 2) xywh -> xyxy（相对 640）
        xyxy = np.empty_like(boxes)
        xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
        xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
        xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
        xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2

        # 3) 关键点坐标从 640 缩放回原图
        kpts_xy = kpts[:, :, :2].copy()
        kpts_xy = self._scale_points(kpts_xy, orig_shape, ratio, pad)
        # 关键点置信度不变
        kpts_conf = kpts[:, :, 2:3]

        # 4) NMS（按 objectness）
        keep = self._nms(xyxy, obj_conf)
        xyxy, obj_conf = xyxy[keep], obj_conf[keep]
        kpts_xy, kpts_conf = kpts_xy[keep], kpts_conf[keep]

        # 5) 框缩放回原图
        scale_coords(self.input_shape, xyxy, orig_shape, ratio_pad=(ratio, pad))

        results = []
        for i in range(len(xyxy)):
            results.append({
                'bbox': xyxy[i].tolist(),
                'conf': float(obj_conf[i]),
                'kpts': np.concatenate([kpts_xy[i], kpts_conf[i]], axis=1).tolist(),
            })
        return results

    def _scale_points(self, pts, orig_shape, ratio, pad):
        """关键点 (N,17,2) 从 640 空间缩放回原图"""
        p = pts.copy()
        # 减去 pad，除以 ratio
        p[:, :, 0] = (p[:, :, 0] - pad[0]) / ratio[0]
        p[:, :, 1] = (p[:, :, 1] - pad[1]) / ratio[1]
        return p

    def _nms(self, boxes, scores):
        """按 objectness 做 NMS，返回保留索引"""
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
            order = order[1:][iou <= self.iou_thres]
        return np.array(keep, dtype=int)


def draw_pose(image_bgr, results, color=(0, 255, 0)):
    """在图上画关键点和骨架"""
    for r in results:
        x1, y1, x2, y2 = [int(v) for v in r['bbox']]
        cv2.rectangle(image_bgr, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image_bgr, '%.2f' % r['conf'], (x1, max(y1 - 4, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        kpts = np.array(r['kpts'])
        for kx, ky, kc in kpts:
            if kc < 0.3:
                continue
            cv2.circle(image_bgr, (int(kx), int(ky)), 3, color, -1)
        for a, b in SKELETON:
            if kpts[a][2] < 0.3 or kpts[b][2] < 0.3:
                continue
            p1 = (int(kpts[a][0]), int(kpts[a][1]))
            p2 = (int(kpts[b][0]), int(kpts[b][1]))
            cv2.line(image_bgr, p1, p2, color, 1)
    return image_bgr


if __name__ == '__main__':
    import sys
    det = YOLOv8PoseDetector('/root/yolov8s_pose.om', conf_thres=0.4)
    img = cv2.imread(sys.argv[1] if len(sys.argv) > 1 else 'test.jpg')
    if img is None:
        print('请提供图片路径')
        sys.exit(1)
    res = det.detect(img)
    print('检测到', len(res), '个人')
    for r in res:
        print('  conf=%.2f bbox=%s' % (r['conf'], [int(v) for v in r['bbox']]))
    draw_pose(img, res)
    cv2.imwrite('/root/pose_result.jpg', img)
    print('已保存 pose_result.jpg')
