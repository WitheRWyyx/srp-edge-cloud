# -*- coding: utf-8 -*-
"""
yolo_detector.py — YOLOv5s 目标检测器（Atlas NPU, 基于 ais_bench InferSession）

依赖：det_utils.py（Huawei 样例提供，letterbox/scale_coords/nms）+ yolo.om + coco_names.txt
运行前需 source /usr/local/Ascend/ascend-toolkit/set_env.sh
"""
import numpy as np
import cv2
import torch
from ais_bench.infer.interface import InferSession
from det_utils import letterbox, scale_coords, nms


class YOLODetector:
    def __init__(self, model_path, names_path, conf_thres=0.4, iou_thres=0.5,
                 input_shape=(640, 640), device_id=0):
        self.model = InferSession(device_id, model_path)
        self.names = self._load_names(names_path)
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.input_shape = tuple(input_shape)

    @staticmethod
    def _load_names(path):
        names = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    names.append(line)
        return names

    def preprocess(self, image_bgr):
        """letterbox + BGR2RGB + HWC2CHW + float32"""
        img, ratio, pad = letterbox(image_bgr, new_shape=self.input_shape)
        img = img[:, :, ::-1]            # BGR -> RGB
        img = img.transpose(2, 0, 1)     # HWC -> CHW
        img = np.ascontiguousarray(img, dtype=np.float32)
        return img, ratio, pad

    def detect(self, image_bgr):
        """对一张 BGR 图推理，返回 (N,6) ndarray: [x1,y1,x2,y2,conf,cls]（原图坐标）"""
        img, ratio, pad = self.preprocess(image_bgr)
        output = self.model.infer([img])[0]
        output = torch.tensor(output)
        boxout = nms(output, conf_thres=self.conf_thres, iou_thres=self.iou_thres)
        pred = boxout[0].numpy()
        if len(pred):
            scale_coords(self.input_shape, pred[:, :4], image_bgr.shape,
                         ratio_pad=(ratio, pad))
        return pred

    def detect_batch(self, image_bgr_list):
        """批量推理（可选，用于提速）"""
        imgs = []
        metas = []
        for image_bgr in image_bgr_list:
            img, ratio, pad = self.preprocess(image_bgr)
            imgs.append(img)
            metas.append((ratio, pad, image_bgr.shape))
        outputs = self.model.infer(imgs)
        results = []
        for output, (ratio, pad, shape) in zip(outputs, metas):
            out = torch.tensor(output)
            boxout = nms(out, conf_thres=self.conf_thres, iou_thres=self.iou_thres)
            pred = boxout[0].numpy()
            if len(pred):
                scale_coords(self.input_shape, pred[:, :4], shape, ratio_pad=(ratio, pad))
            results.append(pred)
        return results

    def draw(self, image_bgr, pred, color=(0, 255, 0), thickness=2):
        """在图上画框，返回标注后的图"""
        for row in pred:
            x1, y1, x2, y2, conf, cls = row
            if conf < 0.05:
                continue
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            cv2.rectangle(image_bgr, (x1, y1), (x2, y2), color, thickness)
            label = '%s %.2f' % (self.names[int(cls)], conf)
            cv2.putText(image_bgr, label, (x1, max(y1 - 4, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        return image_bgr

    def format_detections(self, pred):
        """把检测结果转成结构化字典列表（供事件判定/云端上传用）"""
        dets = []
        for row in pred:
            x1, y1, x2, y2, conf, cls = row
            dets.append({
                'class': self.names[int(cls)],
                'class_id': int(cls),
                'conf': float(conf),
                'bbox': [float(x1), float(y1), float(x2), float(y2)],
            })
        return dets
