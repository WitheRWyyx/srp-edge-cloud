# -*- coding: utf-8 -*-
"""yolo_test.py — YOLOv5s 目标检测单图测试（headless）"""
import sys
import cv2
import numpy as np
from yolo_detector import YOLODetector

MODEL = '/home/HwHiAiUser/samples/notebooks/01-yolov5/yolo.om'
NAMES = '/root/coco_names.txt'
IMG = '/home/HwHiAiUser/samples/notebooks/01-yolov5/world_cup.jpg'
OUT = '/root/yolo_result.jpg'


def main():
    det = YOLODetector(MODEL, NAMES, conf_thres=0.4, iou_thres=0.5)
    img = cv2.imread(IMG)
    if img is None:
        print('[ERR] 无法读取图片', IMG)
        sys.exit(1)
    print('图片尺寸:', img.shape)

    # 预热 + 正式推理
    _ = det.detect(img)
    import time
    t0 = time.time()
    N = 20
    pred = None
    for _ in range(N):
        pred = det.detect(img)
    dt = (time.time() - t0) / N
    print('平均推理耗时: %.1f ms/frame (%.1f fps)' % (dt * 1000, 1.0 / dt))

    print('\n检测结果（%d 个目标）:' % len(pred))
    for d in det.format_detections(pred):
        print('  %-15s conf=%.2f bbox=[%.0f, %.0f, %.0f, %.0f]' % (
            d['class'], d['conf'], d['bbox'][0], d['bbox'][1], d['bbox'][2], d['bbox'][3]))

    out = det.draw(img.copy(), pred)
    cv2.imwrite(OUT, out)
    print('\n已保存标注图:', OUT)


if __name__ == '__main__':
    main()
