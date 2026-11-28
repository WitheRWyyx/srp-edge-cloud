# -*- coding: utf-8 -*-
"""
mi1602_test.py — MI1602 热成像采集测试（生成伪彩色图 + 温度数据）

用法:
    python3 mi1602_test.py                  # 自动发现端口，采集 10 帧保存到 ./thermal_out
    python3 mi1602_test.py -p /dev/ttyACM1  # 指定端口
    python3 mi1602_test.py -n 30            # 采集 30 帧

输出:
    thermal_out/ir_<时间戳>.png   伪彩色热图
    thermal_out/frames.npy        原始温度帧 (N,120,160) float32 摄氏度
"""
import os, time, argparse
import numpy as np
import cv2

from mi1602_reader import MI1602, discover_mi1602


def to_bgr(frame_c, vmin=None, vmax=None):
    """温度帧 -> 伪彩色 BGR 图"""
    if vmin is None:
        vmin = np.percentile(frame_c, 2)
    if vmax is None:
        vmax = np.percentile(frame_c, 98)
    span = max(vmax - vmin, 0.1)
    norm = np.clip((frame_c - vmin) / span * 255.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(norm, cv2.COLORMAP_JET)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-p', '--port', default=None)
    ap.add_argument('-n', '--frames', type=int, default=10)
    ap.add_argument('-o', '--outdir', default='thermal_out')
    args = ap.parse_args()

    port = args.port
    if port is None:
        ports = discover_mi1602()
        if not ports:
            print('[ERR] 未检测到 MI1602 (VID=0x0416)。请检查 USB 连接，或运行: lsusb / dmesg | tail')
            return
        port = ports[0]
    print('使用端口:', port)

    cam = MI1602(port)
    status = cam.boot()
    print('boot 完成, STATUS=0x%02X' % (status if status is not None else -1))
    info = cam.camera_info()
    print('相机信息:', info)
    if not cam.start_stream():
        print('[ERR] 启动连续流失败')
        cam.close()
        return
    print('连续流已启动，等待首帧...')

    os.makedirs(args.outdir, exist_ok=True)
    frames = []
    t0 = time.time()
    got = 0
    while got < args.frames and (time.time() - t0) < 30:
        frame, hdr = cam.read_frame(check_crc=True)
        if frame is None:
            time.sleep(0.01)
            continue
        got += 1
        frames.append(frame)
        img = to_bgr(frame)
        img = cv2.resize(img, (640, 480), interpolation=cv2.INTER_NEAREST)
        cv2.putText(img, 'max=%.1fC min=%.1fC' % (frame.max(), frame.min()),
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        print('帧 %d/%d  max=%.2fC  min=%.2fC  mean=%.2fC  CRC=%s' % (
            got, args.frames, frame.max(), frame.min(), frame.mean(),
            hdr.get('crc_ok', '未校验')))
        cv2.imwrite(os.path.join(args.outdir, 'ir_%d.png' % int(time.time() * 1000)), img)

    cam.close()

    if frames:
        arr = np.stack(frames, axis=0)
        np.save(os.path.join(args.outdir, 'frames.npy'), arr)
        print('\n[OK] 采集 %d 帧，已保存到 %s/' % (len(frames), args.outdir))
        print('     平均温度 %.2fC，全局最高 %.2fC' % (arr.mean(), arr.max()))
    else:
        print('\n[FAIL] 未采集到任何帧。请检查：')
        print('  1) USB 供电是否充足（建议直插开发板后置口或外供电 Hub）')
        print('  2) 是否被其它程序占用端口（先杀掉旧的 python 进程）')
        print('  3) dmesg | grep -i usb 看是否有枚举错误')


if __name__ == '__main__':
    main()
