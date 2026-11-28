# -*- coding: utf-8 -*-
"""
dual_capture.py — 可见光 + 红外 双路同步采集（Atlas 200I DK A2 部署版）

硬件：
    可见光 DS-E15a (UVC, /dev/video0)  +  热成像 MI1602 (USB串口, /dev/ttyACM*)
功能：
    - 双路同步采集，按时间戳保存成对帧
    - 热成像输出伪彩色图 + 原始温度数组(.npy)
    - 无显示器(headless)模式，Ctrl+C 或 --duration 秒后优雅退出

用法：
    python3 dual_capture.py                          # 自动发现端口，保存到 ./dual_output
    python3 dual_capture.py --thermal /dev/ttyACM1 --webcam 0 --duration 30
"""
import os
import sys
import time
import signal
import argparse
import numpy as np

from mi1602_reader import MI1602, discover_mi1602

try:
    import cv2
except ImportError:
    cv2 = None


def open_webcam(index, width=None, height=None):
    """打开可见光摄像头，V4L2 优先，失败降级 CAP_ANY"""
    if cv2 is None:
        return None
    backends = []
    if sys.platform.startswith('linux'):
        backends = [cv2.CAP_V4L2, cv2.CAP_ANY]
    else:
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY]
    for b in backends:
        cap = cv2.VideoCapture(index, b)
        if cap.isOpened():
            if width and height:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print('[可见光] 已打开 index=%d backend=%d 分辨率=%dx%d' % (index, b, w, h))
            return cap
        cap.release()
    return None


def to_bgr(frame_c, vmin=None, vmax=None):
    if vmin is None:
        vmin = np.percentile(frame_c, 2)
    if vmax is None:
        vmax = np.percentile(frame_c, 98)
    span = max(vmax - vmin, 0.1)
    norm = np.clip((frame_c - vmin) / span * 255.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(norm, cv2.COLORMAP_JET)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--thermal', default=None, help='热成像串口（默认自动发现）')
    ap.add_argument('--webcam', type=int, default=0, help='可见光摄像头索引')
    ap.add_argument('--duration', type=float, default=0, help='采集时长秒（0=持续到 Ctrl+C）')
    ap.add_argument('--interval', type=float, default=2.0, help='保存帧对间隔（秒）')
    ap.add_argument('--outdir', default='dual_output', help='输出目录')
    args = ap.parse_args()

    if cv2 is None:
        print('[ERR] opencv 未安装')
        sys.exit(1)

    # ---- 热成像 ----
    port = args.thermal
    if port is None:
        ports = discover_mi1602()
        if not ports:
            print('[ERR] 未发现 MI1602')
            sys.exit(1)
        port = ports[0]
    cam = MI1602(port)
    status = cam.boot()
    print('[热成像] boot -> STATUS=0x%02X' % (status if status is not None else -1))
    info = cam.camera_info()
    print('[热成像] SN=%s FW=%s' % (info.get('sn'), info.get('fw_version')))
    if not cam.start_stream():
        print('[ERR] 热成像启动连续流失败！请检查 USB 供电/重新插拔热成像后重试')
    else:
        print('[热成像] 连续流已启动')

    # ---- 可见光 ----
    cap = open_webcam(args.webcam)
    if cap is None:
        print('[WARN] 可见光未打开，仅采集热成像')
    # 预热可见光（丢弃前几帧）
    if cap is not None:
        for _ in range(5):
            cap.read()
        time.sleep(0.2)

    os.makedirs(args.outdir, exist_ok=True)
    print('输出目录: %s' % os.path.abspath(args.outdir))
    print('按 Ctrl+C 停止...')

    running = [True]

    def stop(sig, frame):
        running[0] = False
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    t0 = time.time()
    last_save = 0.0
    pair_count = 0
    th_frames = 0
    vis_frames = 0
    last_stat = t0
    fail_count = 0

    while running[0]:
        if args.duration > 0 and (time.time() - t0) >= args.duration:
            break

        # 读热成像
        tframe, hdr = cam.read_frame(check_crc=False)
        if tframe is not None:
            th_frames += 1
            fail_count = 0
        else:
            fail_count += 1
            # 连续约 10 次读不到（~5 秒）自动重新初始化，自愈偶发断流
            if fail_count >= 10:
                print('[热成像] 连续读帧失败，自动重新初始化...')
                try:
                    cam.stop_stream()
                    cam.boot()
                    ok = cam.start_stream()
                    print('[热成像] 重新初始化:', 'OK' if ok else '失败（请检查USB连接）')
                except Exception as e:
                    print('[热成像] 重新初始化异常:', e)
                fail_count = 0

        # 读可见光
        vis = None
        if cap is not None:
            ret, vis = cap.read()
            if ret:
                vis_frames += 1

        now = time.time()
        # 每 interval 秒保存一对
        if (tframe is not None) and (now - last_save >= args.interval):
            ts = int(now * 1000)
            ir_png = os.path.join(args.outdir, 'ir_%d.png' % ts)
            vis_png = os.path.join(args.outdir, 'vis_%d.png' % ts)
            ir_npy = os.path.join(args.outdir, 'ir_%d.npy' % ts)

            img = to_bgr(tframe)
            img = cv2.resize(img, (640, 480), interpolation=cv2.INTER_NEAREST)
            cv2.putText(img, 'Tmax=%.1fC Tmin=%.1fC' % (tframe.max(), tframe.min()),
                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imwrite(ir_png, img)
            np.save(ir_npy, tframe)
            if vis is not None:
                cv2.imwrite(vis_png, vis)
            pair_count += 1
            last_save = now

        # 统计
        if now - last_stat >= 3.0:
            dt = now - last_stat
            print('[统计] 热成像%.1ffps 可见光%.1ffps 已保存%d对' % (
                th_frames / max(now - t0, 1e-6), vis_frames / max(now - t0, 1e-6), pair_count))
            last_stat = now

        time.sleep(0.01)

    cam.close()
    if cap is not None:
        cap.release()
    print('\n[完成] 采集 %.1f 秒，保存 %d 对帧到 %s' % (
        time.time() - t0, pair_count, os.path.abspath(args.outdir)))


if __name__ == '__main__':
    main()
