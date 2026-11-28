# -*- coding: utf-8 -*-
"""
cloud_uploader.py — 端侧事件异步回传模块

功能：
    - 后台线程周期性把本地 events.jsonl 里的新事件 POST 到云端
    - 断网/失败时自动重试（事件仍保留在本地，实现"断网缓存、异步回传"）
    - 通过标记文件记录已上传位置，避免重复上传

用法：
    up = CloudUploader(cloud_url='http://127.0.0.1:8000', events_file='events.jsonl')
    up.start()
    ...
    up.stop()
"""
import os
import time
import json
import threading
import urllib.request
import urllib.error

DEFAULT_INTERVAL = 3.0  # 上传间隔（秒）


class CloudUploader:
    def __init__(self, cloud_url, events_file, interval=DEFAULT_INTERVAL,
                 marker_file=None):
        self.cloud_url = cloud_url.rstrip('/')
        self.events_file = events_file
        self.interval = interval
        self.marker_file = marker_file or (events_file + '.marker')
        self._stop = threading.Event()
        self._thread = None
        self.uploaded = 0
        self.failed = 0
        self.online = False
        self._last_offset = self._load_marker()

    def _load_marker(self):
        if os.path.exists(self.marker_file):
            try:
                with open(self.marker_file) as f:
                    return int(f.read().strip())
            except Exception:
                pass
        return 0

    def _save_marker(self, offset):
        try:
            with open(self.marker_file, 'w') as f:
                f.write(str(offset))
        except Exception:
            pass

    def _read_new_events(self):
        """读取自上次上传后的新事件，返回 (list_of_dict, 文件末尾偏移)"""
        events = []
        offset = 0
        if os.path.exists(self.events_file):
            with open(self.events_file, 'r', encoding='utf-8') as f:
                f.seek(self._last_offset)
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            events.append(json.loads(line))
                        except Exception:
                            pass
                offset = f.tell()
        return events, offset

    def _upload(self, events):
        """上传一批事件；返回 True/False"""
        if not events:
            return True
        payload = json.dumps(events, ensure_ascii=False).encode('utf-8')
        req = urllib.request.Request(
            self.cloud_url + '/api/events',
            data=payload,
            headers={'Content-Type': 'application/json'},
            method='POST')
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status == 200
        except Exception:
            return False

    def _loop(self):
        while not self._stop.is_set():
            events, offset = self._read_new_events()
            if events:
                if self._upload(events):
                    self._last_offset = offset
                    self._save_marker(offset)
                    self.uploaded += len(events)
                    if not self.online:
                        print('[回传] 网络恢复，成功上传 %d 条事件' % len(events))
                    self.online = True
                else:
                    self.failed += 1
                    if self.online:
                        print('[回传] 网络不可用，%d 条事件暂存本地（断网缓存）' % len(events))
                    self.online = False
            else:
                self.online = True  # 无新事件，不判定离线
            self._stop.wait(self.interval)

    def start(self):
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        print('[回传] 后台上传线程已启动 -> %s' % self.cloud_url)

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)

    def status(self):
        return {'uploaded': self.uploaded, 'failed': self.failed,
                'online': self.online, 'pending': self._pending_count()}

    def _pending_count(self):
        n = 0
        if os.path.exists(self.events_file):
            with open(self.events_file, encoding='utf-8') as f:
                f.seek(self._last_offset)
                for line in f:
                    if line.strip():
                        n += 1
        return n


if __name__ == '__main__':
    # 自测：向指定云端上传本地事件
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--cloud', default='http://127.0.0.1:8000')
    ap.add_argument('--events', default='events.jsonl')
    args = ap.parse_args()
    up = CloudUploader(args.cloud, args.events, interval=2)
    up.start()
    try:
        while True:
            time.sleep(3)
            print('状态:', up.status())
    except KeyboardInterrupt:
        up.stop()
        print('已停止')
