# -*- coding: utf-8 -*-
"""
cloud_server.py — 简易云端事件接收与日志展示服务（零依赖，Python 标准库）

功能：
    POST /api/events    接收端侧上传的事件 JSON（追加到本地日志）
    GET  /api/events    返回所有已接收事件（JSON）
    GET  /              日志查看页面（HTML，自动刷新）

用法：
    python3 cloud_server.py --port 8000
    （可在 Windows PC 或另一台机器上运行，模拟"云端"）
"""
import json
import os
import sys
import argparse
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

EVENTS_FILE = 'cloud_events.jsonl'
_lock = threading.Lock()

HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>SRP 云端事件日志</title>
<style>
body{font-family:monospace;background:#111;color:#ddd;padding:20px}
h1{color:#4af}
table{border-collapse:collapse;width:100%}
td,th{border:1px solid #444;padding:4px 8px;font-size:13px;text-align:left}
th{background:#222;color:#4af}
tr.person{color:#8f8}
tr.vehicle{color:#8cf}
tr.fire_risk{color:#f66;font-weight:bold}
tr.crowd{color:#ff8}
</style></head>
<body>
<h1>SRP 端-云协同 · 云端事件日志</h1>
<p id="meta"></p>
<table id="t"><thead><tr><th>时间</th><th>类型</th><th>详情</th></tr></thead><tbody></tbody></table>
<script>
function load(){
  fetch('/api/events').then(r=>r.json()).then(evs=>{
    document.getElementById('meta').textContent='共 '+evs.length+' 条事件';
    var t=document.getElementById('t').getElementsByTagName('tbody')[0];
    t.innerHTML='';
    evs.slice().reverse().slice(0,200).forEach(e=>{
      var tr=document.createElement('tr');
      tr.className=e.type;
      tr.innerHTML='<td>'+(e.time||'')+'</td><td>'+e.type+'</td><td>'+
        JSON.stringify(e.details).slice(0,160)+'</td>';
      t.appendChild(tr);
    });
  });
}
setInterval(load,2000); load();
</script>
</body></html>"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype='application/json; charset=utf-8'):
        if isinstance(body, str):
            body = body.encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path == '/api/events':
            try:
                length = int(self.headers.get('Content-Length', 0))
                body = self.rfile.read(length).decode('utf-8')
                data = json.loads(body)
                with _lock:
                    with open(EVENTS_FILE, 'a', encoding='utf-8') as f:
                        if isinstance(data, list):
                            # 批量上传：逐条展平写入
                            for ev in data:
                                f.write(json.dumps(ev, ensure_ascii=False) + '\n')
                        else:
                            f.write(json.dumps(data, ensure_ascii=False) + '\n')
                self._send(200, '{"ok": true}')
            except Exception as e:
                self._send(500, json.dumps({'ok': False, 'err': str(e)}))
        else:
            self._send(404, '{"ok": false, "err": "not found"}')

    def do_GET(self):
        if self.path == '/api/events':
            events = []
            with _lock:
                if os.path.exists(EVENTS_FILE):
                    with open(EVENTS_FILE, encoding='utf-8') as f:
                        for line in f:
                            line = line.strip()
                            if line:
                                try:
                                    events.append(json.loads(line))
                                except Exception:
                                    pass
            self._send(200, json.dumps(events, ensure_ascii=False))
        elif self.path in ('/', '/index.html'):
            self._send(200, HTML, 'text/html; charset=utf-8')
        else:
            self._send(404, 'not found', 'text/plain')

    def log_message(self, *args):
        pass  # 静默


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--host', default='0.0.0.0')
    args = ap.parse_args()
    server = HTTPServer((args.host, args.port), Handler)
    print('云端服务已启动: http://%s:%d/' % (args.host, args.port))
    print('事件日志文件: %s' % os.path.abspath(EVENTS_FILE))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\n已停止')
        server.shutdown()


if __name__ == '__main__':
    main()
