# -*- coding: utf-8 -*-
"""mi1602_probe.py — 诊断：设备到底有没有输出原始字节"""
import serial, time, sys

port = '/dev/ttyACM1'
ser = serial.Serial(port, 115200, timeout=0.5, write_timeout=0.5, rtscts=True, dsrdtr=True)
try:
    ser.dtr = True; ser.rts = True
except Exception:
    pass
time.sleep(0.3)
ser.reset_input_buffer()

def wcmd(s):
    full = ('   #' + ('%04X' % len(s)) + s).encode('ascii')
    ser.reset_input_buffer()
    ser.write(full)

def read_ack():
    while True:
        h = ser.read(4)
        if h in (b'', None):
            return None, None
        if h == b'   #':
            break
    l = ser.read(4)
    if len(l) < 4:
        return None, None
    try:
        alen = int(l.decode('ascii'), 16)
    except Exception:
        return None, None
    dl = alen - 8
    c = ser.read(4)
    d = ser.read(dl) if dl > 0 else b''
    ser.read(4)
    return c, d

# 1) 停止残留流
wcmd('WREGB100XXXX')
time.sleep(0.15)
ser.reset_input_buffer()

# 2) 读 STATUS
wcmd('RREGB6XXXXXX')
c, d = read_ack()
print('STATUS ack: cmd=%r data=%r' % (c, d))

# 3) 启动连续流
wcmd('WREGB102XXXX')
c, d = read_ack()
print('START ack: cmd=%r data=%r' % (c, d))

# 4) 读原始字节 3 秒
time.sleep(0.2)
ser.reset_input_buffer()
t0 = time.time()
total = 0
first = b''
while time.time() - t0 < 3:
    chunk = ser.read(4096)
    if chunk:
        total += len(chunk)
        if len(first) < 64:
            first += chunk
print('3 秒收到字节数: %d' % total)
print('前 64 字节 repr: %r' % first[:64])
print('前 64 字节 hex : %s' % first[:64].hex())
ser.close()
