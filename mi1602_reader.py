# -*- coding: utf-8 -*-
"""
mi1602_reader.py — MI1602 (MI48 Panther) 热成像 USB 读取器（自包含，正确实现官方协议）

为什么之前"第一次能跑、之后收不到帧"：
    MI48 不会上电自动出流。必须通过 USB 寄存器协议 (RREG/WREG) 初始化：
        1) 写 FRAME_MODE(0xB1)=0x00 停止残留流
        2) 读 STATUS(0xB6) 等 boot 完成
        3) 写 FRAME_MODE(0xB1)=0x02 进入连续流模式
    之后设备持续推送 GFRA 帧。

数据格式：
    连续流模式下（不带 DATA_TYPE_ADC 位），像素数据是"已补偿温度"，单位 deciKelvin。
    T(℃) = 像素值 / 10 - 273.15  —— 无需自行标定。

依赖：pyserial + numpy（不需要 crcmod / pysenxor 包）
兼容：Windows (COMx) / Linux-Atlas (/dev/ttyACMx)
"""
import time
import serial
import numpy as np

KELVIN_0 = -273.15

MI_VID = 0x0416

REG_FRAME_MODE = 0xB1   # 采集/读出的控制
REG_STATUS     = 0xB6   # 状态
REG_SENXOR_TYPE = 0xBA  # 传感器类型
REG_MODULE_TYPE = 0xBB  # 模组类型
REG_MCU_TYPE    = 0x33  # MCU 类型
REG_FW_VER1     = 0xB2  # 固件版本 (major,minor)
REG_FW_VER2     = 0xB3  # 固件版本 (build)
REG_SENXOR_ID   = 0xE0  # 序列号（连续 6 字节）

BOOTING_UP = 0x20


def crc16_ccitt_false(data_bytes):
    """CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF, no-reflect, no-xorout)"""
    crc = 0xFFFF
    for byte in data_bytes:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def discover_mi1602():
    """扫描串口，返回所有 MI1602 (VID=0x0416) 的端口设备路径列表"""
    import serial.tools.list_ports
    found = []
    for p in serial.tools.list_ports.comports():
        if p.vid == MI_VID:
            found.append(p.device)
    return found


class MI1602:
    def __init__(self, port=None, baud=115200):
        if port is None:
            ports = discover_mi1602()
            if not ports:
                raise RuntimeError("未检测到 MI1602 (VID=0x0416) 设备，请检查 USB 连接")
            port = ports[0]
        self.port = port
        self.ser = serial.Serial(
            port, baud,
            timeout=0.5,
            write_timeout=0.5,
            rtscts=True,
            dsrdtr=True,
        )
        try:
            self.ser.dtr = True
            self.ser.rts = True
        except Exception:
            pass
        time.sleep(0.3)
        self.ser.reset_input_buffer()
        self.ncols, self.nrows = 160, 120
        self.ncols_header = 160                    # 帧头 160 word
        self.data_size = self.ncols * self.nrows   # 19200 word

    # ---------------- 底层 IO ----------------
    def _read_exact(self, n):
        """尽量读满 n 字节；不足返回已读到的内容"""
        if n <= 0:
            return b''
        buf = b''
        deadline = time.time() + 1.0
        while len(buf) < n and time.time() < deadline:
            chunk = self.ser.read(n - len(buf))
            if not chunk:
                break
            buf += chunk
        return buf

    def _write_cmd(self, cmd_str):
        """cmd_str 形如 'RREGB4XXXXXX' 或 'WREGB102XXXX'"""
        full = ('   #' + ('%04X' % len(cmd_str)) + cmd_str).encode('ascii')
        self.ser.reset_input_buffer()
        self.ser.write(full)

    def _read_ack(self):
        """读一个 ACK，返回 (cmd_bytes, data_bytes)；超时/失败返回 (None, None)"""
        # 同步到 '   #'
        while True:
            hdr = self.ser.read(4)
            if hdr in (b'', None):
                return None, None
            if hdr == b'   #':
                break
        _len = self._read_exact(4)
        if len(_len) < 4:
            return None, None
        try:
            ack_len = int(_len.decode('ascii'), 16)
        except (ValueError, UnicodeDecodeError):
            return None, None
        data_len = ack_len - 8
        cmd = self._read_exact(4)
        data = self._read_exact(data_len) if data_len > 0 else b''
        self._read_exact(4)  # checksum（忽略校验）
        return cmd, data

    def regread(self, reg):
        """读一个寄存器（仅用于非流模式），返回 int 或 None"""
        for _ in range(8):
            self._write_cmd('RREG%02XXXXXX' % reg)
            cmd, data = self._read_ack()
            if cmd == b'RREG' and data:
                try:
                    return int(data.decode('ascii'), 16)
                except (ValueError, UnicodeDecodeError):
                    return None
            time.sleep(0.02)
        return None

    def regwrite(self, reg, value):
        """写一个寄存器（仅用于非流模式），返回 True/False"""
        for _ in range(8):
            self._write_cmd('WREG%02X%02XXXX' % (reg, value))
            cmd, _ = self._read_ack()
            if cmd == b'WREG':
                return True
            time.sleep(0.02)
        return False

    def drain(self, timeout=0.4):
        """丢弃输入缓冲区里的所有残留数据（清掉残留 GFRA 帧）"""
        self.ser.reset_input_buffer()
        end = time.time() + timeout
        while time.time() < end:
            try:
                n = self.ser.in_waiting
                if n:
                    self.ser.read(n)
                else:
                    time.sleep(0.02)
            except Exception:
                break

    # ---------------- 启动/停止 ----------------
    def boot(self):
        """停止残留流并等待 boot 完成，返回 STATUS 值"""
        # 1) 盲发停止命令（可能被 GFRA 淹没，不强求 ack）
        self._write_cmd('WREG%02X%02XXXX' % (REG_FRAME_MODE, 0x00))
        time.sleep(0.15)
        # 2) 清空残留
        self.drain()
        # 3) 正式停止（此时应能读到 WREG ack）
        self.regwrite(REG_FRAME_MODE, 0x00)
        time.sleep(0.1)
        self.drain(0.2)
        # 4) 等待 boot 完成
        status = None
        for _ in range(60):
            status = self.regread(REG_STATUS)
            if status is not None and not (status & BOOTING_UP):
                break
            time.sleep(0.05)
        return status

    def start_stream(self, retries=3, verify_timeout=1.5):
        """进入连续流模式，并验证确实能出帧（失败自动重试）。

        仅写 WREG 并不能保证设备真的开始推流（偶发状态异常时不会生效），
        因此这里在写完后主动尝试读一帧来验证；失败则停流重试。
        """
        for _ in range(retries):
            self._write_cmd('WREG%02X%02XXXX' % (REG_FRAME_MODE, 0x02))
            time.sleep(0.15)
            self.drain(0.1)
            t0 = time.time()
            while time.time() - t0 < verify_timeout:
                frame, _ = self.read_frame()
                if frame is not None:
                    return True
                time.sleep(0.02)
            # 本次未出帧，先停一下再重试
            self._write_cmd('WREG%02X%02XXXX' % (REG_FRAME_MODE, 0x00))
            time.sleep(0.1)
        return False

    def stop_stream(self):
        """停止连续流"""
        self._write_cmd('WREG%02X%02XXXX' % (REG_FRAME_MODE, 0x00))
        time.sleep(0.12)
        self.drain(0.1)
        return True

    # ---------------- 读帧 ----------------
    def read_frame(self, check_crc=False):
        """读一帧 GFRA，返回 (temp_c_2darray, header_dict) 或 (None, None)"""
        while True:
            hdr = self.ser.read(4)
            if hdr in (b'', None):
                return None, None
            if hdr == b'   #':
                break
        _len = self._read_exact(4)
        if len(_len) < 4:
            return None, None
        try:
            ack_len = int(_len.decode('ascii'), 16)
        except (ValueError, UnicodeDecodeError):
            return None, None
        data_len = ack_len - 8
        cmd = self._read_exact(4)
        data = self._read_exact(data_len) if data_len > 0 else b''
        self._read_exact(4)  # checksum
        if cmd not in (b'GFRA', b'GFRB'):
            return None, None

        words = np.frombuffer(data, dtype='<u2')
        # 取最后 (帧头 + 像素) 个 word；USB 头大小因 MCU 而异（MI1602 用 Nuvoton，头更大）
        need = self.ncols_header + self.data_size
        if len(words) < need:
            return None, None
        spi = words[-need:]
        hdr_words = spi[:self.ncols_header]
        px_words = spi[self.ncols_header:self.ncols_header + self.data_size]

        temp_c = (px_words.astype(np.float32) / 10.0) + KELVIN_0
        frame = temp_c.reshape((self.nrows, self.ncols))

        header = {
            'frame_counter': int(hdr_words[0]),
            'senxor_temp': int(hdr_words[2]) / 100.0 + KELVIN_0,
            'pixel_max': int(hdr_words[5]) / 10.0 + KELVIN_0,
            'pixel_min': int(hdr_words[6]) / 10.0 + KELVIN_0,
            'crc': int(hdr_words[7]),
        }
        if check_crc:
            px_bytes = px_words.astype('<u2').tobytes()
            header['crc_ok'] = (crc16_ccitt_false(px_bytes) == header['crc'])
        return frame, header

    # ---------------- 相机信息 ----------------
    def camera_info(self):
        senxor_type = self.regread(REG_SENXOR_TYPE)
        module_type = self.regread(REG_MODULE_TYPE)
        mcu_type = self.regread(REG_MCU_TYPE)
        fw1 = self.regread(REG_FW_VER1)
        fw2 = self.regread(REG_FW_VER2)
        sn = [self.regread(REG_SENXOR_ID + i) for i in range(6)]
        fw = None
        if fw1 is not None and fw2 is not None:
            fw = '%d.%d.%d' % ((fw1 >> 4) & 0xF, fw1 & 0xF, fw2)
        sn_hex = ''.join('%02X' % b for b in sn if b is not None)
        return {
            'port': self.port,
            'senxor_type': senxor_type,
            'module_type': module_type,
            'mcu_type': mcu_type,
            'fw_version': fw,
            'sn': ('SN' + sn_hex) if len(sn_hex) == 12 else None,
        }

    def close(self):
        try:
            self.stop_stream()
        except Exception:
            pass
        try:
            self.ser.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


if __name__ == '__main__':
    print('扫描 MI1602 设备...')
    ports = discover_mi1602()
    print('发现端口:', ports if ports else '(无)')
    if not ports:
        raise SystemExit('未发现 MI1602，请检查 USB 连接')
    cam = MI1602(ports[0])
    print('打开:', cam.port)
    status = cam.boot()
    print('STATUS after boot: 0x%02X' % (status if status is not None else -1))
    print('相机信息:', cam.camera_info())
    print('启动连续流:', cam.start_stream())
    for i in range(5):
        frame, hdr = cam.read_frame(check_crc=True)
        if frame is None:
            print('第 %d 帧: 未收到' % (i + 1))
            continue
        print('第 %d 帧: min=%.2f℃ max=%.2f℃ mean=%.2f℃ 中心=%.2f℃ CRC=%s' % (
            i + 1, frame.min(), frame.max(), frame.mean(),
            frame[cam.nrows // 2, cam.ncols // 2],
            hdr.get('crc_ok', '未校验')))
    cam.close()
