import sys
import serial
import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication
import re
import collections

# ==========================================
# ⚙️ CONFIGURATION
# ==========================================
SERIAL_PORT = 'Your port'  
BAUD_RATE = 921600
WINDOW_SIZE = 100  

class MainApp:
    def __init__(self):
        try:
            self.ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.1)
            print(f"✅ Connected to {SERIAL_PORT}")
        except Exception as e:
            print(f"❌ Serial Error: {e}")
            sys.exit(1)

        self.app = QApplication([])
        self.win = pg.GraphicsLayoutWidget(show=True, title="WiSpeed: ACF Average")
        self.win.resize(1000, 600)

        # Plot 1: Power
        self.p1 = self.win.addPlot(title="Raw CSI Power (Avg across subcarriers)")
        self.p1.setLabel('left', 'Power', units='dB')
        self.curve_power = self.p1.plot(pen='y')
        self.power_display_buffer = collections.deque(maxlen=200)

        self.win.nextRow()

        # Plot 2: ACF
        self.p2 = self.win.addPlot(title="Averaged ACF (Mean of subcarrier ACFs)")
        self.p2.setLabel('left', 'Correlation')
        self.p2.setLabel('bottom', 'Lag')
        self.p2.setYRange(-1, 1)
        self.p2.showGrid(x=True, y=True)
        self.curve_acf = self.p2.plot(pen='c', width=2)

        self.csi_matrix_buffer = collections.deque(maxlen=WINDOW_SIZE)
        
        # [FIX 1] ตัวแปรสำหรับจำค่าจำนวน Subcarrier ที่ถูกต้อง
        self.expected_subcarriers = None 

        self.timer = QTimer()
        self.timer.timeout.connect(self.update)
        self.timer.start(20)

    def parse_csi(self, line):
        try:
            match = re.search(r'"\[(.*?)\]"', line)
            if match:
                raw = match.group(1).split(',')
                return [int(x) for x in raw if x != '']
        except: pass
        return None

    def calculate_average_acf(self, csi_matrix, M=100):
        """
        M: จำนวน samples สำหรับคำนวณ ACF (ตาม paper)
        """
        data = np.array(csi_matrix)
    
        # ✅ เอาแค่ M samples ล่าสุด
        if len(data) > M:
            data = data[-M:]  # ⬅️ แก้ตรงนี้
    
        mean_centered = data - np.mean(data, axis=0)
        acfs = []
        num_subcarriers = data.shape[1]

        for i in range(num_subcarriers):
            col = mean_centered[:, i]
            if np.var(col) < 1e-9: 
                continue
        
            # ✅ np.correlate ใช้ได้ถูกต้อง
            corr = np.correlate(col, col, mode='full')
            corr = corr[corr.size // 2:]
            corr /= (corr[0] + 1e-9)
            acfs.append(corr)

        if len(acfs) > 0:
            return np.mean(acfs, axis=0)
        return None

    def update(self):
        while self.ser.in_waiting:
            try:
                line = self.ser.readline().decode('utf-8', errors='ignore').strip()
                if "CSI_DATA" in line:
                    data = self.parse_csi(line)
                    if data:
                        complex_data = np.array(data)
                        real, imag = complex_data[0::2], complex_data[1::2]
                        
                        if len(real) > 0:
                            power_per_subcarrier = real**2 + imag**2
                            
                            # ==================================================
                            # [FIX 2] ตรวจสอบความยาวข้อมูลก่อนใส่ Buffer
                            # ==================================================
                            
                            # ถ้าเป็น Packet แรก ให้จำความยาวไว้เป็นมาตรฐาน
                            if self.expected_subcarriers is None:
                                self.expected_subcarriers = len(power_per_subcarrier)
                                print(f"🔒 Locked Subcarriers Count: {self.expected_subcarriers}")
                            
                            # ถ้าความยาวไม่เท่ากับมาตรฐาน ให้โยนทิ้ง (Drop Packet)
                            if len(power_per_subcarrier) != self.expected_subcarriers:
                                # print(f"⚠️ Dropped: Got {len(power_per_subcarrier)}, Expected {self.expected_subcarriers}")
                                continue 
                            
                            # ==================================================

                            self.csi_matrix_buffer.append(power_per_subcarrier)

                            avg_power_db = 10 * np.log10(np.mean(power_per_subcarrier) + 1e-9)
                            self.power_display_buffer.append(avg_power_db)

            except Exception as e:
                pass

        if len(self.power_display_buffer) > 0:
            self.curve_power.setData(list(self.power_display_buffer))

        # ต้องเช็คว่า Buffer มีข้อมูลพอสมควรก่อนคำนวณ
        if len(self.csi_matrix_buffer) >= WINDOW_SIZE:
            avg_acf = self.calculate_average_acf(self.csi_matrix_buffer)
            if avg_acf is not None:
                self.curve_acf.setData(avg_acf)

    def start(self):
        sys.exit(self.app.exec_())

if __name__ == '__main__':
    main = MainApp()
    main.start()