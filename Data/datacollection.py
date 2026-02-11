import serial
import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel
import re
import collections
import time
from scipy.signal import butter, filtfilt, medfilt, savgol_filter
import sys
import csv
import os
from datetime import datetime

# ==========================================
# ⚙️ CONFIGURATION & PARAMETERS
# ==========================================
SERIAL_PORT = 'Your Port'  
BAUD_RATE = 921600
EXPECTED_SUBCARRIERS = 

# --- Parameters การกรองสัญญาณ ---
SAMPLING_RATE = 50        
BUTTER_CUTOFF = 5         
BUTTER_ORDER = 4          
SAVGOL_WINDOW = 11        
SAVGOL_POLY = 2           

# --- Parameters ตัด Spike ---
MAX_JUMP_DB = 3.0         

# --- Parameters การตรวจจับ ---
VARIANCE_WINDOW = 15      
VARIANCE_THRESHOLD = 0.4  
FALL_COOLDOWN = 3.0       

# Data Quality Thresholds
MAX_MAGNITUDE = 1000  # ค่า magnitude สูงสุดที่ยอมรับได้
MIN_MAGNITUDE = 0.1    # ค่า magnitude ต่ำสุด

# Buffer Size
CSV_BUFFER_SIZE = 50  

class MainApp(QWidget):
    def __init__(self):
        super().__init__()
        
        # 1. Setup Data & CSV
        self.connect_serial()
        self.is_recording = False
        self.current_label = 0
        self.packet_count = 0
        self.session_count = 0 
        
        # CSV Buffer
        self.csv_buffer = []
        self.csv_file = None
        self.csv_writer = None

        # 2. Setup UI
        self.setWindowTitle("WiSpeed: Improved CSI Data Recorder")
        self.resize(1000, 700)
        
        # Layout 
        self.layout = QVBoxLayout()
        self.setLayout(self.layout)

        # --- Graph ---
        self.win = pg.GraphicsLayoutWidget(title="WiSpeed: CSI Monitor")
        self.layout.addWidget(self.win)

        # Plot 1: Raw vs Cleaned
        self.p1 = self.win.addPlot(title="Signal Processing")
        self.p1.setLabel('left', 'Power', units='dB')
        self.p1.addLegend()
        
        self.curve_raw = self.p1.plot(pen=pg.mkPen('y', width=2), name="Raw")
        self.curve_clean = self.p1.plot(pen=pg.mkPen('c', width=2), name="Cleaned")

        # Plot 2: Variance
        self.win.nextRow()
        self.p2 = self.win.addPlot(title="Real-time Variance")
        self.curve_var = self.p2.plot(pen='m', name="Variance")
        
        self.inf_line = pg.InfiniteLine(pos=VARIANCE_THRESHOLD, angle=0, 
                                       pen=pg.mkPen('r', style=pg.QtCore.Qt.DashLine))
        self.p2.addItem(self.inf_line)

        # --- Button Control ---
        control_layout = QHBoxLayout()
        
        self.lbl_status = QLabel("Status: NOT RECORDING")
        self.lbl_status.setStyleSheet("font-size: 16px; font-weight: bold; color: gray;")
        control_layout.addWidget(self.lbl_status)

        btn_normal = QPushButton("Record NORMAL (0)")
        btn_normal.setStyleSheet("background-color: green; color: white; padding: 10px;")
        btn_normal.clicked.connect(lambda: self.start_recording(0))
        control_layout.addWidget(btn_normal)

        btn_fall = QPushButton("Record FALL (1)")
        btn_fall.setStyleSheet("background-color: red; color: white; padding: 10px;")
        btn_fall.clicked.connect(lambda: self.start_recording(1))
        control_layout.addWidget(btn_fall)

        btn_stop = QPushButton("STOP Recording")
        btn_stop.setStyleSheet("background-color: #555; color: white; padding: 10px;")
        btn_stop.clicked.connect(self.stop_recording)
        control_layout.addWidget(btn_stop)

        self.layout.addLayout(control_layout)
    
        # Buffers
        self.buffer_size = 200
        self.raw_buffer = collections.deque(maxlen=self.buffer_size)  
        self.clean_buffer = collections.deque(maxlen=self.buffer_size)
        self.var_buffer = collections.deque(maxlen=self.buffer_size)
        
        # Buffer สำหรับเก็บ raw magnitude ที่ผ่าน validation 
        self.raw_magnitude_buffer = collections.deque(maxlen=100)
        
        self.last_fall_time = 0
        self.last_valid_db = None 

        self.timer = QTimer()
        self.timer.timeout.connect(self.update)
        self.timer.start(20) 

    def connect_serial(self):
        try:
            self.ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.1)
            print(f"✅ Connected to {SERIAL_PORT}")
        except Exception as e:
            print(f"❌ Serial Error: {e}")
            self.ser = None 

    # ฟังก์ชันเริ่มอัด - สร้างไฟล์ใหม่ทุกครั้ง
    def start_recording(self, label):
        if self.is_recording:
            self.stop_recording() 
        
        self.is_recording = True
        self.current_label = label
        self.packet_count = 0  
        self.session_count += 1
        
        # สร้างชื่อไฟล์ใหม่สำหรับแต่ละ session
        label_name = "normal" if label == 0 else "fall"
        filename = f"csi_{label_name}_session{self.session_count}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        try:
            # เปิดไฟล์และเก็บ handle ไว้
            self.csv_file = open(filename, mode='w', newline='')
            self.csv_writer = csv.writer(self.csv_file)
            
            #  เขียน Metadata ก่อน
            self.csv_writer.writerow(['# Metadata'])
            self.csv_writer.writerow(['# Timestamp', datetime.now().isoformat()])
            self.csv_writer.writerow(['# Label', label_name])
            self.csv_writer.writerow(['# Sampling_Rate', SAMPLING_RATE])
            self.csv_writer.writerow(['# Subcarriers', EXPECTED_SUBCARRIERS])
            self.csv_writer.writerow(['# Data_Type', 'raw_magnitude_validated'])
            self.csv_writer.writerow(['# Validation', 'passed'])
            self.csv_writer.writerow(['# Filters_Applied', 'none'])
            self.csv_writer.writerow([])  # บรรทัดว่าง
            
            # 🔧 Header ที่ถูกต้อง
            header = ["timestamp", "label", "packet_id"] + [f"sub_{i}" for i in range(EXPECTED_SUBCARRIERS)]
            self.csv_writer.writerow(header)
            
            self.csv_buffer = []
            
            status_text = "NORMAL" if label == 0 else "FALL"
            color = "green" if label == 0 else "red"
            self.lbl_status.setText(f"Recording: {status_text} → {filename}")
            self.lbl_status.setStyleSheet(f"font-size: 14px; font-weight: bold; color: {color};")
            
            print(f"📝 Started recording: {filename}")
            
        except Exception as e:
            print(f"❌ Failed to create CSV: {e}")
            self.is_recording = False

    # 🆕 ฟังก์ชันหยุดอัด - Flush buffer และปิดไฟล์
    def stop_recording(self):
        if not self.is_recording:
            return
            
        self.is_recording = False
        
        # Flush buffer ที่เหลือ
        if self.csv_buffer and self.csv_writer:
            self.csv_writer.writerows(self.csv_buffer)
            self.csv_buffer = []
        
        # ปิดไฟล์
        if self.csv_file:
            self.csv_file.close()
            print(f"✅ Saved {self.packet_count} packets")
            self.csv_file = None
            self.csv_writer = None
        
        self.lbl_status.setText(f"Stopped - Saved {self.packet_count} packets")
        self.lbl_status.setStyleSheet("font-size: 14px; font-weight: bold; color: gray;")

    # 🆕 ฟังก์ชันตรวจสอบคุณภาพข้อมูล
    def validate_magnitude(self, magnitude):
        try:
            if np.any(np.isnan(magnitude)) or np.any(np.isinf(magnitude)):
                return False
            # ลบการเช็ค MIN_MAGNITUDE ออก หรือตั้งเป็น 0
            if np.any(magnitude > 50000): # เช็คแค่ค่าที่สูงเว่อร์เกินจริงพอ
                return False
            return True
        except:
            return False

    # 🆕 ฟังก์ชันบันทึกข้อมูล (ใช้ buffer)
    def save_to_csv(self, magnitude):
        """บันทึก magnitude array (128 subcarriers) โดยใช้ buffer เพื่อเพิ่มประสิทธิภาพ"""
        if not self.is_recording or not self.csv_writer:
            return
        
        try:
            # บันทึก timestamp, label, packet_id, และ 128 subcarriers
            row = [time.time(), self.current_label, self.packet_count] + list(magnitude)
            self.csv_buffer.append(row)
            
            # เขียนเมื่อ buffer เต็ม
            if len(self.csv_buffer) >= CSV_BUFFER_SIZE:
                self.csv_writer.writerows(self.csv_buffer)
                self.csv_file.flush()  # Force write to disk
                self.csv_buffer = []
            
            self.packet_count += 1
            
            # Update UI ทุก 10 packets
            if self.packet_count % 10 == 0:
                label_name = "NORMAL" if self.current_label == 0 else "FALL"
                color = "green" if self.current_label == 0 else "red"
                self.lbl_status.setText(f"Recording {label_name}: {self.packet_count} packets")
                self.lbl_status.setStyleSheet(f"font-size: 14px; font-weight: bold; color: {color};")
                
        except Exception as e:
            print(f"❌ CSV Write Error: {e}")

    def apply_filters(self, data_list):
        if len(data_list) < 21: 
            return data_list
        data_np = np.array(data_list)

        # 1. Median
        step1 = medfilt(data_np, kernel_size=3) 
        
        # 2. Low-pass
        nyq = 0.5 * SAMPLING_RATE
        normal_cutoff = BUTTER_CUTOFF / nyq
        b, a = butter(BUTTER_ORDER, normal_cutoff, btype='low', analog=False)
        step2 = filtfilt(b, a, step1)

        # 3. Savitzky-Golay
        try:
            step3 = savgol_filter(step2, SAVGOL_WINDOW, SAVGOL_POLY)
        except:
            step3 = step2
        
        return step3

    def detect_fall(self):
        if len(self.clean_buffer) < VARIANCE_WINDOW: 
            return

        recent_data = list(self.clean_buffer)[-VARIANCE_WINDOW:]
        current_variance = np.var(recent_data)
        self.var_buffer.append(current_variance)

        if current_variance > VARIANCE_THRESHOLD:
            if time.time() - self.last_fall_time > FALL_COOLDOWN:
                print(f"\n🚨 FALL DETECTED! (Var: {current_variance:.4f})")
                self.last_fall_time = time.time()

    def parse_csi(self, line):
        try:
            match = re.search(r'"\[(.*?)\]"', line)
            if match:
                raw = match.group(1).split(',')
                return [int(x) for x in raw if x != '']
        except: 
            pass
        return None

    def update(self):
        if self.ser and self.ser.in_waiting:
            try:
                # 🔧 อ่านทุก line ใน buffer (กลับมาใช้ while loop)
                while self.ser.in_waiting:
                    line = self.ser.readline().decode('utf-8', errors='ignore').strip()
                    
                    if "CSI_DATA" in line:
                        data = self.parse_csi(line)
                    
                        if data:
                            complex_data = np.array(data)
                            
                            # จัดการข้อมูล Complex
                            if len(complex_data) % 2 != 0: 
                                complex_data = complex_data[:-1]
                            
                            real = complex_data[0::2]
                            imag = complex_data[1::2]
                            magnitude = np.sqrt(real**2 + imag**2)

                            # 🔧 กรองข้อมูลที่ไม่ถูกต้อง
                            if len(magnitude) != EXPECTED_SUBCARRIERS:
                                return
                            
                            # 🆕 ตรวจสอบคุณภาพข้อมูล
                            if not self.validate_magnitude(magnitude):
                                # print(f"⚠️ Invalid data detected - skipped")  # ปิด warning ไว้ไม่งั้นเยอะ
                                return

                            # 🆕 เก็บ raw magnitude ที่ผ่าน validation แล้ว
                            self.raw_magnitude_buffer.append(magnitude.copy())

                            # แสดงกราฟ (ใช้ค่าเฉลี่ย)
                            avg_val = np.mean(magnitude)
                            if avg_val > 0:
                                avg_db = 10 * np.log10(avg_val)
                                self.raw_buffer.append(avg_db)
        
            except Exception as e:
                print(f"⚠️ Update error: {e}")

        # Update Plot
        if len(self.raw_buffer) > 0:
            self.curve_raw.setData(list(self.raw_buffer))

            if len(self.raw_buffer) > 25:
                processed_data = self.apply_filters(list(self.raw_buffer))
                self.curve_clean.setData(processed_data)
                self.clean_buffer = collections.deque(processed_data, maxlen=self.buffer_size)
                self.detect_fall()
                
                # 🆕 บันทึกข้อมูล RAW magnitude (ผ่าน validation แล้ว)
                if self.is_recording and len(self.raw_magnitude_buffer) > 0:
                    # บันทึก magnitude ล่าสุด
                    self.save_to_csv(self.raw_magnitude_buffer[-1])
            else:
                self.curve_clean.setData(list(self.raw_buffer))

        if len(self.var_buffer) > 0:
            self.curve_var.setData(list(self.var_buffer))

    def closeEvent(self, event):
        """ปิดโปรแกรม - ต้อง flush buffer และปิดไฟล์"""
        self.stop_recording()
        if self.ser:
            self.ser.close()
        event.accept()

if __name__ == '__main__':
    app = QApplication(sys.argv)
    main = MainApp()
    main.show()
    sys.exit(app.exec_())