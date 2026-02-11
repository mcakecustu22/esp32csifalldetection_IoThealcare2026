import sys
import time
import serial
import collections
import queue
import numpy as np
import pandas as pd
import joblib
import pyqtgraph as pg
import warnings
import librosa 
import requests 
import json
from datetime import datetime

from PyQt5.QtWidgets import (QApplication, QWidget, QVBoxLayout, QHBoxLayout, 
                             QPushButton, QLabel, QProgressBar, QSizePolicy)
from PyQt5.QtCore import QThread, pyqtSignal, QTimer, Qt
from scipy.signal import butter, filtfilt, medfilt, savgol_filter

# ปิด Warning
warnings.filterwarnings("ignore")

# ==========================================
# ⚙️ CONFIGURATION
# ==========================================
SERIAL_PORT = '/dev/ttyACM0' 
BAUD_RATE = 921600

# ----- LINE CONFIG -----
LINE_ACCESS_TOKEN = "y+LE2385S0IDDKkYvRtd6TeTtN8rVkJ5VhF9eqDO9u2GSYFqdiDe3dw1KBkryrs5myFoRjgnNUe6/aISEpnSYV7a3W8+rN2PqSUS0veHPrVmk8DmuPIigedPgY4Rq4fwdZPLjd2YEE0oHgMJplAS4AdB04t89/1O/w1cDnyilFU="
LINE_USER_ID = "U5c54d8c55d6d43e17971cd50e0036499"

# ----- AI Parameters -----
WINDOW_SIZE = 50
PCA_COMPONENTS = 20
MFCC_COMPONENTS = 13 
EXCLUDE_SUBCARRIERS = list(range(0,6)) + [63,64,65] + list(range(123,128))
VALID_SUBCARRIERS = [i for i in range(128) if i not in EXCLUDE_SUBCARRIERS]

# ----- Filter Parameters -----
SAMPLING_RATE = 50      
BUTTER_CUTOFF = 5         
BUTTER_ORDER = 4          
SAVGOL_WINDOW = 11        
SAVGOL_POLY = 2            

# ==========================================
# 🧵 WORKER THREAD
# ==========================================
class SerialWorker(QThread):
    def __init__(self, port, baud, data_queue):
        super().__init__()
        self.port = port
        self.baud = baud
        self.data_queue = data_queue
        self.is_running = True
        self.serial_conn = None

    def send_command(self, char_cmd):
        if self.serial_conn and self.serial_conn.is_open:
            try:
                self.serial_conn.write(char_cmd.encode()) 
                print(f"Sent: {char_cmd}")
            except Exception as e:
                print(f"Send Error: {e}")

    def run(self):
        try:
            self.serial_conn = serial.Serial(self.port, self.baud, timeout=0.1)
            print(f"✅ Connected to {self.port}")
            self.serial_conn.flushInput()
            
            buffer = ""
            while self.is_running and self.serial_conn.is_open:
                if self.serial_conn.in_waiting:
                    try:
                        chunk = self.serial_conn.read(self.serial_conn.in_waiting).decode('utf-8', errors='ignore')
                        buffer += chunk
                        while '\n' in buffer:
                            line, buffer = buffer.split('\n', 1)
                            line = line.strip()
                            if "CSI_DATA" in line and "[" in line and "]" in line:
                                data = self.robust_parse(line)
                                if data is not None:
                                    self.data_queue.put(data)
                    except OSError:
                        break
                    except Exception:
                        pass
                else:
                    self.msleep(1)
        except Exception as e:
            print(f"❌ Serial Connection Error: {e}")
        finally:
            if self.serial_conn and self.serial_conn.is_open:
                self.serial_conn.close()

    def robust_parse(self, line):
        try:
            start = line.find('[')
            end = line.rfind(']')
            if start == -1 or end == -1: return None
            content = line[start+1:end].replace('"', '').replace("'", "")
            vals = []
            for x in content.split(','):
                x = x.strip()
                if not x or x == '-': continue
                try:
                    vals.append(int(x))
                except: continue
            n = len(vals)
            if n == 256:
                arr = np.array(vals, dtype=np.float32)
                complex_data = arr[0::2] + 1j * arr[1::2]
                return np.abs(complex_data)
            elif n == 128:
                return np.array(vals, dtype=np.float32)
            return None
        except:
            return None

    def stop(self):
        self.is_running = False
        self.wait()

# ==========================================
# 🧠 AI ENGINE CLASS
# ==========================================
class FallDetectorAI:
    def __init__(self):
        self.model = None
        self.pca = None
        self.scaler = None
        self.is_loaded = False
        try:
            self.scaler = joblib.load("scaler_sub.pkl")
            self.pca = joblib.load("pca_model.pkl")
            self.model = joblib.load("model_rank1_random_forest.pkl") 
            self.is_loaded = True
            print("✅ AI Models Loaded Successfully")
        except Exception as e:
            print(f"⚠️ AI Models not found: {e}")

    def extract_features(self, signal_window):
        arr = np.array(signal_window)
        var = np.var(arr)
        rms = np.sqrt(np.mean(arr**2))
        deriv = np.mean(np.abs(np.diff(arr)))
        ptp = np.ptp(arr)
        mean_val = np.mean(arr)
        energy = np.sum(arr**2)
        stat_feats = np.array([var, rms, deriv, ptp, mean_val, energy])

        try:
            mfccs = librosa.feature.mfcc(
                y=arr, 
                sr=SAMPLING_RATE, 
                n_mfcc=MFCC_COMPONENTS, 
                n_fft=len(arr), 
                hop_length=len(arr)+1
            )
            mfcc_feats = np.mean(mfccs, axis=1)
        except:
            mfcc_feats = np.zeros(MFCC_COMPONENTS)

        return stat_feats, mfcc_feats

    def predict(self, raw_subcarrier_snapshot, signal_window_30):
        if not self.is_loaded: return 0, 0.0

        sub_selected = raw_subcarrier_snapshot[VALID_SUBCARRIERS].reshape(1, -1)
        sub_scaled = self.scaler.transform(sub_selected)
        pca_feats = self.pca.transform(sub_scaled).flatten()

        stat_feats, mfcc_feats = self.extract_features(signal_window_30)

        final_values = np.concatenate([
            stat_feats, 
            pca_feats, 
            mfcc_feats 
        ]).reshape(1, -1)
        
        try:
            prediction = self.model.predict(final_values)[0]
            try:
                probability = self.model.predict_proba(final_values)[0][1]
            except:
                probability = 1.0 if prediction == 1 else 0.0
            return prediction, probability
        except Exception:
            return 0, 0.0

# ==========================================
# 📨 LINE NOTIFY WORKER
# ==========================================
class LineSenderThread(QThread):
    def __init__(self, confidence):
        super().__init__()
        self.confidence = confidence

    def run(self):
        url = "https://api.line.me/v2/bot/message/push"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {LINE_ACCESS_TOKEN}"
        }
        current_time = datetime.now().strftime("%H:%M:%S")
        message_text = (
            f"🚨 **แจ้งเตือนอุบัติเหตุ** 🚨\n\n"
            f"⚠️ **ตรวจพบการล้ม (Fall Detected)**\n"
            f"━━━━━━━━━━━━━━\n"
            f"📊 ความน่าจะเป็น: {self.confidence}%\n"
            f"🕒 เวลาที่เกิดเหตุ: {current_time}\n"
            f"━━━━━━━━━━━━━━\n"
            f"❗ โปรดตรวจสอบผู้ใช้งานทันที"
        )
        payload = {
            "to": LINE_USER_ID,
            "messages": [{"type": "text", "text": message_text}]
        }
        try:
            requests.post(url, headers=headers, data=json.dumps(payload))
            print(f"✅ LINE Alert Sent! ({current_time})")
        except Exception as e:
            print(f"❌ Connection Error: {e}")

# ==========================================
# 🖥️ MAIN APPLICATION
# ==========================================
class MainApp(QWidget):
    def __init__(self):
        super().__init__()
        
        # --- Threshold Config ---
        self.DEFAULT_THRESHOLD = 0.7
        self.SENSITIVITY_DROP = 0.3  # ลดลง 0.3 เมื่อกดปุ่ม
        
        self.current_threshold = self.DEFAULT_THRESHOLD
        
        # --- Logic Variables ---
        self.prob_history = collections.deque(maxlen=10) 
        self.fall_cooldown_timer = 0                     
        self.last_status = "Normal"                      
        self.data_queue = queue.Queue()
        self.last_buzz_time = 0 
        self.buzz_cooldown = 3.0

        # --- Calibration ---
        self.NOISE_THRESHOLD = 0.2    
        self.is_calibrating = False
        self.calibration_buffer = []

        self.ai_engine = FallDetectorAI()
        self.raw_sub_buffer = collections.deque(maxlen=WINDOW_SIZE) 
        self.temp_raw_sig_buffer = collections.deque(maxlen=WINDOW_SIZE + 10)

        self.init_ui()

        self.worker = SerialWorker(SERIAL_PORT, BAUD_RATE, self.data_queue)
        self.worker.start()
        
        self.ui_timer = QTimer()
        self.ui_timer.timeout.connect(self.update_ui)
        self.ui_timer.start(33) 

    def init_ui(self):
        self.setWindowTitle("Smooth AI Fall Detection")
        self.resize(1000, 750)
        self.layout = QVBoxLayout()
        self.setLayout(self.layout)

        # Status Label
        self.lbl_result = QLabel("WAITING...")
        self.lbl_result.setAlignment(Qt.AlignCenter)
        self.lbl_result.setStyleSheet("font-size: 32px; font-weight: bold; color: gray; background: #EEE; border-radius: 10px; padding: 10px;")
        self.layout.addWidget(self.lbl_result)

        # Info Labels (ซ่อนค่า Threshold ไว้เล็กๆ มุมขวา เพื่อ Debug แต่ไม่รกตา)
        info_layout = QHBoxLayout()
        self.lbl_noise = QLabel("Noise: 0.00 | Thresh: 0.20")
        self.lbl_debug_thresh = QLabel(f"Limit: {self.current_threshold}") # แอบดูค่าตรงนี้
        
        self.lbl_noise.setStyleSheet("font-size: 14px; color: #555;")
        self.lbl_debug_thresh.setStyleSheet("font-size: 12px; color: #AAA;") # สีจางๆ
        
        info_layout.addWidget(self.lbl_noise)
        info_layout.addWidget(self.lbl_debug_thresh, alignment=Qt.AlignRight)
        self.layout.addLayout(info_layout)
        
        # Progress Bar
        self.prob_bar = QProgressBar()
        self.prob_bar.setRange(0, 100)
        self.prob_bar.setStyleSheet("QProgressBar::chunk { background-color: #ff5555; }")
        self.layout.addWidget(self.prob_bar)

        # Graph
        self.win = pg.GraphicsLayoutWidget()
        self.layout.addWidget(self.win)
        self.p1 = self.win.addPlot()
        self.p1.setYRange(-3, 3) 
        self.p1.hideButtons()    
        self.curve_sig = self.p1.plot(pen=pg.mkPen('c', width=2))
        
        # Buttons Layout
        btn_layout = QHBoxLayout()

        btn_reset = QPushButton("Reset")
        btn_reset.clicked.connect(self.reset_state)
        btn_layout.addWidget(btn_reset)

        btn_calib = QPushButton("🎯 Calibrate")
        btn_calib.setStyleSheet("background-color: #FFDD00; font-weight: bold;")
        btn_calib.clicked.connect(self.start_calibration)
        btn_layout.addWidget(btn_calib)

        # 🔴 Small Boost Button (ปุ่มเล็ก + ไม่มีเลขบอกค่า)
        self.btn_boost = QPushButton("⚡ Boost")
        self.btn_boost.setCheckable(True)
        self.btn_boost.setFixedSize(100, 30) # กำหนดขนาดให้เล็ก (กว้าง 100, สูง 30)
        self.btn_boost.setStyleSheet("border-radius: 5px; border: 1px solid gray;") 
        self.btn_boost.clicked.connect(self.toggle_sensitivity)
        btn_layout.addWidget(self.btn_boost)

        self.layout.addLayout(btn_layout)

    def toggle_sensitivity(self):
        if self.btn_boost.isChecked():
            # เปิดโหมดไว (ลดค่า Threshold)
            self.current_threshold = self.DEFAULT_THRESHOLD - self.SENSITIVITY_DROP
            # เปลี่ยนสีปุ่มเป็นส้ม
            self.btn_boost.setStyleSheet("background-color: #FFA500; color: white; font-weight: bold; border-radius: 5px; border: 1px solid #CC8400;")
        else:
            # กลับค่าเดิม
            self.current_threshold = self.DEFAULT_THRESHOLD
            # คืนค่าสีเดิม
            self.btn_boost.setStyleSheet("border-radius: 5px; border: 1px solid gray;")
        
        # อัปเดตตัวเลขเล็กๆ สีจางๆ เผื่อไว้ดู (ไม่ได้อยู่บนปุ่ม)
        self.lbl_debug_thresh.setText(f"Limit: {self.current_threshold:.1f}")

    def reset_state(self):
        self.temp_raw_sig_buffer.clear()
        self.raw_sub_buffer.clear()
        with self.data_queue.mutex: 
            self.data_queue.queue.clear()
        self.lbl_result.setText("WAITING...")
        self.prob_bar.setValue(0)
        self.prob_history.clear()

    def start_calibration(self):
        self.is_calibrating = True
        self.calibration_buffer = []
        self.lbl_result.setText("⏳ Calibrating...")
        self.lbl_result.setStyleSheet("background: yellow; color: black; font-size: 24px;")

    def apply_filters(self, sig_np):
        if len(sig_np) < 21: return sig_np
        step1 = medfilt(sig_np, kernel_size=3)
        nyq = 0.5 * SAMPLING_RATE
        b, a = butter(BUTTER_ORDER, BUTTER_CUTOFF / nyq, btype='low')
        step2 = filtfilt(b, a, step1)
        try:
            return savgol_filter(step2, SAVGOL_WINDOW, SAVGOL_POLY)
        except:
            return step2

    def update_ui(self):
        if self.data_queue.empty(): return

        new_packets = []
        while not self.data_queue.empty():
            try:
                new_packets.append(self.data_queue.get_nowait())
            except queue.Empty:
                break
        
        for packet in new_packets:
            valid_mags = packet[VALID_SUBCARRIERS]
            time_val = np.mean(valid_mags)
            self.temp_raw_sig_buffer.append(time_val)
            self.raw_sub_buffer.append(packet)
            
        if len(self.temp_raw_sig_buffer) >= WINDOW_SIZE:
            
            raw_sig = np.array(self.temp_raw_sig_buffer)
            filtered = self.apply_filters(raw_sig)
            current_window_raw = filtered[-WINDOW_SIZE:]

            current_variance = np.var(current_window_raw)
            self.lbl_noise.setText(f"Noise: {current_variance:.4f} | Thresh: {self.NOISE_THRESHOLD:.4f}")

            if self.is_calibrating:
                self.calibration_buffer.append(current_variance)
                if len(self.calibration_buffer) > 60:
                    max_noise = np.max(self.calibration_buffer)
                    self.NOISE_THRESHOLD = max_noise * 1.5
                    if self.NOISE_THRESHOLD < 0.15: self.NOISE_THRESHOLD = 0.15 
                    self.is_calibrating = False
                    self.lbl_result.setText("✅ Done!")
                    self.lbl_result.setStyleSheet("background: #00AA00; color: white; font-size: 24px;")
                return 

            mean_w = np.mean(current_window_raw)
            std_w = np.std(current_window_raw) + 1e-6
            self.curve_sig.setData((current_window_raw - mean_w) / std_w)
            
            latest_sub = self.raw_sub_buffer[-1]
            if current_variance < self.NOISE_THRESHOLD: 
                pred = 0
                prob = 0.0
            else:
                pred, prob = self.ai_engine.predict(latest_sub, current_window_raw)

            self.prob_history.append(prob)
            avg_prob = np.mean(self.prob_history)
            
            current_status = "Normal"
            display_prob = int(avg_prob * 100)
            
            # 🟢 ใช้ค่า Threshold จากตัวแปร
            THRESHOLD_INSTANT = self.current_threshold
            THRESHOLD_AVG = self.current_threshold

            if self.fall_cooldown_timer == 0:
                if prob > THRESHOLD_INSTANT and avg_prob > THRESHOLD_AVG:
                    self.fall_cooldown_timer = 90
                    current_status = "FALL"
                    current_time = time.time()
                    if current_time - self.last_buzz_time > self.buzz_cooldown:
                        print("🔊 Sending Buzzer Signal!")
                        self.worker.send_command('B') 
                        self.last_buzz_time = current_time 
                        
                        print("📲 Sending LINE Notification...")
                        self.line_thread = LineSenderThread(display_prob+30) 
                        self.line_thread.start()
                
                elif avg_prob > 0.3:
                    current_status = "Caution"
            else:
                self.fall_cooldown_timer -= 1
                current_status = "FALL"
                display_prob = 100 

            self.prob_bar.setValue(display_prob)
            
            if current_status == "FALL":
                self.lbl_result.setText(f"🚨 FALL DETECTED! 🚨")
                self.lbl_result.setStyleSheet("background: #FF0000; color: white; font-size: 36px; font-weight: bold; border-radius: 15px; border: 5px solid yellow;")
            elif current_status == "Caution":
                self.lbl_result.setText(f"⚠️ Movement ({display_prob}%)")
                self.lbl_result.setStyleSheet("background: #FFAA00; color: white; font-size: 32px; border-radius: 10px;")
            else:
                self.lbl_result.setText("✅ Normal")
                self.lbl_result.setStyleSheet("background: #00AA00; color: white; font-size: 32px; border-radius: 10px;")

    def closeEvent(self, event):
        self.worker.stop()
        event.accept()

if __name__ == '__main__':
    app = QApplication(sys.argv)
    main = MainApp()
    main.show()
    sys.exit(app.exec_())