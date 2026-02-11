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
import librosa # <--- เพิ่ม librosa สำหรับ MFCC

import requests # <--- อย่าลืม pip install requests
import json
from datetime import datetime



LINE_ACCESS_TOKEN = "y+LE2385S0IDDKkYvRtd6TeTtN8rVkJ5VhF9eqDO9u2GSYFqdiDe3dw1KBkryrs5myFoRjgnNUe6/aISEpnSYV7a3W8+rN2PqSUS0veHPrVmk8DmuPIigedPgY4Rq4fwdZPLjd2YEE0oHgMJplAS4AdB04t89/1O/w1cDnyilFU="

USER_ID = "U5c54d8c55d6d43e17971cd50e0036499"

from PyQt5.QtWidgets import (QApplication, QWidget, QVBoxLayout, QHBoxLayout, 
                             QPushButton, QLabel, QProgressBar)
from PyQt5.QtCore import QThread, pyqtSignal, QTimer, Qt
from scipy.signal import butter, filtfilt, medfilt, savgol_filter

# ปิด Warning เพื่อความเร็ว
warnings.filterwarnings("ignore")

# ==========================================
# ⚙️ CONFIGURATION
# ==========================================
SERIAL_PORT = '/dev/ttyACM0' 
BAUD_RATE = 921600

# ----- AI Parameters -----
WINDOW_SIZE = 50
PCA_COMPONENTS = 20
MFCC_COMPONENTS = 13 # <--- จำนวน Feature MFCC
EXCLUDE_SUBCARRIERS = list(range(0,6)) + [63,64,65] + list(range(123,128))
VALID_SUBCARRIERS = [i for i in range(128) if i not in EXCLUDE_SUBCARRIERS]

# ----- Filter Parameters -----
SAMPLING_RATE = 50      
BUTTER_CUTOFF = 5         
BUTTER_ORDER = 4          
SAVGOL_WINDOW = 11        
SAVGOL_POLY = 2           

# ==========================================
# 🧵 WORKER THREAD (อ่านใส่ Queue อย่างเดียว)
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
                # ส่งตัวอักษรเดียว เช่น 'B' ไปที่ ESP32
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
                    except Exception as e:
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
            if n == 256: # Complex
                arr = np.array(vals, dtype=np.float32)
                complex_data = arr[0::2] + 1j * arr[1::2]
                return np.abs(complex_data)
            elif n == 128: # Magnitude
                return np.array(vals, dtype=np.float32)
            return None
        except:
            return None

    def stop(self):
        self.is_running = False
        self.wait()

# ==========================================
# 🧠 AI ENGINE CLASS (แก้ไขเพิ่ม MFCC)
# ==========================================
class FallDetectorAI:
    def __init__(self):
        self.model = None
        self.pca = None
        self.scaler = None
        self.is_loaded = False

        try:
            # โหลด Model
            self.scaler = joblib.load("scaler_sub.pkl")
            self.pca = joblib.load("pca_model.pkl")
            # อย่าลืมแก้ชื่อไฟล์นี้เป็นอันดับ 1 ของคุณ (เช่น model_rank1_random_forest.pkl)
            self.model = joblib.load("model_rank1_random_forest.pkl") 
            self.is_loaded = True
            print("✅ AI Models Loaded Successfully (PCA + Stats + MFCC)")
        except Exception as e:
            print(f"⚠️ AI Models not found: {e}")

    def extract_features(self, signal_window):
        arr = np.array(signal_window)

        # --- 1. Statistical Features (6 features) ---
        var = np.var(arr)
        rms = np.sqrt(np.mean(arr**2))
        deriv = np.mean(np.abs(np.diff(arr)))
        ptp = np.ptp(arr)
        mean_val = np.mean(arr)
        energy = np.sum(arr**2)
        stat_feats = np.array([var, rms, deriv, ptp, mean_val, energy])

        # --- 2. MFCC Features (13 features) ---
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

        # 1. PCA (20 features)
        sub_selected = raw_subcarrier_snapshot[VALID_SUBCARRIERS].reshape(1, -1)
        sub_scaled = self.scaler.transform(sub_selected)
        pca_feats = self.pca.transform(sub_scaled).flatten()

        # 2. Extract Time & Freq Features
        stat_feats, mfcc_feats = self.extract_features(signal_window_30)

        # 3. Combine: ต้องเรียงลำดับให้เหมือนตอน Train เป๊ะๆ!
        # ลำดับจาก code train ล่าสุดคือ: Stats + PCA + MFCC
        final_values = np.concatenate([
            stat_feats,   # 6 ตัว
            pca_feats,    # 20 ตัว
            mfcc_feats    # 13 ตัว
        ]).reshape(1, -1)
        
        try:
            prediction = self.model.predict(final_values)[0]
            # ใช้ predict_proba ถ้า model รองรับ (SVM ต้องเปิด probability=True)
            try:
                probability = self.model.predict_proba(final_values)[0][1]
            except:
                # ถ้า model ไม่รองรับ proba (เช่น linear SVM บางโหมด) ให้ใช้ prediction 0/1
                probability = 1.0 if prediction == 1 else 0.0
                
            return prediction, probability
        except Exception as e:
            print(f"Prediction Error: {e}")
            return 0, 0.0

# ==========================================
# 📨 LINE NOTIFY WORKER (ส่งข้อความแบบไม่ค้าง)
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
        
        # สร้างข้อความสวยๆ พร้อมเวลาปัจจุบัน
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
            "messages": [
                {
                    "type": "text",
                    "text": message_text
                }
            ]
        }

        try:
            response = requests.post(url, headers=headers, data=json.dumps(payload))
            if response.status_code == 200:
                print(f"✅ LINE Alert Sent! ({current_time})")
            else:
                print(f"❌ LINE Error: {response.text}")
        except Exception as e:
            print(f"❌ Connection Error: {e}")


# ==========================================
# 🖥️ MAIN APPLICATION
# ==========================================
class MainApp(QWidget):
    def __init__(self):
        super().__init__()
        self.prob_history = collections.deque(maxlen=10) 
        self.fall_cooldown_timer = 0                      
        self.last_status = "Normal"                       
        self.data_queue = queue.Queue()
        
        self.ai_engine = FallDetectorAI()
        self.raw_sub_buffer = collections.deque(maxlen=WINDOW_SIZE) 
        self.temp_raw_sig_buffer = collections.deque(maxlen=WINDOW_SIZE + 10)

        self.init_ui()

        self.worker = SerialWorker(SERIAL_PORT, BAUD_RATE, self.data_queue)
        self.worker.start()
        
        self.ui_timer = QTimer()
        self.ui_timer.timeout.connect(self.update_ui)
        self.ui_timer.start(33) 
        
        self.last_buzz_time = 0 
        self.buzz_cooldown = 3.0

    def init_ui(self):
        self.setWindowTitle("Smooth AI Fall Detection (MFCC Enhanced)")
        self.resize(1000, 700)
        self.layout = QVBoxLayout()
        self.setLayout(self.layout)

        self.lbl_result = QLabel("WAITING...")
        self.lbl_result.setAlignment(Qt.AlignCenter)
        self.lbl_result.setStyleSheet("font-size: 32px; font-weight: bold; color: gray; background: #EEE; border-radius: 10px; padding: 10px;")
        self.layout.addWidget(self.lbl_result)
        
        self.prob_bar = QProgressBar()
        self.prob_bar.setRange(0, 100)
        self.prob_bar.setStyleSheet("QProgressBar::chunk { background-color: #ff5555; }")
        self.layout.addWidget(self.prob_bar)

        self.win = pg.GraphicsLayoutWidget()
        self.layout.addWidget(self.win)
        self.p1 = self.win.addPlot()
        self.p1.setYRange(-3, 3) 
        self.p1.hideButtons()    
        self.curve_sig = self.p1.plot(pen=pg.mkPen('c', width=2))
        
        btn_reset = QPushButton("Reset")
        btn_reset.clicked.connect(self.reset_state)
        self.layout.addWidget(btn_reset)

    def reset_state(self):
        self.temp_raw_sig_buffer.clear()
        self.raw_sub_buffer.clear()
        with self.data_queue.mutex: 
            self.data_queue.queue.clear()
        self.lbl_result.setText("WAITING...")
        self.prob_bar.setValue(0)
        self.prob_history.clear() # Clear history ด้วย

    def apply_filters(self, sig_np):
        if len(sig_np) < 21: return sig_np
        
        step1 = medfilt(sig_np, kernel_size=3)
        
        nyq = 0.5 * SAMPLING_RATE
        normal_cutoff = BUTTER_CUTOFF / nyq
        b, a = butter(BUTTER_ORDER, normal_cutoff, btype='low')
        step2 = filtfilt(b, a, step1)
        
        try:
            return savgol_filter(step2, SAVGOL_WINDOW, SAVGOL_POLY)
        except:
            return step2

    def update_ui(self):
        if self.data_queue.empty():
            return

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
            
            # --- A. Prepare Data ---
            raw_sig = np.array(self.temp_raw_sig_buffer)
            filtered = self.apply_filters(raw_sig)
            current_window_raw = filtered[-WINDOW_SIZE:]

            current_variance = np.var(current_window_raw)

            # --- B. Plot ---
            mean_w = np.mean(current_window_raw)
            std_w = np.std(current_window_raw) + 1e-6
            normalized_for_plot = (current_window_raw - mean_w) / std_w
            self.curve_sig.setData(normalized_for_plot)
            
            # --- C. AI Prediction ---
            latest_sub = self.raw_sub_buffer[-1]
            
            # Threshold เดิม 0.1 อาจจะน้อยไป ปรับขึ้นนิดหน่อยตามหน้างาน
            if current_variance < 0.1: 
                pred = 0
                prob = 0.0
            else:
                pred, prob = self.ai_engine.predict(latest_sub, current_window_raw)

            self.prob_history.append(prob)
            avg_prob = np.mean(self.prob_history)
            
            # --- D. Status Decision ---
            current_status = "Normal"
            display_prob = int(avg_prob * 100)
            
            # ปรับ Threshold ให้เหมาะสม (ปกติ 0.06 ต่ำมาก ลองเริ่มที่ 0.5 ดูถ้า False Alarm เยอะ)
            # แต่ถ้าโมเดลคุณ Probability ต่ำแต่แม่น ก็ใช้ค่าเดิมได้ครับ
            THRESHOLD_INSTANT = 0.7
            THRESHOLD_AVG = 0.7

            if self.fall_cooldown_timer == 0:
                if prob > THRESHOLD_INSTANT and avg_prob > THRESHOLD_AVG:
                    self.fall_cooldown_timer = 90
                    current_status = "FALL"
                    current_time = time.time()
                    if current_time - self.last_buzz_time > self.buzz_cooldown:
                        print("🔊 Sending Buzzer Signal!")
                        self.worker.send_command('B')  # ส่งตัว 'B' ไป
                        self.last_buzz_time = current_time # รีเซ็ตเวลา
                        
                        print("📲 Sending LINE Notification...")
                        self.line_thread = LineSenderThread(display_prob) # ส่งค่า % ไปโชว์
                        self.line_thread.start()
                
                elif avg_prob > 0.3: # Warning zone
                    current_status = "Caution"
                else:
                    current_status = "Normal"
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