# Fall Detection System using Wi-Fi Signals (CSI) #esp32csifalldetection_IoThealcare2026

**Fall Detection System using Wi-Fi Channel State Information (CSI).**
This system is camera-free and wearable-free. It utilizes Machine Learning techniques combined with feature extraction and provides real-time alerts via LINE Notify.

---

## 📂 Project Structure

Since the project consists of multiple code segments, it is recommended to save the files with the following names to align with the workflow:

| Step | Recommended Filename | Details |
| --- | --- | --- |
| **1. Data Collection** | `1_data_recorder.py` | First part: Code for recording raw CSI data, separated into Normal and Fall categories. |
| **2. Preprocessing** | `2_feature_extraction.py` | Second part (Pandas/Glob): Code for converting raw CSV files into Features. |
| **3. Training** | `3_train_model.py` | Third part (Sklearn): Code for training the model and generating `.pkl` files. |
| **4. Deployment** | `4_realtime_inference.py` | Fourth part (Main App): Code for running the real-time system with LINE alerts. |

---

## ⚙️ Installation & Requirements

Install the necessary libraries via pip:

```bash
pip install numpy pandas scipy pyqt5 pyqtgraph pyserial scikit-learn joblib librosa requests matplotlib seaborn

```

**Hardware Requirements:**

* A Wi-Fi CSI receiver device (e.g., ESP32) flashed with firmware capable of sending CSI data via Serial Port.
* Computer running Python 3.8+.

---

## 🚀 How to Run

### Step 1: Data Collection

Run the file `1_data_recorder.py` to collect behavioral data.

1. Edit `SERIAL_PORT` to match your device connection (e.g., `COM3` or `/dev/ttyUSB0`).
2. Press **Record NORMAL (0)** to capture normal postures (walking, sitting, standing).
3. Press **Record FALL (1)** to simulate falling.
4. Files will be saved as `.csv`, for example: `csi_normal_session1_...csv`.

### Step 2: Feature Extraction

Run the file `2_feature_extraction.py` to convert raw data into a format the model can understand.

* The system reads all `csi_*.csv` files in the folder.
* Performs signal filtering (Butterworth, Savitzky-Golay).
* Extracts Features: **Statistical** (Var, RMS, Energy), **PCA** (Dimensionality Reduction), **MFCC** (Audio-like characteristics).
* **Output:** Generates `features_cleaned.csv`, `scaler_sub.pkl`, and `pca_model.pkl`.

### Step 3: Model Training

Run the file `3_train_model.py` to build the AI brain.

* The system reads `features_cleaned.csv`.
* Compares models: Logistic Regression, Random Forest, SVM, KNN, Gradient Boosting.
* Selects the top 3 best-performing models.
* **Output:** Model files (e.g., `model_rank1_random_forest.pkl`) and a summary graph `model_evaluation_results.png`.

### Step 4: Real-time Inference

Run the file `4_realtime_inference.py`.

1. **Setup:** Check that the Model filename in the code matches the file obtained from Step 3 (e.g., `model_rank1_random_forest.pkl`).
2. **LINE Notify:** Insert your token in the `LINE_ACCESS_TOKEN` variable.
3. **Usage:**
* Press **Calibrate** to measure current room noise levels.
* The graph will display the Probability in Real-time.
* If a fall is detected (Prob > Threshold), a red alert appears, and a message is sent to LINE.



---

## 🔧 Configuration Details

### Parameters

You can adjust values at the top of each code file to suit your environment:

* **`SAMPLING_RATE`**: Standard is 100Hz (Adjust based on your ESP32 hardware settings).
* **`WINDOW_SIZE`**: The size of the data window used for analysis (Default: 50 packets).
* **`BUTTER_CUTOFF`**: Frequency for cutting off noise (Default: 5Hz, suitable for human movement).
* **`LINE_ACCESS_TOKEN`**: The key required for sending notifications.

### Alert System Status

* **Status: Normal**: Normal behavior (Green).
* **Status: Caution**: Abnormal movement detected but fall not confirmed (Yellow).
* **Status: FALL**: Fall detected (Red + Sends LINE message + Sends 'B' via Serial to the board to trigger the Buzzer).

---
