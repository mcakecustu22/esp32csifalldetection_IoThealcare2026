import pandas as pd
import numpy as np
import glob
from scipy.signal import butter, filtfilt, medfilt, savgol_filter
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import joblib
import librosa

# ================= CONFIGURATION =================
WINDOW_SIZE = 50
SAMPLING_RATE = 50
BUTTER_CUTOFF = 5
BUTTER_ORDER = 4
SAVGOL_WINDOW = 11
SAVGOL_POLY = 2
PCA_COMPONENTS = 20
MFCC_COMPONENTS = 13 

EXCLUDE_SUBCARRIERS = list(range(0,6)) + [63,64,65] + list(range(123,128))
VALID_SUBCARRIERS = [i for i in range(128) if i not in EXCLUDE_SUBCARRIERS]

# ================= PART 1: FEATURE EXTRACTION FUNCTIONS =================
def apply_filters(signal):
    if len(signal) < 21: return signal
    signal = np.array(signal)
    step1 = medfilt(signal, kernel_size=3)
    nyq = 0.5 * SAMPLING_RATE
    normal_cutoff = BUTTER_CUTOFF / nyq
    b, a = butter(BUTTER_ORDER, normal_cutoff, btype='low')
    step2 = filtfilt(b, a, step1)
    try:
        step3 = savgol_filter(step2, SAVGOL_WINDOW, SAVGOL_POLY)
    except:
        step3 = step2
    return step3

def extract_features(signal_window):
    arr = np.array(signal_window)
    # --- 1. Statistical Features ---
    variance = np.var(arr)
    rms = np.sqrt(np.mean(arr**2))
    first_derivative = np.mean(np.abs(np.diff(arr)))
    peak_to_peak = np.max(arr) - np.min(arr)
    mean_val = np.mean(arr)
    energy = np.sum(arr**2)
    stat_features = np.array([variance, rms, first_derivative, peak_to_peak, mean_val, energy])

    # --- 2. MFCC Features ---
    try:
        mfccs = librosa.feature.mfcc(
            y=arr, 
            sr=SAMPLING_RATE, 
            n_mfcc=MFCC_COMPONENTS, 
            n_fft=len(arr), 
            hop_length=len(arr)+1 
        )
        mfcc_features = np.mean(mfccs, axis=1) 
    except:
        mfcc_features = np.zeros(MFCC_COMPONENTS)

    return np.concatenate((stat_features, mfcc_features))

# ================= PART 2: PROCESSING RAW CSV FILES =================
csv_files = glob.glob("csi_*.csv")
all_rows = []
all_subcarrier_samples = []

print(f"Found {len(csv_files)} files. Starting extraction...")

for file in csv_files:
    print("Processing:", file)
    df_raw = pd.read_csv(file, skiprows=1)
    label = 1 if "fall" in file.lower() else 0
    
    subcarrier_cols = df_raw.columns[3:]
    magnitude_data = df_raw[subcarrier_cols].values.astype(float)
    magnitude_selected = magnitude_data[:, VALID_SUBCARRIERS]
    
    # Pre-processing signal
    time_signal = np.mean(magnitude_selected, axis=1)
    time_signal_filtered = apply_filters(time_signal)
    # Z-score Normalization
    time_signal_filtered = (time_signal_filtered - np.mean(time_signal_filtered)) / (np.std(time_signal_filtered) + 1e-6)
    
    for i in range(WINDOW_SIZE, len(time_signal_filtered)):
        window = time_signal_filtered[i-WINDOW_SIZE:i]
        features = extract_features(window)
        
        row_meta = [df_raw.iloc[i,0], label, df_raw.iloc[i,2]] # timestamp, label, packet_id
        subcarrier_sample = magnitude_selected[i]
        
        all_rows.append((row_meta, features))
        all_subcarrier_samples.append(subcarrier_sample)

# ================= PART 3: PCA & SAVING RAW FEATURES =================
print("\nFitting PCA on subcarriers...")
X_sub = np.array(all_subcarrier_samples)
scaler = StandardScaler()
X_sub_scaled = scaler.fit_transform(X_sub)
pca = PCA(n_components=PCA_COMPONENTS)
X_pca = pca.fit_transform(X_sub_scaled)

# Create Header
header = (
    ["timestamp", "label", "packet_id"]
    + [f"pca_{i}" for i in range(PCA_COMPONENTS)]
    + ["variance", "rms", "first_derivative", "peak_to_peak", "mean", "energy"]
    + [f"mfcc_{i}" for i in range(MFCC_COMPONENTS)]
)

# Prepare to save
out_normal = "features_normal.csv"
out_fall = "features_fall.csv"
normal_list = []
fall_list = []

for idx, (meta, features) in enumerate(all_rows):
    row = meta + list(X_pca[idx]) + list(features)
    if meta[1] == 0:
        normal_list.append(row)
    else:
        fall_list.append(row)

pd.DataFrame(normal_list, columns=header).to_csv(out_normal, index=False)
pd.DataFrame(fall_list, columns=header).to_csv(out_fall, index=False)

joblib.dump(scaler, "scaler_sub.pkl") 
joblib.dump(pca, "pca_model.pkl")
print("✅ Extraction Complete: Saved scaler_sub.pkl, pca_model.pkl")

# ================= PART 4: DATA CLEANING & FINAL DATASET =================
print("\n--- Starting Data Cleaning ---")
file_list = ["features_normal.csv", "features_fall.csv"]
df_clean = pd.concat([pd.read_csv(f) for f in file_list], ignore_index=True)

# 1. Drop Leakage Columns
cols_to_drop = [c for c in ["timestamp", "packet_id"] if c in df_clean.columns]
df_clean = df_clean.drop(columns=cols_to_drop)

# 2. Remove NaN / INF
df_clean.replace([np.inf, -np.inf], np.nan, inplace=True)
df_clean.dropna(inplace=True)

# 3. Remove Duplicates
df_clean = df_clean.drop_duplicates()

# 4. Feature Selection
y = df_clean["label"]
X = df_clean.drop(columns=["label"])

stat_features = ["variance", "rms", "first_derivative", "peak_to_peak", "mean", "energy"]
pca_features = [c for c in X.columns if "pca_" in c]
mfcc_features = [c for c in X.columns if "mfcc_" in c]

# รวมกลุ่ม Feature ที่ต้องการใช้ (Stats + PCA + MFCC)
selected_features = stat_features + pca_features + mfcc_features
X_final = X[selected_features]

print(f"Final Feature Groups: Stats({len(stat_features)}), PCA({len(pca_features)}), MFCC({len(mfcc_features)})")
print("Final Shape:", X_final.shape)

# 5. Save Final CSV
final_dataset = pd.concat([X_final, y], axis=1)
final_dataset.to_csv("features_cleaned.csv", index=False)

print("\n🚀 All Processes Finished!")
print("Final file: features_cleaned.csv")