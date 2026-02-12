import pandas as pd
import numpy as np
import joblib

# Sklearn Imports
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.base import clone 
from sklearn.model_selection import cross_val_score
# ML Models
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

# =========================
# 1) LOAD DATA
# =========================
filename = "features_cleaned.csv"
print(f"Loading data from: {filename}...")

try:
    df = pd.read_csv(filename)
except FileNotFoundError:
    print(f"❌ Error: ไม่พบไฟล์ {filename} กรุณารันไฟล์ก่อนหน้าเพื่อสร้าง Dataset ก่อน")
    exit()

# แยก feature / label
# เช็คว่ามีคอลัมน์ label หรือไม่
if "label" not in df.columns:
    print("❌ Error: ไม่พบคอลัมน์ 'label' ในไฟล์ CSV")
    exit()

X = df.drop(columns=["label"])
y = df["label"]

print(f"Data Shape: {X.shape}")
print(f"Class Distribution:\n{y.value_counts()}")

# split train/test
# Stratify=y เพื่อรักษาสัดส่วน Normal/Fall ใน Test set ให้เท่าเดิม
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# =========================
# 2) DEFINE MODELS
# =========================
models = {
    "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
    "random_forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "svm_rbf": SVC(kernel="rbf", probability=True, random_state=42),
    "knn": KNeighborsClassifier(n_neighbors=5),
    "gradient_boosting": GradientBoostingClassifier(random_state=42)
}

# =========================
# 3) TRAIN + EVALUATE
# =========================
results = []

print("\nStarting Training...")
print("="*50)

for name, model in models.items():
    print(f"Evaluating: {name} with K-Fold...")

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", clone(model))
    ])

    # ทำ K-Fold Cross Validation (เช่น cv=5)
    # เราใช้ X และ y (ข้อมูลทั้งหมดก่อน split) หรือจะใช้แค่ X_train ก็ได้
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring='f1_weighted')
    
    avg_f1 = cv_scores.mean()
    std_f1 = cv_scores.std()

    # หลังจาก Check CV แล้วค่อย Fit จริงเพื่อเก็บไว้ใช้งาน
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"  -> K-Fold F1 (Avg): {avg_f1:.4f} (+/- {std_f1:.4f})")
    print(f"  -> Hold-out Accuracy: {acc:.4f}")

    results.append({
        "name": name,
        "pipeline": pipe,
        "accuracy": acc,
        "f1": avg_f1 # ใช้ค่าเฉลี่ยจาก CV แทนเพื่อความแม่นยำในการจัดอันดับ
    })
    print("-" * 30)

# =========================
# 4) SORT & PICK TOP 3
# =========================
# เรียงลำดับตาม F1-Score (จากมากไปน้อย)
results_sorted = sorted(results, key=lambda x: x["f1"], reverse=True)
top3 = results_sorted[:3]

print("\n===== 🏆 TOP 3 MODELS 🏆 =====")
for i, r in enumerate(top3):
    print(f"{i+1}. {r['name']} | F1 = {r['f1']:.4f} | Acc = {r['accuracy']:.4f}")

# =========================
# 5) SAVE TOP 3 MODELS
# =========================
print("\nSaving models...")
for i, r in enumerate(top3):
    # ตั้งชื่อไฟล์ให้ชัดเจน: rank_name.pkl
    filename_pkl = f"model_rank{i+1}_{r['name']}.pkl"
    joblib.dump(r["pipeline"], filename_pkl)
    print(f"✅ Saved: {filename_pkl}")

print("\nAll Done! Ready for inference.")


import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# =========================
# 6) VISUALIZATION
# =========================
print("\nGenerating Visualizations...")

# ดึงข้อมูล Best Model (อันดับ 1 จากผลการ Sort)
best_model_info = results_sorted[0]
best_model_name = best_model_info['name']
best_pipeline = best_model_info['pipeline']

# ทำนายผลด้วย Best Model อีกครั้งเพื่อสร้าง Confusion Matrix
y_pred_best = best_pipeline.predict(X_test)
cm = confusion_matrix(y_test, y_pred_best)

# สร้างรูปภาพ (1 แถว 2 คอลัมน์)
fig, ax = plt.subplots(1, 2, figsize=(16, 6))

# --- กราฟที่ 1: Confusion Matrix ---
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax[0])
ax[0].set_title(f'Confusion Matrix: {best_model_name}\n(Best Model)')
ax[0].set_xlabel('Predicted Label')
ax[0].set_ylabel('True Label')
# ถ้าทราบชื่อคลาส (เช่น 0=Normal, 1=Fall) สามารถใส่เพิ่มได้ดังนี้:
# ax[0].xaxis.set_ticklabels(['Normal', 'Fall']); ax[0].yaxis.set_ticklabels(['Normal', 'Fall'])

# --- กราฟที่ 2: F1-Score Comparison ---
# เตรียมข้อมูลสำหรับ Bar Chart
model_names = [r['name'] for r in results_sorted]
f1_scores = [r['f1'] for r in results_sorted]

sns.barplot(x=f1_scores, y=model_names, palette='viridis', ax=ax[1])
ax[1].set_title('Model Comparison: F1-Score (Weighted)')
ax[1].set_xlabel('F1-Score')
ax[1].set_xlim(0, 1.1) # ตั้งขอบเขต 0-1 (บวกนิดหน่อยให้เห็นตัวเลขชัด)

# ใส่ตัวเลขคะแนนที่ปลายแท่ง
for i, v in enumerate(f1_scores):
    ax[1].text(v + 0.01, i, f'{v:.4f}', va='center', fontweight='bold')

plt.tight_layout()
plt.show()

# บันทึกรูปภาพเก็บไว้
fig.savefig('model_evaluation_results.png')
print("✅ Saved visualization: model_evaluation_results.png")