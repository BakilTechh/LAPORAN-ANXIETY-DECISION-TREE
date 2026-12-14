# -*- coding: utf-8 -*-
"""
DECISION TREE - Prediksi Anxiety pada Pemain Game (GamingStudy, Kaggle)
Alur: Load -> Preprocessing -> Split -> Training -> Evaluasi -> Cek Overfit/Underfit
      -> Tuning (cross-validation) -> Grafik (matplotlib)

Cara pakai:
    pip install pandas numpy scikit-learn matplotlib
    python decision_tree_anxiety.py
Ubah CSV_PATH sesuai lokasi file Anda (di Google Colab: upload file dulu).
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, learning_curve
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report, ConfusionMatrixDisplay,
                             roc_curve, auc)

# ======================================================================
# 0. KONFIGURASI
# ======================================================================
CSV_PATH = "GamingStudy_data.csv"
OUT_DIR = "hasil_grafik"
RANDOM_STATE = 42
ANXIETY_CUTOFF = 10          # GAD-7 >= 10 -> Anxiety (cut-off klinis standar)
os.makedirs(OUT_DIR, exist_ok=True)

# ======================================================================
# 1. LOAD DATA
# ======================================================================
try:
    df = pd.read_csv(CSV_PATH)
except UnicodeDecodeError:           # file Kaggle ini tidak UTF-8
    df = pd.read_csv(CSV_PATH, encoding="latin-1")

print("=" * 70)
print("1. DATA AWAL")
print("=" * 70)
print("Ukuran data (baris, kolom):", df.shape)
print("Duplikat baris:", df.duplicated().sum())
print("\nMissing value (hanya kolom yang ada):")
mv = df.isna().sum()
print(mv[mv > 0].sort_values(ascending=False).to_string())

# ======================================================================
# 2. PREPROCESSING
# ======================================================================
print("\n" + "=" * 70)
print("2. PREPROCESSING")
print("=" * 70)

# 2.1 Buat label (target) dari skor GAD-7 total
df["Anxiety"] = (df["GAD_T"] >= ANXIETY_CUTOFF).astype(int)   # 1 = Anxiety, 0 = Tidak
print(f"Label dibuat: GAD_T >= {ANXIETY_CUTOFF} -> 1 (Anxiety), selain itu 0")
print(df["Anxiety"].value_counts().rename({0: "Tidak Anxiety", 1: "Anxiety"}).to_string())
print("Proporsi kelas (%):")
print((df["Anxiety"].value_counts(normalize=True) * 100).round(2).to_string())

# 2.2 Hapus kolom yang menyebabkan DATA LEAKAGE & kolom tidak informatif
#     GAD1-GAD7, GAD_T, GADE = penyusun/turunan langsung label -> WAJIB dibuang,
#     kalau tidak, akurasi ~100% tetapi tidak bermakna.
leak = [f"GAD{i}" for i in range(1, 8)] + ["GAD_T", "GADE"]
#     Kolom ID/administratif/duplikat informasi/hampir kosong
drop_other = ["S. No.", "Timestamp", "accept", "highestleague", "League",
              "Birthplace", "Residence", "Birthplace_ISO3", "Residence_ISO3",
              "Reference", "whyplay", "earnings", "Game"]
#     Item mentah SPIN & SWL diringkas lewat SPIN_T & SWL_T
raw_items = [f"SPIN{i}" for i in range(1, 18)] + [f"SWL{i}" for i in range(1, 6)]
df = df.drop(columns=leak + drop_other + raw_items, errors="ignore")
print("\nKolom dibuang (leakage/ID/redundan):", len(leak + drop_other + raw_items))

# 2.3 Hapus duplikat
before = len(df)
df = df.drop_duplicates()
print(f"Duplikat dihapus: {before - len(df)} baris")

# 2.4 Outlier tidak masuk akal pada Hours (jam/minggu maks 168) dan Age
df = df[(df["Hours"].isna()) | ((df["Hours"] >= 0) & (df["Hours"] <= 112))]
df = df[(df["Age"] >= 10) & (df["Age"] <= 80)]
print("Setelah filter outlier (Hours<=112 jam/minggu, Age 10-80):", df.shape)

# 2.5 Pisahkan fitur & label
y = df["Anxiety"]
X = df.drop(columns=["Anxiety"])

num_cols = X.select_dtypes(include=np.number).columns.tolist()
cat_cols = X.select_dtypes(exclude=np.number).columns.tolist()
print("Fitur numerik :", num_cols)
print("Fitur kategorik:", cat_cols)

# 2.6 Split STRATIFIED dulu (70 train / 15 validasi / 15 test), baru preprocessing
#     -> mencegah data leakage (imputasi/encoding di-fit hanya pada training).
X_tmp, X_test, y_tmp, y_test = train_test_split(
    X, y, test_size=0.15, stratify=y, random_state=RANDOM_STATE)
X_train, X_val, y_train, y_val = train_test_split(
    X_tmp, y_tmp, test_size=0.15 / 0.85, stratify=y_tmp, random_state=RANDOM_STATE)
print(f"\nSplit -> train: {len(X_train)}, validasi: {len(X_val)}, test: {len(X_test)}")

# 2.7 Imputasi (median / modus dari TRAINING), lalu One-Hot Encoding
med = X_train[num_cols].median()
mode = X_train[cat_cols].mode().iloc[0]

def preprocess(part):
    p = part.copy()
    p[num_cols] = p[num_cols].fillna(med)
    p[cat_cols] = p[cat_cols].fillna(mode)
    return pd.get_dummies(p, columns=cat_cols)

X_train_p = preprocess(X_train)
X_val_p = preprocess(X_val).reindex(columns=X_train_p.columns, fill_value=0)
X_test_p = preprocess(X_test).reindex(columns=X_train_p.columns, fill_value=0)
print("Jumlah fitur setelah One-Hot Encoding:", X_train_p.shape[1])
print("Missing value tersisa:", int(X_train_p.isna().sum().sum()))
# Catatan: Decision Tree TIDAK butuh standardisasi (tidak berbasis jarak seperti KNN).

# ======================================================================
# 3. FUNGSI EVALUASI
# ======================================================================
def evaluasi(model, X, y_true, nama):
    y_pred = model.predict(X)
    acc = accuracy_score(y_true, y_pred)
    return {
        "Data": nama,
        "Accuracy": acc,
        "Error Rate": 1 - acc,
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, zero_division=0),
    }

def tabel_metrik(model, judul):
    t = pd.DataFrame([evaluasi(model, X_train_p, y_train, "Training"),
                      evaluasi(model, X_val_p, y_val, "Validasi"),
                      evaluasi(model, X_test_p, y_test, "Testing")]).set_index("Data")
    print(f"\n{judul}")
    print((t * 100).round(2).astype(str).add("%").to_string())
    return t

def cek_fit(t, ambang_gap=0.05, ambang_f1=0.50):
    """Diagnosis overfit/underfit memakai gap training-testing (akurasi & F1),
    serta kemampuan model dibanding tebakan kelas mayoritas."""
    tr, te = t.loc["Training", "Accuracy"], t.loc["Testing", "Accuracy"]
    f_tr, f_te = t.loc["Training", "F1-Score"], t.loc["Testing", "F1-Score"]
    maj = max(y_train.mean(), 1 - y_train.mean())
    gap, gap_f1 = tr - te, f_tr - f_te
    print(f"   Akurasi  : training {tr*100:.2f}% | testing {te*100:.2f}% | gap {gap*100:.2f} poin")
    print(f"   F1-Score : training {f_tr*100:.2f}% | testing {f_te*100:.2f}% | gap {gap_f1*100:.2f} poin")
    print(f"   Akurasi tebakan kelas mayoritas = {maj*100:.2f}%")
    if gap > ambang_gap or gap_f1 > 0.15:
        status = "OVERFITTING (performa training jauh di atas testing, model menghafal data latih)"
    elif f_tr < ambang_f1 and f_te < ambang_f1:
        status = "UNDERFITTING (F1 training & testing sama-sama rendah, model terlalu sederhana / fitur kurang informatif)"
    else:
        status = "GOOD FIT (gap training-testing kecil dan performa memadai)"
    print("   Diagnosis:", status)
    return status

# ======================================================================
# 4. MODEL 1 - BASELINE (pohon tanpa batasan -> biasanya overfit)
# ======================================================================
print("\n" + "=" * 70)
print("3. MODEL BASELINE (tanpa pembatasan kedalaman)")
print("=" * 70)
base = DecisionTreeClassifier(random_state=RANDOM_STATE)
base.fit(X_train_p, y_train)
t_base = tabel_metrik(base, "Hasil evaluasi baseline:")
print(f"   Kedalaman pohon: {base.get_depth()} | Jumlah leaf: {base.get_n_leaves()}")
cek_fit(t_base)

# ======================================================================
# 5. MODEL 2 - TUNING (GridSearch + 5-fold Stratified CV, pada data training)
# ======================================================================
print("\n" + "=" * 70)
print("4. TUNING HYPERPARAMETER (GridSearchCV, 5-fold, scoring = F1)")
print("=" * 70)
param_grid = {
    "criterion": ["gini", "entropy"],
    "max_depth": [2, 3, 4, 5, 6, 8, 10],
    "min_samples_split": [2, 20, 50],
    "min_samples_leaf": [1, 10, 30],
    "ccp_alpha": [0.0, 0.0005, 0.001, 0.002],
    "class_weight": [None, "balanced"],   # menangani kelas tidak seimbang (Anxiety hanya ~17%)
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
gs = GridSearchCV(DecisionTreeClassifier(random_state=RANDOM_STATE), param_grid,
                  scoring="f1", cv=cv, n_jobs=-1)
gs.fit(X_train_p, y_train)
print("Parameter terbaik:", gs.best_params_)
print(f"F1 rata-rata CV   : {gs.best_score_*100:.2f}%")

best = gs.best_estimator_
t_best = tabel_metrik(best, "Hasil evaluasi model terbaik (tuned):")
print(f"   Kedalaman pohon: {best.get_depth()} | Jumlah leaf: {best.get_n_leaves()}")
status = cek_fit(t_best)

# ======================================================================
# 6. EVALUASI AKHIR PADA DATA TESTING
# ======================================================================
print("\n" + "=" * 70)
print("5. EVALUASI AKHIR (DATA TESTING)")
print("=" * 70)
y_pred = best.predict(X_test_p)
cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()
print("Confusion Matrix  [[TN FP] [FN TP]]:\n", cm)
print(f"TP={tp} | TN={tn} | FP={fp} | FN={fn}")
print(f"Accuracy   = (TP+TN)/N       = {(tp+tn)/cm.sum()*100:.2f}%")
print(f"Error Rate = (FP+FN)/N       = {(fp+fn)/cm.sum()*100:.2f}%")
print(f"Precision  = TP/(TP+FP)      = {tp/(tp+fp)*100 if tp+fp else 0:.2f}%")
print(f"Recall     = TP/(TP+FN)      = {tp/(tp+fn)*100 if tp+fn else 0:.2f}%")
print(f"F1-Score   = 2PR/(P+R)       = {f1_score(y_test, y_pred)*100:.2f}%")
print("\nClassification report:")
print(classification_report(y_test, y_pred, target_names=["Tidak Anxiety", "Anxiety"], zero_division=0))

# Pembanding: baseline mayoritas (apakah model lebih baik dari sekadar menebak kelas terbanyak?)
maj_acc = max(y_test.mean(), 1 - y_test.mean())
print(f"Pembanding: akurasi jika selalu menebak kelas mayoritas = {maj_acc*100:.2f}%")

# Fitur terpenting
imp = pd.Series(best.feature_importances_, index=X_train_p.columns).sort_values(ascending=False)
print("\n10 fitur terpenting:")
print(imp.head(10).round(4).to_string())

# ======================================================================
# 7. GRAFIK (matplotlib) - disimpan sebagai PNG dan ditampilkan
# ======================================================================
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})

# G1. Distribusi kelas
fig, ax = plt.subplots(figsize=(5, 4))
vc = y.value_counts().sort_index()
bars = ax.bar(["Tidak Anxiety", "Anxiety"], vc.values, color=["#4C9F70", "#D9534F"])
ax.bar_label(bars)
ax.set_title("Distribusi Kelas Anxiety (GAD-7 >= %d)" % ANXIETY_CUTOFF)
ax.set_ylabel("Jumlah pemain")
fig.tight_layout(); fig.savefig(f"{OUT_DIR}/01_distribusi_kelas.png"); 

# G2. Missing value awal
raw = pd.read_csv(CSV_PATH, encoding="latin-1")
mv_raw = raw.isna().sum()
mv_raw = mv_raw[mv_raw > 0].sort_values().tail(12)
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.barh(mv_raw.index, mv_raw.values, color="#5B8DB8")
ax.set_title("Missing Value per Kolom (data mentah, 12 teratas)")
ax.set_xlabel("Jumlah data kosong")
fig.tight_layout(); fig.savefig(f"{OUT_DIR}/02_missing_value.png")

# G3. Distribusi fitur numerik utama per kelas
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, col in zip(axes, ["SPIN_T", "SWL_T", "Hours"]):
    for lab, c, nm in [(0, "#4C9F70", "Tidak Anxiety"), (1, "#D9534F", "Anxiety")]:
        ax.hist(df.loc[df["Anxiety"] == lab, col].dropna(), bins=30, alpha=0.6, color=c, label=nm, density=True)
    ax.set_title(f"Distribusi {col}"); ax.set_xlabel(col); ax.set_ylabel("Densitas"); ax.legend()
fig.tight_layout(); fig.savefig(f"{OUT_DIR}/03_distribusi_fitur.png")

# G4. Heatmap korelasi fitur numerik
corr = df[num_cols + ["Anxiety"]].corr()
fig, ax = plt.subplots(figsize=(6.5, 5.5))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=45, ha="right")
ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
ax.grid(False); fig.colorbar(im); ax.set_title("Korelasi Fitur Numerik")
fig.tight_layout(); fig.savefig(f"{OUT_DIR}/04_korelasi.png")

# G5. Confusion matrix (data testing)
fig, ax = plt.subplots(figsize=(5, 4.5))
ConfusionMatrixDisplay(cm, display_labels=["Tidak Anxiety", "Anxiety"]).plot(ax=ax, cmap="Blues", colorbar=False)
ax.grid(False); ax.set_title("Confusion Matrix - Data Testing")
fig.tight_layout(); fig.savefig(f"{OUT_DIR}/05_confusion_matrix.png")

# G6. Perbandingan metrik Train vs Val vs Test
fig, ax = plt.subplots(figsize=(8, 4.5))
metrik = ["Accuracy", "Precision", "Recall", "F1-Score"]
w = 0.25
for k, (nm, c) in enumerate([("Training", "#4C9F70"), ("Validasi", "#F0AD4E"), ("Testing", "#5B8DB8")]):
    ax.bar(np.arange(4) + (k - 1) * w, t_best.loc[nm, metrik].values * 100, w, label=nm, color=c)
ax.set_xticks(range(4)); ax.set_xticklabels(metrik); ax.set_ylim(0, 105)
ax.set_ylabel("Skor (%)"); ax.set_title("Metrik Model Terbaik: Training vs Validasi vs Testing"); ax.legend()
fig.tight_layout(); fig.savefig(f"{OUT_DIR}/06_metrik_train_val_test.png")

# G7. Deteksi overfitting: akurasi vs kedalaman pohon
depths = range(1, 21)
tr_acc, va_acc = [], []
for d in depths:
    m = DecisionTreeClassifier(max_depth=d, random_state=RANDOM_STATE).fit(X_train_p, y_train)
    tr_acc.append(m.score(X_train_p, y_train)); va_acc.append(m.score(X_val_p, y_val))
fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.plot(depths, np.array(tr_acc) * 100, "o-", label="Training", color="#4C9F70")
ax.plot(depths, np.array(va_acc) * 100, "s-", label="Validasi", color="#D9534F")
ax.axvline(best.get_depth(), ls="--", color="gray", label=f"max_depth terpilih ({best.get_depth()})")
ax.set_xlabel("max_depth"); ax.set_ylabel("Akurasi (%)")
ax.set_title("Kurva Kompleksitas: Underfit -> Good Fit -> Overfit"); ax.legend()
fig.tight_layout(); fig.savefig(f"{OUT_DIR}/07_overfitting_depth.png")

# G8. Learning curve
sizes, trs, vas = learning_curve(best, X_train_p, y_train, cv=cv, scoring="accuracy",
                                 train_sizes=np.linspace(0.1, 1.0, 8), n_jobs=-1)
fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.plot(sizes, trs.mean(1) * 100, "o-", label="Training", color="#4C9F70")
ax.plot(sizes, vas.mean(1) * 100, "s-", label="Cross-validation", color="#D9534F")
ax.fill_between(sizes, (trs.mean(1) - trs.std(1)) * 100, (trs.mean(1) + trs.std(1)) * 100, alpha=0.15, color="#4C9F70")
ax.fill_between(sizes, (vas.mean(1) - vas.std(1)) * 100, (vas.mean(1) + vas.std(1)) * 100, alpha=0.15, color="#D9534F")
ax.set_xlabel("Jumlah data training"); ax.set_ylabel("Akurasi (%)"); ax.set_title("Learning Curve"); ax.legend()
fig.tight_layout(); fig.savefig(f"{OUT_DIR}/08_learning_curve.png")

# G9. Kurva ROC
proba = best.predict_proba(X_test_p)[:, 1]
fpr, tpr, _ = roc_curve(y_test, proba); roc_auc = auc(fpr, tpr)
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.plot(fpr, tpr, color="#D9534F", label=f"AUC = {roc_auc:.3f}")
ax.plot([0, 1], [0, 1], "--", color="gray", label="Acak")
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("Kurva ROC - Data Testing"); ax.legend()
fig.tight_layout(); fig.savefig(f"{OUT_DIR}/09_roc.png")
print(f"\nAUC (testing) = {roc_auc:.4f}")

# G10. Feature importance
top = imp.head(10)[::-1]
fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.barh(top.index, top.values, color="#5B8DB8")
ax.set_title("10 Fitur Terpenting (Decision Tree)"); ax.set_xlabel("Importance")
fig.tight_layout(); fig.savefig(f"{OUT_DIR}/10_feature_importance.png")

# G11. Visualisasi pohon (dibatasi 3 level agar terbaca)
fig, ax = plt.subplots(figsize=(18, 8))
plot_tree(best, feature_names=X_train_p.columns, class_names=["Tidak Anxiety", "Anxiety"],
          filled=True, rounded=True, max_depth=3, fontsize=8, ax=ax)
ax.set_title("Struktur Decision Tree (ditampilkan sampai level 3)")
fig.tight_layout(); fig.savefig(f"{OUT_DIR}/11_decision_tree.png")

print(f"\nSemua grafik tersimpan di folder '{OUT_DIR}/'")
plt.show()