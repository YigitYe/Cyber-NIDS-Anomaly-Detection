import pandas as pd
import numpy as np
import joblib
import time
import warnings
import json

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc
)
from sklearn.preprocessing import label_binarize
from imblearn.over_sampling import SMOTE

warnings.filterwarnings('ignore')

# ─── 1. VERİ YÜKLEME ─────────────────────────────────────────────────────────
print("=" * 60)
print("1. Veri seti yükleniyor...")
t0 = time.time()
df = pd.read_csv('Week_filtered.csv')
df.columns = df.columns.str.strip()
print(f"   Yüklendi: {df.shape[0]:,} satır, {df.shape[1]} sütun ({time.time()-t0:.1f}s)")

# ─── 2. ÖN İŞLEME ────────────────────────────────────────────────────────────
print("\n2. Ön işleme yapılıyor...")
df.replace([np.inf, -np.inf], np.nan, inplace=True)
before = len(df)
df.dropna(inplace=True)
dupes = df.duplicated().sum()
df.drop_duplicates(inplace=True)
print(f"   Inf/NaN temizleme: {before - len(df) - dupes} satır düşürüldü")
print(f"   Duplicate temizleme: {dupes} satır düşürüldü")
print(f"   Kalan: {len(df):,} geçerli kayıt")

# ─── 3. LABEL ENKODİNG ───────────────────────────────────────────────────────
print("\n3. Label encoding...")
target_col = 'Label'
X = df.drop(columns=[target_col])
y = df[target_col]

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
classes = label_encoder.classes_
print(f"   Sınıflar ({len(classes)}): {list(classes)}")
for cls, count in zip(*np.unique(y, return_counts=True)):
    print(f"   {cls:<35} {count:>8,} ({count/len(y)*100:.2f}%)")

# ─── 4. FEATURE SELECTION ────────────────────────────────────────────────────
print("\n4. Feature selection yapılıyor...")
numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
X_num = X[numeric_cols].copy()

# Neredeyse sabit özellikleri kaldır (std < 0.01 normalizasyondan önce)
std_vals = X_num.std()
low_var = std_vals[std_vals < 1e-3].index.tolist()
X_num.drop(columns=low_var, inplace=True)
print(f"   Düşük varyans: {len(low_var)} özellik kaldırıldı")

# Elle seçilen 8 özellik — her saldırı tipini ayırt eden en anlamlı değişkenler
MANUAL_FEATURES = [
    "Destination Port",       # hangi servise saldırılıyor
    "Flow Duration",          # DDoS'ta çok kısa
    "Flow Bytes/s",           # DDoS'ta milyonlara çıkar
    "Flow Packets/s",         # flood'da çok yüksek
    "Total Fwd Packets",      # paket sayısı
    "Flow IAT Mean",          # paketler arası süre — flood'da ~0
    "Fwd Packet Length Max",  # paket boyutu
    "Init_Win_bytes_backward",# TCP window — 0 ise sunucu cevap vermedi
]
available = [f for f in MANUAL_FEATURES if f in X_num.columns]
missing   = [f for f in MANUAL_FEATURES if f not in X_num.columns]
if missing:
    print(f"   UYARI: Şu özellikler bulunamadı: {missing}")
selected_features = available
X_num = X_num[selected_features]
print(f"   Seçilen {len(selected_features)} özellik: {selected_features}")

# ─── 5. TRAIN/TEST SPLIT ─────────────────────────────────────────────────────
print("\n5. Eğitim/Test ayrımı (80/20, stratified)...")
X_train, X_test, y_train, y_test = train_test_split(
    X_num, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# ─── 6. NORMALIZASYON (MinMax) ────────────────────────────────────────────────
print("\n6. MinMax normalizasyon...")
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ─── 7. SMOTE (sadece train üzerinde) ────────────────────────────────────────
print("\n7. SMOTE uygulanıyor (sadece train partition)...")
t1 = time.time()
class_counts = pd.Series(y_train).value_counts()
# Çok az örneği olan sınıflar için k_neighbors'ı küçük tut
min_samples = class_counts.min()
k = min(5, min_samples - 1) if min_samples > 1 else 1
smote = SMOTE(random_state=42, k_neighbors=k)
X_train_sm, y_train_sm = smote.fit_resample(X_train_scaled, y_train)
print(f"   SMOTE öncesi: {len(y_train):,} — sonrası: {len(y_train_sm):,} ({time.time()-t1:.1f}s)")

# ─── 8. METRİK FONKSİYONU ────────────────────────────────────────────────────
def compute_metrics(y_true, y_pred, y_proba, model_name):
    acc   = accuracy_score(y_true, y_pred)
    prec  = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    rec   = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1_w  = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    f1_m  = f1_score(y_true, y_pred, average='macro', zero_division=0)

    cm = confusion_matrix(y_true, y_pred)
    fp = cm.sum(axis=0) - np.diag(cm)
    tn = cm.sum() - (cm.sum(axis=0) + cm.sum(axis=1) - np.diag(cm))
    fpr_mean = float(np.mean(fp / (fp + tn + 1e-9)))

    # Per-class metrikler
    per_class = {}
    for i, cls in enumerate(classes):
        p = precision_score(y_true, y_pred, labels=[i], average='micro', zero_division=0)
        r = recall_score(y_true, y_pred, labels=[i], average='micro', zero_division=0)
        f = f1_score(y_true, y_pred, labels=[i], average='micro', zero_division=0)
        per_class[cls] = {'precision': round(p, 4), 'recall': round(r, 4), 'f1': round(f, 4)}

    # ROC (OvR)
    y_bin = label_binarize(y_true, classes=list(range(len(classes))))
    roc_data = {}
    for i, cls in enumerate(classes):
        if y_bin[:, i].sum() == 0:
            continue
        fpr_r, tpr_r, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        roc_auc = auc(fpr_r, tpr_r)
        roc_data[cls] = {
            'fpr': fpr_r.tolist(),
            'tpr': tpr_r.tolist(),
            'auc': round(roc_auc, 4)
        }

    print(f"\n--- {model_name} Sonuçları ---")
    print(f"  Accuracy        : {acc*100:.2f}%")
    print(f"  Precision (w)   : {prec*100:.2f}%")
    print(f"  Recall (w)      : {rec*100:.2f}%")
    print(f"  F1 Weighted     : {f1_w*100:.2f}%")
    print(f"  F1 Macro        : {f1_m*100:.2f}%")
    print(f"  FPR (mean)      : {fpr_mean*100:.2f}%")
    print(f"\n  Per-class F1:")
    for cls, m in per_class.items():
        print(f"    {cls:<35} F1={m['f1']:.3f}  P={m['precision']:.3f}  R={m['recall']:.3f}")

    return {
        'accuracy': round(acc, 4),
        'precision': round(prec, 4),
        'recall': round(rec, 4),
        'f1_weighted': round(f1_w, 4),
        'f1_macro': round(f1_m, 4),
        'fpr': round(fpr_mean, 4),
        'confusion_matrix': cm.tolist(),
        'per_class': per_class,
        'roc': roc_data,
    }

# ─── 9. RANDOM FOREST ────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("8. Random Forest Eğitimi (200 ağaç, depth=30)...")
t2 = time.time()
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=30,
    min_samples_leaf=2,
    criterion='gini',
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train_sm, y_train_sm)
y_pred_rf = rf.predict(X_test_scaled)
y_proba_rf = rf.predict_proba(X_test_scaled)
print(f"   Süre: {time.time()-t2:.1f}s")

rf_metrics = compute_metrics(y_test, y_pred_rf, y_proba_rf, "Random Forest")

# Feature importance
fi = pd.Series(rf.feature_importances_, index=selected_features).sort_values(ascending=False)
top20 = fi.head(20)
rf_metrics['feature_importance'] = {k: round(float(v), 6) for k, v in top20.items()}
print(f"\n  Top-5 Özellik: {list(top20.head(5).index)}")

# ─── 10. MLP ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("9. MLP Eğitimi (256-128-64, adam, early stopping)...")
t3 = time.time()
mlp = MLPClassifier(
    hidden_layer_sizes=(256, 128, 64),
    activation='relu',
    solver='adam',
    learning_rate_init=0.001,
    max_iter=100,
    batch_size=512,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=10,
    random_state=42
)
mlp.fit(X_train_sm, y_train_sm)
y_pred_mlp = mlp.predict(X_test_scaled)
y_proba_mlp = mlp.predict_proba(X_test_scaled)
print(f"   Süre: {time.time()-t3:.1f}s  |  Epoch: {mlp.n_iter_}")

mlp_metrics = compute_metrics(y_test, y_pred_mlp, y_proba_mlp, "MLP")

# ─── 11. KAYDETME ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("10. Model ve metrikler kaydediliyor...")

joblib.dump(rf,              'rf_model.pkl')
joblib.dump(mlp,             'mlp_model.pkl')
joblib.dump(scaler,          'scaler.pkl')
joblib.dump(selected_features, 'numeric_cols.pkl')
joblib.dump(classes,         'classes.pkl')

results = {
    'random_forest': rf_metrics,
    'mlp': mlp_metrics,
    'classes': classes.tolist(),
    'n_features': len(selected_features),
    'n_train': len(y_train_sm),
    'n_test': len(y_test),
}
with open('metrics.json', 'w') as f:
    json.dump(results, f, indent=2)

print("   Kaydedildi: rf_model.pkl, mlp_model.pkl, scaler.pkl, metrics.json")
print("\nTüm işlemler tamamlandı!")
print("=" * 60)
