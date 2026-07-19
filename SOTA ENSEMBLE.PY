import os
import kagglehub
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import balanced_accuracy_score
from sklearn.utils.class_weight import compute_sample_weight
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
import warnings
warnings.filterwarnings('ignore')

print("1. Mengunduh Data dari Kaggle...")
path = kagglehub.competition_download('playground-series-s6e7')

print("\n2. Membaca Data...")
train = pd.read_csv(os.path.join(path, 'train.csv'))
test = pd.read_csv(os.path.join(path, 'test.csv')) 
sample_sub = pd.read_csv(os.path.join(path, 'sample_submission.csv'))

# Pisahkan Target dan ID
target_col = 'health_condition'
X = train.drop(columns=['id', target_col])
y = train[target_col]
X_test = test.drop(columns=['id'])

# Encode target teks ke angka (0, 1, 2)
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# ----------------------------------------------------
# PERBAIKAN ERROR CATBOOST (Penanganan NaN Kategori)
# ----------------------------------------------------
cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

for col in cat_cols:
    # 1. Isi nilai NaN dengan teks 'Missing'
    # 2. Pastikan tipe datanya string
    # 3. Ubah ke category agar optimal untuk LGBM dan XGBoost
    X[col] = X[col].fillna('Missing').astype(str).astype('category')
    X_test[col] = X_test[col].fillna('Missing').astype(str).astype('category')

# Setup Cross Validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

lgb_test_preds = np.zeros((len(X_test), 3))
xgb_test_preds = np.zeros((len(X_test), 3))
cat_test_preds = np.zeros((len(X_test), 3))
oof_preds = np.zeros((len(X), 3))

print("\n3. Memulai Training SOTA Ensemble...")

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y_encoded)):
    print(f"\n--- Melatih Fold {fold+1} ---")
    X_tr, y_tr = X.iloc[train_idx], y_encoded[train_idx]
    X_va, y_va = X.iloc[val_idx], y_encoded[val_idx]
    
    # --- MODEL 1: LightGBM ---
    # Iterasi diturunkan ke 800 & learning rate dinaikkan ke 0.05 untuk efisiensi waktu
    model_lgb = lgb.LGBMClassifier(
        n_estimators=800,
        learning_rate=0.05,
        class_weight='balanced', 
        random_state=42,
        verbose=-1
    )
    model_lgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(50, verbose=False)])
    
    # --- MODEL 2: XGBoost ---
    model_xgb = xgb.XGBClassifier(
        n_estimators=800,
        learning_rate=0.05,
        enable_categorical=True, 
        tree_method='hist',
        random_state=42
    )
    sample_weights = compute_sample_weight(class_weight='balanced', y=y_tr)
    model_xgb.fit(X_tr, y_tr, sample_weight=sample_weights, eval_set=[(X_va, y_va)], verbose=False)
    
    # --- MODEL 3: CatBoost ---
    model_cat = CatBoostClassifier(
        iterations=800,
        learning_rate=0.05,
        cat_features=cat_cols,
        auto_class_weights='Balanced', 
        random_state=42,
        verbose=0
    )
    model_cat.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=50)
    
    # Kumpulkan Prediksi Out-Of-Fold
    oof_preds[val_idx] = (model_lgb.predict_proba(X_va) + 
                          model_xgb.predict_proba(X_va) + 
                          model_cat.predict_proba(X_va)) / 3
    
    # Prediksi Test Data
    lgb_test_preds += model_lgb.predict_proba(X_test) / skf.n_splits
    xgb_test_preds += model_xgb.predict_proba(X_test) / skf.n_splits
    cat_test_preds += model_cat.predict_proba(X_test) / skf.n_splits

# Evaluasi Lokal
final_oof_preds = np.argmax(oof_preds, axis=1)
score = balanced_accuracy_score(y_encoded, final_oof_preds)
print(f"\n✅ SKOR AKHIR LOKAL (Balanced Accuracy): {score:.5f}")

# Ensemble Probabilitas Akhir & Pembuatan File Submit
final_test_prob = (lgb_test_preds + xgb_test_preds + cat_test_preds) / 3
final_test_labels = np.argmax(final_test_prob, axis=1)

submission_labels = le.inverse_transform(final_test_labels)

sample_sub['health_condition'] = submission_labels
sample_sub.to_csv('submission_sota_ensemble.csv', index=False)
print("File 'submission_sota_ensemble.csv' berhasil dibuat!")