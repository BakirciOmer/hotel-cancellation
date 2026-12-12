import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)

# 1. Verileri Yükle
X_train = pd.read_csv('X_train_scaled.csv')
X_test = pd.read_csv('X_test_scaled.csv')
y_train = pd.read_csv('y_train.csv').values.ravel()
y_test = pd.read_csv('y_test.csv').values.ravel()

# 2. En İyi Parametreleri Ara (GridSearchCV)
param_grid = {
    'C': [0.01, 0.1, 1, 10],
    'penalty': ['l2'],
    'solver': ['lbfgs'],
    'class_weight': [None, 'balanced']
}

grid = GridSearchCV(
    estimator=LogisticRegression(max_iter=1000, random_state=42),
    param_grid=param_grid,
    cv=3,
    scoring='f1',
    n_jobs=-1
)

print("En iyi parametreler aranıyor, lütfen bekleyin...")
grid.fit(X_train, y_train)

# 3. En İyi Modeli Seç ve Test Et
best_model = grid.best_estimator_
y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)
cm = confusion_matrix(y_test, y_pred)

print("\n=== EN İYİ PARAMETRELER ===")
print(grid.best_params_)

print("\n=== OPTİMİZE EDİLMİŞ LOGISTIC REGRESSION SONUÇLARI ===")
print(f"Accuracy  : {acc:.4f}")
print(f"Precision : {prec:.4f}")
print(f"Recall    : {rec:.4f}")
print(f"F1-Score  : {f1:.4f}")
print(f"ROC-AUC   : {auc:.4f}")
print("\nConfusion Matrix:")
print(cm)

# 4. En İyi Modeli Kaydet (Arayüz entegrasyonu için)
joblib.dump(best_model, 'logistic_regression_best_model.pkl')
print("\nEn iyi model 'logistic_regression_best_model.pkl' olarak kaydedildi.")

# 5. Grafikleri Kaydet
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['İptal Yok (0)', 'İptal Var (1)'],
            yticklabels=['İptal Yok (0)', 'İptal Var (1)'])
axes[0].set_title('Logistic Regression (Tuned) - Confusion Matrix')
axes[0].set_xlabel('Tahmin Edilen')
axes[0].set_ylabel('Gerçek Değer')

fpr, tpr, _ = roc_curve(y_test, y_prob)
axes[1].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Eğrisi (AUC = {auc:.4f})')
axes[1].plot([0, 1], [0, 1], color='navy', lw=1.5, linestyle='--', label='Rastgele Tahmin (0.50)')
axes[1].set_xlabel('False Positive Rate (Yanlış Alarm Oranı)')
axes[1].set_ylabel('True Positive Rate (Yakalama Oranı)')
axes[1].set_title('Logistic Regression (Tuned) - ROC Eğrisi')
axes[1].legend(loc='lower right')
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('lr_best_sonuclar.png', dpi=150)
plt.show()

