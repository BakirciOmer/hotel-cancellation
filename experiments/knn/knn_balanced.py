"""
OTEL REZERVASYON İPTAL TAHMİNİ – KNN: DENGESİZ (default) vs DENGELİ KARŞILAŞTIRMA
Sorumlu: 5. üye (Elektrik-Elektronik Müh.)

knn_model.py'de bulunan hiperparametreler sabit tutulur (outputs_knn/knn_metrics.json'dan okunur):
    K, mesafe metriği, ağırlıklandırma, ölçekleyici
ve şu yöntemler aynı test setinde karşılaştırılır:
    1) Default (dengeleme yok, eşik 0.5)
    2) Random Undersampling   – çoğunluk sınıfından rastgele örnek atılır
    3) Random Oversampling    – azınlık sınıfı rastgele çoğaltılır
    4) SMOTE                  – azınlık sınıfı için sentetik örnek üretilir
    5) Eşik ayarı             – veri değişmez, karar eşiği 5-katlı CV'de F1'i en yüksek yapan değere çekilir

ÖNEMLİ: Yeniden örnekleme SADECE train verisine uygulanır (imblearn Pipeline bunu garanti eder);
test seti hiç değiştirilmez → tüm yöntemler aynı, gerçek dağılımlı (%27 iptal) test setinde ölçülür.

Kullanım:  python knn_balanced.py
Gerekli:   pandas numpy scikit-learn imbalanced-learn matplotlib joblib
"""

import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

RANDOM_STATE = 42
BASE = Path(__file__).parent
DATA = BASE / "data"
OUT = BASE / "outputs_knn_balanced"
OUT.mkdir(exist_ok=True)


def load():
    X_train = pd.read_csv(DATA / "X_train_scaled.csv")
    X_test = pd.read_csv(DATA / "X_test_scaled.csv")
    y_train = pd.read_csv(DATA / "y_train.csv").squeeze("columns")
    y_test = pd.read_csv(DATA / "y_test.csv").squeeze("columns")
    return X_train, X_test, y_train, y_test


def numeric_cols(X):
    return [c for c in X.columns if not set(np.unique(X[c].values[:5000])) <= {0.0, 1.0}]


def best_params():
    f = BASE / "outputs_knn" / "knn_metrics.json"
    if f.exists():
        p = json.load(open(f, encoding="utf-8"))["params"]
        return p["n_neighbors"], (1 if p["metric"] == "manhattan" else 2), p["weights"], p["scaler"]
    return 11, 1, "distance", "RobustScaler"


def make(num, scaler_name, k, p, w, sampler=None):
    scaler = {"RobustScaler": RobustScaler(), "MinMaxScaler": MinMaxScaler(),
              "StandardScaler": None}[scaler_name]
    steps = []
    if scaler is not None:
        steps.append(("scale", ColumnTransformer([("num", scaler, num)], remainder="passthrough")))
    if sampler is not None:
        steps.append(("sample", sampler))
    steps.append(("knn", KNeighborsClassifier(n_neighbors=k, p=p, weights=w, n_jobs=-1)))
    return Pipeline(steps)


def scores(y, prob, thr):
    pred = (prob >= thr).astype(int)
    cm = confusion_matrix(y, pred)
    return {
        "accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred),
        "recall": recall_score(y, pred), "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, prob),
        "TN": int(cm[0, 0]), "FP": int(cm[0, 1]), "FN": int(cm[1, 0]), "TP": int(cm[1, 1]),
        "threshold": thr,
    }


def main():
    t0 = time.time()
    X_train, X_test, y_train, y_test = load()
    num = numeric_cols(X_train)
    k, p, w, sc = best_params()
    print(f"Sabit hiperparametreler: K={k}, {'Manhattan' if p == 1 else 'Öklid'}, weights={w}, {sc}")
    print(f"Train iptal oranı: {y_train.mean():.3f}  ({(y_train == 0).sum()} / {(y_train == 1).sum()})\n")

    methods = {
        "Default (dengesiz)": None,
        "Random Undersampling": RandomUnderSampler(random_state=RANDOM_STATE),
        "Random Oversampling": RandomOverSampler(random_state=RANDOM_STATE),
        "SMOTE": SMOTE(random_state=RANDOM_STATE, k_neighbors=5),
    }
    results, probs = {}, {}
    for name, sampler in methods.items():
        ts = time.time()
        model = make(num, sc, k, p, w, sampler)
        model.fit(X_train, y_train)
        prob = model.predict_proba(X_test)[:, 1]
        probs[name] = prob
        results[name] = scores(y_test, prob, 0.5)
        r = results[name]
        print(f"[{name:22s}] Acc={r['accuracy']:.4f} Prec={r['precision']:.4f} "
              f"Rec={r['recall']:.4f} F1={r['f1']:.4f} AUC={r['roc_auc']:.4f}  ({time.time() - ts:.0f} sn)")
        if name == "SMOTE":
            joblib.dump(model, OUT / "knn_smote_model.joblib", compress=3)

    # ---- Eşik ayarı: eşik TRAIN üzerinde 5-katlı CV ile seçilir (test'e bakılmaz) ----
    ts = time.time()
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    oof = cross_val_predict(make(num, sc, k, p, w), X_train, y_train, cv=cv,
                            method="predict_proba", n_jobs=1)[:, 1]
    pr, rc, th = precision_recall_curve(y_train, oof)
    f1s = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-12, None)
    best_thr = float(th[np.argmax(f1s)])
    name = f"Eşik ayarı (t={best_thr:.2f})"
    probs[name] = probs["Default (dengesiz)"]
    results[name] = scores(y_test, probs[name], best_thr)
    r = results[name]
    print(f"[{name:22s}] Acc={r['accuracy']:.4f} Prec={r['precision']:.4f} "
          f"Rec={r['recall']:.4f} F1={r['f1']:.4f} AUC={r['roc_auc']:.4f}  ({time.time() - ts:.0f} sn)")

    # ---- Kaydet ----
    df = pd.DataFrame(results).T
    df.index.name = "yöntem"
    df.round(4).to_csv(OUT / "knn_balanced_comparison.csv")
    json.dump({"params": {"n_neighbors": k, "metric": "manhattan" if p == 1 else "euclidean",
                          "weights": w, "scaler": sc}, "cv_threshold": best_thr,
               "results": results}, open(OUT / "knn_balanced_metrics.json", "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)

    print("\n================ KARŞILAŞTIRMA TABLOSU ================")
    print(df[["accuracy", "precision", "recall", "f1", "roc_auc"]].round(4).to_string())

    # Grafik 1: metrik karşılaştırma
    mets = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    labels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    fig, ax = plt.subplots(figsize=(12, 5.2))
    n = len(df)
    wbar = 0.8 / n
    colors = ["#4C72B0", "#C44E52", "#DD8452", "#55A868", "#8172B2"]
    for i, (nm, row) in enumerate(df.iterrows()):
        xs = np.arange(len(mets)) + (i - (n - 1) / 2) * wbar
        bars = ax.bar(xs, [row[m] for m in mets], wbar, label=nm, color=colors[i % len(colors)])
        for b, v in zip(bars, [row[m] for m in mets]):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(range(len(mets)), labels)
    ax.set_ylim(0, 1.08); ax.set_ylabel("Skor"); ax.grid(axis="y", alpha=.3); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.08), frameon=False)
    ax.set_title(f"KNN – Dengesiz vs Dengeli (K={k}, {'Manhattan' if p == 1 else 'Öklid'}, {w})",
                 fontsize=13, fontweight="bold")
    plt.tight_layout(); plt.savefig(OUT / "balanced_comparison.png", dpi=160); plt.close()

    # Grafik 2: confusion matrix'ler
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    for a, (nm, row) in zip(axes, df.iterrows()):
        cm = np.array([[row.TN, row.FP], [row.FN, row.TP]]).astype(int)
        ConfusionMatrixDisplay(cm, display_labels=["Yok", "İptal"]).plot(ax=a, cmap="Blues",
                                                                         values_format="d", colorbar=False)
        a.set_title(nm, fontsize=10)
    plt.tight_layout(); plt.savefig(OUT / "balanced_confusion_matrices.png", dpi=150); plt.close()

    print(f"\nÇıktılar: {OUT}   (toplam {time.time() - t0:.0f} sn)")


if __name__ == "__main__":
    main()
