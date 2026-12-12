"""
OTEL REZERVASYON İPTAL TAHMİNİ – KNN MODELİ
Sorumlu: 5. üye (Elektrik-Elektronik Müh.)

Girdi: Grubun ortak ayrımı (1. üyeden) – data/ klasöründe:
    X_train_scaled.csv, X_test_scaled.csv, y_train.csv, y_test.csv
    (One-hot kodlanmış + sayısal sütunlar StandardScaler ile ölçeklenmiş, 102 özellik)

Adımlar:
  1) Veri yükleme ve kontrol
  2) Ölçeklendirme karşılaştırması (StandardScaler [hazır] / MinMaxScaler / RobustScaler)
  3) K, ağırlık (uniform/distance) ve mesafe metriği (Öklid/Manhattan) seçimi – 5 katlı CV
  4) Final model → test metrikleri, confusion matrix, ROC, grafikler, model dosyası

Kullanım:  python knn_model.py            (varsayılan)
           python knn_model.py --tune-sample 30000
Gerekli:   pandas numpy scikit-learn matplotlib joblib
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler

RANDOM_STATE = 42
DATA = Path(__file__).parent / "data"
OUT = Path(__file__).parent / "outputs_knn"
OUT.mkdir(exist_ok=True)


def load():
    X_train = pd.read_csv(DATA / "X_train_scaled.csv")
    X_test = pd.read_csv(DATA / "X_test_scaled.csv")
    y_train = pd.read_csv(DATA / "y_train.csv").squeeze("columns")
    y_test = pd.read_csv(DATA / "y_test.csv").squeeze("columns")
    assert list(X_train.columns) == list(X_test.columns), "Train/test sütunları farklı!"
    assert len(X_train) == len(y_train) and len(X_test) == len(y_test)
    return X_train, X_test, y_train, y_test


def numeric_cols(X):
    """One-hot (0/1) olmayan, ölçeklenmiş sürekli sütunlar."""
    return [c for c in X.columns if not set(np.unique(X[c].values[:5000])) <= {0.0, 1.0}]


def main(tune_sample, cv_folds):
    t0 = time.time()
    X_train, X_test, y_train, y_test = load()
    num = numeric_cols(X_train)
    print(f"Train {X_train.shape} | Test {X_test.shape} | sürekli özellik: {len(num)}, "
          f"one-hot: {X_train.shape[1] - len(num)}")
    print(f"İptal oranı  train={y_train.mean():.3f}  test={y_test.mean():.3f}")

    Xt, _, yt, _ = train_test_split(X_train, y_train, train_size=tune_sample,
                                    stratify=y_train, random_state=RANDOM_STATE)
    cv = StratifiedKFold(cv_folds, shuffle=True, random_state=RANDOM_STATE)

    # ---------- 1) Ölçeklendirme karşılaştırması ----------
    # Not: MinMax ve Robust doğrusal (afin) dönüşüm olduğundan, standartlaştırılmış veriye
    # uygulandıklarında ham veriye uygulanmalarıyla aynı sonucu verirler → karşılaştırma geçerli.
    print("\n[1/3] Ölçeklendirme karşılaştırması (K=15)")
    scalers = {"StandardScaler": None, "MinMaxScaler": MinMaxScaler(), "RobustScaler": RobustScaler()}

    def make(scaler, **kw):
        steps = []
        if scaler is not None:
            steps.append(("scale", ColumnTransformer([("num", scaler, num)], remainder="passthrough")))
        steps.append(("knn", KNeighborsClassifier(n_jobs=-1, **kw)))
        return Pipeline(steps)

    sc_res = {}
    for n, s in scalers.items():
        r = cross_val_score(make(s, n_neighbors=15), Xt, yt, cv=cv, scoring="f1")
        sc_res[n] = (r.mean(), r.std())
        print(f"   {n:15s} F1 = {r.mean():.4f} ± {r.std():.4f}")
    best_sc = max(sc_res, key=lambda k: sc_res[k][0])
    print(f"   -> seçilen: {best_sc}")

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(sc_res.keys(), [v[0] for v in sc_res.values()],
           yerr=[v[1] for v in sc_res.values()], capsize=5, color=["#4C72B0", "#55A868", "#C44E52"])
    for i, v in enumerate(sc_res.values()):
        ax.text(i, v[0] + v[1] + 0.003, f"{v[0]:.3f}", ha="center")
    ax.set_ylim(min(v[0] for v in sc_res.values()) - 0.05, max(v[0] for v in sc_res.values()) + 0.03)
    ax.set_ylabel("CV F1-score"); ax.set_title("Ölçeklendirme Yönteminin Etkisi (K=15)")
    plt.tight_layout(); plt.savefig(OUT / "scaler_comparison.png", dpi=150); plt.close()

    # ---------- 2) Hiperparametre araması ----------
    print("\n[2/3] K / ağırlık / mesafe araması")
    k_vals = [1, 3, 5, 7, 9, 11, 13, 15, 19, 23, 29, 35, 41, 51]
    grid = GridSearchCV(
        make(scalers[best_sc]),
        {"knn__n_neighbors": k_vals, "knn__weights": ["uniform", "distance"], "knn__p": [1, 2]},
        scoring={"f1": "f1", "roc_auc": "roc_auc", "accuracy": "accuracy"},
        refit="f1", cv=cv, return_train_score=True, n_jobs=1,
    )
    grid.fit(Xt, yt)
    bp = grid.best_params_
    print(f"   -> en iyi: {bp}  CV F1={grid.best_score_:.4f}")
    res = pd.DataFrame(grid.cv_results_)
    res.to_csv(OUT / "k_search_results.csv", index=False)

    # 4 kombinasyon için K–F1 eğrisi
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for (w, p), st in zip([(w, p) for w in ("uniform", "distance") for p in (1, 2)], ["o-", "s-", "o--", "s--"]):
        s = res[(res.param_knn__weights == w) & (res.param_knn__p == p)].sort_values("param_knn__n_neighbors")
        ax.plot(s.param_knn__n_neighbors.astype(int), s.mean_test_f1, st, ms=4,
                label=f"{w}, {'Manhattan' if p == 1 else 'Öklid'}")
    ax.axvline(bp["knn__n_neighbors"], color="gray", ls=":")
    ax.set_xlabel("K"); ax.set_ylabel("Validation F1"); ax.grid(alpha=.3); ax.legend()
    ax.set_title("K Değerine Göre Doğrulama F1 Skoru")
    plt.tight_layout(); plt.savefig(OUT / "k_vs_f1_all.png", dpi=150); plt.close()

    # Train vs validation (overfit / underfit). 'distance' ağırlıkta train skoru her zaman ~1
    # olur (nokta kendi komşusudur), bu yüzden bias-variance eğrisi 'uniform' ile çizilir.
    s = res[(res.param_knn__weights == "uniform") & (res.param_knn__p == bp["knn__p"])] \
        .sort_values("param_knn__n_neighbors")
    ks = s.param_knn__n_neighbors.astype(int)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(ks, s.mean_train_f1, "o-", label="Train", color="#DD8452")
    axes[0].plot(ks, s.mean_test_f1, "o-", label="Validation", color="#4C72B0")
    axes[0].fill_between(ks, s.mean_test_f1 - s.std_test_f1, s.mean_test_f1 + s.std_test_f1, alpha=.2)
    axes[0].axvline(bp["knn__n_neighbors"], color="gray", ls="--", label=f"K={bp['knn__n_neighbors']}")
    axes[0].set_title(f"Train vs Validation F1 (uniform, {'Manhattan' if bp['knn__p'] == 1 else 'Öklid'})");axes[0].set_xlabel("K"); axes[0].legend(); axes[0].grid(alpha=.3)
    axes[1].plot(ks, 1 - s.mean_test_accuracy, "o-", color="#C44E52")
    axes[1].axvline(bp["knn__n_neighbors"], color="gray", ls="--")
    axes[1].set_title("Doğrulama Hata Oranı (Elbow)"); axes[1].set_xlabel("K")
    axes[1].set_ylabel("1 - Accuracy"); axes[1].grid(alpha=.3)
    plt.tight_layout(); plt.savefig(OUT / "k_selection.png", dpi=150); plt.close()

    # ---------- 3) Final model ----------
    print("\n[3/3] Final model (tüm train) → test")
    final = make(scalers[best_sc], n_neighbors=bp["knn__n_neighbors"],
                 weights=bp["knn__weights"], p=bp["knn__p"])
    final.fit(X_train, y_train)
    tp = time.time()
    y_prob = final.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    pred_time = time.time() - tp

    cm = confusion_matrix(y_test, y_pred)
    m = {
        "model": "KNN",
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "confusion_matrix": {"TN": int(cm[0, 0]), "FP": int(cm[0, 1]), "FN": int(cm[1, 0]), "TP": int(cm[1, 1])},
        "params": {"n_neighbors": int(bp["knn__n_neighbors"]), "weights": bp["knn__weights"],
                   "metric": "manhattan" if bp["knn__p"] == 1 else "euclidean", "scaler": best_sc},
        "cv_f1": grid.best_score_, "tuning_sample": tune_sample,
        "scaler_comparison_f1": {k: v[0] for k, v in sc_res.items()},
        "test_prediction_seconds": round(pred_time, 1),
    }
    print("\n========= TEST SONUÇLARI (KNN) =========")
    for k in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        print(f"  {k:9s}: {m[k]:.4f}")
    print(f"  CM: {m['confusion_matrix']}")
    report = classification_report(y_test, y_pred, target_names=["İptal yok (0)", "İptal (1)"], digits=4)
    print(report)
    (OUT / "classification_report.txt").write_text(report, encoding="utf-8")
    json.dump(m, open(OUT / "knn_metrics.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    pd.DataFrame([{k: m[k] for k in ("model", "accuracy", "precision", "recall", "f1", "roc_auc")}]) \
        .round(4).to_csv(OUT / "knn_metrics_row.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    lab = ["İptal yok", "İptal"]
    ConfusionMatrixDisplay(cm, display_labels=lab).plot(ax=axes[0], cmap="Blues", values_format="d")
    axes[0].set_title("Confusion Matrix (adet)")
    ConfusionMatrixDisplay(cm / cm.sum(1, keepdims=True), display_labels=lab) \
        .plot(ax=axes[1], cmap="Blues", values_format=".2f")
    axes[1].set_title("Confusion Matrix (satır oranı)")
    plt.tight_layout(); plt.savefig(OUT / "confusion_matrix.png", dpi=150); plt.close()

    fig, ax = plt.subplots(figsize=(5.5, 5))
    RocCurveDisplay.from_predictions(y_test, y_prob, ax=ax, name=f"KNN (K={bp['knn__n_neighbors']})")
    ax.plot([0, 1], [0, 1], "k--", alpha=.5); ax.set_title("ROC Eğrisi – KNN")
    plt.tight_layout(); plt.savefig(OUT / "roc_curve.png", dpi=150); plt.close()

    joblib.dump(final, OUT / "knn_model.joblib", compress=3)
    print(f"Çıktılar: {OUT}/   (toplam {time.time() - t0:.0f} sn)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune-sample", type=int, default=15000)
    ap.add_argument("--cv", type=int, default=5)
    a = ap.parse_args()
    main(a.tune_sample, a.cv)
