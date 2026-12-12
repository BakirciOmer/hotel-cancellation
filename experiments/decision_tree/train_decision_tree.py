import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.tree import DecisionTreeClassifier, plot_tree

# 1. Veriler klasöründen dosyaları oku
X_train = pd.read_csv("X_train_tree.csv")
X_test = pd.read_csv("X_test_tree.csv")
y_train = pd.read_csv("y_train.csv").squeeze()
y_test = pd.read_csv("y_test.csv").squeeze()

# 2. En iyi hiperparametrelerle modeli eğit
dt_model = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=18,
    min_samples_leaf=35,
    min_samples_split=100,
    random_state=42,
)
dt_model.fit(X_train, y_train)

# 3. Tahminler ve metrikler
y_pred = dt_model.predict(X_test)
y_prob = dt_model.predict_proba(X_test)[:, 1]

print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall   : {recall_score(y_test, y_pred):.4f}")
print(f"F1-score : {f1_score(y_test, y_pred):.4f}")
print(f"ROC-AUC  : {roc_auc_score(y_test, y_prob):.4f}")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# 4. Modeli kaydet
joblib.dump(dt_model, "decision_tree_model.pkl")

# 5. Grafik 1: Confusion Matrix + ROC + En Önemli 10 Özellik
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

ConfusionMatrixDisplay(
    confusion_matrix(y_test, y_pred), display_labels=["Not Canceled (0)", "Canceled (1)"]
).plot(ax=axes[0], cmap="Blues", values_format="d", colorbar=False)
axes[0].set_title("Confusion Matrix")

RocCurveDisplay.from_predictions(y_test, y_prob, ax=axes[1], name="Decision Tree")
axes[1].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random (AUC = 0.50)")
axes[1].set_title("ROC Curve")
axes[1].legend(loc="lower right")

feat_imp = (
    pd.Series(dt_model.feature_importances_, index=X_train.columns)
    .sort_values(ascending=True)
    .tail(10)
)
feat_imp.plot(kind="barh", ax=axes[2], color="#2b6cb0")
axes[2].set_title("En Önemli 10 Özellik")
axes[2].set_xlabel("Önem Skoru")

plt.tight_layout()
plt.savefig("decision_tree_metrics_dashboard.png", dpi=150)

# 6. Grafik 2: Karar Ağacı (İlk 3 Seviye)
plt.figure(figsize=(22, 10))
plot_tree(
    dt_model,
    max_depth=3,
    feature_names=X_train.columns,
    class_names=["Not Canceled (0)", "Canceled (1)"],
    filled=True,
    rounded=True,
    fontsize=9,
)
plt.title("Decision Tree - İlk 3 Seviye")
plt.tight_layout()
plt.savefig("decision_tree_viz.png", dpi=150)

plt.show()
