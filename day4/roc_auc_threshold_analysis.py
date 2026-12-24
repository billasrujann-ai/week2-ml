import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    auc,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

X, y = make_classification(
    n_samples=3000,
    n_features=20,
    n_informative=10,
    n_redundant=4,
    weights=[0.95, 0.05],
    flip_y=0.01,
    random_state=42,
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

neg_count = int((y_train == 0).sum())
pos_count = int((y_train == 1).sum())
scale_pos_weight = neg_count / max(pos_count, 1)

models = {
    'Logistic Regression': LogisticRegression(
        class_weight='balanced', max_iter=1000, random_state=42
    ),
    'Random Forest': RandomForestClassifier(
        n_estimators=200, class_weight='balanced', random_state=42, n_jobs=-1
    ),
    'XGBoost': XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        scale_pos_weight=scale_pos_weight,
        eval_metric='logloss',
        random_state=42,
    ),
}


def best_threshold(y_true, proba, min_recall=0.80):
    thresholds = np.linspace(0.01, 0.99, 99)
    candidates = []
    for t in thresholds:
        preds = (proba >= t).astype(int)
        rec = recall_score(y_true, preds, zero_division=0)
        prec = precision_score(y_true, preds, zero_division=0)
        if rec >= min_recall:
            candidates.append((prec, rec, float(t)))
    if not candidates:
        return 0.5, precision_score(y_true, (proba >= 0.5).astype(int), zero_division=0), recall_score(y_true, (proba >= 0.5).astype(int), zero_division=0)
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    best_prec, best_rec, best_t = candidates[0]
    return best_t, best_prec, best_rec


summary_rows = []
probas = {}

fig_roc, ax_roc = plt.subplots(figsize=(8, 6))
fig_pr, ax_pr = plt.subplots(figsize=(8, 6))

for name, clf in models.items():
    clf.fit(X_train, y_train)
    y_proba = clf.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)
    probas[name] = y_proba

    roc_auc = roc_auc_score(y_test, y_proba)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    ax_roc.plot(fpr, tpr, linewidth=2, label=f'{name} (AUC = {roc_auc:.4f})')

    prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_proba)
    pr_auc = auc(rec_curve, prec_curve)
    ax_pr.plot(rec_curve, prec_curve, linewidth=2, label=f'{name} (PR-AUC = {pr_auc:.4f})')

    t_star, prec_star, rec_star = best_threshold(y_test, y_proba, min_recall=0.80)

    summary_rows.append({
        'Model': name,
        'AUC': round(roc_auc, 4),
        'F1': round(f1, 4),
        'Threshold(>=80% recall)': round(t_star, 2),
        'Precision@Thresh': round(prec_star, 4),
        'Recall@Thresh': round(rec_star, 4),
    })

ax_roc.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Random Baseline')
ax_roc.set_title('ROC Curves (Imbalanced Dataset)')
ax_roc.set_xlabel('False Positive Rate')
ax_roc.set_ylabel('True Positive Rate (Recall)')
ax_roc.legend(loc='lower right')
ax_roc.grid(alpha=0.3)
fig_roc.tight_layout()
fig_roc.savefig('day4/roc_curves_comparison.png', dpi=150)
plt.close(fig_roc)

baseline_pos = y_test.mean()
ax_pr.axhline(
    baseline_pos, linestyle='--', color='gray', label=f'Baseline ({baseline_pos:.2f})'
)
ax_pr.set_title('Precision-Recall Curves (Imbalanced Dataset)')
ax_pr.set_xlabel('Recall')
ax_pr.set_ylabel('Precision')
ax_pr.legend(loc='upper right')
ax_pr.grid(alpha=0.3)
fig_pr.tight_layout()
fig_pr.savefig('day4/pr_curves_comparison.png', dpi=150)
plt.close(fig_pr)

summary_df = pd.DataFrame(summary_rows)
print("=== Model | AUC | F1 & Threshold Analysis (>= 80% Recall) ===")
print(summary_df.to_string(index=False))
print("\nSaved plots:")
print("- day4/roc_curves_comparison.png")
print("- day4/pr_curves_comparison.png")
print("\nWhich curve is better for imbalanced data:")
print(
    "Precision-Recall (PR) curve is better for imbalanced data because it ignores "
    "True Negatives and focuses directly on positive-class precision and recall, "
    "whereas ROC can look overly optimistic when negatives dominate."
)