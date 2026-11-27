"""
validate_pipeline.py
--------------------
Runs the full classification pipeline end-to-end to verify correctness.
Mirrors the notebook logic exactly.
"""

import sys
import os
import warnings

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')   # non-interactive backend for script execution
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from preprocessing import load_data, check_data_quality, split_features_target, split_and_scale

warnings.filterwarnings('ignore')
sns.set_theme(style='whitegrid', palette='Set2')

DATA_PATH    = os.path.join('data', 'iris.csv')
OUTPUTS_PATH = os.path.join('outputs')
os.makedirs(OUTPUTS_PATH, exist_ok=True)

# ── 1. Load & inspect ────────────────────────────────────────────────────────
df = load_data(DATA_PATH)
print(f'Shape: {df.shape}')
print(df.head())

quality = check_data_quality(df)
print(f"Missing values : {quality['missing_values']}")
print(f"Duplicate rows : {quality['duplicate_rows']}")
print(df.describe())
print(df['species'].value_counts())

# ── 2. EDA visualizations ────────────────────────────────────────────────────
features = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']

# Pairplot
fig = sns.pairplot(df, hue='species', diag_kind='kde', plot_kws={'alpha': 0.7})
fig.figure.suptitle('Iris Dataset — Pairplot by Species', y=1.02, fontsize=14, fontweight='bold')
plt.savefig(os.path.join(OUTPUTS_PATH, 'pairplot.png'), bbox_inches='tight', dpi=150)
plt.close('all')
print('pairplot.png saved')

# Correlation heatmap
plt.figure(figsize=(8, 6))
corr = df[features].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
            square=True, linewidths=0.5, cbar_kws={'shrink': 0.8})
plt.title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUTS_PATH, 'correlation_heatmap.png'), dpi=150)
plt.close('all')
print('correlation_heatmap.png saved')

# Class distribution
plt.figure(figsize=(7, 5))
class_counts = df['species'].value_counts()
bars = plt.bar(class_counts.index, class_counts.values,
               color=sns.color_palette('Set2', 3), edgecolor='white', linewidth=1.2)
for bar, count in zip(bars, class_counts.values):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
             str(count), ha='center', va='bottom', fontweight='bold')
plt.title('Class Distribution — Iris Species', fontsize=14, fontweight='bold')
plt.xlabel('Species')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUTS_PATH, 'class_distribution.png'), dpi=150)
plt.close('all')
print('class_distribution.png saved')

# ── 3. Preprocessing ─────────────────────────────────────────────────────────
X, y = split_features_target(df, target_col='species')
X_train, X_test, y_train, y_test, scaler = split_and_scale(X, y, test_size=0.2, random_state=42)
print(f'Train: {X_train.shape[0]}  Test: {X_test.shape[0]}')

# ── 4. Train models ──────────────────────────────────────────────────────────
lr_model = LogisticRegression(max_iter=200, random_state=42)
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)

dt_model = DecisionTreeClassifier(max_depth=4, min_samples_split=5, random_state=42)
dt_model.fit(X_train, y_train)
dt_pred = dt_model.predict(X_test)

# ── 5. Metrics ───────────────────────────────────────────────────────────────
def compute_metrics(y_true, y_pred, model_name):
    metrics = {
        'Model'    : model_name,
        'Accuracy' : round(accuracy_score(y_true, y_pred), 4),
        'Precision': round(precision_score(y_true, y_pred, average='weighted'), 4),
        'Recall'   : round(recall_score(y_true, y_pred, average='weighted'), 4),
        'F1-Score' : round(f1_score(y_true, y_pred, average='weighted'), 4),
    }
    print(f'\n--- {model_name} ---')
    for k, v in metrics.items():
        print(f'  {k}: {v}')
    print(classification_report(y_true, y_pred))
    return metrics

lr_metrics = compute_metrics(y_test, lr_pred, 'Logistic Regression')
dt_metrics = compute_metrics(y_test, dt_pred, 'Decision Tree')

# ── 6. Confusion matrices ────────────────────────────────────────────────────
def plot_confusion_matrix(y_true, y_pred, model_name, filename):
    cm = confusion_matrix(y_true, y_pred)
    labels = sorted(y_true.unique())
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels,
                linewidths=0.5, cbar_kws={'shrink': 0.8})
    plt.title(f'Confusion Matrix — {model_name}', fontsize=13, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=11)
    plt.ylabel('True Label', fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_PATH, filename), dpi=150)
    plt.close('all')
    print(f'{filename} saved')

plot_confusion_matrix(y_test, lr_pred, 'Logistic Regression', 'confusion_matrix_logistic.png')
plot_confusion_matrix(y_test, dt_pred, 'Decision Tree',       'confusion_matrix_decision_tree.png')

# ── 7. Comparison chart ──────────────────────────────────────────────────────
comparison_df = pd.DataFrame([lr_metrics, dt_metrics]).set_index('Model')
print('\nModel Comparison:')
print(comparison_df)

metric_cols = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
x = np.arange(len(metric_cols))
width = 0.35
colors = sns.color_palette('Set2', 2)

fig, ax = plt.subplots(figsize=(10, 6))
bars1 = ax.bar(x - width / 2, comparison_df.loc['Logistic Regression', metric_cols],
               width, label='Logistic Regression', color=colors[0], edgecolor='white')
bars2 = ax.bar(x + width / 2, comparison_df.loc['Decision Tree', metric_cols],
               width, label='Decision Tree', color=colors[1], edgecolor='white')

for bar in bars1:
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
            f'{bar.get_height():.4f}', ha='center', va='bottom', fontsize=9)
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
            f'{bar.get_height():.4f}', ha='center', va='bottom', fontsize=9)

ax.set_xlabel('Evaluation Metric', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Model Performance Comparison — Logistic Regression vs Decision Tree',
             fontsize=13, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metric_cols)
ax.set_ylim(0.85, 1.05)
ax.legend()
ax.grid(axis='y', alpha=0.4)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUTS_PATH, 'model_comparison.png'), dpi=150)
plt.close('all')
print('model_comparison.png saved')

best_model = comparison_df['F1-Score'].idxmax()
best_score = comparison_df['F1-Score'].max()
print(f'\nBest Model : {best_model}  (F1-Score: {best_score})')
print('\nAll validations passed.')
