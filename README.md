# Multi-Class Benchmark Classification Pipeline — Iris Dataset

**Internship:** Machine Learning & Data Science Internship — Datheon  
**Task:** Task 1 — Supervised Classification Pipeline  
**Author:** Thamira  

---

## Project Overview

An end-to-end supervised machine learning classification pipeline built on the classic Iris dataset. The project trains and compares two classification algorithms — Logistic Regression and Decision Tree Classifier — and evaluates their performance using standard industry metrics.

---

## Problem Statement

Given four morphological measurements of iris flowers (sepal length, sepal width, petal length, petal width), classify each sample into one of three species: *Iris setosa*, *Iris versicolor*, or *Iris virginica*.

---

## Objectives

- Load, explore, and preprocess the Iris dataset
- Apply StandardScaler correctly to prevent data leakage
- Train Logistic Regression and Decision Tree Classifier models
- Evaluate both models using Accuracy, Precision, Recall, and F1-Score
- Compare model performance visually and programmatically
- Identify the best-performing algorithm based on test results

---

## Technologies Used

| Tool | Version |
|------|---------|
| Python | 3.9+ |
| Pandas | 1.5+ |
| NumPy | 1.23+ |
| Scikit-learn | 1.2+ |
| Matplotlib | 3.6+ |
| Seaborn | 0.12+ |
| Jupyter Notebook | 1.0+ |

---

## Dataset Description

| Property | Value |
|----------|-------|
| Source | [Seaborn GitHub](https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv) |
| Samples | 150 |
| Features | 4 (sepal_length, sepal_width, petal_length, petal_width) |
| Target | species (setosa, versicolor, virginica) |
| Class Balance | 50 samples per class (perfectly balanced) |
| Missing Values | None |

---

## Project Structure

```
Datheon_ML_Internship/
│
├── data/
│   └── iris.csv                          # Iris dataset
│
├── notebooks/
│   └── iris_classification.ipynb         # Main Jupyter Notebook
│
├── src/
│   └── preprocessing.py                  # Reusable preprocessing utilities
│
├── outputs/
│   ├── pairplot.png
│   ├── correlation_heatmap.png
│   ├── class_distribution.png
│   ├── confusion_matrix_logistic.png
│   ├── confusion_matrix_decision_tree.png
│   └── model_comparison.png
│
├── validate_pipeline.py                  # Standalone validation script
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Implementation Workflow

```
Load Data → EDA → Preprocessing → Train Models → Evaluate → Compare → Visualize
```

1. Load CSV using Pandas
2. Inspect shape, missing values, duplicates, statistics
3. Generate EDA visualizations (pairplot, heatmap, class distribution)
4. Separate features (X) and target (y)
5. 80:20 train-test split with stratification and random_state=42
6. Apply StandardScaler — fit on train only, transform both sets
7. Train Logistic Regression and Decision Tree Classifier
8. Compute Accuracy, Precision, Recall, F1-Score for both models
9. Generate confusion matrix heatmaps
10. Build comparison table and bar chart

---

## Algorithms Used

### Logistic Regression
- Multi-class classification using softmax
- `max_iter=200`, `random_state=42`
- Works well on linearly separable data

### Decision Tree Classifier
- Recursive feature splitting using Gini impurity
- `max_depth=4`, `min_samples_split=5`, `random_state=42`
- Captures non-linear boundaries

---

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| Accuracy | Fraction of correctly classified samples |
| Precision | Weighted average precision across all classes |
| Recall | Weighted average recall across all classes |
| F1-Score | Harmonic mean of Precision and Recall (weighted) |

---

## Results

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Logistic Regression | 0.9333 | 0.9333 | 0.9333 | 0.9333 |
| Decision Tree | 0.9667 | 0.9697 | 0.9667 | 0.9666 |

**Best Model: Decision Tree Classifier**  
Reason: Higher F1-Score (0.9666 vs 0.9333), better precision on versicolor class, and zero false negatives on virginica.

---

## Visualizations

All visualizations are saved in the `outputs/` folder:

- `pairplot.png` — Feature relationships colored by species
- `correlation_heatmap.png` — Pearson correlation between features
- `class_distribution.png` — Bar chart of class counts
- `confusion_matrix_logistic.png` — Logistic Regression confusion matrix
- `confusion_matrix_decision_tree.png` — Decision Tree confusion matrix
- `model_comparison.png` — Side-by-side metric comparison bar chart

---

## Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/Datheon_ML_Internship.git
cd Datheon_ML_Internship

# (Optional) Create a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

---

## Execution

### Option 1 — Jupyter Notebook (recommended)
```bash
jupyter notebook notebooks/iris_classification.ipynb
```
Run all cells from top to bottom (Kernel → Restart & Run All).

### Option 2 — Validation Script
```bash
python validate_pipeline.py
```
Runs the full pipeline headlessly and saves all outputs to `outputs/`.

---

## Conclusion

Both models performed well on the balanced Iris dataset. The Decision Tree Classifier outperformed Logistic Regression across all four metrics, achieving 96.67% accuracy and 96.66% weighted F1-Score. The pipeline is fully reproducible using `random_state=42` and follows industry best practices including proper train-test separation and scaler fitting to prevent data leakage.

---

## License

This project is developed for educational purposes as part of the Datheon ML & Data Science Internship.
