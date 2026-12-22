# ML Classifier Benchmark & Interactive Dashboard

A collection of 8 hands-on **Machine Learning & Artificial Intelligence** labs built with **Python (`scikit-learn`, `pandas`, `NumPy`, `matplotlib`)** and **Interactive HTML Dashboards**, covering data preprocessing, supervised classification, unsupervised clustering, cross-validation benchmarking, and neural networks across **MCU Movies**, **Employees**, and **Bank Marketing** datasets.

---

## Folder Structure

| # | Folder | Topic / Algorithm | Dataset | Key Output |
| :-: | :--- | :--- | :--- | :--- |
| **01** | [`01_Data_Normalization_MCU`](./01_Data_Normalization_MCU) | Min-Max Feature Normalization (0–1 Scaling) | MCU Movies (`mcu.csv`) | `mcu_normalized.csv` |
| **02** | [`02_Decision_Tree_MCU`](./02_Decision_Tree_MCU) | Decision Tree Classifier (Gini, `max_depth=3`, Blockbuster vs Regular) | MCU Movies (`mcu.csv`) | `mcu_decision_tree.png` |
| **03** | [`03_Naive_Bayes_MCU`](./03_Naive_Bayes_MCU) | Interactive Naive Bayes Classification Web App | MCU Movies (`mcu.csv`) | `mcu_naive_bayes_classifier.html` |
| **04** | [`04_KNN_Classifier_Employees`](./04_KNN_Classifier_Employees) | Interactive K-Nearest Neighbors (K-NN) Web Classifier | Employees (`Employees_raw_Data.csv.csv`) | `employee_k_nn_classifier.html` |
| **05** | [`05_5Fold_CV_Benchmark_Dashboard`](./05_5Fold_CV_Benchmark_Dashboard) | **5-Fold Stratified Cross-Validation Benchmark** (Naive Bayes, Decision Tree, K-NN) + Confusion Matrix (TP/FP/FN/TN) | Employees (`Employees_raw_Data.csv.csv`) | `model_evaluation_report.html` |
| **06** | [`06_Feature_Distance_Calculator`](./06_Feature_Distance_Calculator) | Interactive Feature Distance & Selection Calculator | Employees (`Employees_raw_Data.csv.csv`) | `feature_distance_calculator_lab_6.html` |
| **07** | [`07_KMeans_Clustering_BankMarketing`](./07_KMeans_Clustering_BankMarketing) | Unsupervised K-Means Clustering (`K=3`, `StandardScaler`) | Bank Marketing (`bankmarketing.csv`) | `kmeans_clusters.png`, `lab7_report.html` |
| **08** | [`08_ANN_vs_Classifiers_BankMarketing`](./08_ANN_vs_Classifiers_BankMarketing) | **Artificial Neural Network (`MLPClassifier`) vs Naive Bayes, Decision Tree & K-NN** (70/30 Stratified Split) | Bank Marketing (`bankmarketing.csv`) | `lab8.py` → `lab8_report.html` |

---

## Tech Stack

- **Language:** Python 3, HTML5, JavaScript
- **Machine Learning & Data:** `scikit-learn`, `pandas`, `NumPy`, `matplotlib`
- **Techniques Covered:**
  - Min-Max Normalization & Standard Scaling (`StandardScaler`)
  - Supervised Classification: `GaussianNB`, `DecisionTreeClassifier`, `KNeighborsClassifier`, `MLPClassifier` (ANN)
  - Unsupervised Clustering: `KMeans`
  - Model Evaluation: `StratifiedKFold` (5-Fold Cross-Validation), Confusion Matrix (`TP`, `FP`, `FN`, `TN`), Accuracy, Precision, Recall, and Macro F1-Score
  - Automated HTML Evaluation Report & Interactive Web Dashboard Generation

---

## Quick Start

```bash
pip install -r requirements.txt
```

Run any Python lab directly inside its folder, for example:

```bash
cd 05_5Fold_CV_Benchmark_Dashboard
python Lab5.py
```

Or open any `.html` interactive classifier / evaluation dashboard directly in your web browser.

---

## Author

**Chatmongkhon Kan (ฉัตรมงคล คาน)**  
3rd-Year Information Technology Undergraduate — Udon Thani Rajabhat University  
- Portfolio: https://pingmypoo.github.io  
- GitHub: https://github.com/pingmypoo  
- Email: Chatmongkhon.kan@gmail.com
