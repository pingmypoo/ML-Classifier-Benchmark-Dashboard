<div align="center">

<!-- Header Banner (XML-safe &amp; encoding: %26amp%3B) -->
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f766e,50:10b981,100:0284c7&height=195&section=header&text=ML%20Classifier%20Benchmark%20%26amp%3B%20Dashboard&fontSize=32&fontColor=ffffff&animation=fadeIn&fontAlignY=36&desc=Python%20%E2%80%A2%20scikit-learn%20%E2%80%A2%205-Fold%20Cross-Validation%20%E2%80%A2%20Neural%20Networks%20%26amp%3B%20Interactive%20HTML%20Reports&descAlignY=58&descSize=14" width="100%" alt="ML Classifier Benchmark and Interactive Dashboard Banner" />

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/scikit--learn-ML_%26_ANN-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/pandas_%26_NumPy-Data_Pipeline-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="pandas and NumPy" />
  <img src="https://img.shields.io/badge/Matplotlib-300_DPI_Plots-11557C?style=for-the-badge" alt="Matplotlib" />
  <img src="https://img.shields.io/badge/Dashboards-Interactive_HTML5-10b981?style=for-the-badge&logo=html5&logoColor=white" alt="Interactive HTML5" />
</p>

<p align="center">
  <b>คลังโปรเจกต์ด้าน Machine Learning &amp; Artificial Intelligence รวม 8 โมดูล ครอบคลุมตั้งแต่การเตรียมข้อมูล (Feature Scaling), โมเดลจำแนกข้อมูล (Naive Bayes, Decision Tree, K-NN, ANN), การจัดกลุ่ม K-Means ไปจนถึงระบบเปรียบเทียบประสิทธิภาพด้วย 5-Fold Cross-Validation และส่งออกรายงานเป็นหน้าเว็บ Interactive Dashboard</b><br/>
  <i>An 8-module Machine Learning &amp; AI engineering suite built with Python (<code>scikit-learn</code>, <code>pandas</code>, <code>NumPy</code>, <code>matplotlib</code>) featuring Stratified 5-Fold Cross-Validation benchmarking, Artificial Neural Networks, K-Means clustering, and automated Interactive HTML Evaluation Dashboards.</i>
</p>

</div>

---

## 📌 Overview | ภาพรวมโปรเจกต์

**ML Classifier Benchmark & Interactive Dashboard** คือโปรเจกต์รวบรวมการทดลองและระบบประเมินผลโมเดล **Machine Learning & Data Science** แบบครบวงจรจำนวน **8 โมดูล** บนชุดข้อมูลจริง 3 ชุด ได้แก่ **MCU Movies Box Office**, **Employees Performance** และ **Bank Marketing Campaigns**

จุดเด่นของโปรเจกต์คือการออกแบบไปป์ไลน์ที่ถูกต้องตามหลัก Data Science (เช่น การทำ `StandardScaler` แยกเฉพาะชุด Train ในแต่ละ Fold เพื่อป้องกัน Data Leakage), การวัดผลเชิงลึกด้วย **5-Fold Stratified Cross-Validation**, การคำนวณ **Confusion Matrix (`TP`, `FP`, `FN`, `TN`)** พร้อมตัวชี้วัด `Accuracy`, `Precision`, `Recall`, `F1-Score` และการเขียนสคริปต์ส่งออกผลลัพธ์เป็นหน้าเว็บ **Interactive HTML Dashboard** ที่เปิดใช้งานผ่านเบราว์เซอร์ได้ทันทีโดยไม่ต้องพึ่งพา Backend Server

---

## ✨ Key Engineering Highlights | จุดเด่นทางเทคนิค

- 🧪 **Rigorous Cross-Validation & Zero Data Leakage:**
  - ใช้ `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` และ `train_test_split(..., stratify=y)` เพื่อรักษาสัดส่วนคลาสในทุกชุดการทดลอง พร้อม Fit `StandardScaler` เฉพาะบน Training Set ก่อน Transform ชุด Test
- 🤖 **Supervised, Unsupervised & Neural Network Benchmarking:**
  - เปรียบเทียบอัลกอริทึมหลากหลายตระกูล ทั้ง **Gaussian Naive Bayes**, **Decision Tree (`Gini`, `max_depth=3`)**, **K-Nearest Neighbors (`K=5`, Euclidean)**, **Artificial Neural Network (`MLPClassifier` hidden layers `10×10×10`)** และ **Unsupervised K-Means Clustering (`K=3`)**
- 📊 **Automated HTML Evaluation Dashboards & Interactive Simulators:**
  - สคริปต์ Python สร้างไฟล์รายงาน HTML อัตโนมัติ แสดงตารางเปรียบเทียบโมเดลและค่า Confusion Matrix ราย Fold (`TP`, `FP`, `FN`, `TN`) รวมถึงเว็บแอปจำลองการทำนายผลและคำนวณระยะห่างฟีเจอร์แบบโต้ตอบได้จริง (`Naive Bayes`, `K-NN`, `Feature Distance Calculator`)
- 🖼️ **Publication-Ready Visualizations:**
  - สร้างแผนภูมิต้นไม้การตัดสินใจ (`plot_tree` ความละเอียด `300 DPI`) และกราฟกระจายกลุ่มข้อมูล 2 มิติพร้อมจุดศูนย์กลางกลุ่ม (`Centroids`) ด้วย `matplotlib`

---

## 🏗️ ML & Benchmarking Pipeline | สถาปัตยกรรมการประมวลผลและประเมินโมเดล

```mermaid
flowchart LR
    subgraph Data["1. Datasets & Preprocessing"]
        DS["CSV Datasets\n(MCU / Employees / Bank)"] --> FE["Feature Engineering\n& Missing-Value Clean"]
        FE --> SC["Min-Max [0,1] &\nStandardScaler (Z-Score)"]
    end

    subgraph Models["2. Learning Algorithms"]
        SC --> SUP["Classical Classifiers\n(Naive Bayes / Decision Tree / K-NN)"]
        SC --> ANN["Neural Network\n(MLPClassifier 10-10-10)"]
        SC --> CLU["Unsupervised Clustering\n(K-Means, K=3)"]
    end

    subgraph Eval["3. Validation & Metrics"]
        SUP & ANN --> CV["5-Fold Stratified CV\n& 70/30 Stratified Split"]
        CV --> CM["Confusion Matrix (TP/FP/FN/TN)\nAcc • Precision • Recall • F1"]
    end

    subgraph Out["4. Visual & Web Outputs"]
        CM --> HTML["Interactive HTML5\nEvaluation Dashboards"]
        SUP & CLU --> PLT["Matplotlib Plots\n(Decision Tree & Clusters)"]
    end
```

---

## 📦 8 Machine Learning Modules | รายละเอียดทั้ง 8 โมดูลในคลัง

| # | Module Directory | Algorithm & Methodology | Dataset | Generated Output / Dashboard |
| :-: | :--- | :--- | :--- | :--- |
| **01** | 📁 [`01_Data_Normalization_MCU`](./01_Data_Normalization_MCU) | **Min-Max Feature Normalization** (`[0, 1]` scaling บน 5 ฟีเจอร์ตัวเลข) | MCU Movies (`mcu.csv`) | [`mcu_normalized.csv`](./01_Data_Normalization_MCU/mcu_normalized.csv) |
| **02** | 📁 [`02_Decision_Tree_MCU`](./02_Decision_Tree_MCU) | **Decision Tree Classifier** (`criterion='gini'`, `max_depth=3`, จำแนกหนัง *Blockbuster ≥ 700M USD* vs *Regular*) | MCU Movies (`mcu.csv`) | [`mcu_decision_tree.png`](./02_Decision_Tree_MCU/mcu_decision_tree.png) |
| **03** | 📁 [`03_Naive_Bayes_MCU`](./03_Naive_Bayes_MCU) | **Interactive Naive Bayes Classifier** (เว็บแอปจำลองการคำนวณความน่าจะเป็นและจำแนกคลาสแบบโต้ตอบ) | MCU Movies (`mcu.csv`) | [`mcu_naive_bayes_classifier.html`](./03_Naive_Bayes_MCU/mcu_naive_bayes_classifier.html) |
| **04** | 📁 [`04_KNN_Classifier_Employees`](./04_KNN_Classifier_Employees) | **Interactive K-Nearest Neighbors (K-NN)** (เว็บแอปทดลองปรับค่า `K` และจำแนกข้อมูลพนักงานแบบเรียลไทม์) | Employees (`Employees_raw_Data.csv.csv`) | [`employee_k_nn_classifier.html`](./04_KNN_Classifier_Employees/employee_k_nn_classifier.html) |
| **05** | 📁 [`05_5Fold_CV_Benchmark_Dashboard`](./05_5Fold_CV_Benchmark_Dashboard) | **5-Fold Stratified Cross-Validation Benchmark** เปรียบเทียบ `Naive Bayes`, `Decision Tree`, `K-NN (K=5)` พร้อม Confusion Matrix (`TP/FP/FN/TN`) | Employees (`salary`, `age`, `experience` → `High`/`Standard`) | [`model_evaluation_report.html`](./05_5Fold_CV_Benchmark_Dashboard/model_evaluation_report.html) |
| **06** | 📁 [`06_Feature_Distance_Calculator`](./06_Feature_Distance_Calculator) | **Interactive Feature Distance & Selection Calculator** (เครื่องมือคำนวณระยะห่างและคัดเลือกฟีเจอร์บนเบราว์เซอร์) | Employees (`Employees_raw_Data.csv.csv`) | [`feature_distance_calculator_lab_6.html`](./06_Feature_Distance_Calculator/feature_distance_calculator_lab_6.html) |
| **07** | 📁 [`07_KMeans_Clustering_BankMarketing`](./07_KMeans_Clustering_BankMarketing) | **Unsupervised K-Means Clustering** (`K=3`, `StandardScaler` บน `age`, `duration`, `campaign`) + Centroid Plot | Bank Marketing (`bankmarketing.csv`) | [`kmeans_clusters.png`](./07_KMeans_Clustering_BankMarketing/kmeans_clusters.png), `lab7_report.html` |
| **08** | 📁 [`08_ANN_vs_Classifiers_BankMarketing`](./08_ANN_vs_Classifiers_BankMarketing) | **Artificial Neural Network (`MLPClassifier`) vs Classical Classifiers** (`Naive Bayes`, `Decision Tree`, `K-NN` บน 70/30 Stratified Split) | Bank Marketing (`5 features` → Term Deposit `yes`/`no`) | `lab8.py` → Automated HTML Report |

---

## 📊 Sample Model Visualizations | ตัวอย่างกราฟผลลัพธ์จากโมเดลในโปรเจกต์

| 🌳 Decision Tree Classifier (`02_Decision_Tree_MCU`) | 🎯 K-Means Clustering (`07_KMeans_Clustering_BankMarketing`) |
| :---: | :---: |
| <img src="./02_Decision_Tree_MCU/mcu_decision_tree.png" alt="MCU Decision Tree Visualization" width="100%" /> | <img src="./07_KMeans_Clustering_BankMarketing/kmeans_clusters.png" alt="K-Means Clustering Plot" width="100%" /> |
| *แผนภูมิต้นไม้ตัดสินใจ (`Gini`, `max_depth=3`) จำแนกภาพยนตร์ MCU ระดับ Blockbuster* | *การจัดกลุ่มข้อมูลลูกค้าธนาคารด้วย K-Means (`K=3`) พร้อมจุดศูนย์กลางกลุ่ม (`Centroids`)* |

---

## 📂 Repository Structure | โครงสร้างไฟล์ในคลัง

```text
ML-Classifier-Benchmark-Dashboard/
├── 📁 01_Data_Normalization_MCU/               # Min-Max Scaling (0–1) บนชุดข้อมูลภาพยนตร์ MCU
│   ├── lab1.py
│   ├── mcu.csv
│   └── mcu_normalized.csv
├── 📁 02_Decision_Tree_MCU/                    # โมเดล Decision Tree + ส่งออกกราฟต้นไม้ 300 DPI
│   ├── lab2-1.py
│   ├── mcu.csv
│   └── mcu_decision_tree.png
├── 📁 03_Naive_Bayes_MCU/                      # Interactive Naive Bayes Web Classifier
│   ├── mcu.csv
│   └── mcu_naive_bayes_classifier.html
├── 📁 04_KNN_Classifier_Employees/             # Interactive K-NN Employee Classifier
│   ├── Employees_raw_Data.csv.csv
│   └── employee_k_nn_classifier.html
├── 📁 05_5Fold_CV_Benchmark_Dashboard/         # ระบบ Benchmark 3 โมเดลด้วย 5-Fold Stratified CV + HTML Dashboard
│   ├── Lab5.py
│   ├── Employees_raw_Data.csv.csv
│   └── model_evaluation_report.html
├── 📁 06_Feature_Distance_Calculator/          # เครื่องมือคำนวณระยะห่างและคัดเลือกฟีเจอร์แบบ Interactive
│   ├── Employees_raw_Data.csv.csv
│   └── feature_distance_calculator_lab_6.html
├── 📁 07_KMeans_Clustering_BankMarketing/      # การแบ่งกลุ่มลูกค้า K-Means (K=3) + กราฟและรายงาน HTML
│   ├── lab7.py
│   ├── kmeans_clusters.png
│   └── lab7_report.html
├── 📁 08_ANN_vs_Classifiers_BankMarketing/     # เปรียบเทียบ Neural Network (MLP) กับ Naive Bayes, DT และ K-NN
│   ├── lab8.py
│   └── bankmarketing.csv
└── requirements.txt                            # รายการไลบรารี Python ที่ใช้ในโปรเจกต์
```

---

## 🚀 Getting Started | วิธีติดตั้งและรันโปรเจกต์

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/pingmypoo/ML-Classifier-Benchmark-Dashboard.git
cd ML-Classifier-Benchmark-Dashboard
pip install -r requirements.txt
```

### 2. Run Python Benchmark Scripts
เลือกเข้าไปรันสคริปต์ในโมดูลที่ต้องการ เช่น โมดูล **5-Fold Cross-Validation Benchmark (`05`)** หรือ **ANN vs Classifiers (`08`)**:
```bash
# รันระบบเปรียบเทียบโมเดล 5-Fold Cross-Validation และสร้างไฟล์ model_evaluation_report.html
cd 05_5Fold_CV_Benchmark_Dashboard
python Lab5.py

# รันระบบเปรียบเทียบ Artificial Neural Network (MLPClassifier) กับโมเดลจำแนกข้อมูลพื้นฐาน
cd ../08_ANN_vs_Classifiers_BankMarketing
python lab8.py
```

### 3. View Interactive Dashboards
ไฟล์ `.html` ในแต่ละโฟลเดอร์ (เช่น `model_evaluation_report.html`, `mcu_naive_bayes_classifier.html`, `employee_k_nn_classifier.html`, `feature_distance_calculator_lab_6.html`) เป็นแบบ **Standalone HTML5** สามารถดับเบิลคลิกเพื่อเปิดใช้งานและทดลองปรับค่าบนเว็บเบราว์เซอร์ได้ทันที

---

## 👨‍💻 Author | ผู้พัฒนา

**Chatmongkhon Kan (ฉัตรมงคล คาน)**  
🎓 B.Sc. in Information Technology — Udon Thani Rajabhat University (UDRU)

<p>
  <a href="https://pingmypoo.github.io" target="_blank">
    <img src="https://img.shields.io/badge/Portfolio-pingmypoo.github.io-10b981?style=flat-square&logo=google-chrome&logoColor=white" alt="Portfolio" />
  </a>
  <a href="https://github.com/pingmypoo" target="_blank">
    <img src="https://img.shields.io/badge/GitHub-@pingmypoo-181717?style=flat-square&logo=github&logoColor=white" alt="GitHub" />
  </a>
  <a href="mailto:Chatmongkhon.kan@gmail.com">
    <img src="https://img.shields.io/badge/Email-Chatmongkhon.kan%40gmail.com-EA4335?style=flat-square&logo=gmail&logoColor=white" alt="Email" />
  </a>
</p>
