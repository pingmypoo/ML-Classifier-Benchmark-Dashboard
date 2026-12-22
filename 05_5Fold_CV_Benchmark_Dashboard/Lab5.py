import os
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ==========================================================
# 1. โหลดและเตรียมข้อมูล (Employees Dataset)
# ==========================================================
filenames = [
    'Employees_raw_Data.csv_2.csv',
    'Employees_raw_Data.csv.csv',
    'Employees_raw_Data.csv',
]
df = None
for fname in filenames:
  try:
    df = pd.read_csv(fname)
    break
  except FileNotFoundError:
    continue

if df is None:
  raise FileNotFoundError('ไม่พบไฟล์ชุดข้อมูล กรุณาตรวจสอบชื่อไฟล์')

df_clean = df.dropna(subset=['salary', 'age', 'performance_rating']).copy()
df_clean['join_year'] = pd.to_datetime(df_clean['join_date']).dt.year
df_clean['experience'] = 2026 - df_clean['join_year']
df_clean['performance_tier'] = df_clean['performance_rating'].apply(
    lambda x: 'High' if x >= 4.0 else 'Standard'
)

features = ['salary', 'age', 'experience']
X = df_clean[features]
y = df_clean['performance_tier']
classes = ['High', 'Standard']

# ==========================================================
# 2. ตั้งค่า 5-Fold Cross Validation & โมเดล
# ==========================================================
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    'Naive Bayes': GaussianNB(),
    'Decision Tree': DecisionTreeClassifier(max_depth=3, random_state=42),
    'K-NN (K=5)': KNeighborsClassifier(n_neighbors=5, metric='euclidean'),
}

model_data = {name: {'cms': [], 'metrics': []} for name in models}

# ==========================================================
# 3. รันการทดสอบ 5 Folds
# ==========================================================
for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
  X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
  y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

  scaler = StandardScaler()
  X_train_scaled = scaler.fit_transform(X_train)
  X_test_scaled = scaler.transform(X_test)

  for name, model in models.items():
    if 'K-NN' in name:
      model.fit(X_train_scaled, y_train)
      y_pred = model.predict(X_test_scaled)
    else:
      model.fit(X_train, y_train)
      y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_test, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=classes)

    model_data[name]['cms'].append(cm)
    model_data[name]['metrics'].append({
        'Fold': f'Fold {fold}',
        'Accuracy (%)': round(acc * 100, 2),
        'Precision (Macro %)': round(prec * 100, 2),
        'Recall (Macro %)': round(rec * 100, 2),
        'F-Measure (Macro %)': round(f1 * 100, 2),
    })

# ==========================================================
# 4. ฟังก์ชันสร้างตาราง HTML Confusion Matrix
# ==========================================================
def render_cm_html(cm, is_float=False):
  tp, fn = cm[0, 0], cm[0, 1]
  fp, tn = cm[1, 0], cm[1, 1]
  fmt = '{:.2f}' if is_float else '{:.0f}'

  return f"""
    <table class="cm-table">
        <thead>
            <tr>
                <th rowspan="2" class="cm-corner">ค่าทำนาย (Predicted)</th>
                <th colspan="2" class="cm-header-actual">ค่าจริง (Actual)</th>
            </tr>
            <tr>
                <th>จริง: High</th>
                <th>จริง: Standard</th>
            </tr>
        </thead>
        <tbody>
            <tr>
                <td class="cm-label">ทำนาย: High</td>
                <td class="cell-tp"><strong>TP</strong> = {fmt.format(tp)}</td>
                <td class="cell-fp"><strong>FP</strong> = {fmt.format(fp)}</td>
            </tr>
            <tr>
                <td class="cm-label">ทำนาย: Standard</td>
                <td class="cell-fn"><strong>FN</strong> = {fmt.format(fn)}</td>
                <td class="cell-tn"><strong>TN</strong> = {fmt.format(tn)}</td>
            </tr>
        </tbody>
    </table>
    """


# ==========================================================
# 5. ประกอบและส่งออกเป็นไฟล์ HTML
# ==========================================================
html_content = """<!DOCTYPE html>
<html lang="th">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Model Evaluation Report</title>
    <link href="https://fonts.googleapis.com/css2?family=Sarabun:wght@300;400;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --primary: #1e3a8a;
            --secondary: #0ea5e9;
            --bg: #f8fafc;
            --card-bg: #ffffff;
            --text: #1e293b;
            --border: #e2e8f0;
        }
        body {
            font-family: 'Sarabun', sans-serif;
            background-color: var(--bg);
            color: var(--text);
            margin: 0;
            padding: 30px 20px;
        }
        .container {
            max-width: 1100px;
            margin: 0 auto;
        }
        h1, h2, h3 {
            color: var(--primary);
            margin-top: 0;
        }
        .header-box {
            text-align: center;
            margin-bottom: 30px;
        }
        .card {
            background: var(--card-bg);
            border-radius: 12px;
            padding: 24px;
            margin-bottom: 25px;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.08);
            border: 1px solid var(--border);
        }
        table {
            width: 100%;
            border-collapse: collapse;
            margin: 15px 0;
        }
        th, td {
            padding: 10px 14px;
            text-align: center;
            border: 1px solid var(--border);
        }
        th {
            background-color: #f1f5f9;
            color: #334155;
            font-weight: 600;
        }
        tr:hover {
            background-color: #f8fafc;
        }
        .avg-row {
            background-color: #eff6ff !important;
            font-weight: bold;
            color: #1d4ed8;
        }
        .badge {
            display: inline-block;
            padding: 4px 10px;
            border-radius: 20px;
            font-size: 0.85rem;
            background-color: #e0f2fe;
            color: #0369a1;
            font-weight: bold;
        }
        /* CM Table Styling */
        .cm-table {
            max-width: 500px;
            margin: 10px auto;
        }
        .cm-corner { background-color: #f8fafc; font-style: italic; }
        .cm-header-actual { background-color: #e2e8f0; }
        .cm-label { background-color: #f8fafc; font-weight: 600; text-align: left; }
        .cell-tp { background-color: #dcfce7; color: #166534; }
        .cell-tn { background-color: #dcfce7; color: #166534; }
        .cell-fp { background-color: #fee2e2; color: #991b1b; }
        .cell-fn { background-color: #fef3c7; color: #92400e; }
        .cm-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
        }
        @media(max-width: 768px) {
            .cm-grid { grid-template-columns: 1fr; }
        }
    </style>
</head>
<body>
<div class="container">
    <div class="header-box">
        <h1>📊 ผลการประเมินโมเดลการจัดกลุ่มพนักงาน (Model Evaluation Report)</h1>
        <p>การทดสอบ 5-Fold Stratified Cross Validation (Naive Bayes, Decision Tree, K-NN)</p>
    </div>
"""

# ส่วนสรุปเปรียบเทียบ 3 วิธีการ
html_content += """
    <div class="card">
        <h2>🏆 ตารางสรุปเปรียบเทียบค่าเฉลี่ย (Average Summary) ทั้ง 3 วิธีการ</h2>
        <table>
            <thead>
                <tr>
                    <th>วิธีการ (Algorithm)</th>
                    <th>Average Accuracy (%)</th>
                    <th>Average Precision (%)</th>
                    <th>Average Recall (%)</th>
                    <th>Average F-Measure (%)</th>
                </tr>
            </thead>
            <tbody>
"""

for name in models:
  df_m = pd.DataFrame(model_data[name]['metrics'])
  html_content += f"""
                <tr>
                    <td><strong>{name}</strong></td>
                    <td>{df_m['Accuracy (%)'].mean():.2f}%</td>
                    <td>{df_m['Precision (Macro %)'].mean():.2f}%</td>
                    <td>{df_m['Recall (Macro %)'].mean():.2f}%</td>
                    <td>{df_m['F-Measure (Macro %)'].mean():.2f}%</td>
                </tr>
    """
html_content += """
            </tbody>
        </table>
    </div>
"""

# ส่วนรายงานรายโมเดล (Fold 1-5 และ Confusion Matrices)
for name in models:
  df_metrics = pd.DataFrame(model_data[name]['metrics'])
  total_cm = np.sum(model_data[name]['cms'], axis=0)
  avg_cm = np.mean(model_data[name]['cms'], axis=0)

  html_content += f"""
    <div class="card">
        <h2><span class="badge">Model</span> รายงานประสิทธิภาพ: {name}</h2>
        
        <h3>ตารางวัดผล 5-Fold Cross Validation</h3>
        <table>
            <thead>
                <tr>
                    <th>Fold</th>
                    <th>Accuracy (%)</th>
                    <th>Precision (Macro %)</th>
                    <th>Recall (Macro %)</th>
                    <th>F-Measure (Macro %)</th>
                </tr>
            </thead>
            <tbody>
    """
  for _, row in df_metrics.iterrows():
    html_content += f"""
                <tr>
                    <td>{row['Fold']}</td>
                    <td>{row['Accuracy (%)']:.2f}%</td>
                    <td>{row['Precision (Macro %)']:.2f}%</td>
                    <td>{row['Recall (Macro %)']:.2f}%</td>
                    <td>{row['F-Measure (Macro %)']:.2f}%</td>
                </tr>
        """

  html_content += f"""
                <tr class="avg-row">
                    <td>>> Average (ค่าเฉลี่ย) &lt;&lt;</td>
                    <td>{df_metrics['Accuracy (%)'].mean():.2f}%</td>
                    <td>{df_metrics['Precision (Macro %)'].mean():.2f}%</td>
                    <td>{df_metrics['Recall (Macro %)'].mean():.2f}%</td>
                    <td>{df_metrics['F-Measure (Macro %)'].mean():.2f}%</td>
                </tr>
            </tbody>
        </table>

        <div class="cm-grid">
            <div>
                <h3>Total Confusion Matrix (รวม 5 Folds)</h3>
                {render_cm_html(total_cm, is_float=False)}
            </div>
            <div>
                <h3>Average Confusion Matrix (เฉลี่ยต่อ Fold)</h3>
                {render_cm_html(avg_cm, is_float=True)}
            </div>
        </div>
    </div>
    """

html_content += """
</div>
</body>
</html>
"""

# บันทึกเป็นไฟล์ HTML
output_file = 'model_evaluation_report.html'
with open(output_file, 'w', encoding='utf-8') as f:
  f.write(html_content)

print(f'✅ บันทึกรายงานเป็น HTML สำเร็จเรียบร้อย: {output_file}')