import os
import sys
sys.stdout.reconfigure(encoding='utf-8')
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

# ==========================================================
# 1. โหลดและเตรียมข้อมูล
# ==========================================================
script_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(script_dir, '..', 'bankmarketing.csv')
try:
    df = pd.read_csv(file_path)
except FileNotFoundError:
    print(f"ไม่พบไฟล์ {file_path}")
    exit()

# คัดกรองข้อมูล
features = ['age', 'duration', 'campaign', 'pdays', 'previous']
df_clean = df.dropna(subset=features + ['y']).copy()

# สร้าง Label (yes = 1, no = 0)
df_clean['target'] = df_clean['y'].apply(lambda x: 1 if x == 'yes' else 0)

X = df_clean[features]
y = df_clean['target']

# แบ่งข้อมูล Train 70%, Test 30% ตามที่โจทย์กำหนด
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# สเกลข้อมูลให้เป็นมาตรฐาน (สำคัญมากสำหรับ ANN และ K-NN)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================================================
# 2. สร้าง Model และประเมินผล
# ==========================================================
models = {
    'Naive Bayes': GaussianNB(),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'K-NN': KNeighborsClassifier(n_neighbors=5),
    'Artificial Neural Network (ANN)': MLPClassifier(hidden_layer_sizes=(10, 10, 10), max_iter=1000, random_state=42)
}

results = []

for name, model in models.items():
    # ฝึกสอน Model (Train)
    model.fit(X_train_scaled, y_train)
    # ทำนายผล (Test)
    y_pred = model.predict(X_test_scaled)
    
    # คำนวณค่า Performance Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0, average='macro')
    rec = recall_score(y_test, y_pred, zero_division=0, average='macro')
    f1 = f1_score(y_test, y_pred, zero_division=0, average='macro')
    
    results.append({
        'Model': name,
        'Accuracy (%)': acc * 100,
        'Precision (%)': prec * 100,
        'Recall (%)': rec * 100,
        'F-Measure (%)': f1 * 100
    })

df_results = pd.DataFrame(results)

# ==========================================================
# 3. สร้างรายงาน HTML
# ==========================================================
html_content = f"""<!DOCTYPE html>
<html lang="th">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Lab 8: Model Evaluation Report</title>
    <style>
        body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: #f0f2f5; color: #333; padding: 20px; }}
        .container {{ max-width: 900px; margin: 0 auto; background: #fff; padding: 30px; border-radius: 8px; box-shadow: 0 4px 12px rgba(0,0,0,0.1); }}
        h1 {{ color: #1a73e8; text-align: center; }}
        h2 {{ color: #333; border-bottom: 2px solid #1a73e8; padding-bottom: 5px; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 20px; }}
        th, td {{ padding: 12px; border: 1px solid #ddd; text-align: center; }}
        th {{ background-color: #1a73e8; color: white; }}
        tr:nth-child(even) {{ background-color: #f9f9f9; }}
        tr:hover {{ background-color: #f1f1f1; }}
        .highlight {{ font-weight: bold; color: #d93025; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>รายงานผลการเปรียบเทียบโมเดล (Lab 8: ANN vs Others)</h1>
        <p><strong>ข้อมูล (Data Set):</strong> Bank Marketing</p>
        <p><strong>การแบ่งข้อมูล:</strong> Train 70%, Test 30%</p>
        <p><strong>Target Variable:</strong> สมัครบัญชีเงินฝากประจำ (y: yes/no)</p>
        
        <h2>ตารางเปรียบเทียบประสิทธิภาพของแต่ละวิธี</h2>
        <table>
            <thead>
                <tr>
                    <th>วิธีที่ใช้ (Algorithm)</th>
                    <th>Accuracy (%)</th>
                    <th>Precision (%)</th>
                    <th>Recall (%)</th>
                    <th>F-Measure (%)</th>
                </tr>
            </thead>
            <tbody>
"""

for idx, row in df_results.iterrows():
    is_ann = "highlight" if "ANN" in row['Model'] else ""
    html_content += f"""
                <tr class="{is_ann}">
                    <td>{row['Model']}</td>
                    <td>{row['Accuracy (%)']:.2f}%</td>
                    <td>{row['Precision (%)']:.2f}%</td>
                    <td>{row['Recall (%)']:.2f}%</td>
                    <td>{row['F-Measure (%)']:.2f}%</td>
                </tr>
"""

html_content += """
            </tbody>
        </table>
    </div>
</body>
</html>
"""

with open('lab8_report.html', 'w', encoding='utf-8') as f:
    f.write(html_content)

print("การประมวลผลเสร็จสิ้น บันทึกรายงานผลไว้ที่: lab8_report.html")
