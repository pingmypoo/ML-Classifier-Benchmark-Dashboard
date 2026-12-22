import os
import sys
sys.stdout.reconfigure(encoding='utf-8')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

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

# เลือก feature ที่จะใช้ในการแบ่งกลุ่ม
features = ['age', 'duration', 'campaign']
df_clean = df.dropna(subset=features).copy()

X = df_clean[features]

# สเกลข้อมูลให้อยู่ในมาตรฐานเดียวกันเพื่อลดอคติของขนาดข้อมูล
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==========================================================
# 2. ทำ K-Means Clustering
# ==========================================================
# กำหนดจำนวนกลุ่ม (K=3)
k = 3
kmeans = KMeans(n_clusters=k, random_state=42)
kmeans.fit(X_scaled)

# เอาผลลัพธ์ cluster กลับไปใส่ใน DataFrame
df_clean['cluster'] = kmeans.labels_

# ==========================================================
# 3. แสดงผลและสร้างกราฟ
# ==========================================================
print("ผลลัพธ์การแบ่งกลุ่มทั้งหมด:")
print(df_clean[['job', 'age', 'duration', 'campaign', 'cluster']])

# วาดกราฟ 2D โดยใช้ Age และ Duration (Feature 0 และ 1)
plt.figure(figsize=(10, 6))

colors = ['r', 'g', 'b', 'c', 'm', 'y', 'k']
for i in range(k):
    cluster_data = X_scaled[df_clean['cluster'] == i]
    plt.scatter(cluster_data[:, 0], cluster_data[:, 1], c=colors[i], label=f'Cluster {i}', alpha=0.6)

centroids = kmeans.cluster_centers_
plt.scatter(centroids[:, 0], centroids[:, 1], c='black', marker='X', s=200, label='Centroids')

plt.title('K-Means Clustering (Age vs Duration)')
plt.xlabel('Age (Standardized)')
plt.ylabel('Duration (Standardized)')
plt.legend()
plt.grid(True)

output_image = 'kmeans_clusters.png'
plt.savefig(output_image)
print(f"บันทึกกราฟผลลัพธ์ไว้ที่ไฟล์: {output_image}")

# สร้างรายงาน HTML
html_content = f"""
<!DOCTYPE html>
<html lang="th">
<head>
    <meta charset="UTF-8">
    <title>Lab 7: K-Means Clustering</title>
    <style>
        body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: #f9fafb; color: #333; margin: 0; padding: 20px; }}
        .container {{ max-width: 1000px; margin: 0 auto; background: #fff; padding: 30px; border-radius: 8px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }}
        h1 {{ color: #2563eb; }}
        img {{ max-width: 100%; height: auto; border: 1px solid #e5e7eb; border-radius: 8px; margin-bottom: 20px; }}
        table {{ border-collapse: collapse; width: 100%; margin-top: 20px; }}
        th, td {{ border: 1px solid #e5e7eb; padding: 10px; text-align: center; }}
        th {{ background-color: #f3f4f6; color: #374151; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>ผลลัพธ์การทำ K-Means Clustering (Lab 7)</h1>
        <p><strong>Features ที่ใช้:</strong> Age, Duration, Campaign</p>
        <p><strong>จำนวนกลุ่ม (K):</strong> {k}</p>
        
        <h2>กราฟแสดงผลลัพธ์การแบ่งกลุ่ม</h2>
        <img src="{output_image}" alt="K-Means Clusters Graph">
        
        <h2>ข้อมูลที่ถูกแบ่งกลุ่มทั้งหมด ({len(df_clean)} แถว)</h2>
        {df_clean[['job', 'age', 'duration', 'campaign', 'cluster']].to_html(index=False, classes="table")}
    </div>
</body>
</html>
"""

with open('lab7_report.html', 'w', encoding='utf-8') as f:
    f.write(html_content)
print("บันทึกรายงานผลเป็น HTML เรียบร้อย: lab7_report.html")
