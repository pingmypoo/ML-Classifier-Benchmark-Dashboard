import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 5 features 2 classification (Blockbuster vs Regular) for MCU movies

# 1. โหลดชุดข้อมูล (สามารถเปลี่ยนเป็น 'mcu_2.csv' หรือ 'mcu.csv' ตามชื่อไฟล์ที่บันทึกไว้)
filename = 'mcu_2.csv'
try:
    df = pd.read_csv(filename)
except FileNotFoundError:
    df = pd.read_csv('mcu.csv')

# 2. เตรียมข้อมูลและตัดแถวที่มีค่าว่าง (เช่น ซีรีส์ที่ไม่มีรายได้ Box Office)
features = [
    'production_budget', 
    'opening_weekend', 
    'tomato_meter', 
    'audience_score', 
    'movie_duration'
]

df_clean = df.dropna(subset=features + ['worldwide_box_office']).copy()

# สร้าง Target สำหรับทำ Classification (รายได้ 700 ล้าน USD ขึ้นไปถือเป็น Blockbuster)
df_clean['is_blockbuster'] = df_clean['worldwide_box_office'].apply(
    lambda x: 'Blockbuster' if x >= 700_000_000 else 'Regular'
)

X = df_clean[features]
y = df_clean['is_blockbuster']

# 3. แบ่งข้อมูล Train และ Test (สัดส่วน 75:25)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# 4. สร้างและเทรนโมเดล Decision Tree (กำหนด max_depth เพื่อให้อ่านแผนภูมิต้นไม้ง่ายและไม่ Overfit)
clf = DecisionTreeClassifier(criterion='gini', max_depth=3, random_state=42)
clf.fit(X_train, y_train)

# 5. ทดสอบโมเดลด้วยชุดข้อมูล Test และประเมินผล
y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"=== ผลการทดสอบโมเดล (Test Data) ===")
print(f"ค่าความแม่นยำ (Accuracy): {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 6. พล็อตแสดงรูปต้นไม้การตัดสินใจ (Decision Tree)
plt.figure(figsize=(14, 8))
plot_tree(
    clf,
    feature_names=features,
    class_names=clf.classes_,
    filled=True,
    rounded=True,
    fontsize=10
)
plt.title("MCU Movie Success Decision Tree", fontsize=15, pad=15)
plt.tight_layout()

# บันทึกเป็นไฟล์ภาพเพื่อใช้ส่งรายงาน
plt.savefig('mcu_decision_tree.png', dpi=300)
print("บันทึกรูปต้นไม้เรียบร้อยแล้วที่ไฟล์: 'mcu_decision_tree.png'")
plt.show()

# 7. ประยุกต์ใช้งาน: กรอกข้อมูลภาพยนตร์เพื่อจำแนกผลลัพธ์
print("\n" + "="*50)
print("   ทดสอบกรอกข้อมูลภาพยนตร์ใหม่เพื่อทำนายผลลัพธ์")
print("="*50)

try:
    budget_in = float(input("กรอกทุนสร้าง (Production Budget - USD เช่น 150000000): "))
    opening_in = float(input("กรอกรายได้เปิดตัวสัปดาห์แรก (Opening Weekend - USD เช่น 85000000): "))
    tomato_in = float(input("กรอกคะแนนนักวิจารณ์ Rotten Tomatoes (0 - 100 เช่น 80): "))
    audience_in = float(input("กรอกคะแนนฝั่งคนดู Audience Score (0 - 100 เช่น 85): "))
    duration_in = float(input("กรอกความยาวภาพยนตร์ (นาที เช่น 125): "))

    # จัดข้อมูลให้อยู่ในรูป DataFrame ตามชื่อ Features
    input_data = pd.DataFrame([[budget_in, opening_in, tomato_in, audience_in, duration_in]], columns=features)

    # ทำนายผล
    prediction = clf.predict(input_data)[0]
    probabilities = clf.predict_proba(input_data)[0]

    print("\n--- สรุปผลการจำแนก ---")
    print(f"ผลลัพธ์ที่ทำนายได้: {prediction}")
    for c, p in zip(clf.classes_, probabilities):
        print(f" - ความน่าจะเป็นของกลุ่ม {c}: {p*100:.2f}%")

except ValueError:
    print("เกิดข้อผิดพลาด: กรุณากรอกเฉพาะตัวเลขเท่านั้น")