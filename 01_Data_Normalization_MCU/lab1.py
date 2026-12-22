import pandas as pd

# ตั้งค่าแสดงผลทั้งหมดไว้ตั้งแต่แรก ก่อนเริ่มสั่ง print
pd.set_option('display.max_rows', None)     
pd.set_option('display.max_columns', None)   
pd.set_option('display.width', 1000)          

# 1. โหลดข้อมูลจากไฟล์ CSV
df = pd.read_csv('mcu.csv')

# 2. เลือก Features ที่เป็นตัวเลขหลายๆ คอลัมน์มาทำการ Normalize
features = [
    'tomato_meter', 
    'audience_score', 
    'movie_duration', 
    'production_budget', 
    'worldwide_box_office'
]

# 3. ทำ Min-Max Normalization จากข้อมูลทั้งหมดโดยไม่ต้อง Clean/ตัดแถว
df_normalized = df.copy()
for col in features:
    min_val = df[col].min()
    max_val = df[col].max()
    df_normalized[col] = (df[col] - min_val) / (max_val - min_val)

# 4. แสดงผลเปรียบเทียบก่อนและหลังทำ Normalization (แสดงครบทั้งหมด 62 แถว)
print("=== ข้อมูลก่อนทำ Normalization ===")
print(df[['movie_title'] + features])

print("\n=== ข้อมูลหลังทำ Normalization (ค่าจะอยู่ในช่วง 0 - 1) ===")
print(df_normalized[['movie_title'] + features])

# 5. บันทึกผลลัพธ์เป็นไฟล์ใหม่ (ถ้าต้องการ)
df_normalized.to_csv('mcu_normalized.csv', index=False)
print("\nบันทึกไฟล์ผลลัพธ์เป็น 'mcu_normalized.csv' เรียบร้อยแล้ว")