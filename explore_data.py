"""
CICIoT2023 - Veri Keşfi (ilk 5 satır + kolon bilgisi)
"""
import pandas as pd, numpy as np

print("=== CICIoT2023 Veri Seti Keşfi ===\n")

# Sadece ilk 1000 satırı oku (hız için)
print("[1/4] Test CSV okunuyor (ilk 1000 satir)...")
df = pd.read_csv(r"C:\Users\acer\OneDrive\Masaüstü\tez\CICIOT23\test\test.csv", nrows=1000)

print(f"\nBoyut (1000 satir): {df.shape}")
print(f"\nKolonlar ({len(df.columns)} adet):")
for i, col in enumerate(df.columns):
    print(f"  {i:3d}: {col}")

print(f"\nVeri tipleri:")
print(df.dtypes.value_counts())

print(f"\nIlk 3 satir:")
print(df.head(3).to_string())

print("\n[2/4] Label kolonunu bul...")
# Etiket kolonu genellikle 'label', 'Label', 'attack_type', 'class' vb.
label_candidates = [c for c in df.columns if 'label' in c.lower() or 'attack' in c.lower() 
                    or 'class' in c.lower() or 'type' in c.lower() or 'target' in c.lower()]
print(f"Etiket adayi kolonlar: {label_candidates}")

if label_candidates:
    for lc in label_candidates:
        print(f"\n  '{lc}' unikleri: {df[lc].unique()[:20]}")
        print(f"  Dagilim:\n{df[lc].value_counts()}")

print("\n[3/4] Sayisal olmayan kolonlar...")
non_num = df.select_dtypes(exclude='number').columns.tolist()
print(f"  Non-numeric: {non_num}")

print("\n[4/4] Eksik deger kontrolu...")
na_counts = df.isnull().sum()
if na_counts.any():
    print(f"  Eksik degerler:\n{na_counts[na_counts > 0]}")
else:
    print("  Eksik deger yok (1000 satir)")

print("\n=== Kesif Tamamlandi ===")
