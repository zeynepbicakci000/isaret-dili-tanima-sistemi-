import pandas as pd

df = pd.read_csv("hand_landmarks.csv")

print("Veri boyutu:", df.shape)
print("\nİlk 5 satır:")
print(df.head())

print("\nEksik değer sayısı:")
print(df.isnull().sum().sum())

print("\nHarf sayıları:")
print(df["etiket"].value_counts())

koordinat_sutunlari = df.drop(columns=["etiket"])

sol_el = koordinat_sutunlari.iloc[:, :63]
sag_el = koordinat_sutunlari.iloc[:, 63:]

sol_algilanan = (sol_el.abs().sum(axis=1) > 0).sum()
sag_algilanan = (sag_el.abs().sum(axis=1) > 0).sum()

print("\nSol el bulunan satır:", sol_algilanan)
print("Sağ el bulunan satır:", sag_algilanan)