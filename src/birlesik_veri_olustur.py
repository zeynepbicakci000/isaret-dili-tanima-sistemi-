import pandas as pd


df1 = pd.read_csv("hand_landmarks.csv")
df2 = pd.read_csv("veriset2_hand_landmarks.csv")

df1.columns = [
    sutun.replace("_nokta_", "_")
    for sutun in df1.columns
]


if set(df1.columns) != set(df2.columns):
    raise ValueError("Veri setlerinin sütunları eşleşmiyor!")


df1 = df1[df2.columns]


birlesik_df = pd.concat(
    [df1, df2],
    ignore_index=True
)


birlesik_df = birlesik_df.drop_duplicates()


birlesik_df.to_csv(
    "birlesik_hand_landmarks.csv",
    index=False
)

print("Birleştirme tamamlandı!")
print("Toplam örnek:", len(birlesik_df))
print("Toplam sınıf:", birlesik_df["etiket"].nunique())

print("\nHarf başına örnek sayıları:")
print(birlesik_df["etiket"].value_counts().sort_index())