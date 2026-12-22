import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
model = joblib.load(
    r"C:\Users\ASUS\Desktop\isaret-dili-tanima-sistemi-\birlesik_svm_model.pkl"
)

print("SVM MODEL TESTI")
print("--------------------")

print("Model:", type(model).__name__)
print("Tahmin özelliği:", hasattr(model, "predict"))
print("Özellik sayısı:", model.n_features_in_)
print("Sınıf sayısı:", len(model.classes_))

print("Model başarıyla yüklendi.")


import numpy as np

# 126 adet örnek koordinat oluşturuyoruz
ornek_veri = np.zeros((1, 126))

# Modelden tahmin alıyoruz
tahmin = model.predict(ornek_veri)

print("Örnek tahmin:", tahmin[0])
import pandas as pd

veri = pd.read_csv(
    r"C:\Users\ASUS\Desktop\isaret-dili-tanima-sistemi-\birlesik_hand_landmarks.csv"
)

print("\nVERİ SETİ KONTROLÜ")
print("Satır sayısı:", len(veri))
print("Sütun sayısı:", len(veri.columns))
print("İlk 5 sütun:", veri.columns[:5].tolist())
print("Son 5 sütun:", veri.columns[-5:].tolist())
print("Etiket örnekleri:", veri["etiket"].unique()[:10])
# Gerçek veri setinden bir örnek al
X_ornek = veri.drop("etiket", axis=1).iloc[[0]]

# Gerçek etiket
gercek_etiket = veri["etiket"].iloc[0]

# Model tahmini
tahmin = model.predict(X_ornek)[0]

print("\nGERCEK VERI TESTI")
print("Gerçek harf:", gercek_etiket)
print("Model tahmini:", tahmin)

if gercek_etiket == tahmin:
    print("Sonuç: Doğru tahmin!")
else:
    print("Sonuç: Yanlış tahmin!")
    from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

X = veri.drop("etiket", axis=1)
y = veri["etiket"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

tahminler = model.predict(X_test)

basari = accuracy_score(y_test, tahminler)

print("\nBAGIMSIZ TEST SONUCU")
print("Test örneği:", len(X_test))
print("Doğruluk oranı: %", round(basari * 100, 2))