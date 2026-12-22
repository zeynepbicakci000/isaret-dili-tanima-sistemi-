
import cv2
import mediapipe as mp
import pandas as pd
import os
import glob

from feature_extraction import extract_features

DATASET_KLASORU = os.path.expanduser(
    "~/Downloads/TSL-DATASET/TSL-DATASET"
)

CIKTI_DOSYASI = "veriset2_hand_landmarks.csv"
RAPOR_DOSYASI = "veriset2_kalite_raporu.csv"

etiket_eslestirme = {
    "C_": "Ç",
    "I": "I"
}

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=2,
    min_detection_confidence=0.5
)

sutunlar = []

for el in ["sol_el", "sag_el"]:
    for nokta in range(21):
        for eksen in ["x", "y", "z"]:
            sutunlar.append(f"{el}_{nokta}_{eksen}")

sutunlar.append("etiket")

veriler = []
kalite_raporu = []

toplam = 0
algilanan = 0
algilanamayan = 0

for klasor in sorted(os.listdir(DATASET_KLASORU)):

    klasor_yolu = os.path.join(DATASET_KLASORU, klasor)

    if not os.path.isdir(klasor_yolu):
        continue

    fotograflar = [
        os.path.join(klasor_yolu, dosya)
        for dosya in os.listdir(klasor_yolu)
        if dosya.lower().endswith((".png", ".jpg", ".jpeg"))
        and os.path.isfile(os.path.join(klasor_yolu, dosya))
    ]

    if not fotograflar:
        continue

    etiket = etiket_eslestirme.get(klasor, klasor)

    sinif_algilanan = 0
    sinif_algilanamayan = 0

    for dosya in fotograflar:

        goruntu = cv2.imread(dosya)

        if goruntu is None:
            continue

        
        goruntu = cv2.flip(goruntu, 1)

        rgb = cv2.cvtColor(goruntu, cv2.COLOR_BGR2RGB)
        sonuc = hands.process(rgb)

        toplam += 1

        if sonuc.multi_hand_landmarks:

            el_sayisi = len(sonuc.multi_hand_landmarks)

            koordinatlar = extract_features(sonuc)

            satir = koordinatlar + [etiket]
            veriler.append(satir)

            algilanan += 1
            sinif_algilanan += 1

        else:
            el_sayisi = 0
            algilanamayan += 1
            sinif_algilanamayan += 1

        kalite_raporu.append({
            "dosya": dosya,
            "etiket": etiket,
            "algilanan_el": el_sayisi
        })

    print(
        f"{klasor} -> "
        f"Algilanan: {sinif_algilanan}, "
        f"Algilanamayan: {sinif_algilanamayan}"
    )

hands.close()

df = pd.DataFrame(veriler, columns=sutunlar)
df.to_csv(CIKTI_DOSYASI, index=False, encoding="utf-8-sig")

rapor = pd.DataFrame(kalite_raporu)
rapor.to_csv(RAPOR_DOSYASI, index=False, encoding="utf-8-sig")

print("\n===== GENEL SONUÇ =====")
print("Toplam fotoğraf:", toplam)
print("Koordinat çıkarılan:", algilanan)
print("El algılanamayan:", algilanamayan)
print("CSV boyutu:", df.shape)
print("\nDosyalar kaydedildi!")
print(CIKTI_DOSYASI)
print(RAPOR_DOSYASI)
