
import cv2
import mediapipe as mp
import os
import glob
import random

DATASET_KLASORU = os.path.expanduser("~/Downloads/TSL-DATASET/TSL-DATASET")

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=2,
    min_detection_confidence=0.5
)

random.seed(42)

genel_toplam = 0
genel_tek = 0
genel_iki = 0
genel_yok = 0

for klasor in sorted(os.listdir(DATASET_KLASORU)):
    klasor_yolu = os.path.join(DATASET_KLASORU, klasor)

    if not os.path.isdir(klasor_yolu):
        continue

    fotograflar = []
    for uzanti in ("*.png", "*.jpg", "*.jpeg"):
        fotograflar.extend(glob.glob(os.path.join(klasor_yolu, uzanti)))

    if not fotograflar:
        continue

    secilenler = random.sample(
        fotograflar, min(50, len(fotograflar))
    )

    tek = 0
    iki = 0
    yok = 0

    for dosya in secilenler:
        goruntu = cv2.imread(dosya)

        if goruntu is None:
            continue

        rgb = cv2.cvtColor(goruntu, cv2.COLOR_BGR2RGB)
        sonuc = hands.process(rgb)

        if sonuc.multi_hand_landmarks:
            if len(sonuc.multi_hand_landmarks) == 1:
                tek += 1
            else:
                iki += 1
        else:
            yok += 1

    toplam = tek + iki + yok

    genel_toplam += toplam
    genel_tek += tek
    genel_iki += iki
    genel_yok += yok

    print(f"\n{klasor}")
    print("Toplam:", toplam)
    print("Tek el:", tek)
    print("İki el:", iki)
    print("Algılanamayan:", yok)

hands.close()

print("\n===== GENEL SONUÇ =====")
print("Toplam:", genel_toplam)
print("Tek el:", genel_tek)
print("İki el:", genel_iki)
print("Algılanamayan:", genel_yok)
print("Algılama oranı: %.2f%%" % (
    (genel_tek + genel_iki) / genel_toplam * 100
))
