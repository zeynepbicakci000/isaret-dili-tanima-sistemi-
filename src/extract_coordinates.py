
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import os
import glob

GORSEL_KLASORU = "Images"
CIKTI_DOSYASI = "hand_landmarks.csv"


etiket_eslestirme = {
    "!": "İ",
    "+": "Ğ",
    ",": "Ç",
    ";": "Ş",
    "=": "Ü",
    "_": "Ö"
}


mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=2,
    min_detection_confidence=0.5
)

veriler = []
algilanan_fotograf = 0
algilanamayan_fotograf = 0


sutunlar = []

for el in ["sol_el", "sag_el"]:
    for nokta in range(21):
        sutunlar.extend([
            f"{el}_nokta_{nokta}_x",
            f"{el}_nokta_{nokta}_y",
            f"{el}_nokta_{nokta}_z"
        ])

sutunlar.append("etiket")

dosyalar = glob.glob(os.path.join(GORSEL_KLASORU, "*.png"))

print("Bulunan fotoğraf:", len(dosyalar))

for sayac, dosya in enumerate(dosyalar, start=1):

    dosya_adi = os.path.basename(dosya)

    etiket = dosya_adi.split(" ")[0].upper()
    etiket = etiket_eslestirme.get(etiket, etiket)

    goruntu = cv2.imread(dosya)

    if goruntu is None:
        continue

    rgb = cv2.cvtColor(goruntu, cv2.COLOR_BGR2RGB)
    sonuc = hands.process(rgb)

    sol_el = [0.0] * 63
    sag_el = [0.0] * 63

    if sonuc.multi_hand_landmarks:
        algilanan_fotograf += 1
        sol_el_algilandi = False
        sag_el_algilandi = False
        algilanan_eller = []

        for i, el in enumerate(sonuc.multi_hand_landmarks):

            el_turu = sonuc.multi_handedness[i].classification[0].label

            koordinatlar = []

            for nokta in el.landmark:
                koordinatlar.extend([nokta.x, nokta.y, nokta.z])

            if el_turu == "Left":
                sol_el = koordinatlar
                sol_el_algilandi = True
            elif el_turu == "Right":
                sag_el = koordinatlar
                sag_el_algilandi = True

            algilanan_eller.append(koordinatlar)

        referans = algilanan_eller[0][:3]
        en_buyuk_deger = 0.0

        for el in algilanan_eller:
            for i in range(0, 63, 3):
                for eksen in range(3):
                    fark = abs(el[i + eksen] - referans[eksen])
                    if fark > en_buyuk_deger:
                        en_buyuk_deger = fark

        if en_buyuk_deger == 0:
            en_buyuk_deger = 1.0

        def normalize_et(el):
            yeni_koordinatlar = []

            for i in range(0, 63, 3):
                for eksen in range(3):
                    yeni_deger = (el[i + eksen] - referans[eksen]) / en_buyuk_deger
                    yeni_koordinatlar.append(yeni_deger)

            return yeni_koordinatlar

        if sol_el_algilandi:
            sol_el = normalize_et(sol_el)

        if sag_el_algilandi:
            sag_el = normalize_et(sag_el)

        satir = sol_el + sag_el + [etiket]
        veriler.append(satir)
    else:
        algilanamayan_fotograf += 1

    if sayac % 100 == 0:
        print(f"İşlenen fotoğraf: {sayac}/{len(dosyalar)}")



df = pd.DataFrame(veriler, columns=sutunlar)

df.to_csv(CIKTI_DOSYASI, index=False, encoding="utf-8-sig")

hands.close()

print("\nİşlem tamamlandı!")
print("Koordinat çıkarılan fotoğraf:", len(df))
print("CSV dosyası:", CIKTI_DOSYASI)
print("Sütun sayısı:", len(df.columns))
print("\nEtiket dağılımı:")
print(df["etiket"].value_counts())
print("\nEl algılama sonuçları:")
print("El algılanan fotoğraf:", algilanan_fotograf)
print("El algılanamayan fotoğraf:", algilanamayan_fotograf)
