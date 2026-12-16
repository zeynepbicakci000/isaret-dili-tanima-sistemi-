

import cv2
import mediapipe as mp
import csv
import os

from feature_extraction1 import koordinatlari_al

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

os.makedirs("data", exist_ok=True)

dosya = open(
    "data/hand_data.csv",
    "a",
    newline="",
    encoding="utf-8"
)

yazici = csv.writer(dosya)

if os.stat("data/hand_data.csv").st_size == 0:
    yazici.writerow(
        ["kelime"] +
        [f"koordinat_{i}" for i in range(126)]
    )

kelime = input("Hangi isareti kaydedeceksin? ").strip().upper()

kamera = cv2.VideoCapture(0)

with mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:

    while kamera.isOpened():

        basarili, goruntu = kamera.read()

        if not basarili:
            break

        goruntu = cv2.flip(goruntu, 1)
        rgb = cv2.cvtColor(goruntu, cv2.COLOR_BGR2RGB)

        sonuc = hands.process(rgb)

        if sonuc.multi_hand_landmarks:

            sag_el = [0] * 63
            sol_el = [0] * 63

            for el, el_bilgisi in zip(
                sonuc.multi_hand_landmarks,
                sonuc.multi_handedness
            ):

                el_tipi = el_bilgisi.classification[0].label

                mp_draw.draw_landmarks(
                    goruntu,
                    el,
                    mp_hands.HAND_CONNECTIONS
                )

                koordinatlar = koordinatlari_al(el)

                if el_tipi == "Right":
                    sag_el = koordinatlar

                elif el_tipi == "Left":
                    sol_el = koordinatlar

            tum_koordinatlar = sag_el + sol_el

            cv2.putText(
                goruntu,
                "S: Kaydet | Q: Cikis",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            tus = cv2.waitKey(1) & 0xFF

            if tus == ord("s"):
                yazici.writerow(
                    [kelime] + tum_koordinatlar
                )
                print("126 koordinatli veri kaydedildi!")

        cv2.imshow("Veri Toplama", goruntu)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

kamera.release()
dosya.close()
cv2.destroyAllWindows()
