
import cv2
import mediapipe as mp
import pandas as pd
import joblib
import sys

from collections import deque, Counter

PROJE_YOLU = r"C:\Users\ASUS\Desktop\isaret-dili-tanima-sistemi-"

sys.path.append(PROJE_YOLU + r"\src")

from feature_extraction import extract_features

# Modeli yukle
model = joblib.load(PROJE_YOLU + r"\birlesik_svm_model.pkl")

# Ozellik isimlerini al
veri = pd.read_csv(
    PROJE_YOLU + r"\birlesik_hand_landmarks.csv",
    nrows=1
)

sutunlar = veri.drop("etiket", axis=1).columns

# Son 15 tahmini sakla
tahmin_gecmisi = deque(maxlen=15)

# MediaPipe
mp_hands = mp.solutions.hands
mp_cizim = mp.solutions.drawing_utils

eller = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

kamera = cv2.VideoCapture(0)

while True:

    basarili, goruntu = kamera.read()

    if not basarili:
        break

    goruntu = cv2.flip(goruntu, 1)

    rgb = cv2.cvtColor(goruntu, cv2.COLOR_BGR2RGB)
    sonuc = eller.process(rgb)

    tahmin = "El bekleniyor"

    if sonuc.multi_hand_landmarks:

        for el in sonuc.multi_hand_landmarks:
            mp_cizim.draw_landmarks(
                goruntu,
                el,
                mp_hands.HAND_CONNECTIONS
            )

        koordinatlar = extract_features(sonuc)

        X = pd.DataFrame(
            [koordinatlar],
            columns=sutunlar
        )

        yeni_tahmin = model.predict(X)[0]

        tahmin_gecmisi.append(yeni_tahmin)

        sayim = Counter(tahmin_gecmisi)

        en_cok_tekrar = sayim.most_common(1)[0]

        if en_cok_tekrar[1] >= 9:
            tahmin = en_cok_tekrar[0]
        else:
            tahmin = "Tahmin bekleniyor"

    else:
        tahmin_gecmisi.clear()

    cv2.putText(
        goruntu,
        "Tahmin: " + str(tahmin),
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("SVM Isaret Dili Testi", goruntu)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

kamera.release()
eller.close()
cv2.destroyAllWindows()
