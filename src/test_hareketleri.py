
import cv2
import mediapipe as mp

from feature_extraction import extract_features

# MediaPipe ayarlari

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

eller = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.3,
    min_tracking_confidence=0.3
)


# Kamerayi ac
kamera = cv2.VideoCapture(0)

if not kamera.isOpened():
    print("Kamera acilamadi!")
    exit()


print("HAREKET TESTI BASLADI")
print("Ellerini kameraya goster.")
print("Cikmak icin Q tusuna bas.")


while True:

    basarili, goruntu = kamera.read()

    if not basarili:
        print("Kamera goruntusu alinamadi!")
        break

    goruntu = cv2.flip(goruntu, 1)

    rgb_goruntu = cv2.cvtColor(
        goruntu,
        cv2.COLOR_BGR2RGB
    )

    sonuc = eller.process(rgb_goruntu)

    el_sayisi = 0

    if sonuc.multi_hand_landmarks:

        el_sayisi = len(sonuc.multi_hand_landmarks)

        for el in sonuc.multi_hand_landmarks:

            mp_drawing.draw_landmarks(
                goruntu,
                el,
                mp_hands.HAND_CONNECTIONS
            )

    # Koordinatlari cikar
    features = extract_features(sonuc)

    sol_el = features[:63]
    sag_el = features[63:]

    # Ekrana bilgileri yaz
    cv2.putText(
        goruntu,
        f"Algilanan el: {el_sayisi}",
        (30, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        goruntu,
        f"Sol el: {any(sol_el)}",
        (30, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        goruntu,
        f"Sag el: {any(sag_el)}",
        (30, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow("Hareket Testi", goruntu)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


kamera.release()
eller.close()
cv2.destroyAllWindows()
