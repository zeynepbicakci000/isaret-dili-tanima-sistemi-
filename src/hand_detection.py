
import cv2
import mediapipe as mp
print("1 - Kutuphaneler yuklendi", flush=True)

kamera = cv2.VideoCapture(0)
print("2 - Kamera baslatildi", flush=True)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
print("3 - MediaPipe el modeli baslatiliyor", flush=True)
eller = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

while True:
    basarili, goruntu = kamera.read()

    if not basarili:
        print("Kameradan goruntu alinamadi!")
        break
 # Goruntuyu aynali hale getir
    
    goruntu = cv2.flip(goruntu, 1)

      # OpenCV BGR, MediaPipe RGB formatini kullanir
    rgb_goruntu = cv2.cvtColor(goruntu, cv2.COLOR_BGR2RGB)

    # Eli algila
    sonuc = eller.process(rgb_goruntu)

    # El bulunduysa 21 noktayi ciz
    if sonuc.multi_hand_landmarks:
        for el in sonuc.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                goruntu,
                el,
                mp_hands.HAND_CONNECTIONS
            )

        cv2.putText(
            goruntu,
            "El algilandi!",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    cv2.imshow("Zeynep - El Algilama", goruntu)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

kamera.release()
eller.close()
cv2.destroyAllWindows()

