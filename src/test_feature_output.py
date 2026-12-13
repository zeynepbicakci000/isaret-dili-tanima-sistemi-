
import cv2
import mediapipe as mp

from feature_output import prepare_feature_output


mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

eller = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.3,
    min_tracking_confidence=0.3
)

kamera = cv2.VideoCapture(0)

if not kamera.isOpened():
    print("Kamera acilamadi!")
    exit()

print("Iki elini kameraya goster.")
print("Test icin Q tusuna basabilirsin.")

test_yapildi = False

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

    cv2.putText(
        goruntu,
        f"Algilanan el: {el_sayisi}/2",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    if el_sayisi == 2 and not test_yapildi:

        print("\n--- EL ETIKETLERI ---")

        for i, el in enumerate(sonuc.multi_hand_landmarks):

            etiket = sonuc.multi_handedness[
                i
            ].classification[0].label

            print(f"{i + 1}. el: {etiket}")

        cikti = prepare_feature_output(sonuc)

        sol_el = [
            cikti[f"sol_el_nokta_{i}_{eksen}"]
            for i in range(21)
            for eksen in ["x", "y", "z"]
        ]

        sag_el = [
            cikti[f"sag_el_nokta_{i}_{eksen}"]
            for i in range(21)
            for eksen in ["x", "y", "z"]
        ]

        print("\n--- KOORDINAT KONTROLU ---")

        print("Toplam sutun:", len(cikti))
        print("Sol el koordinatlari var mi:", any(sol_el))
        print("Sag el koordinatlari var mi:", any(sag_el))

        print("\nSol el ilk 9 deger:")
        print(sol_el[:9])

        print("\nSag el ilk 9 deger:")
        print(sag_el[:9])

        test_yapildi = True

    cv2.imshow("Feature Output Test", goruntu)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

kamera.release()
eller.close()
cv2.destroyAllWindows()
