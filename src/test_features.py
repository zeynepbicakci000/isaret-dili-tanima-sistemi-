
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


test_tamamlandi = False

while True:

    basarili, goruntu = kamera.read()

    if not basarili:
        print("Kamera goruntusu alinamadi!")
        break

    # Goruntuyu aynala
    goruntu = cv2.flip(goruntu, 1)
    # BGR -> RGB
    
    rgb_goruntu = cv2.cvtColor(
        goruntu,
        cv2.COLOR_BGR2RGB
    )
    # El algilama
    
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

      # Ekrana algilanan el sayisini yaz
    cv2.putText(
        goruntu,
        f"Algilanan el: {el_sayisi}/2",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )
   # Iki el algilandiginda testi yap
    
    if el_sayisi == 2 and not test_tamamlandi:

        print("\n--- EL ALGILAMA TESTI ---")
        print("Algilanan el sayisi:", el_sayisi)

        print("\n--- EL ETIKETLERI ---")

        for el_sirasi, el in enumerate(
            sonuc.multi_hand_landmarks
        ):

            el_adi = sonuc.multi_handedness[
                el_sirasi
            ].classification[0].label

            print("Algilanan el:", el_adi)

        # Koordinatlari cikar
        features = extract_features(sonuc)

        sol_el = features[:63]
        sag_el = features[63:]

        print("\n--- KOORDINAT TESTI ---")

        print("Toplam koordinat:", len(features))

        print("Sol el koordinat sayisi:", len(sol_el))
        print("Sag el koordinat sayisi:", len(sag_el))

        print("Sol el koordinatlari var mi:", any(sol_el))
        print("Sag el koordinatlari var mi:", any(sag_el))

        print("\n--- NORMALIZASYON TESTI ---")

        print("Sol el bilek X:", sol_el[0])
        print("Sol el bilek Y:", sol_el[1])
        print("Sol el bilek Z:", sol_el[2])

        print("Sag el bilek X:", sag_el[0])
        print("Sag el bilek Y:", sag_el[1])
        print("Sag el bilek Z:", sag_el[2])

        print("En kucuk koordinat:", min(features))
        print("En buyuk koordinat:", max(features))

        test_tamamlandi = True

        # Kamera penceresi
    cv2.imshow("Iki El Testi", goruntu)

       # Q tusuyla kapat
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Kaynaklari serbest birak

kamera.release()
eller.close()
cv2.destroyAllWindows()
