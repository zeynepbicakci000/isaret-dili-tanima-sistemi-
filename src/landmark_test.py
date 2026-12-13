
import cv2
import mediapipe as mp
import time

son_yazdirma_zamani = 0


mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


kamera = cv2.VideoCapture(0)


eller = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

while True:

    basarili, goruntu = kamera.read()

    if not basarili:
        print("Kamera goruntusu alinamadi!")
        break

   
    goruntu = cv2.flip(goruntu, 1)

    rgb_goruntu = cv2.cvtColor(
        goruntu, cv2.COLOR_BGR2RGB
    )

  
    sonuc = eller.process(rgb_goruntu)

    simdiki_zaman = time.time()

    
    if sonuc.multi_hand_landmarks:

        for el_sirasi, el in enumerate(
            sonuc.multi_hand_landmarks
        ):

           
            mp_drawing.draw_landmarks(
                goruntu,
                el,
                mp_hands.HAND_CONNECTIONS
            )

        
        if simdiki_zaman - son_yazdirma_zamani >= 1:

            for el_sirasi, el in enumerate(
                sonuc.multi_hand_landmarks
            ):

                print(f"\n--- {el_sirasi + 1}. EL ---")

                for nokta_sirasi, nokta in enumerate(
                    el.landmark
                ):

                    x = nokta.x
                    y = nokta.y
                    z = nokta.z

                    print(
                        f"Nokta {nokta_sirasi}: "
                        f"x={x:.4f}, "
                        f"y={y:.4f}, "
                        f"z={z:.4f}"
                    )

            son_yazdirma_zamani = simdiki_zaman

    
    cv2.imshow("Landmark Test", goruntu)

    
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


kamera.release()
eller.close()
cv2.destroyAllWindows()
