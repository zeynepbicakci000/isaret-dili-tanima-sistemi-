

import cv2
import mediapipe as mp


def kamerayi_ac():

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    )

    kamera = cv2.VideoCapture(0)

    if not kamera.isOpened():
        print("Kamera acilamadi!")
        hands.close()
        return

    while kamera.isOpened():

        basarili, goruntu = kamera.read()

        if not basarili:
            break

        goruntu = cv2.flip(goruntu, 1)

        rgb = cv2.cvtColor(
            goruntu,
            cv2.COLOR_BGR2RGB
        )

        sonuc = hands.process(rgb)

        if sonuc.multi_hand_landmarks:

            for el in sonuc.multi_hand_landmarks:

                mp_draw.draw_landmarks(
                    goruntu,
                    el,
                    mp_hands.HAND_CONNECTIONS
                )

        cv2.imshow("Isaret Dili Kamerasi", goruntu)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    kamera.release()
    hands.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    kamerayi_ac()

