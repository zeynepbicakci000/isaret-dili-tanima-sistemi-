

import cv2
import mediapipe as mp
import joblib
import pandas as pd

from feature_extraction import extract_features
from PIL import Image, ImageDraw, ImageFont
import numpy as np



model = joblib.load("birlesik_random_forest_model.pkl")


mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

camera = cv2.VideoCapture(0)

while True:

    success, frame = camera.read()

    if not success:
        print("Kamera goruntusu alinamadi!")
        break

    frame = cv2.flip(frame, 1)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:

        for hand in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

        features = extract_features(results)

        
        features_df = pd.DataFrame(
            [features],
            columns=model.feature_names_in_
        )

        prediction = model.predict(features_df)[0]

        
        olasiliklar = model.predict_proba(features_df)[0]
        siniflar = model.classes_

        en_iyi = olasiliklar.argsort()[-3:][::-1]

        print("\nTahmin:", prediction)
        print("En yakin 3 tahmin:")

        for i in en_iyi:
            print(
                f"{siniflar[i]}: "
                f"%{olasiliklar[i] * 100:.2f}"
            )

        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 40)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)

        draw = ImageDraw.Draw(pil_image)
        draw.text((20, 20), f"Harf: {prediction}", font=font, fill=(0, 255, 0))

        frame = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    else:
        cv2.putText(
            frame,
            "El algilanmadi",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

    cv2.imshow("Turk Isaret Dili Tanima Sistemi", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
hands.close()
cv2.destroyAllWindows()
