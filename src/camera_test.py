
import cv2

kamera = cv2.VideoCapture(0)

if not kamera.isOpened():
    print("Kamera acilamadi!")
else:
    print("Kamera acildi! Cikmak icin Q tusuna bas.")

    while True:
        basarili, goruntu = kamera.read()

        if not basarili:
            print("Goruntu alinamadi!")
            break

        cv2.imshow("Zeynep - Kamera Testi", goruntu)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

kamera.release()
cv2.destroyAllWindows()

