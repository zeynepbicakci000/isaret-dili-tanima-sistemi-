
import tkinter as tk
import cv2
import joblib
import mp_solutions_compat

from pathlib import Path
from PIL import Image, ImageTk

mp_solutions_compat.install()

import mediapipe as mp

from feature_extraction import extract_features

from text_builder import (
    kelime_ekle,
    son_kelimeyi_sil,
    metni_temizle,
    metni_goster,
    bosluk_ekle,
    cumleyi_tamamla
)

proje_klasoru = Path(__file__).resolve().parent.parent
model_yolu = proje_klasoru / "birlesik_random_forest_model.pkl"

model = joblib.load(model_yolu)

son_tahminler = []
sabit_tahmin = ""

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

kamera = cv2.VideoCapture(0)

pencere = tk.Tk()
pencere.title("İşaret Dili Tanıma Sistemi")
pencere.geometry("1100x750")
pencere.configure(bg="#f0f0f0")

baslik = tk.Label(
    pencere,
    text="İŞARET DİLİ TANIMA SİSTEMİ",
    font=("Arial", 22, "bold"),
    bg="#f0f0f0"
)
baslik.pack(pady=10)

kamera_alani = tk.Label(pencere, bg="black")
kamera_alani.pack(pady=5)

tahmin_baslik = tk.Label(
    pencere,
    text="Tanınan Harf:",
    font=("Arial", 15, "bold"),
    bg="#f0f0f0"
)
tahmin_baslik.pack(pady=5)

tahmin_etiketi = tk.Label(
    pencere,
    text="Henüz tahmin yok",
    font=("Arial", 20),
    bg="white",
    width=25
)
tahmin_etiketi.pack(pady=5)

metin_baslik = tk.Label(
    pencere,
    text="Oluşturulan Metin:",
    font=("Arial", 15, "bold"),
    bg="#f0f0f0"
)
metin_baslik.pack(pady=5)

metin_etiketi = tk.Label(
    pencere,
    text="",
    font=("Arial", 17),
    bg="white",
    width=45,
    height=3,
    wraplength=700
)
metin_etiketi.pack(pady=5)

buton_alani = tk.Frame(pencere, bg="#f0f0f0")
buton_alani.pack(pady=15, fill="x")


def metin_guncelle():
    metin_etiketi.config(text=metni_goster())


def kelime_ekle_buton():
    tahmin = tahmin_etiketi.cget("text")

    if tahmin not in (
        "Henüz tahmin yok",
        "El algılanmadı",
        "Tahmin bekleniyor",
        "Kamera açılamadı"
    ):
        kelime_ekle(tahmin)
        metin_guncelle()


def bosluk_ekle_buton():
    bosluk_ekle()
    metin_guncelle()


def sil_buton():
    son_kelimeyi_sil()
    metin_guncelle()


def temizle_buton():
    metni_temizle()
    metin_guncelle()


def tamamla_buton():
    cumleyi_tamamla()
    metin_guncelle()


tk.Button(
    buton_alani,
    text="Harf Ekle",
    width=13,
    command=kelime_ekle_buton
).pack(side="left", padx=5)

tk.Button(
    buton_alani,
    text="Boşluk Ekle",
    width=13,
    command=bosluk_ekle_buton
).pack(side="left", padx=5)

tk.Button(
    buton_alani,
    text="Son Harfi Sil",
    width=13,
    command=sil_buton
).pack(side="left", padx=5)

tk.Button(
    buton_alani,
    text="Temizle",
    width=13,
    command=temizle_buton
).pack(side="left", padx=5)

tk.Button(
    buton_alani,
    text="Cümleyi Tamamla",
    width=15,
    command=tamamla_buton
).pack(side="left", padx=5)


def kamerayi_guncelle():
    global sabit_tahmin

    ret, frame = kamera.read()

    if ret:
        frame = cv2.flip(frame, 1)

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = hands.process(rgb_frame)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

            koordinatlar = extract_features(results)
            tahmin = str(model.predict([koordinatlar])[0])

            son_tahminler.append(tahmin)

            if len(son_tahminler) > 10:
                son_tahminler.pop(0)

            if len(son_tahminler) == 10:
                en_cok_tekrar = max(
                    set(son_tahminler),
                    key=son_tahminler.count
                )

                if son_tahminler.count(en_cok_tekrar) >= 8:
                    sabit_tahmin = en_cok_tekrar

            tahmin_etiketi.config(
                text=sabit_tahmin if sabit_tahmin else "Tahmin bekleniyor"
            )

        else:
            son_tahminler.clear()
            sabit_tahmin = ""
            tahmin_etiketi.config(text="El algılanmadı")

        frame = cv2.resize(frame, (640, 360))

        goruntu = Image.fromarray(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        )

        foto = ImageTk.PhotoImage(image=goruntu)

        kamera_alani.configure(image=foto)
        kamera_alani.image = foto

    else:
        tahmin_etiketi.config(text="Kamera açılamadı")

    pencere.after(10, kamerayi_guncelle)


def uygulamayi_kapat():
    kamera.release()
    hands.close()
    pencere.destroy()


pencere.protocol(
    "WM_DELETE_WINDOW",
    uygulamayi_kapat
)

kamerayi_guncelle()
pencere.mainloop()
