
import tkinter as tk
import cv2
import mediapipe as mp
import pandas as pd
import joblib

from pathlib import Path
from PIL import Image, ImageTk
from collections import deque, Counter

from feature_extraction import extract_features

from text_builder import (
    kelime_ekle,
    son_kelimeyi_sil,
    metni_temizle,
    metni_goster,
    bosluk_ekle,
    cumleyi_tamamla
)

# Proje dosya yolları
proje_klasoru = Path(__file__).resolve().parent.parent

model_yolu = proje_klasoru / "birlesik_svm_model.pkl"
veri_yolu = proje_klasoru / "birlesik_hand_landmarks.csv"

# SVM modelini yükle
model = joblib.load(model_yolu)

# Özellik sütunlarını al
veri = pd.read_csv(veri_yolu, nrows=1)
sutunlar = veri.drop("etiket", axis=1).columns

# Tahmin geçmişi
tahmin_gecmisi = deque(maxlen=15)
sabit_tahmin = ""

# MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

eller = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

kamera = cv2.VideoCapture(0)

# Tkinter arayüzü
pencere = tk.Tk()
pencere.title("İşaret Dili Tanıma Sistemi - SVM")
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

tahmin_etiketi = tk.Label(
    pencere,
    text="El bekleniyor",
    font=("Arial", 20),
    bg="white",
    width=25
)
tahmin_etiketi.pack(pady=10)

metin_etiketi = tk.Label(
    pencere,
    text="",
    font=("Arial", 17),
    bg="white",
    width=45,
    height=3,
    wraplength=700
)
metin_etiketi.pack(pady=10)


def metin_guncelle():
    metin_etiketi.config(text=metni_goster())


def harf_ekle():
    tahmin = tahmin_etiketi.cget("text")

    if tahmin not in ("El bekleniyor", "Tahmin bekleniyor"):
        kelime_ekle(tahmin)
        metin_guncelle()


def bosluk_ekle_buton():
    bosluk_ekle()
    metin_guncelle()


def harf_sil():
    son_kelimeyi_sil()
    metin_guncelle()


def metni_temizle_buton():
    metni_temizle()
    metin_guncelle()


def cumleyi_tamamla_buton():
    cumleyi_tamamla()
    metin_guncelle()


buton_alani = tk.Frame(pencere, bg="#f0f0f0")
buton_alani.pack(pady=15)

tk.Button(buton_alani, text="Harf Ekle", width=13,
          command=harf_ekle).pack(side="left", padx=5)

tk.Button(buton_alani, text="Boşluk Ekle", width=13,
          command=bosluk_ekle_buton).pack(side="left", padx=5)

tk.Button(buton_alani, text="Son Harfi Sil", width=13,
          command=harf_sil).pack(side="left", padx=5)

tk.Button(buton_alani, text="Temizle", width=13,
          command=metni_temizle_buton).pack(side="left", padx=5)

tk.Button(buton_alani, text="Cümleyi Tamamla", width=15,
          command=cumleyi_tamamla_buton).pack(side="left", padx=5)


def kamerayi_guncelle():
    global sabit_tahmin

    ret, frame = kamera.read()

    if ret:
        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        sonuc = eller.process(rgb)

        if sonuc.multi_hand_landmarks:

            for el in sonuc.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    el,
                    mp_hands.HAND_CONNECTIONS
                )

            koordinatlar = extract_features(sonuc)

            X = pd.DataFrame(
                [koordinatlar],
                columns=sutunlar
            )

            yeni_tahmin = str(model.predict(X)[0])
            tahmin_gecmisi.append(yeni_tahmin)

            sayim = Counter(tahmin_gecmisi)
            en_cok_tekrar = sayim.most_common(1)[0]

            if en_cok_tekrar[1] >= 9:
                sabit_tahmin = en_cok_tekrar[0]
                tahmin = sabit_tahmin
            else:
                tahmin = "Tahmin bekleniyor"

            tahmin_etiketi.config(text=tahmin)

        else:
            tahmin_gecmisi.clear()
            sabit_tahmin = ""
            tahmin_etiketi.config(text="El bekleniyor")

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
    eller.close()
    pencere.destroy()


pencere.protocol("WM_DELETE_WINDOW", uygulamayi_kapat)

kamerayi_guncelle()
pencere.mainloop()
