
import tkinter as tk
from tkinter import ttk
import cv2
from PIL import Image, ImageTk

from text_builder import (
    kelime_ekle,
    son_kelimeyi_sil,
    metni_temizle,
    metni_goster,
    cumleyi_tamamla
)

kamera = None
kamera_acik = False
kamera_goruntu = None
son_tahmin = None
son_tahmin_zamani = 0


def kamerayi_baslat():
    global kamera, kamera_acik

    if kamera_acik:
        return

    kamera = cv2.VideoCapture(0)

    if not kamera.isOpened():
        durum.config(text="Kamera acilamadi!")
        kamera.release()
        kamera = None
        return

    kamera_acik = True
    durum.config(text="Kamera acik")
    kamera_guncelle()



def kamera_guncelle():
    global kamera_goruntu

    if not kamera_acik:
        return

    basarili, goruntu = kamera.read()

    if basarili:
        goruntu = cv2.flip(goruntu, 1)
        goruntu = cv2.cvtColor(
            goruntu,
            cv2.COLOR_BGR2RGB
        )

        resim = Image.fromarray(goruntu)
        resim = resim.resize((480, 270))

        kamera_goruntu = ImageTk.PhotoImage(resim)
        kamera_alani.config(
            image=kamera_goruntu,
            text=""
        )

    pencere.after(15, kamera_guncelle)



def kamerayi_durdur():
    global kamera, kamera_acik

    kamera_acik = False

    if kamera is not None:
        kamera.release()
        kamera = None

    kamera_alani.config(
        image="",
        text="Kamera kapali"
    )

    durum.config(text="Kamera durduruldu")



def metni_guncelle():
    metin_alani.config(state="normal")

    metin_alani.delete("1.0", tk.END)

    metin_alani.insert(
        "1.0",
        metni_goster()
    )

    metin_alani.config(state="disabled")



def tahmini_guncelle(tahmin):
    global son_tahmin, son_tahmin_zamani

    import time

    simdiki_zaman = time.time()

    tahmin_alani.config(
        text=f"Taninan isaret: {tahmin}"
    )

    if tahmin != son_tahmin or simdiki_zaman - son_tahmin_zamani >= 2:
        kelime_ekle(tahmin)
        metni_guncelle()

        son_tahmin = tahmin
        son_tahmin_zamani = simdiki_zaman

   



def kelime_ekle_ornek():
    tahmini_guncelle("MERHABA")



def sil():
    son_kelimeyi_sil()
    metni_guncelle()



def temizle():
    metni_temizle()
    metni_guncelle()

def cumleyi_tamamla_buton():
    cumleyi_tamamla()
    metni_guncelle()


def cikis():
    kamerayi_durdur()
    pencere.destroy()



pencere = tk.Tk()

pencere.title("Isaret Dili Tanima")
pencere.geometry("650x650")



baslik = ttk.Label(
    pencere,
    text="Isaret Dili Tanima Sistemi",
    font=("Arial", 16, "bold")
)

baslik.pack(pady=15)



kamera_alani = ttk.Label(
    pencere,
    text="Kamera kapali",
    anchor="center"
)

kamera_alani.pack(pady=10)



durum = ttk.Label(
    pencere,
    text="Kamera bekleniyor"
)

durum.pack()



ttk.Button(
    pencere,
    text="Kamerayi Baslat",
    command=kamerayi_baslat
).pack(pady=5)



ttk.Button(
    pencere,
    text="Kamerayi Durdur",
    command=kamerayi_durdur
).pack(pady=5)



tahmin_alani = ttk.Label(
    pencere,
    text="Taninacak isaret: Henuz tahmin yok",
    font=("Arial", 12)
)

tahmin_alani.pack(pady=10)



metin_alani = tk.Text(
    pencere,
    height=4,
    width=50,
    state="disabled"
)

metin_alani.pack(pady=10)



dugmeler = ttk.Frame(pencere)

dugmeler.pack(pady=10)


ttk.Button(
    dugmeler,
    text="Ornek Kelime Ekle",
    command=kelime_ekle_ornek
).pack(side="left", padx=5)


ttk.Button(
    dugmeler,
    text="Son Kelimeyi Sil",
    command=sil
).pack(side="left", padx=5)


ttk.Button(
    dugmeler,
    text="Metni Temizle",
    command=temizle
).pack(side="left", padx=5)

ttk.Button(
    dugmeler,
    text="Cumleyi Tamamla",
    command=cumleyi_tamamla_buton
).pack(side="left", padx=5)

pencere.protocol(
    "WM_DELETE_WINDOW",
    cikis
)



pencere.mainloop()
