
def koordinatlari_al(el_landmarks):
    koordinatlar = []

    for nokta in el_landmarks.landmark:
        koordinatlar.append(nokta.x)
        koordinatlar.append(nokta.y)
        koordinatlar.append(nokta.z)

    return koordinatlar


def koordinatlari_normalize_et(koordinatlar):

    if len(koordinatlar) != 126:
        raise ValueError("126 koordinat gerekli!")

    referans_x = koordinatlar[0]
    referans_y = koordinatlar[1]
    referans_z = koordinatlar[2]

    normalize_edilmis = []

    en_buyuk_deger = 0

    for i in range(0, 126, 3):
        fark_x = koordinatlar[i] - referans_x
        fark_y = koordinatlar[i + 1] - referans_y
        fark_z = koordinatlar[i + 2] - referans_z

        for fark in (fark_x, fark_y, fark_z):
            if abs(fark) > en_buyuk_deger:
                en_buyuk_deger = abs(fark)

    if en_buyuk_deger == 0:
        en_buyuk_deger = 1

    for i in range(0, 126, 3):
        x = (koordinatlar[i] - referans_x) / en_buyuk_deger
        y = (koordinatlar[i + 1] - referans_y) / en_buyuk_deger
        z = (koordinatlar[i + 2] - referans_z) / en_buyuk_deger

        normalize_edilmis.extend([x, y, z])

    return normalize_edilmis


def iki_el_koordinatlarini_al(sonuc):

    sol_el = [0.0] * 63
    sag_el = [0.0] * 63

    if sonuc.multi_hand_landmarks:

        for el, el_bilgisi in zip(
            sonuc.multi_hand_landmarks,
            sonuc.multi_handedness
        ):

            el_adi = el_bilgisi.classification[0].label

            koordinatlar = koordinatlari_al(el)

            if el_adi == "Left":
                sol_el = koordinatlar

            elif el_adi == "Right":
                sag_el = koordinatlar

    tum_koordinatlar = sol_el + sag_el

    return koordinatlari_normalize_et(tum_koordinatlar)
