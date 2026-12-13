

def extract_hand_features(hand_landmarks):
    """
    Bir elin 21 noktasinin X, Y ve Z koordinatlarini alir.
    Toplam 63 deger dondurur.
    """

    features = []

    for nokta in hand_landmarks.landmark:
        features.append(nokta.x)
        features.append(nokta.y)
        features.append(nokta.z)

    return features


def extract_features(results):
    """
    Sol ve sag elin koordinatlarini cikarir.
    Koordinatlari normalize eder.
    Her zaman toplam 126 deger dondurur.
    """

    sol_el = [0.0] * 63
    sag_el = [0.0] * 63

    sol_el_algilandi = False
    sag_el_algilandi = False

    algilanan_eller = []

    # Elleri kontrol et
    if results.multi_hand_landmarks:

        for el_sirasi, el in enumerate(results.multi_hand_landmarks):

            el_adi = results.multi_handedness[
                el_sirasi
            ].classification[0].label

            koordinatlar = extract_hand_features(el)

            if el_adi == "Left":
                sol_el = koordinatlar
                sol_el_algilandi = True

            elif el_adi == "Right":
                sag_el = koordinatlar
                sag_el_algilandi = True

            algilanan_eller.append(koordinatlar)

    # Hic el algilanmadiysa sifir dondur
    if not algilanan_eller:
        return [0.0] * 126

    # Ilk algilanan elin bilegini referans al
    referans = algilanan_eller[0][:3]

    # Ortak olcegi hesapla
    en_buyuk_deger = 0.0

    for el in algilanan_eller:

        for i in range(0, 63, 3):

            for eksen in range(3):

                fark = abs(el[i + eksen] - referans[eksen])

                if fark > en_buyuk_deger:
                    en_buyuk_deger = fark

    if en_buyuk_deger == 0:
        en_buyuk_deger = 1.0

    # Koordinatlari normalize et
    def normalize_et(el):

        yeni_koordinatlar = []

        for i in range(0, 63, 3):

            for eksen in range(3):

                yeni_deger = (
                    el[i + eksen] - referans[eksen]
                ) / en_buyuk_deger

                yeni_koordinatlar.append(yeni_deger)

        return yeni_koordinatlar

    # Sadece algilanan elleri normalize et
    if sol_el_algilandi:
        sol_el = normalize_et(sol_el)

    if sag_el_algilandi:
        sag_el = normalize_et(sag_el)

    # Sol el + sag el = 126 deger
    return sol_el + sag_el
