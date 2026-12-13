
from feature_extraction import extract_features


def get_feature_names():
    """
    126 koordinat icin sutun isimlerini olusturur.
    """

    sutun_isimleri = []

    el_isimleri = ["sol_el", "sag_el"]

    for el_adi in el_isimleri:

        for nokta_no in range(21):

            sutun_isimleri.append(
                f"{el_adi}_nokta_{nokta_no}_x"
            )

            sutun_isimleri.append(
                f"{el_adi}_nokta_{nokta_no}_y"
            )

            sutun_isimleri.append(
                f"{el_adi}_nokta_{nokta_no}_z"
            )

    return sutun_isimleri


def prepare_feature_output(results):
    """
    MediaPipe sonucundan 126 koordinat alir.
    Sutun isimleriyle birlikte duzenli bir cikti olusturur.
    """

    koordinatlar = extract_features(results)

    sutun_isimleri = get_feature_names()

    cikti = {}

    for i in range(len(sutun_isimleri)):

        sutun_adi = sutun_isimleri[i]

        koordinat = koordinatlar[i]

        cikti[sutun_adi] = koordinat

    return cikti
