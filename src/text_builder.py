metin = ""


def kelime_ekle(harf):
    global metin
    metin += harf


def son_kelimeyi_sil():
    global metin
    metin = metin[:-1]


def metni_temizle():
    global metin
    metin = ""


def metni_goster():
    return metin


def bosluk_ekle():
    global metin

    if metin and not metin.endswith(" "):
        metin += " "


def cumleyi_tamamla():
    global metin

    metin = metin.strip()

    if metin == "":
        return

    metin = metin[0].upper() + metin[1:]

    if metin[-1] not in ".!?:":
        metin += "."
