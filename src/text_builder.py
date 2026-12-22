
metin = ""

def kelime_ekle(kelime):
    global metin
    metin = (metin + " " + kelime).strip()

def son_kelimeyi_sil():
    global metin
    kelimeler = metin.split()

    if kelimeler:
        metin = " ".join(kelimeler[:-1])

def metni_temizle():
    global metin
    metin = ""

def metni_goster():
    return metin

def cumleyi_tamamla():
    global metin

    metin = metin.strip()

    if metin == "":
        return

    metin = metin[0].upper() + metin[1:]

    if metin[-1] not in ".!?:":
        metin += "."