
from text_builder import (
    kelime_ekle,
    son_kelimeyi_sil,
    metni_temizle,
    metni_goster
)

kelime_ekle("MERHABA")
kelime_ekle("TESEKKUR")

print("Metin:", metni_goster())

son_kelimeyi_sil()
print("Son kelime silindi:", metni_goster())

metni_temizle()
print("Temizlendi:", metni_goster())
