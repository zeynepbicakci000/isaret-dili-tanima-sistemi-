
from text_builder import *

kelime_ekle("Merhaba")
kelime_ekle("Nasılsın")
kelime_ekle("İyiyim")

print("Oluşan metin:", metni_goster())

son_kelimeyi_sil()
print("Son kelime silindikten sonra:", metni_goster())

metni_temizle()
print("Temizlendikten sonra:", metni_goster())
