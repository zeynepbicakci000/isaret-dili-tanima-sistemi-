
def tahmin_yap(model, koordinatlar):

    if len(koordinatlar) != 126:
        raise ValueError(
            "Iki el icin 126 koordinat gerekli!"
        )

    tahmin = model.predict([koordinatlar])

    return tahmin[0]
