from collections import Counter, defaultdict


def taraf(p, a, b):
    d = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    # tam cizgi ustundeyse bir tarafa yaziyorum, yoksa iki kez sayilabiliyor
    return 1 if d >= 0 else -1


def kesisiyor(p1, p2, a, b):
    if taraf(p1, a, b) == taraf(p2, a, b):
        return False
    return taraf(a, p1, p2) != taraf(b, p1, p2)


class CizgiSayaci:
    def __init__(self, a, b, ad="cizgi"):
        self.a = tuple(a)
        self.b = tuple(b)
        self.ad = ad
        self.son_nokta = {}
        self.sayilanlar = set()
        self.sayim = Counter()
        self.yon_sayim = Counter()
        self.olaylar = []

    def guncelle(self, iz_id, nokta, sinif, kare_no):
        onceki = self.son_nokta.get(iz_id)
        self.son_nokta[iz_id] = nokta
        if onceki is None or iz_id in self.sayilanlar:
            return None
        if not kesisiyor(onceki, nokta, self.a, self.b):
            return None
        self.sayilanlar.add(iz_id)
        yon = "a->b" if taraf(nokta, self.a, self.b) > 0 else "b->a"
        self.sayim[sinif] += 1
        self.yon_sayim[yon] += 1
        olay = {"iz": iz_id, "sinif": sinif, "kare": kare_no, "yon": yon, "cizgi": self.ad}
        self.olaylar.append(olay)
        return olay

    def toplam(self):
        return sum(self.sayim.values())


class SinifOylamasi:
    # takipte sinif kareden kareye oynayabiliyor, izin cogunluk sinifini kullaniyorum
    def __init__(self):
        self.oylar = defaultdict(Counter)

    def ekle(self, iz_id, sinif):
        self.oylar[iz_id][sinif] += 1
        return self.oylar[iz_id].most_common(1)[0][0]
