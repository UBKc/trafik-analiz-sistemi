from collections import defaultdict, deque

import cv2
import numpy as np

from .sayim import kesisiyor, taraf


class YanlisYon:
    def __init__(self, seritler, adim=10, en_az_yol=8.0, ardisik=6, kos_esik=-0.5, hucre_boyu=None):
        self.seritler = []
        self.hucre_boyu = hucre_boyu
        self.izgara = {}
        for s in seritler:
            yon = np.array(s["yon"], dtype=np.float64)
            serit = {
                "ad": s["ad"],
                "poligon": np.float32(s["poligon"]).reshape(-1, 1, 2),
                "yon": yon / np.linalg.norm(yon),
            }
            self.seritler.append(serit)
            if hucre_boyu and "hucre" in s:
                self.izgara[tuple(s["hucre"])] = serit
        self.adim = adim
        self.en_az_yol = en_az_yol
        self.ardisik = ardisik
        self.kos_esik = kos_esik
        self.gecmis = defaultdict(lambda: deque(maxlen=adim + 1))
        self.sayac = defaultdict(int)
        self.ihlalciler = set()
        self.olaylar = []
        self.kontrol = defaultdict(int)

    def serit_bul(self, nokta):
        if self.hucre_boyu:
            # ogrenilmis yon haritasinda poligon testi yerine hucreye bakiyorum, cok daha hizli
            return self.izgara.get((int(nokta[0] // self.hucre_boyu), int(nokta[1] // self.hucre_boyu)))
        for s in self.seritler:
            if cv2.pointPolygonTest(s["poligon"], (float(nokta[0]), float(nokta[1])), False) >= 0:
                return s
        return None

    def guncelle(self, iz_id, nokta, sinif, kare_no):
        g = self.gecmis[iz_id]
        g.append((kare_no, nokta))
        if iz_id in self.ihlalciler or len(g) <= self.adim:
            return None
        s = self.serit_bul(nokta)
        # haritada olmayan hucreden gecerken sayaci sifirlamiyorum, sadece bu kareyi atliyorum
        if s is None:
            return None
        d = np.array(nokta, dtype=np.float64) - np.array(g[0][1], dtype=np.float64)
        uzunluk = np.linalg.norm(d)
        # duran ya da cok yavas araclarda kutu titremesi yon gibi gorunuyor
        if uzunluk < self.en_az_yol:
            return None
        kos = float(d @ s["yon"] / uzunluk)
        self.kontrol[iz_id] += 1
        if kos < self.kos_esik:
            self.sayac[iz_id] += 1
        else:
            self.sayac[iz_id] = 0
        if self.sayac[iz_id] >= self.ardisik:
            self.ihlalciler.add(iz_id)
            olay = {"tur": "yanlis_yon", "iz": iz_id, "sinif": sinif, "kare": kare_no, "serit": s["ad"]}
            self.olaylar.append(olay)
            return olay
        return None


class IsikZamanlamasi:
    # gercek isik durumu yoksa sabit dongu ile simule ediyorum
    def __init__(self, kirmizi_sn, yesil_sn, sari_sn=3.0, baslangic_sn=0.0):
        self.dongu = [("kirmizi", kirmizi_sn), ("yesil", yesil_sn), ("sari", sari_sn)]
        self.toplam = kirmizi_sn + yesil_sn + sari_sn
        self.baslangic = baslangic_sn

    def durum(self, kare_no, fps, kare=None):
        t = (kare_no / fps + self.baslangic) % self.toplam
        for ad, sure in self.dongu:
            if t < sure:
                return ad
            t -= sure
        return self.dongu[-1][0]


class IsikRengi:
    # isigin goruntudeki kutusunda parlak kirmizi, sari ve yesil pikselleri sayiyorum
    def __init__(self, kutu, en_az_oran=0.02, takip_payi=0, arama=60):
        self.kutu = [int(v) for v in kutu]
        self.en_az_oran = en_az_oran
        self.son = "bilinmiyor"
        # kamera kayabiliyor, isigi etrafindaki sabit yapiyla birlikte sablon eslestirmeyle takip ediyorum
        # pay: sol, ust, sag, alt. alttaki yolu sablona katmiyorum, gecen araclar eslesmeyi bozuyor
        self.takip_payi = [takip_payi] * 4 if isinstance(takip_payi, int) else list(takip_payi)
        self.arama = arama
        self.sablon = None
        self.kayma = (0, 0)
        self.anlik = "bilinmiyor"

    def _takip(self, kare):
        x, y, w, h = self.kutu
        sol, ust, sag, alt = self.takip_payi
        gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
        H, W = gri.shape
        if self.sablon is None:
            self.sablon_xy = (max(0, x - sol), max(0, y - ust))
            self.sablon = gri[self.sablon_xy[1]:y + h + alt, self.sablon_xy[0]:x + w + sag].copy()
            return
        sx, sy = self.sablon_xy[0] + self.kayma[0], self.sablon_xy[1] + self.kayma[1]
        th, tw = self.sablon.shape
        x0, y0 = max(0, sx - self.arama), max(0, sy - self.arama)
        x1, y1 = min(W, sx + tw + self.arama), min(H, sy + th + self.arama)
        if x1 - x0 < tw or y1 - y0 < th:
            return
        r = cv2.matchTemplate(gri[y0:y1, x0:x1], self.sablon, cv2.TM_CCOEFF_NORMED)
        _, en, _, yer = cv2.minMaxLoc(r)
        if en > 0.5:
            self.kayma = (x0 + yer[0] - self.sablon_xy[0], y0 + yer[1] - self.sablon_xy[1])

    def guncel_kutu(self):
        x, y, w, h = self.kutu
        return [x + self.kayma[0], y + self.kayma[1], w, h]

    def durum(self, kare_no, fps, kare=None):
        if kare is None:
            return self.son
        if any(self.takip_payi):
            self._takip(kare)
        x, y, w, h = self.guncel_kutu()
        parca = kare[max(0, y):y + h, max(0, x):x + w]
        if parca.size == 0:
            return self.son
        hsv = cv2.cvtColor(parca, cv2.COLOR_BGR2HSV)
        parlak = (hsv[..., 1] > 90) & (hsv[..., 2] > 150)
        kirmizi = parlak & ((hsv[..., 0] < 10) | (hsv[..., 0] > 165))
        sari = parlak & (hsv[..., 0] >= 15) & (hsv[..., 0] <= 35)
        yesil = parlak & (hsv[..., 0] >= 45) & (hsv[..., 0] <= 95)
        n = float(parca.shape[0] * parca.shape[1])
        oranlar = {"kirmizi": kirmizi.sum() / n, "sari": sari.sum() / n, "yesil": yesil.sum() / n}
        en = max(oranlar, key=oranlar.get)
        self.anlik = en if oranlar[en] >= self.en_az_oran else "bilinmiyor"
        if self.anlik != "bilinmiyor":
            self.son = self.anlik
        return self.son


class KirmiziIsik:
    def __init__(self, cizgi, gecis_tarafi, isik, fps):
        self.a = tuple(cizgi[0])
        self.b = tuple(cizgi[1])
        # gecis_tarafi: arac cizgiyi gectikten sonra hangi tarafa dusuyor (1 ya da -1)
        self.gecis_tarafi = gecis_tarafi
        self.isik = isik
        self.fps = fps
        self.son_nokta = {}
        self.ihlalciler = set()
        self.olaylar = []
        self.durum = "bilinmiyor"

    def kare_basi(self, kare_no, kare=None):
        self.durum = self.isik.durum(kare_no, self.fps, kare)
        return self.durum

    def guncelle(self, iz_id, nokta, sinif, kare_no):
        onceki = self.son_nokta.get(iz_id)
        self.son_nokta[iz_id] = nokta
        if onceki is None or iz_id in self.ihlalciler:
            return None
        if not kesisiyor(onceki, nokta, self.a, self.b):
            return None
        if taraf(nokta, self.a, self.b) != self.gecis_tarafi:
            return None
        if self.durum != "kirmizi":
            return None
        self.ihlalciler.add(iz_id)
        olay = {"tur": "kirmizi_isik", "iz": iz_id, "sinif": sinif, "kare": kare_no}
        self.olaylar.append(olay)
        return olay


def yon_haritasi_ogren(izler, hucre=40, adim=10, en_az_yol=8.0, en_az_iz=4, tutarlilik=0.85):
    # izler: iz -> [(kare, x, y)], normal akistan her hucrenin baskin yonunu cikariyorum
    toplam = defaultdict(lambda: np.zeros(2))
    ornek = defaultdict(int)
    izset = defaultdict(set)
    for k, v in izler.items():
        for i in range(adim, len(v)):
            d = np.array(v[i][1:], dtype=np.float64) - np.array(v[i - adim][1:], dtype=np.float64)
            uz = np.linalg.norm(d)
            if uz < en_az_yol:
                continue
            h = (int(v[i][1] // hucre), int(v[i][2] // hucre))
            toplam[h] += d / uz
            ornek[h] += 1
            izset[h].add(k)
    seritler = []
    for h, vek in toplam.items():
        r = np.linalg.norm(vek) / ornek[h]
        # iki yonlu akis olan hucreleri almiyorum, oralarda kural anlamsiz
        if len(izset[h]) >= en_az_iz and r >= tutarlilik:
            x, y = h[0] * hucre, h[1] * hucre
            seritler.append({"ad": f"h{h[0]}_{h[1]}", "hucre": list(h),
                             "poligon": [[x, y], [x + hucre, y], [x + hucre, y + hucre], [x, y + hucre]],
                             "yon": (vek / np.linalg.norm(vek)).tolist()})
    return seritler
