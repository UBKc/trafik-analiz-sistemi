import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trafik.hiz import HizOlcer
from trafik.ihlal import IsikZamanlamasi, KirmiziIsik, YanlisYon, yon_haritasi_ogren
from trafik.sayim import CizgiSayaci

# 7,5 m x 40 m yol parcasi, perspektifle yukarida daralan bir dortgene dusuyor
GORUNTU = [[380, 200], [580, 200], [900, 520], [60, 520]]
DUNYA = [[0, 40], [7.5, 40], [7.5, 0], [0, 0]]


def dunyadan_goruntuye(noktalar):
    H = cv2.getPerspectiveTransform(np.float32(DUNYA), np.float32(GORUNTU))
    return cv2.perspectiveTransform(np.float32(noktalar).reshape(-1, 1, 2), H).reshape(-1, 2)


@pytest.mark.parametrize("kmh", [30, 50, 72, 110])
def test_hiz_bilinen_hareket(kmh):
    fps = 25
    olcer = HizOlcer(GORUNTU, DUNYA, fps)
    v = kmh / 3.6
    yol = [[3.0, 1.0 + v * k / fps] for k in range(int(fps * 38 / v))]
    for k, p in enumerate(dunyadan_goruntuye(yol)):
        olcer.guncelle(1, p, k)
    assert olcer.iz_hizi(1) == pytest.approx(kmh, rel=0.01)


def test_hiz_gurultulu_kutu():
    fps = 25
    rng = np.random.default_rng(0)
    olcer = HizOlcer(GORUNTU, DUNYA, fps)
    v = 60 / 3.6
    yol = [[3.0, 1.0 + v * k / fps] for k in range(int(fps * 38 / v))]
    goruntu = dunyadan_goruntuye(yol) + rng.normal(0, 1.0, (len(yol), 2))
    for k, p in enumerate(goruntu):
        olcer.guncelle(1, p, k)
    assert olcer.iz_hizi(1) == pytest.approx(60, rel=0.05)


def test_hiz_bolge_disi_olculmez():
    olcer = HizOlcer(GORUNTU, DUNYA, 25)
    for k in range(50):
        assert olcer.guncelle(1, (10, 10 + k), k) is None
    assert olcer.iz_hizi(1) is None


def test_sayim_bir_kez():
    s = CizgiSayaci((0, 300), (960, 300))
    noktalar = [(100, 280), (100, 295), (100, 305), (100, 298), (100, 310), (100, 330)]
    for k, p in enumerate(noktalar):
        s.guncelle(7, p, "car", k)
    assert s.toplam() == 1
    assert s.sayim["car"] == 1


def test_sayim_cizgi_disindan_gecen_sayilmaz():
    s = CizgiSayaci((0, 300), (400, 300))
    for k, y in enumerate(range(250, 350, 10)):
        s.guncelle(1, (600, y), "car", k)
    assert s.toplam() == 0


def test_sayim_yonler():
    s = CizgiSayaci((0, 300), (960, 300))
    for k, y in enumerate(range(250, 350, 10)):
        s.guncelle(1, (200, y), "car", k)
    for k, y in enumerate(range(350, 250, -10)):
        s.guncelle(2, (500, y), "bus", k)
    assert s.toplam() == 2
    assert s.yon_sayim["a->b"] == 1 and s.yon_sayim["b->a"] == 1


SERIT = [{"ad": "sag", "poligon": [[400, 0], [800, 0], [800, 540], [400, 540]], "yon": [0, 1]}]


def test_yanlis_yon_dogru_giden():
    y = YanlisYon(SERIT)
    for k in range(100):
        y.guncelle(1, (600, 20 + 4 * k), "car", k)
    assert y.olaylar == []


def test_yanlis_yon_ters_giden():
    y = YanlisYon(SERIT)
    for k in range(100):
        y.guncelle(1, (600, 520 - 4 * k), "car", k)
    assert len(y.olaylar) == 1


def test_yanlis_yon_duran_arac():
    y = YanlisYon(SERIT)
    rng = np.random.default_rng(1)
    for k in range(200):
        y.guncelle(1, (600 + rng.normal(0, 1.5), 300 + rng.normal(0, 1.5)), "car", k)
    assert y.olaylar == []


def test_yanlis_yon_serit_disi():
    y = YanlisYon(SERIT)
    for k in range(100):
        y.guncelle(1, (200, 520 - 4 * k), "car", k)
    assert y.olaylar == []


def _isik_testi(gecis_sn):
    fps = 25
    k = KirmiziIsik([(0, 300), (960, 300)], 1, IsikZamanlamasi(10, 10, 3), fps)
    bas = int(gecis_sn * fps) - 10
    for i in range(20):
        no = bas + i
        k.kare_basi(no)
        k.guncelle(1, (300, 290 + i), "car", no)
    return k.olaylar


def test_kirmizida_gecen():
    assert len(_isik_testi(5.0)) == 1


def test_yesilde_gecen():
    assert _isik_testi(15.0) == []


def test_kirmizida_ters_yonden_gecen_sayilmaz():
    fps = 25
    k = KirmiziIsik([(0, 300), (960, 300)], 1, IsikZamanlamasi(10, 10, 3), fps)
    for i in range(20):
        k.kare_basi(100 + i)
        k.guncelle(1, (300, 310 - i), "car", 100 + i)
    assert k.olaylar == []


def test_ogrenilmis_yon_haritasi():
    rng = np.random.default_rng(2)
    izler = {}
    for k in range(60):
        x = 420 + 6 * k
        izler[k] = [(i, x + rng.normal(0, 1), 10 + 5 * i) for i in range(100)]
    seritler = yon_haritasi_ogren(izler)
    assert len(seritler) > 0
    assert all(s["yon"][1] > 0.9 for s in seritler)
    dogru = YanlisYon(seritler, hucre_boyu=40)
    ters = YanlisYon(seritler, hucre_boyu=40)
    for i in range(100):
        dogru.guncelle(1, (600, 10 + 5 * i), "car", i)
        ters.guncelle(1, (600, 505 - 5 * i), "car", i)
    assert dogru.olaylar == []
    assert len(ters.olaylar) == 1
    assert dogru.kontrol[1] > 0


def doku(gen=960, yuk=540, tohum=0):
    r = np.random.default_rng(tohum)
    g = cv2.GaussianBlur(r.integers(0, 255, (yuk, gen), dtype=np.uint8), (0, 0), 1.5)
    return cv2.cvtColor(cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX), cv2.COLOR_GRAY2BGR)


@pytest.mark.parametrize("dx,dy", [(12, -7), (-20, 15), (0, 0)])
def test_kamera_kaymasi(dx, dy):
    from trafik.kamera import KameraKaymasi

    ilk = doku()
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    sonraki = cv2.warpAffine(ilk, m, (ilk.shape[1], ilk.shape[0]), borderMode=cv2.BORDER_REFLECT)
    k = KameraKaymasi()
    k.guncelle(ilk)
    kx, ky = k.guncelle(sonraki)
    assert abs(kx - dx) < 1.5 and abs(ky - dy) < 1.5
    x, y = k.duzelt((100 + dx, 50 + dy))
    assert abs(x - 100) < 1.5 and abs(y - 50) < 1.5


@pytest.mark.parametrize("renk,beklenen", [((0, 0, 255), "kirmizi"), ((0, 220, 0), "yesil"), ((0, 200, 255), "sari")])
def test_isik_rengi(renk, beklenen):
    from trafik.ihlal import IsikRengi

    kare = np.full((200, 300, 3), 30, np.uint8)
    cv2.circle(kare, (150, 100), 12, renk, -1)
    okuyucu = IsikRengi([130, 80, 40, 40])
    assert okuyucu.durum(1, 25, kare) == beklenen
