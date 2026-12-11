import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from . import ciz
from .hiz import HizOlcer
from .ihlal import IsikRengi, IsikZamanlamasi, KirmiziIsik, YanlisYon
from .kamera import KameraKaymasi
from .sayim import CizgiSayaci, SinifOylamasi

ARACLAR = {"car", "van", "bus", "others", "truck", "motorcycle"}


def kare_kaynagi(yol, fps=25.0):
    yol = Path(yol)
    if yol.is_dir():
        dosyalar = sorted(yol.glob("*.jpg"))
        ilk = cv2.imread(str(dosyalar[0]))

        def uret():
            for i, d in enumerate(dosyalar):
                yield i, (ilk if i == 0 else cv2.imread(str(d)))

        return uret(), fps, (ilk.shape[1], ilk.shape[0]), len(dosyalar)
    cap = cv2.VideoCapture(str(yol))
    if not cap.isOpened():
        raise ValueError(f"video acilamadi: {yol}")
    v_fps = cap.get(cv2.CAP_PROP_FPS) or fps
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def uret():
        i = 0
        while True:
            ok, kare = cap.read()
            if not ok:
                break
            yield i, kare
            i += 1
        cap.release()

    return uret(), v_fps, (w, h), n


def ignore_icinde(nokta, ignore):
    for l, t, w, h in ignore:
        if l <= nokta[0] <= l + w and t <= nokta[1] <= t + h:
            return True
    return False


class Analizci:
    def __init__(self, model, sahne, fps, izleyici="botsort.yaml", conf=None, imgsz=640, cihaz=None):
        self.model = model
        self.sahne = sahne
        self.fps = fps
        self.izleyici = izleyici
        self.conf = conf
        self.imgsz = imgsz
        self.cihaz = cihaz
        self.siniflar = [i for i, ad in model.names.items() if ad in ARACLAR]
        self.ignore = sahne.get("ignore", [])
        self.oylama = SinifOylamasi()
        self.sayaclar = [CizgiSayaci(c["a"], c["b"], c.get("ad", "cizgi")) for c in sahne.get("sayim_cizgileri", [])]
        self.hiz = None
        if sahne.get("hiz"):
            h = sahne["hiz"]
            self.hiz = HizOlcer(h["goruntu"], h["dunya"], fps, bolge=h.get("bolge"))
        self.yanlis = YanlisYon(sahne["seritler"], hucre_boyu=sahne.get("hucre_boyu")) if sahne.get("seritler") else None
        self.kirmizi = None
        if sahne.get("kirmizi_isik"):
            k = sahne["kirmizi_isik"]
            isik = k["isik"]
            if isik["tur"] == "renk":
                kaynak = IsikRengi(isik["kutu"], takip_payi=isik.get("takip_payi", 0))
            else:
                kaynak = IsikZamanlamasi(isik["kirmizi_sn"], isik["yesil_sn"], isik.get("sari_sn", 3.0), isik.get("baslangic_sn", 0.0))
            self.kirmizi = KirmiziIsik(k["cizgi"], k["gecis_tarafi"], kaynak, fps)
        self.kamera = KameraKaymasi() if sahne.get("kamera_sabitle") else None
        self.son_hiz = {}
        self.ihlalli = set()
        self.ilk_kare = {}
        self.son_kare = {}

    def isle(self, kare, kare_no):
        # nms sinifsiz: ayni araca hem car hem van kutusu gelince iki ayri iz aciliyordu
        kw = dict(persist=True, tracker=self.izleyici, imgsz=self.imgsz, classes=self.siniflar, verbose=False,
                  agnostic_nms=True)
        if self.conf is not None:
            kw["conf"] = self.conf
        if self.cihaz is not None:
            kw["device"] = self.cihaz
        sonuc = self.model.track(kare, **kw)[0]
        izler = []
        olaylar = []
        if self.kirmizi is not None:
            self.kirmizi.kare_basi(kare_no, kare)
        if self.kamera is not None:
            self.kamera.guncelle(kare)
        b = sonuc.boxes
        if b is None or b.id is None:
            return izler, olaylar
        kutular = b.xyxy.cpu().numpy()
        idler = b.id.int().cpu().numpy()
        sinif_no = b.cls.int().cpu().numpy()
        skorlar = b.conf.cpu().numpy()
        for kutu, iz_id, c, s in zip(kutular, idler, sinif_no, skorlar):
            iz_id = int(iz_id)
            # yere degen nokta olarak kutunun alt ortasini kullaniyorum
            nokta = (float((kutu[0] + kutu[2]) / 2), float(kutu[3]))
            if self.kamera is not None:
                nokta = self.kamera.duzelt(nokta)
            if ignore_icinde(nokta, self.ignore):
                continue
            sinif = self.oylama.ekle(iz_id, self.model.names[int(c)])
            self.ilk_kare.setdefault(iz_id, kare_no)
            self.son_kare[iz_id] = kare_no
            for sayac in self.sayaclar:
                o = sayac.guncelle(iz_id, nokta, sinif, kare_no)
                if o:
                    olaylar.append({"tur": "sayim", **o})
            if self.hiz is not None:
                v = self.hiz.guncelle(iz_id, nokta, kare_no)
                if v is not None:
                    self.son_hiz[iz_id] = v
            for kural in (self.yanlis, self.kirmizi):
                if kural is not None:
                    o = kural.guncelle(iz_id, nokta, sinif, kare_no)
                    if o:
                        self.ihlalli.add(iz_id)
                        olaylar.append(o)
            izler.append({"id": iz_id, "kutu": kutu.tolist(), "sinif": sinif, "skor": float(s), "nokta": nokta})
        return izler, olaylar

    def ciz(self, kare, izler):
        img = kare.copy()
        dx, dy = self.kamera.kayma if self.kamera is not None else (0.0, 0.0)

        def k(p):
            return (p[0] + dx, p[1] + dy)

        if self.yanlis is not None and not self.yanlis.hucre_boyu:
            for s in self.sahne["seritler"]:
                ciz.serit_ciz(img, [k(p) for p in s["poligon"]], s["yon"])
        for sayac in self.sayaclar:
            ciz.cizgi_ciz(img, k(sayac.a), k(sayac.b))
        if self.kirmizi is not None:
            renk = {"kirmizi": (0, 0, 255), "yesil": (0, 200, 0), "sari": (0, 220, 255)}.get(self.kirmizi.durum, (160, 160, 160))
            ciz.cizgi_ciz(img, k(self.kirmizi.a), k(self.kirmizi.b), renk, 3)
            if isinstance(self.kirmizi.isik, IsikRengi):
                x, y, w, h = self.kirmizi.isik.guncel_kutu()
                cv2.rectangle(img, (x, y), (x + w, y + h), renk, 2)
        if self.hiz is not None:
            cv2.polylines(img, [np.int32([k(p) for p in self.hiz.bolge.reshape(-1, 2)]).reshape(-1, 1, 2)], True, (255, 255, 255), 1, cv2.LINE_AA)
        for iz in izler:
            ciz.iz_ciz(img, iz["kutu"], iz["id"], iz["sinif"], self.son_hiz.get(iz["id"]), iz["id"] in self.ihlalli)
        satirlar = []
        for sayac in self.sayaclar:
            parca = " ".join(f"{k}:{v}" for k, v in sorted(sayac.sayim.items()))
            satirlar.append(f"{sayac.ad} toplam {sayac.toplam()}  {parca}")
        if self.kirmizi is not None:
            satirlar.append(f"isik: {self.kirmizi.durum}")
        ciz.panel(img, satirlar)
        return img

    def ozet(self):
        sayim = Counter()
        for s in self.sayaclar:
            sayim.update(s.sayim)
        hizlar = {}
        if self.hiz is not None:
            for iz_id in self.hiz.olcumler:
                v = self.hiz.iz_hizi(iz_id)
                if v is not None:
                    hizlar[iz_id] = v
        return {
            "sayim": dict(sayim),
            "cizgiler": [{"ad": s.ad, "sayim": dict(s.sayim), "yon": dict(s.yon_sayim), "toplam": s.toplam()} for s in self.sayaclar],
            "iz_sayisi": len(self.ilk_kare),
            "hizlar": {str(k): round(v, 1) for k, v in hizlar.items()},
            "iz_siniflari": {str(k): v.most_common(1)[0][0] for k, v in self.oylama.oylar.items()},
        }


def video_yazici(yol, boyut, fps):
    import imageio_ffmpeg

    w = imageio_ffmpeg.write_frames(
        str(yol), boyut, fps=fps, codec="libx264", pix_fmt_in="bgr24",
        macro_block_size=2, output_params=["-preset", "veryfast", "-crf", "26", "-movflags", "+faststart"],
    )
    w.send(None)
    return w


def video_analiz(kaynak, sahne, model, cikti, izleyici="botsort.yaml", imgsz=640, conf=None,
                 maks_kare=None, ilerleme=None, video_kaydet=True, cihaz=None):
    cikti = Path(cikti)
    (cikti / "olaylar").mkdir(parents=True, exist_ok=True)
    kareler, fps, boyut, n = kare_kaynagi(kaynak, sahne.get("fps", 25.0))
    if sahne.get("fps"):
        fps = sahne["fps"]
    if maks_kare:
        n = min(n, maks_kare) if n > 0 else maks_kare
    if not sahne.get("sayim_cizgileri"):
        # sahne verilmediyse ekranin %60 yuksekliginde yatay bir cizgi koyuyorum
        w, h = boyut
        sahne = {**sahne, "sayim_cizgileri": [{"ad": "varsayilan", "a": [0, 0.6 * h], "b": [w, 0.6 * h]}]}
    an = Analizci(model, sahne, fps, izleyici, conf, imgsz, cihaz)
    yazici = video_yazici(cikti / "analiz.mp4", boyut, fps) if video_kaydet else None
    olaylar = []
    dakikalik = defaultdict(Counter)
    t0 = time.time()
    islenen = 0
    for kare_no, kare in kareler:
        if maks_kare and kare_no >= maks_kare:
            break
        izler, yeni = an.isle(kare, kare_no)
        img = an.ciz(kare, izler) if (yazici is not None or yeni) else None
        for o in yeni:
            o["zaman_sn"] = round(kare_no / fps, 2)
            if o["tur"] == "sayim":
                dakikalik[int(kare_no / fps // 60)][o["sinif"]] += 1
            else:
                iz = next((i for i in izler if i["id"] == o["iz"]), None)
                if iz is not None:
                    x1, y1, x2, y2 = [int(v) for v in iz["kutu"]]
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 3)
                ad = f"{o['tur']}_{o['iz']}.jpg"
                cv2.imwrite(str(cikti / "olaylar" / ad), img)
                o["goruntu"] = ad
            olaylar.append(o)
        if yazici is not None:
            yazici.send(np.ascontiguousarray(img).tobytes())
        islenen += 1
        if ilerleme is not None and islenen % 10 == 0:
            ilerleme(islenen, n)
    if yazici is not None:
        yazici.close()
    sure = time.time() - t0
    ozet = an.ozet()
    ozet.update({
        "kare": islenen,
        "fps_video": fps,
        "islem_sn": round(sure, 1),
        "islem_fps": round(islenen / sure, 1) if sure > 0 else None,
        "dakikalik": {str(k): dict(v) for k, v in sorted(dakikalik.items())},
        "olaylar": olaylar,
        "ihlal_sayisi": sum(1 for o in olaylar if o["tur"] != "sayim"),
    })
    with open(cikti / "sonuc.json", "w", encoding="utf-8") as f:
        json.dump(ozet, f, ensure_ascii=False, indent=1)
    if ilerleme is not None:
        ilerleme(islenen, islenen)
    return ozet
