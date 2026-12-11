import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import trackeval
from ultralytics import YOLO

from detrac import ignore_icinde, xml_listesi, xml_oku
from trafik.analiz import ARACLAR
from trafik.sayim import CizgiSayaci, SinifOylamasi


def dizi_klasorleri(ham):
    return {p.name: p for p in Path(ham).rglob("MVI_*") if p.is_dir()}


def gt_izleri(s):
    izler = defaultdict(list)
    for no, liste in s["kareler"].items():
        for t in liste:
            l, tp, w, h = t["kutu"]
            if ignore_icinde(l + w / 2, tp + h / 2, s["ignore"]):
                continue
            izler[t["id"]].append((no, l, tp, w, h, t["tip"]))
    for v in izler.values():
        v.sort()
    return izler


def sayim_cizgisi(izler, W, H):
    # trafik akisina dik bir cizgi seciyorum, yeri gercek izlerin en cok gectigi konum
    dx = dy = 0.0
    for v in izler.values():
        if len(v) > 1:
            dx += abs((v[-1][1] + v[-1][3] / 2) - (v[0][1] + v[0][3] / 2))
            dy += abs((v[-1][2] + v[-1][4]) - (v[0][2] + v[0][4]))
    dikey = dy >= dx
    en_iyi = None
    for oran in np.arange(0.35, 0.76, 0.05):
        if dikey:
            a, b = (0.0, oran * H), (float(W), oran * H)
        else:
            a, b = (oran * W, 0.0), (oran * W, float(H))
        n = sayim_yap({k: [(r[0], r[1] + r[3] / 2, r[2] + r[4], r[5]) for r in v] for k, v in izler.items()}, a, b).toplam()
        puan = (n, -abs(oran - 0.55))
        if en_iyi is None or puan > en_iyi[0]:
            en_iyi = (puan, a, b)
    return en_iyi[1], en_iyi[2]


def sayim_yap(izler, a, b):
    sayac = CizgiSayaci(a, b)
    sinif = {k: Counter(r[3] for r in v).most_common(1)[0][0] for k, v in izler.items()}
    olaylar = []
    for k, v in izler.items():
        for r in v:
            olaylar.append((r[0], k, (r[1], r[2])))
    olaylar.sort()
    for no, k, p in olaylar:
        sayac.guncelle(k, p, sinif[k], no)
    return sayac


def dizi_takip(model_yolu, klasor, s, izleyici, imgsz, conf, cihaz=None, sinifsiz_nms=False):
    model = YOLO(model_yolu)
    # detrac motosiklet etiketlemiyor, onlari almiyorum
    secili = [i for i, a in model.names.items() if a in ARACLAR - {"motorcycle"}]
    eslesme = {"truck": "van"} if "truck" in model.names.values() else {}
    oy = SinifOylamasi()
    satirlar = []
    izler = defaultdict(list)
    dosyalar = sorted(klasor.glob("*.jpg"))
    for i, d in enumerate(dosyalar):
        kare = cv2.imread(str(d))
        kw = dict(persist=True, tracker=izleyici, imgsz=imgsz, classes=secili, verbose=False, agnostic_nms=sinifsiz_nms)
        if conf is not None:
            kw["conf"] = conf
        if cihaz:
            kw["device"] = cihaz
        r = model.track(kare, **kw)[0]
        b = r.boxes
        if b is None or b.id is None:
            continue
        for xyxy, iz, c, sk in zip(b.xyxy.cpu().numpy(), b.id.int().cpu().numpy(), b.cls.int().cpu().numpy(), b.conf.cpu().numpy()):
            x1, y1, x2, y2 = xyxy.tolist()
            if ignore_icinde((x1 + x2) / 2, (y1 + y2) / 2, s["ignore"]):
                continue
            ad = model.names[int(c)]
            ad = eslesme.get(ad, ad)
            sinif = oy.ekle(int(iz), ad)
            satirlar.append(f"{i + 1},{int(iz)},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{sk:.4f},-1,-1,-1")
            izler[int(iz)].append((i + 1, x1, y1, x2 - x1, y2 - y1, ad))
    # sayimda her izin cogunluk sinifini kullaniyorum
    for k, v in izler.items():
        c = Counter(r[5] for r in v).most_common(1)[0][0]
        izler[k] = [(r[0], r[1], r[2], r[3], r[4], c) for r in v]
    return satirlar, izler, len(dosyalar)


def trackeval_calistir(gt_kok, iz_kok, izleyici_adi, uzunluklar, cikti):
    ev = trackeval.Evaluator({"USE_PARALLEL": False, "PRINT_RESULTS": False, "PRINT_CONFIG": False,
                              "TIME_PROGRESS": False, "OUTPUT_SUMMARY": True, "OUTPUT_DETAILED": False,
                              "PLOT_CURVES": False, "PRINT_ONLY_COMBINED": True})
    ds = trackeval.datasets.MotChallenge2DBox({
        "GT_FOLDER": str(gt_kok), "TRACKERS_FOLDER": str(iz_kok), "OUTPUT_FOLDER": str(cikti),
        "TRACKERS_TO_EVAL": [izleyici_adi], "SKIP_SPLIT_FOL": True, "SEQ_INFO": uzunluklar,
        "BENCHMARK": "DETRAC", "PRINT_CONFIG": False,
    })
    metrikler = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
    sonuc, _ = ev.evaluate([ds], metrikler)
    r = sonuc["MotChallenge2DBox"][izleyici_adi]["COMBINED_SEQ"]["pedestrian"]
    return {
        "HOTA": round(float(np.mean(r["HOTA"]["HOTA"])) * 100, 2),
        "DetA": round(float(np.mean(r["HOTA"]["DetA"])) * 100, 2),
        "AssA": round(float(np.mean(r["HOTA"]["AssA"])) * 100, 2),
        "MOTA": round(float(r["CLEAR"]["MOTA"]) * 100, 2),
        "IDF1": round(float(r["Identity"]["IDF1"]) * 100, 2),
        "IDSW": int(r["CLEAR"]["IDSW"]),
        "FP": int(r["CLEAR"]["CLR_FP"]),
        "FN": int(r["CLEAR"]["CLR_FN"]),
        "Frag": int(r["CLEAR"]["Frag"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--izleyici", default="bytetrack.yaml")
    ap.add_argument("--ad", required=True)
    ap.add_argument("--ham", default="D:/trafik_veri/ham")
    ap.add_argument("--xml", default="D:/trafik_veri/indirilen/annos/xml/DETRAC-Test-Annotations-XML")
    ap.add_argument("--kok", default="D:/trafik_veri/takip")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=None)
    ap.add_argument("--diziler", default="")
    ap.add_argument("--cihaz", default=None)
    # siniflar birbirini dislar, ayni araca car ve van diye iki kutu gelmesin; dogrulama videolarinda karsilastirip sectim
    ap.add_argument("--sinif_nms", action="store_true", help="nms'i sinif bazinda yap (eski ayar)")
    ap.add_argument("--cikti", required=True)
    a = ap.parse_args()

    klasorler = dizi_klasorleri(a.ham)
    kok = Path(a.kok)
    gt_kok = kok / "gt"
    iz_kok = kok / "izleyiciler"
    (iz_kok / a.ad / "data").mkdir(parents=True, exist_ok=True)
    secili = set(d for d in a.diziler.split(",") if d)
    uzunluklar = {}
    sayim = {}
    toplam_kare = 0
    t0 = time.time()
    for x in xml_listesi(a.xml):
        if secili and x.stem not in secili:
            continue
        s = xml_oku(x)
        klasor = klasorler[x.stem]
        satirlar, tahmin_izleri, n = dizi_takip(a.model, klasor, s, a.izleyici, a.imgsz, a.conf, a.cihaz, not a.sinif_nms)
        toplam_kare += n
        uzunluklar[x.stem] = n
        (iz_kok / a.ad / "data" / f"{x.stem}.txt").write_text("\n".join(satirlar) + "\n")
        gi = gt_izleri(s)
        gt_dir = gt_kok / x.stem / "gt"
        gt_dir.mkdir(parents=True, exist_ok=True)
        gsat = []
        for k, v in gi.items():
            for r in v:
                gsat.append((r[0], k, f"{r[0]},{k},{r[1]:.2f},{r[2]:.2f},{r[3]:.2f},{r[4]:.2f},1,1,1"))
        gsat.sort()
        (gt_dir / "gt.txt").write_text("\n".join(g[2] for g in gsat) + "\n")

        img = cv2.imread(str(sorted(klasor.glob("*.jpg"))[0]))
        H, W = img.shape[:2]
        ca, cb = sayim_cizgisi(gi, W, H)
        gt_say = sayim_yap({k: [(r[0], r[1] + r[3] / 2, r[2] + r[4], r[5]) for r in v] for k, v in gi.items()}, ca, cb)
        th_say = sayim_yap({k: [(r[0], r[1] + r[3] / 2, r[2] + r[4], r[5]) for r in v] for k, v in tahmin_izleri.items()}, ca, cb)
        sayim[x.stem] = {"cizgi": [list(ca), list(cb)], "gt": dict(gt_say.sayim), "tahmin": dict(th_say.sayim),
                         "gt_toplam": gt_say.toplam(), "tahmin_toplam": th_say.toplam()}
        print(x.stem, n, "kare | sayim gt", gt_say.toplam(), "tahmin", th_say.toplam(), flush=True)
    sure = time.time() - t0

    metrik = trackeval_calistir(gt_kok, iz_kok, a.ad, uzunluklar, kok / "trackeval_cikti")
    gt_t = sum(v["gt_toplam"] for v in sayim.values())
    th_t = sum(v["tahmin_toplam"] for v in sayim.values())
    mutlak = [abs(v["tahmin_toplam"] - v["gt_toplam"]) for v in sayim.values()]
    yuzde = [abs(v["tahmin_toplam"] - v["gt_toplam"]) / v["gt_toplam"] for v in sayim.values() if v["gt_toplam"] > 0]
    sinif_gt, sinif_th = Counter(), Counter()
    for v in sayim.values():
        sinif_gt.update(v["gt"])
        sinif_th.update(v["tahmin"])
    sonuc = {
        "model": a.model, "izleyici": a.izleyici, "sinifsiz_nms": not a.sinif_nms, "dizi": len(uzunluklar), "kare": toplam_kare,
        "sure_sn": round(sure, 1), "fps": round(toplam_kare / sure, 1),
        "takip": metrik,
        "sayim": {
            "gt_toplam": gt_t, "tahmin_toplam": th_t,
            "toplam_hata_yuzde": round((th_t - gt_t) / gt_t * 100, 2),
            "dizi_mae": round(float(np.mean(mutlak)), 2),
            "dizi_ortalama_yuzde_hata": round(float(np.mean(yuzde)) * 100, 2),
            "sinif_gt": dict(sinif_gt), "sinif_tahmin": dict(sinif_th),
            "diziler": sayim,
        },
    }
    Path(a.cikti).parent.mkdir(parents=True, exist_ok=True)
    Path(a.cikti).write_text(json.dumps(sonuc, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in sonuc.items() if k != "sayim"}, indent=1))
    print({k: v for k, v in sonuc["sayim"].items() if k != "diziler"})


if __name__ == "__main__":
    main()
