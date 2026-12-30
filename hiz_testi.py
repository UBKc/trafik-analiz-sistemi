import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from detrac import xml_oku
from trafik.analiz import ARACLAR
from trafik.hiz import HizOlcer
from trafik.kamera import KameraKaymasi


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    k = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return k / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - k + 1e-9)


def hizlari_olc(kutular, kaymalar, sahne, fps):
    # kutular: kare -> [(iz, x1, y1, x2, y2)]
    h = sahne["hiz"]
    olcer = HizOlcer(h["goruntu"], h["dunya"], fps, bolge=h.get("bolge"))
    yakin_uzak = defaultdict(lambda: {"yakin": [], "uzak": []})
    for k in sorted(kutular):
        dx, dy = kaymalar[k]
        for iz, x1, y1, x2, y2 in kutular[k]:
            p = ((x1 + x2) / 2 - dx, y2 - dy)
            v = olcer.guncelle(iz, p, k)
            if v is not None:
                yy = olcer.dunyaya([p])[0][1]
                yakin_uzak[iz]["yakin" if yy < 15 else "uzak"].append(v)
    hiz = {iz: olcer.iz_hizi(iz) for iz in olcer.olcumler}
    return {k: v for k, v in hiz.items() if v is not None}, yakin_uzak


def esle(tahmin, gt):
    # tahmin izlerini gercek izlerle kutu ortusmesine gore esliyorum
    oy = defaultdict(lambda: defaultdict(int))
    for k in tahmin:
        for p in tahmin[k]:
            en, eid = 0.5, None
            for g in gt.get(k, []):
                o = iou(p[1:], g[1:])
                if o > en:
                    en, eid = o, g[0]
            if eid is not None:
                oy[p[0]][eid] += 1
    return {iz: max(v, key=v.get) for iz, v in oy.items()}


def dizi_isle(ad, ham, xml, ref_kare, sahne, fps, model_yolu, izleyici="botsort.yaml"):
    # ayni yerdeki diziler icin kaymayi sahnenin cizildigi kareye gore olcuyorum
    kamera = KameraKaymasi()
    kamera.guncelle(ref_kare)
    kaymalar = {}
    tahmin = defaultdict(list)
    model = None
    if model_yolu:
        from ultralytics import YOLO
        model = YOLO(model_yolu)
        secili = [i for i, n in model.names.items() if n in ARACLAR]
    dosyalar = sorted((Path(ham) / ad).glob("*.jpg"))
    for k, d in enumerate(dosyalar, start=1):
        kare = cv2.imread(str(d))
        kaymalar[k] = kamera.guncelle(kare)
        if model is not None:
            r = model.track(kare, persist=True, tracker=izleyici, classes=secili, agnostic_nms=True, verbose=False)[0]
            if r.boxes is not None and r.boxes.id is not None:
                for xyxy, iz in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.id.int().cpu().numpy()):
                    tahmin[k].append((int(iz), *xyxy.tolist()))
    s = xml_oku(str(Path(xml) / f"{ad}.xml"))
    gt = defaultdict(list)
    for k, liste in s["kareler"].items():
        for t in liste:
            l, tp, w, h = t["kutu"]
            gt[k].append((t["id"], l, tp, l + w, tp + h))
    gt_hiz, gt_yu = hizlari_olc(gt, kaymalar, sahne, fps)
    sonuc = {"kare": len(dosyalar), "kaymalar": kaymalar, "gt_hiz": gt_hiz, "gt_yu": gt_yu}
    if model is not None:
        th_hiz, _ = hizlari_olc(tahmin, kaymalar, sahne, fps)
        sonuc["th_hiz"] = th_hiz
        sonuc["eslesme"] = esle(tahmin, gt)
    return sonuc


def dagilim(x, ondalik=1):
    x = np.asarray(x, dtype=float)
    return {"ortanca": round(float(np.median(x)), ondalik), "c25": round(float(np.percentile(x, 25)), ondalik),
            "c75": round(float(np.percentile(x, 75)), ondalik), "en_az": round(float(x.min()), ondalik),
            "en_cok": round(float(x.max()), ondalik)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sahne", default="sahneler/MVI_20032_hiz.json")
    ap.add_argument("--diziler", default="MVI_20032")
    ap.add_argument("--ham", default="D:/trafik_veri/ham/DETRAC-Images", help="MVI_* klasorlerinin oldugu klasor")
    ap.add_argument("--xml", default="D:/trafik_veri/indirilen/annos/xml/DETRAC-Train-Annotations-XML")
    ap.add_argument("--referans", default="", help="bos birakinca sahnenin cizildigi videonun ilk karesi")
    ap.add_argument("--model", default="")
    ap.add_argument("--izleyici", default="botsort.yaml")
    ap.add_argument("--cikti", default="sonuclar/hiz_kontrol.json")
    a = ap.parse_args()

    sahne = json.loads(Path(a.sahne).read_text(encoding="utf-8"))
    fps = sahne.get("fps", 25)
    ref_kare = cv2.imread(a.referans or str(Path(a.ham) / sahne["ad"] / "img00001.jpg"))
    sonuc = {"sahne": a.sahne, "diziler": {}}
    tum_gt, tum_oran, farklar = [], [], []
    tahmin_olculen = 0
    for ad in a.diziler.split(","):
        d = dizi_isle(ad, a.ham, a.xml, ref_kare, sahne, fps, a.model, a.izleyici)
        kx = [v[0] for v in d["kaymalar"].values()]
        ky = [v[1] for v in d["kaymalar"].values()]
        oranlar = [np.median(v["uzak"]) / np.median(v["yakin"]) for v in d["gt_yu"].values()
                   if len(v["yakin"]) >= 5 and len(v["uzak"]) >= 5]
        ozet = {"kare": d["kare"], "kamera_kaymasi_px": {"x": [round(min(kx), 1), round(max(kx), 1)], "y": [round(min(ky), 1), round(max(ky), 1)]},
                "gt_iz_olculen": len(d["gt_hiz"])}
        if d["gt_hiz"]:
            ozet["gt_hiz_kmh"] = dagilim(list(d["gt_hiz"].values()))
        tum_gt += list(d["gt_hiz"].values())
        tum_oran += oranlar
        if a.model:
            f = [v - d["gt_hiz"][d["eslesme"][iz]] for iz, v in d["th_hiz"].items()
                 if iz in d["eslesme"] and d["eslesme"][iz] in d["gt_hiz"]]
            ozet["tahmin_iz_olculen"] = len(d["th_hiz"])
            ozet["eslesen"] = len(f)
            farklar += f
            tahmin_olculen += len(d["th_hiz"])
        sonuc["diziler"][ad] = ozet
        print(ad, json.dumps(ozet, ensure_ascii=False))
    sonuc["toplam"] = {"gt_iz_olculen": len(tum_gt), "gt_hiz_kmh": dagilim(tum_gt),
                       "uzak_yakin_orani": dict(iz=len(tum_oran), **dagilim(tum_oran, 3)) if tum_oran else None}
    if a.model:
        f = np.array(farklar)
        sonuc["tahmin"] = {"model": a.model, "izleyici": a.izleyici, "iz_olculen": tahmin_olculen, "eslesen": len(f),
                           "fark_kmh": {"ortalama": round(float(f.mean()), 2), "ortalama_mutlak": round(float(np.abs(f).mean()), 2),
                                        "ortanca_mutlak": round(float(np.median(np.abs(f))), 2),
                                        "c90_mutlak": round(float(np.percentile(np.abs(f), 90)), 2)}}
    Path(a.cikti).write_text(json.dumps(sonuc, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(sonuc["toplam"], indent=1, ensure_ascii=False))
    if "tahmin" in sonuc:
        print(json.dumps(sonuc["tahmin"], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
