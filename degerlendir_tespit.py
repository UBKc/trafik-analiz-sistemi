import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO

from detrac import SINIFLAR, xml_listesi, xml_oku

# coco modelinde araca karsilik gelen siniflar
COCO_ARAC = {"car", "bus", "truck"}


def gt_olustur(img_klasor, lbl_klasor, sinifsiz):
    resimler, etiketler = [], []
    dosyalar = sorted(Path(img_klasor).glob("*.jpg"))
    for i, d in enumerate(dosyalar):
        W, H = Image.open(d).size
        resimler.append({"id": i, "file_name": d.name, "width": W, "height": H})
        for satir in (Path(lbl_klasor) / f"{d.stem}.txt").read_text().splitlines():
            c, xc, yc, w, h = satir.split()
            w, h = float(w) * W, float(h) * H
            x, y = float(xc) * W - w / 2, float(yc) * H - h / 2
            etiketler.append({
                "id": len(etiketler) + 1, "image_id": i, "category_id": 0 if sinifsiz else int(c),
                "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0,
            })
    kategoriler = [{"id": 0, "name": "arac"}] if sinifsiz else [{"id": i, "name": s} for i, s in enumerate(SINIFLAR)]
    return {"images": resimler, "annotations": etiketler, "categories": kategoriler}, dosyalar


def tahmin_et(model, dosyalar, imgsz, sinifsiz, batch=16, cihaz=None):
    adlar = model.names
    coco_model = "truck" in adlar.values()
    if coco_model:
        secili = [i for i, a in adlar.items() if a in COCO_ARAC]
    else:
        secili = [i for i, a in adlar.items() if a in SINIFLAR]
    tahminler = []
    for bas in range(0, len(dosyalar), batch):
        parca = [str(d) for d in dosyalar[bas:bas + batch]]
        # sinifsiz olcumde ayni araca iki sinif (car ve truck gibi) cift kutu vermesin diye nms'i sinifsiz yapiyorum
        for j, r in enumerate(model.predict(parca, imgsz=imgsz, conf=0.001, iou=0.7, max_det=300,
                                            classes=secili, agnostic_nms=sinifsiz, verbose=False,
                                            **({"device": cihaz} if cihaz else {}))):
            b = r.boxes
            for xyxy, c, s in zip(b.xyxy.cpu().numpy(), b.cls.int().cpu().numpy(), b.conf.cpu().numpy()):
                x1, y1, x2, y2 = xyxy.tolist()
                if sinifsiz:
                    kat = 0
                elif coco_model:
                    continue
                else:
                    kat = SINIFLAR.index(adlar[int(c)])
                tahminler.append({"image_id": bas + j, "category_id": kat,
                                  "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(s)})
    return tahminler


def coco_puanla(gt, tahminler, kat=None, resimler=None):
    with contextlib.redirect_stdout(io.StringIO()):
        g = COCO()
        g.dataset = gt
        g.createIndex()
        t = g.loadRes(tahminler) if tahminler else None
        if t is None:
            return None
        e = COCOeval(g, t, "bbox")
        if kat is not None:
            e.params.catIds = [kat]
        if resimler is not None:
            e.params.imgIds = resimler
        e.evaluate()
        e.accumulate()
        e.summarize()
    s = e.stats
    return {"mAP50_95": round(float(s[0]), 4), "mAP50": round(float(s[1]), 4), "mAP75": round(float(s[2]), 4),
            "AP_kucuk": round(float(s[3]), 4), "AP_orta": round(float(s[4]), 4), "AP_buyuk": round(float(s[5]), 4),
            "AR100": round(float(s[8]), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--veri", default="D:/trafik_veri/yolo")
    ap.add_argument("--bolum", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--sinifsiz", action="store_true")
    ap.add_argument("--xml", default="D:/trafik_veri/indirilen/annos/xml")
    ap.add_argument("--cihaz", default=None)
    ap.add_argument("--cikti", required=True)
    a = ap.parse_args()

    veri = Path(a.veri)
    gt, dosyalar = gt_olustur(veri / "images" / a.bolum, veri / "labels" / a.bolum, a.sinifsiz)
    model = YOLO(a.model)
    tahminler = tahmin_et(model, dosyalar, a.imgsz, a.sinifsiz, cihaz=a.cihaz)
    sonuc = {"model": a.model, "bolum": a.bolum, "imgsz": a.imgsz, "sinifsiz": a.sinifsiz,
             "resim": len(gt["images"]), "kutu": len(gt["annotations"]), "tahmin": len(tahminler),
             "genel": coco_puanla(gt, tahminler)}
    # hava durumuna gore ayri ayri, dizi adi dosya adinin basinda
    hava = {}
    for x in xml_listesi(Path(a.xml) / "DETRAC-Test-Annotations-XML") + xml_listesi(Path(a.xml) / "DETRAC-Train-Annotations-XML"):
        hava[x.stem] = xml_oku(x)["hava"]
    gruplar = {}
    for r in gt["images"]:
        gruplar.setdefault(hava.get(r["file_name"].rsplit("_", 1)[0], "?"), []).append(r["id"])
    sonuc["hava"] = {h: {"resim": len(ids), **(coco_puanla(gt, tahminler, resimler=ids) or {})}
                     for h, ids in sorted(gruplar.items())}
    if not a.sinifsiz:
        sonuc["sinif"] = {}
        for i, s in enumerate(SINIFLAR):
            n = sum(1 for e in gt["annotations"] if e["category_id"] == i)
            sonuc["sinif"][s] = {"kutu": n, **(coco_puanla(gt, tahminler, i) or {})}
    Path(a.cikti).parent.mkdir(parents=True, exist_ok=True)
    Path(a.cikti).write_text(json.dumps(sonuc, indent=1, ensure_ascii=False))
    print(json.dumps(sonuc, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
