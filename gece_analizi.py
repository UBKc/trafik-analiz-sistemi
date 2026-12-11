import argparse
import json
from pathlib import Path

from ultralytics import YOLO

import degerlendir_tespit as dt
from detrac import xml_listesi, xml_oku


def main():
    # ince ayar gece videolarinda kotulesti, hangi videolardan geldigine bakiyorum
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", default="D:/trafik_veri/modeller/yolo11n.pt")
    ap.add_argument("--ft", default="D:/trafik_veri/modeller/yolo11n/weights/best.pt")
    ap.add_argument("--veri", default="D:/trafik_veri/yolo")
    ap.add_argument("--xml", default="D:/trafik_veri/indirilen/annos/xml/DETRAC-Test-Annotations-XML")
    ap.add_argument("--hava", default="night")
    ap.add_argument("--cihaz", default=None)
    ap.add_argument("--cikti", default="sonuclar/tespit_gece_dizi.json")
    a = ap.parse_args()

    hava = {x.stem: xml_oku(x)["hava"] for x in xml_listesi(a.xml)}
    veri = Path(a.veri)
    gt, dosyalar = dt.gt_olustur(veri / "images" / "test", veri / "labels" / "test", True)
    secili = [r["id"] for r in gt["images"] if hava[r["file_name"].rsplit("_", 1)[0]] == a.hava]
    kume = set(secili)
    gt = {"images": [r for r in gt["images"] if r["id"] in kume],
          "annotations": [e for e in gt["annotations"] if e["image_id"] in kume], "categories": gt["categories"]}
    diziler = {}
    for r in gt["images"]:
        diziler.setdefault(r["file_name"].rsplit("_", 1)[0], []).append(r["id"])
    sonuc = {"hava": a.hava, "resim": len(secili), "modeller": {}}
    for ad, yol in (("coco", a.coco), ("ince_ayar", a.ft)):
        t = dt.tahmin_et(YOLO(yol), [dosyalar[i] for i in secili], 640, True, cihaz=a.cihaz)
        for x in t:
            x["image_id"] = secili[x["image_id"]]
        sonuc["modeller"][ad] = {"genel": dt.coco_puanla(gt, t),
                                 "diziler": {s: dt.coco_puanla(gt, t, resimler=ids) for s, ids in sorted(diziler.items())}}
    Path(a.cikti).write_text(json.dumps(sonuc, indent=1), encoding="utf-8")
    for s in sorted(diziler):
        c, f = sonuc["modeller"]["coco"]["diziler"][s], sonuc["modeller"]["ince_ayar"]["diziler"][s]
        print(s, c["mAP50"], f["mAP50"], c["mAP50_95"], f["mAP50_95"])


if __name__ == "__main__":
    main()
