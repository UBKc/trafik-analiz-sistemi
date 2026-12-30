import argparse
import json
from pathlib import Path

import numpy as np
import trackeval

from detrac import xml_listesi, xml_oku


def dizi_klasorleri(ham):
    return {p.name: p for p in Path(ham).rglob("MVI_*") if p.is_dir()}


def dizi_bazinda(kok, ad, uzunluklar):
    ev = trackeval.Evaluator({"USE_PARALLEL": False, "PRINT_RESULTS": False, "PRINT_CONFIG": False,
                              "TIME_PROGRESS": False, "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False,
                              "PLOT_CURVES": False})
    ds = trackeval.datasets.MotChallenge2DBox({
        "GT_FOLDER": f"{kok}/gt", "TRACKERS_FOLDER": f"{kok}/izleyiciler", "OUTPUT_FOLDER": f"{kok}/trackeval_dizi",
        "TRACKERS_TO_EVAL": [ad], "SKIP_SPLIT_FOL": True, "SEQ_INFO": uzunluklar,
        "BENCHMARK": "DETRAC", "PRINT_CONFIG": False,
    })
    r, _ = ev.evaluate([ds], [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()])
    r = r["MotChallenge2DBox"][ad]
    return {s: {"HOTA": round(float(np.mean(r[s]["pedestrian"]["HOTA"]["HOTA"])) * 100, 2),
                "IDF1": round(float(r[s]["pedestrian"]["Identity"]["IDF1"]) * 100, 2),
                "IDSW": int(r[s]["pedestrian"]["CLEAR"]["IDSW"])} for s in uzunluklar}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ham", default="D:/trafik_veri/ham/DETRAC-Images")
    ap.add_argument("--xml", default="D:/trafik_veri/indirilen/annos/xml/DETRAC-Test-Annotations-XML")
    # takip_degerlendir.py'nin --kok ve --ad ile yazdigi klasorler
    ap.add_argument("--izleyiciler", default="D:/trafik_veri/takip:bytetrack_ft,D:/trafik_veri/takip_b:botsort_ft,"
                                              "D:/trafik_veri/takip_k:botsort_kamerasiz,D:/trafik_veri/takip_c:bytetrack_coco")
    ap.add_argument("--cikti", default="sonuclar/takip_kamera_durumu.json")
    a = ap.parse_args()

    diziler = {x.stem: xml_oku(x) for x in xml_listesi(a.xml)}
    klasorler = dizi_klasorleri(a.ham)
    uzunluklar = {s: len(list(klasorler[s].glob("*.jpg"))) for s in diziler}
    sonuc = {"kare": sum(uzunluklar.values()), "gruplar": {}, "diziler": {}}
    for parca in a.izleyiciler.split(","):
        kok, ad = parca.rsplit(":", 1)
        sonuc["diziler"][ad] = dizi_bazinda(kok, ad, uzunluklar)

    # camera_state xml'de stable / unstable olarak geciyor
    for durum in ("stable", "unstable"):
        ss = [s for s in diziler if diziler[s]["kamera"] == durum]
        g = {"dizi": len(ss), "kare": sum(uzunluklar[s] for s in ss)}
        for ad, d in sonuc["diziler"].items():
            g[ad] = {"HOTA_ortalama": round(float(np.mean([d[s]["HOTA"] for s in ss])), 2),
                     "IDF1_ortalama": round(float(np.mean([d[s]["IDF1"] for s in ss])), 2),
                     "IDSW": sum(d[s]["IDSW"] for s in ss)}
        sonuc["gruplar"][durum] = g
        print(durum, json.dumps(g, ensure_ascii=False))
    Path(a.cikti).write_text(json.dumps(sonuc, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
