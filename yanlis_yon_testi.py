import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
from ultralytics import YOLO

from detrac import ignore_icinde, xml_listesi, xml_oku
from trafik.analiz import ARACLAR
from trafik.ihlal import YanlisYon, yon_haritasi_ogren

HUCRE = 40


def dizi_klasorleri(ham):
    return {p.name: p for p in Path(ham).rglob("MVI_*") if p.is_dir()}


def mot_oku(yol):
    izler = defaultdict(list)
    for satir in Path(yol).read_text().splitlines():
        if not satir:
            continue
        p = satir.split(",")
        k, i = int(p[0]), int(p[1])
        x, y, w, h = map(float, p[2:6])
        izler[i].append((k, x + w / 2, y + h))
    for v in izler.values():
        v.sort()
    return izler


def ters_takip(model_yolu, dosyalar, ignore, izleyici, imgsz, cihaz=None):
    model = YOLO(model_yolu)
    secili = [i for i, a in model.names.items() if a in ARACLAR - {"motorcycle"}]
    izler = defaultdict(list)
    for k, d in enumerate(reversed(dosyalar)):
        kw = {"device": cihaz} if cihaz else {}
        r = model.track(cv2.imread(str(d)), persist=True, tracker=izleyici, imgsz=imgsz,
                        classes=secili, agnostic_nms=True, verbose=False, **kw)[0]
        b = r.boxes
        if b is None or b.id is None:
            continue
        for xyxy, iz in zip(b.xyxy.cpu().numpy(), b.id.int().cpu().numpy()):
            x1, y1, x2, y2 = xyxy.tolist()
            if ignore_icinde((x1 + x2) / 2, (y1 + y2) / 2, ignore):
                continue
            izler[int(iz)].append((k, (x1 + x2) / 2, y2))
    return izler


def kural_uygula(izler, seritler):
    kural = YanlisYon(seritler, hucre_boyu=HUCRE)
    for i, v in izler.items():
        for k, x, y in v:
            kural.guncelle(i, (x, y), "arac", k)
    uygun = {i for i, n in kural.kontrol.items() if n >= kural.ardisik}
    return uygun, kural.ihlalciler, kural.olaylar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--izler", required=True, help="takip_degerlendir.py'nin yazdigi ileri yon mot klasoru")
    ap.add_argument("--izleyici", default="botsort.yaml")
    ap.add_argument("--ham", default="D:/trafik_veri/ham")
    ap.add_argument("--xml", default="D:/trafik_veri/indirilen/annos/xml/DETRAC-Test-Annotations-XML")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--diziler", default="")
    ap.add_argument("--cihaz", default=None)
    ap.add_argument("--goruntu", default="D:/trafik_veri/yanlis_yon")
    ap.add_argument("--cikti", required=True)
    a = ap.parse_args()

    klasorler = dizi_klasorleri(a.ham)
    g_kok = Path(a.goruntu)
    g_kok.mkdir(parents=True, exist_ok=True)
    diziler = {}
    secili = set(d for d in a.diziler.split(",") if d)
    for x in xml_listesi(a.xml):
        if secili and x.stem not in secili:
            continue
        s = xml_oku(x)
        dosyalar = sorted(klasorler[x.stem].glob("*.jpg"))
        yari = len(dosyalar) // 2
        ileri = mot_oku(Path(a.izler) / f"{x.stem}.txt")
        # haritayi ilk yarinin normal akisindan ogreniyorum, test ikinci yarida
        ogren = {i: [p for p in v if p[0] <= yari] for i, v in ileri.items()}
        seritler = yon_haritasi_ogren({i: v for i, v in ogren.items() if len(v) > 1}, hucre=HUCRE)
        ikinci = {i: [p for p in v if p[0] > yari] for i, v in ileri.items()}
        ikinci = {i: v for i, v in ikinci.items() if v}
        i_uygun, i_alarm, i_olay = kural_uygula(ikinci, seritler)
        geri = ters_takip(a.model, dosyalar[yari:], s["ignore"], a.izleyici, a.imgsz, a.cihaz)
        g_uygun, g_alarm, _ = kural_uygula(geri, seritler)
        # ileri yondeki alarmlari gozle bakmak icin kaydediyorum
        for o in i_olay:
            img = cv2.imread(str(dosyalar[o["kare"] - 1]))
            v = dict((p[0], p) for p in ikinci[o["iz"]])
            for k in range(max(yari + 1, o["kare"] - 20), o["kare"] + 1):
                if k in v:
                    cv2.circle(img, (int(v[k][1]), int(v[k][2])), 3, (0, 0, 255), -1)
            cv2.imwrite(str(g_kok / f"ileri_{x.stem}_{o['iz']}.jpg"), img)
        diziler[x.stem] = {
            "harita_hucre": len(seritler),
            "ileri_uygun": len(i_uygun), "ileri_alarm": len(i_alarm & i_uygun), "ileri_alarm_tum": len(i_alarm),
            "geri_uygun": len(g_uygun), "geri_alarm": len(g_alarm & g_uygun),
        }
        print(x.stem, diziler[x.stem], flush=True)
    t = {k: sum(d[k] for d in diziler.values()) for k in next(iter(diziler.values()))}
    sonuc = {
        "model": a.model, "izleyici": a.izleyici, "dizi": len(diziler), "toplam": t,
        "yanlis_alarm_orani": round(t["ileri_alarm"] / max(1, t["ileri_uygun"]) * 100, 2),
        "yakalama_orani": round(t["geri_alarm"] / max(1, t["geri_uygun"]) * 100, 2),
        "diziler": diziler,
    }
    Path(a.cikti).write_text(json.dumps(sonuc, indent=1))
    print({k: v for k, v in sonuc.items() if k != "diziler"})


if __name__ == "__main__":
    main()
