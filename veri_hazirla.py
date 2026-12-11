import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from detrac import SINIFLAR, ignore_icinde, xml_listesi, xml_oku

GRI = (114, 114, 114)


def dizi_klasorleri(ham):
    return {p.name: p for p in Path(ham).rglob("MVI_*") if p.is_dir()}


def onizleme(klasorler, diziler, cikti, sutun=10):
    kucukler = []
    for ad in diziler:
        img = cv2.imread(str(sorted(klasorler[ad].glob("*.jpg"))[0]))
        img = cv2.resize(img, (192, 108))
        cv2.putText(img, ad[4:], (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        kucukler.append(img)
    while len(kucukler) % sutun:
        kucukler.append(np.zeros_like(kucukler[0]))
    satirlar = [np.hstack(kucukler[i:i + sutun]) for i in range(0, len(kucukler), sutun)]
    cv2.imwrite(str(cikti), np.vstack(satirlar))


def dizi_cevir(xml_yolu, klasor, img_cikti, lbl_cikti, adim):
    s = xml_oku(xml_yolu)
    n_kare = n_kutu = 0
    for no in sorted(s["kareler"]):
        if (no - 1) % adim:
            continue
        kaynak = klasor / f"img{no:05d}.jpg"
        img = cv2.imread(str(kaynak))
        if img is None:
            continue
        H, W = img.shape[:2]
        # etiketlenmemis bolgeleri boyuyorum, yoksa oradaki araclar yanlis pozitif sayilir
        for l, t, w, h in s["ignore"]:
            cv2.rectangle(img, (int(l), int(t)), (int(l + w), int(t + h)), GRI, -1)
        ad = f"{s['ad']}_{no:05d}"
        cv2.imwrite(str(img_cikti / f"{ad}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        satirlar = []
        for t in s["kareler"][no]:
            l, tp, w, h = t["kutu"]
            if ignore_icinde(l + w / 2, tp + h / 2, s["ignore"]):
                continue
            x1, y1 = max(0.0, l), max(0.0, tp)
            x2, y2 = min(float(W), l + w), min(float(H), tp + h)
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            c = SINIFLAR.index(t["tip"])
            satirlar.append(f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
        (lbl_cikti / f"{ad}.txt").write_text("\n".join(satirlar))
        n_kare += 1
        n_kutu += len(satirlar)
    return n_kare, n_kutu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ham", default="D:/trafik_veri/ham")
    ap.add_argument("--xml", default="D:/trafik_veri/indirilen/annos/xml")
    ap.add_argument("--cikti", default="D:/trafik_veri/yolo")
    ap.add_argument("--adim", type=int, default=10)
    ap.add_argument("--dogrulama", default="MVI_39801,MVI_39811,MVI_39821,MVI_39851,MVI_39861,MVI_63521,MVI_63525",
                    help="virgulle ayrilmis egitim dizileri, yer bazinda sectim")
    ap.add_argument("--onizleme", default="")
    a = ap.parse_args()

    klasorler = dizi_klasorleri(a.ham)
    egitim_xml = xml_listesi(Path(a.xml) / "DETRAC-Train-Annotations-XML")
    test_xml = xml_listesi(Path(a.xml) / "DETRAC-Test-Annotations-XML")
    eksik = [x.stem for x in egitim_xml + test_xml if x.stem not in klasorler]
    print("dizi klasoru:", len(klasorler), "eksik:", eksik)

    if a.onizleme:
        onizleme(klasorler, [x.stem for x in egitim_xml + test_xml], a.onizleme)
        print("onizleme yazildi:", a.onizleme)
        return

    dogrulama = set(d for d in a.dogrulama.split(",") if d)
    bolumler = {"egitim": [], "dogrulama": [], "test": []}
    for x in egitim_xml:
        bolumler["dogrulama" if x.stem in dogrulama else "egitim"].append(x)
    bolumler["test"] = test_xml

    cikti = Path(a.cikti)
    rapor = {"adim": a.adim, "bolumler": {}}
    for bol, liste in bolumler.items():
        img_c = cikti / "images" / bol
        lbl_c = cikti / "labels" / bol
        img_c.mkdir(parents=True, exist_ok=True)
        lbl_c.mkdir(parents=True, exist_ok=True)
        tk = tb = 0
        for x in liste:
            k, b = dizi_cevir(x, klasorler[x.stem], img_c, lbl_c, a.adim)
            tk += k
            tb += b
        rapor["bolumler"][bol] = {"diziler": [x.stem for x in liste], "kare": tk, "kutu": tb}
        print(bol, len(liste), "dizi", tk, "kare", tb, "kutu")

    yaml = (
        f"path: {cikti.as_posix()}\ntrain: images/egitim\nval: images/dogrulama\ntest: images/test\n"
        "names:\n" + "".join(f"  {i}: {s}\n" for i, s in enumerate(SINIFLAR))
    )
    (cikti / "detrac.yaml").write_text(yaml)
    (cikti / "bolme.json").write_text(json.dumps(rapor, indent=1))


if __name__ == "__main__":
    main()
