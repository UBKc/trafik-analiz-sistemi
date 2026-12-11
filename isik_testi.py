import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from trafik.ihlal import IsikRengi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dizi", default="D:/trafik_veri/ham/DETRAC-Images/MVI_39361")
    ap.add_argument("--etiket", default="etiketler/isik_MVI_39361.json")
    ap.add_argument("--cikti", default="sonuclar/isik_okuma.json")
    ap.add_argument("--gorsel", default="")
    a = ap.parse_args()

    e = json.loads(Path(a.etiket).read_text(encoding="utf-8"))
    etiket = {int(k): v for k, v in e["kareler"].items()}
    okuyucu = IsikRengi(e["kutu"], takip_payi=e["takip_payi"])
    dosyalar = sorted(Path(a.dizi).glob("*.jpg"))
    tahmin, kutular, parcalar = {}, {}, []
    for i, d in enumerate(dosyalar, start=1):
        kare = cv2.imread(str(d))
        okuyucu.durum(i, 25, kare)
        # degerlendirmede son bilinen durumu degil o karedeki okumayi kullaniyorum, takip kaybolursa gizlenmesin
        tahmin[i] = okuyucu.anlik
        kutular[i] = okuyucu.guncel_kutu()
        if a.gorsel and i in etiket:
            x, y, w, h = kutular[i]
            p = kare[max(0, y - 30):y + h + 30, max(0, x - 60):x + w + 60].copy()
            cv2.rectangle(p, (min(60, x), min(30, y)), (min(60, x) + w, min(30, y) + h), (255, 255, 255), 1)
            p = cv2.resize(p, (196 * 2, 88 * 2), interpolation=cv2.INTER_NEAREST)
            renk = (0, 200, 0) if tahmin[i] == etiket[i] else (0, 0, 255)
            cv2.putText(p, f"{i} {tahmin[i]}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, renk, 2)
            parcalar.append(p)
    dogru = sum(tahmin[k] == v for k, v in etiket.items())
    karisiklik = {}
    for k, v in etiket.items():
        karisiklik.setdefault(v, {}).setdefault(tahmin[k], 0)
        karisiklik[v][tahmin[k]] += 1
    kayma = np.array([[kutular[k][0] - e["kutu"][0], kutular[k][1] - e["kutu"][1]] for k in kutular])
    sonuc = {
        "dizi": Path(a.dizi).name, "kare": len(dosyalar), "etiketli_kare": len(etiket),
        "dogru": int(dogru), "dogruluk": round(dogru / len(etiket) * 100, 2),
        "karisiklik": karisiklik,
        "kamera_kaymasi_px": {"x_en_az": int(kayma[:, 0].min()), "x_en_cok": int(kayma[:, 0].max()),
                              "y_en_az": int(kayma[:, 1].min()), "y_en_cok": int(kayma[:, 1].max())},
        "durum_degisimi_kareleri": [k for k in range(2, len(dosyalar) + 1) if tahmin[k] != tahmin[k - 1]],
    }
    Path(a.cikti).parent.mkdir(parents=True, exist_ok=True)
    Path(a.cikti).write_text(json.dumps(sonuc, indent=1, ensure_ascii=False))
    print(json.dumps(sonuc, indent=1, ensure_ascii=False))
    if a.gorsel and parcalar:
        while len(parcalar) % 6:
            parcalar.append(np.zeros_like(parcalar[0]))
        cv2.imwrite(a.gorsel, np.vstack([np.hstack(parcalar[i:i + 6]) for i in range(0, len(parcalar), 6)]))


if __name__ == "__main__":
    main()
