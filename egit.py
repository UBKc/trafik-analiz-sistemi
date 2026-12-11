import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--veri", default="D:/trafik_veri/yolo/detrac.yaml")
    ap.add_argument("--epoch", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--sabir", type=int, default=15)
    ap.add_argument("--proje", default="D:/trafik_veri/modeller")
    ap.add_argument("--ad", default="yolo11n")
    a = ap.parse_args()

    model = YOLO(a.model)
    model.train(data=a.veri, epochs=a.epoch, batch=a.batch, imgsz=a.imgsz, patience=a.sabir,
                project=a.proje, name=a.ad, seed=0, workers=4, close_mosaic=10, exist_ok=False)

    # en iyi agirligi ayrica yukleyip testte olcuyorum, egitimin sonundaki model last.pt olabiliyor
    en_iyi = Path(a.proje) / a.ad / "weights" / "best.pt"
    m = YOLO(str(en_iyi))
    sonuc = {}
    for bolum in ("val", "test"):
        r = m.val(data=a.veri, split=bolum, imgsz=a.imgsz, batch=a.batch, plots=False, verbose=False)
        sonuc[bolum] = {
            "mAP50": round(float(r.box.map50), 4),
            "mAP50_95": round(float(r.box.map), 4),
            "sinif_mAP50_95": {m.names[i]: round(float(v), 4) for i, v in enumerate(r.box.maps)},
            "hiz_ms": {k: round(float(v), 2) for k, v in r.speed.items()},
        }
    (Path(a.proje) / a.ad / "ultralytics_val.json").write_text(json.dumps(sonuc, indent=1))
    print(json.dumps(sonuc, indent=1))


if __name__ == "__main__":
    main()
