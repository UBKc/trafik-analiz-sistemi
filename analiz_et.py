import argparse
import json
from pathlib import Path

from ultralytics import YOLO

from trafik.analiz import video_analiz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaynak", default="ornek/ornek.mp4")
    ap.add_argument("--sahne", default="sahneler/ornek.json")
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--izleyici", default="botsort.yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--maks_kare", type=int, default=0)
    ap.add_argument("--cihaz", default=None)
    ap.add_argument("--cikti", default="calisma/cli")
    a = ap.parse_args()

    sahne = json.loads(Path(a.sahne).read_text(encoding="utf-8")) if a.sahne else {}

    def yaz(i, n):
        if n:
            print(f"\r{i}/{n} kare", end="", flush=True)

    ozet = video_analiz(a.kaynak, sahne, YOLO(a.model), a.cikti, izleyici=a.izleyici, imgsz=a.imgsz,
                        maks_kare=a.maks_kare or None, ilerleme=yaz, cihaz=a.cihaz)
    print()
    for k in ("sayim", "iz_sayisi", "kare", "islem_fps", "ihlal_sayisi"):
        print(k, ozet.get(k))
    print("cikti:", Path(a.cikti).resolve())


if __name__ == "__main__":
    main()
