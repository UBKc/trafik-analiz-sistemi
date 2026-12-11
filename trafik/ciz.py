import cv2
import numpy as np

RENKLER = {
    "car": (80, 200, 80),
    "van": (230, 160, 40),
    "bus": (40, 140, 240),
    "others": (200, 80, 200),
    "truck": (40, 140, 240),
    "motorcycle": (200, 200, 60),
}


def yazi(img, metin, xy, renk=(255, 255, 255), olcek=0.5, kalinlik=1, zemin=(0, 0, 0)):
    (w, h), b = cv2.getTextSize(metin, cv2.FONT_HERSHEY_SIMPLEX, olcek, kalinlik)
    x, y = int(xy[0]), int(xy[1])
    cv2.rectangle(img, (x, y - h - b - 2), (x + w + 4, y + 2), zemin, -1)
    cv2.putText(img, metin, (x + 2, y - b), cv2.FONT_HERSHEY_SIMPLEX, olcek, renk, kalinlik, cv2.LINE_AA)


def iz_ciz(img, kutu, iz_id, sinif, hiz=None, ihlal=False):
    x1, y1, x2, y2 = [int(v) for v in kutu]
    renk = (0, 0, 255) if ihlal else RENKLER.get(sinif, (200, 200, 200))
    cv2.rectangle(img, (x1, y1), (x2, y2), renk, 2)
    etiket = f"#{iz_id} {sinif}"
    if hiz is not None:
        etiket += f" {hiz:.0f} km/h"
    yazi(img, etiket, (x1, y1), zemin=renk, olcek=0.45)


def cizgi_ciz(img, a, b, renk=(0, 255, 255), kalinlik=2):
    cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), renk, kalinlik, cv2.LINE_AA)


def serit_ciz(img, poligon, yon, renk=(255, 200, 0)):
    p = np.int32(poligon).reshape(-1, 1, 2)
    kat = img.copy()
    cv2.fillPoly(kat, [p], renk)
    cv2.addWeighted(kat, 0.12, img, 0.88, 0, img)
    cv2.polylines(img, [p], True, renk, 1, cv2.LINE_AA)
    m = np.float32(poligon).mean(axis=0)
    y = np.float32(yon) / (np.linalg.norm(yon) + 1e-9)
    cv2.arrowedLine(img, tuple(int(v) for v in m - y * 30), tuple(int(v) for v in m + y * 30), renk, 2, tipLength=0.4)


def panel(img, satirlar, xy=(10, 24)):
    x, y = xy
    for s in satirlar:
        yazi(img, s, (x, y), olcek=0.55)
        y += 22
