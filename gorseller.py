import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from trafik.ihlal import IsikRengi


def isik_gorseli(cikti, ham, kareler=(1, 601, 1201, 1331, 1351, 2001)):
    e = json.loads(Path("etiketler/isik_MVI_39361.json").read_text(encoding="utf-8"))
    okuyucu = IsikRengi(e["kutu"], takip_payi=e["takip_payi"])
    dosyalar = sorted((Path(ham) / "MVI_39361").glob("*.jpg"))
    parcalar = []
    for i, d in enumerate(dosyalar, start=1):
        kare = cv2.imread(str(d))
        okuyucu.durum(i, 25, kare)
        if i in kareler:
            x, y, w, h = [int(v) for v in okuyucu.guncel_kutu()]
            p = kare[max(0, y - 24):y + h + 24, max(0, x - 40):x + w + 40].copy()
            cv2.rectangle(p, (min(40, x), min(24, y)), (min(40, x) + w, min(24, y) + h), (255, 255, 255), 1)
            p = cv2.resize(p, (312, 152), interpolation=cv2.INTER_CUBIC)
            ok = okuyucu.anlik
            renk = {"kirmizi": (60, 60, 255), "yesil": (60, 220, 60)}.get(ok, (200, 200, 200))
            cv2.rectangle(p, (0, 0), (311, 26), (20, 20, 20), -1)
            cv2.putText(p, f"kare {i}: {ok}", (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, renk, 1, cv2.LINE_AA)
            parcalar.append(p)
    ara = np.full((152, 6, 3), 255, np.uint8)
    satir = []
    for p in parcalar:
        satir += [p, ara]
    cv2.imwrite(cikti, np.hstack(satir[:-1]), [cv2.IMWRITE_JPEG_QUALITY, 92])


def hiz_gorseli(cikti, ham, sahne="sahneler/MVI_20032_hiz.json", olcek=12, x_aralik=(-14, 12), y_aralik=(-2, 40)):
    s = json.loads(Path(sahne).read_text(encoding="utf-8"))
    kare = cv2.imread(str(Path(ham) / s["ad"] / "img00001.jpg"))
    g = np.float32(s["hiz"]["goruntu"])
    w = np.float32(s["hiz"]["dunya"])
    # kus bakisi: dunya koordinatini piksele ceviriyorum, y yukari dogru artiyor
    gen = int((x_aralik[1] - x_aralik[0]) * olcek)
    yuk = int((y_aralik[1] - y_aralik[0]) * olcek)
    w_px = np.float32([[(x - x_aralik[0]) * olcek, (y_aralik[1] - y) * olcek] for x, y in w])
    H = cv2.getPerspectiveTransform(g, w_px)
    ust = cv2.warpPerspective(kare, H, (gen, yuk), flags=cv2.INTER_LINEAR)
    for y in range(0, int(y_aralik[1]) + 1, 5):
        yy = int((y_aralik[1] - y) * olcek)
        cv2.line(ust, (0, yy), (gen, yy), (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(ust, f"{y} m", (4, yy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.polylines(ust, [np.int32(w_px)], True, (0, 0, 255), 2, cv2.LINE_AA)
    sol = kare.copy()
    cv2.polylines(sol, [np.int32(s["hiz"]["bolge"])], True, (255, 160, 0), 1, cv2.LINE_AA)
    cv2.polylines(sol, [np.int32(g)], True, (0, 0, 255), 2, cv2.LINE_AA)
    for (x, y), (wx, wy) in zip(g, w):
        cv2.circle(sol, (int(x), int(y)), 4, (0, 0, 255), -1)
        cv2.putText(sol, f"({wx:g}, {wy:g}) m", (int(x) + 6, int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    ust = cv2.resize(ust, (int(gen * 540 / yuk), 540), interpolation=cv2.INTER_AREA)
    ara = np.full((540, 8, 3), 255, np.uint8)
    cv2.imwrite(cikti, np.hstack([sol, ara, ust]), [cv2.IMWRITE_JPEG_QUALITY, 92])


def gif_yap(video, cikti, bas=0.0, sure=5.0, fps=8, gen=640):
    import imageio_ffmpeg

    ff = imageio_ffmpeg.get_ffmpeg_exe()
    filtre = (f"fps={fps},scale={gen}:-1:flags=lanczos,split[a][b];"
              "[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4")
    subprocess.run([ff, "-y", "-loglevel", "error", "-ss", str(bas), "-t", str(sure), "-i", str(video),
                    "-vf", filtre, "-map_metadata", "-1", str(cikti)], check=True)


def egitim_grafigi(cikti, csv_yolu="sonuclar/egitim_yolo11n.csv"):
    import csv

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    satirlar = list(csv.DictReader(open(csv_yolu, encoding="utf-8")))
    ep = [int(r["epoch"]) for r in satirlar]
    al = lambda k: [float(r[k]) for r in satirlar]
    m50, m5095 = al("metrics/mAP50(B)"), al("metrics/mAP50-95(B)")
    uygunluk = [0.1 * a + 0.9 * b for a, b in zip(m50, m5095)]
    en_iyi = ep[max(range(len(ep)), key=lambda i: uygunluk[i])]
    mavi, turuncu, yazi, ikincil = "#257de0", "#f47230", "#191919", "#666666"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": ikincil,
                         "xtick.color": ikincil, "ytick.color": ikincil, "text.color": yazi})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6), dpi=150)
    for ax, (s1, s2, e1, e2, baslik) in zip((a1, a2), (
            (al("train/box_loss"), al("val/box_loss"), "eğitim", "doğrulama", "Kutu kaybı"),
            (m50, m5095, "mAP50", "mAP50-95", "Doğrulama mAP (4 sınıf ortalaması)"))):
        ax.plot(ep, s1, color=mavi, lw=2, label=e1)
        ax.plot(ep, s2, color=turuncu, lw=2, label=e2)
        ax.axvline(en_iyi, color="#999999", lw=1, ls="--")
        ax.set_title(baslik, loc="left", fontsize=11)
        ax.set_xlabel("epoch")
        ax.grid(axis="y", color="#eeeeee", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="best")
    a2.text(en_iyi + 0.6, a2.get_ylim()[0] + 0.02, f"en iyi: epoch {en_iyi}", color=ikincil, fontsize=9)
    fig.text(0.01, 0.01, "doğrulama: eğitimden ayrılan 7 video (alacakaranlık, gece, yağmur)", color=ikincil, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(cikti, metadata={"Software": None})
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ne", default="isik,hiz")
    ap.add_argument("--ham", default="D:/trafik_veri/ham/DETRAC-Images", help="MVI_* klasorlerinin oldugu klasor")
    ap.add_argument("--video", default="")
    ap.add_argument("--bas", type=float, default=0.0)
    ap.add_argument("--sure", type=float, default=5.0)
    ap.add_argument("--gif", default="sonuclar/demo.gif")
    a = ap.parse_args()
    if a.video:
        gif_yap(a.video, a.gif, a.bas, a.sure)
    Path("sonuclar").mkdir(exist_ok=True)
    if "isik" in a.ne:
        isik_gorseli("sonuclar/isik_okuma.jpg", a.ham)
    if "egitim" in a.ne:
        egitim_grafigi("sonuclar/egitim_grafigi.png")
    if "hiz" in a.ne:
        hiz_gorseli("sonuclar/hiz_kalibrasyonu.jpg", a.ham)


if __name__ == "__main__":
    main()
