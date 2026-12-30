import json
import os
import queue
import shutil
import sqlite3
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trafik.analiz import video_analiz

MODEL = os.environ.get("TRAFIK_MODEL", "yolo11n.pt")
IZLEYICI = os.environ.get("TRAFIK_IZLEYICI", "botsort.yaml")
IMGSZ = int(os.environ.get("TRAFIK_IMGSZ", "640"))
CIHAZ = os.environ.get("TRAFIK_CIHAZ") or None
KLASOR = Path(os.environ.get("TRAFIK_KLASOR", "calisma"))
KLASOR.mkdir(parents=True, exist_ok=True)
DB = KLASOR / "trafik.db"

app = FastAPI(title="Trafik analiz API")
kuyruk = queue.Queue()
kilit = threading.Lock()


def baglan():
    c = sqlite3.connect(DB, timeout=30)
    c.row_factory = sqlite3.Row
    return c


def tablolari_kur():
    with baglan() as c:
        c.executescript("""
        create table if not exists isler (
            id text primary key, video text, durum text, ilerleme real, olusturma real,
            bitis real, sahne text, sonuc text, hata text
        );
        create table if not exists olaylar (
            is_id text, tur text, iz integer, sinif text, kare integer, zaman_sn real, goruntu text, ek text
        );
        create index if not exists olay_is on olaylar(is_id);
        """)


def is_guncelle(is_id, **alanlar):
    with kilit, baglan() as c:
        parca = ", ".join(f"{k} = ?" for k in alanlar)
        c.execute(f"update isler set {parca} where id = ?", (*alanlar.values(), is_id))


def isci():
    from ultralytics import YOLO

    while True:
        is_id, maks_kare = kuyruk.get()
        klasor = KLASOR / is_id
        try:
            with baglan() as c:
                r = c.execute("select video, sahne from isler where id = ?", (is_id,)).fetchone()
            sahne = json.loads(r["sahne"])
            is_guncelle(is_id, durum="isleniyor")
            # her iste yeni model, izleyicinin durumu onceki videodan tasinmasin
            model = YOLO(MODEL)

            def ilerleme(i, n):
                if n:
                    is_guncelle(is_id, ilerleme=round(min(1.0, i / n), 3))

            ozet = video_analiz(klasor / r["video"], sahne, model, klasor, IZLEYICI, IMGSZ,
                                maks_kare=maks_kare, ilerleme=ilerleme, cihaz=CIHAZ)
            with kilit, baglan() as c:
                for o in ozet["olaylar"]:
                    ek = {k: v for k, v in o.items() if k not in ("tur", "iz", "sinif", "kare", "zaman_sn", "goruntu")}
                    c.execute("insert into olaylar values (?,?,?,?,?,?,?,?)",
                              (is_id, o["tur"], o["iz"], o["sinif"], o["kare"], o["zaman_sn"], o.get("goruntu"), json.dumps(ek)))
            is_guncelle(is_id, durum="bitti", ilerleme=1.0, bitis=time.time(), sonuc=json.dumps(ozet, ensure_ascii=False))
        except Exception:
            is_guncelle(is_id, durum="hata", hata=traceback.format_exc()[-2000:])
        finally:
            kuyruk.task_done()


@app.on_event("startup")
def basla():
    tablolari_kur()
    with baglan() as c:
        c.execute("update isler set durum = 'hata', hata = 'sunucu yeniden basladi' where durum in ('sirada', 'isleniyor')")
    threading.Thread(target=isci, daemon=True).start()


@app.get("/saglik")
def saglik():
    return {"durum": "ok", "model": MODEL, "izleyici": IZLEYICI, "sirada": kuyruk.qsize()}


@app.post("/analizler")
async def analiz_baslat(video: UploadFile = File(...), sahne: str = Form("{}"), maks_kare: int = Form(0)):
    try:
        sahne_d = json.loads(sahne or "{}")
    except json.JSONDecodeError:
        raise HTTPException(400, "sahne gecerli bir JSON degil")
    if not isinstance(sahne_d, dict):
        raise HTTPException(400, "sahne bir JSON nesnesi olmali")
    uzanti = Path(video.filename or "video.mp4").suffix.lower() or ".mp4"
    if uzanti not in {".mp4", ".avi", ".mov", ".mkv"}:
        raise HTTPException(400, "desteklenmeyen video turu")
    is_id = uuid.uuid4().hex[:12]
    klasor = KLASOR / is_id
    klasor.mkdir(parents=True)
    ad = f"girdi{uzanti}"
    with open(klasor / ad, "wb") as f:
        shutil.copyfileobj(video.file, f)
    with kilit, baglan() as c:
        c.execute("insert into isler (id, video, durum, ilerleme, olusturma, sahne) values (?,?,?,?,?,?)",
                  (is_id, ad, "sirada", 0.0, time.time(), json.dumps(sahne_d)))
    kuyruk.put((is_id, maks_kare or None))
    return {"id": is_id, "durum": "sirada"}


def is_getir(is_id):
    with baglan() as c:
        r = c.execute("select * from isler where id = ?", (is_id,)).fetchone()
    if r is None:
        raise HTTPException(404, "analiz bulunamadi")
    return r


@app.get("/analizler")
def analizler():
    with baglan() as c:
        rows = c.execute("select id, durum, ilerleme, olusturma, bitis from isler order by olusturma desc").fetchall()
    return [dict(r) for r in rows]


@app.get("/analizler/{is_id}")
def analiz_durumu(is_id: str):
    r = is_getir(is_id)
    return {"id": r["id"], "durum": r["durum"], "ilerleme": r["ilerleme"], "hata": r["hata"]}


@app.get("/analizler/{is_id}/sonuc")
def analiz_sonucu(is_id: str):
    r = is_getir(is_id)
    if r["durum"] != "bitti":
        raise HTTPException(409, f"analiz henuz bitmedi: {r['durum']}")
    return json.loads(r["sonuc"])


@app.get("/analizler/{is_id}/olaylar")
def olaylar(is_id: str, tur: str | None = None):
    is_getir(is_id)
    sorgu = "select tur, iz, sinif, kare, zaman_sn, goruntu, ek from olaylar where is_id = ?"
    arg = [is_id]
    if tur:
        sorgu += " and tur = ?"
        arg.append(tur)
    with baglan() as c:
        rows = c.execute(sorgu + " order by kare", arg).fetchall()
    return [{**{k: r[k] for k in r.keys() if k != "ek"}, **json.loads(r["ek"] or "{}")} for r in rows]


@app.get("/analizler/{is_id}/video")
def video(is_id: str):
    is_getir(is_id)
    yol = KLASOR / is_id / "analiz.mp4"
    if not yol.exists():
        raise HTTPException(404, "video yok")
    return FileResponse(yol, media_type="video/mp4")


@app.get("/analizler/{is_id}/goruntu/{ad}")
def goruntu(is_id: str, ad: str):
    is_getir(is_id)
    yol = (KLASOR / is_id / "olaylar" / ad).resolve()
    if yol.parent != (KLASOR / is_id / "olaylar").resolve() or not yol.exists():
        raise HTTPException(404, "goruntu yok")
    return FileResponse(yol, media_type="image/jpeg")
