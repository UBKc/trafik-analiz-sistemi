import argparse
import time

import requests
from playwright.sync_api import sync_playwright


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adres", default="http://localhost:8501")
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--video", default="ornek/ornek.mp4")
    ap.add_argument("--sahne", default="ornek")
    ap.add_argument("--sahne_dosyasi", default="", help="hazir sahne yerine bu json'u yaziyorum")
    ap.add_argument("--maks_kare", default="0")
    ap.add_argument("--cikti", default="sonuclar/pano.jpg")
    a = ap.parse_args()

    onceki = {i["id"] for i in requests.get(f"{a.api}/analizler", timeout=30).json()}
    with sync_playwright() as p:
        tarayici = p.chromium.launch()
        sayfa = tarayici.new_page(viewport={"width": 1400, "height": 900}, device_scale_factor=2)
        sayfa.goto(a.adres)
        sayfa.wait_for_selector("text=Yeni analiz", timeout=60000)
        sayfa.set_input_files("input[type=file]", a.video)
        sayfa.wait_for_timeout(1500)
        sayfa.locator("[data-testid=stSelectbox]").first.click()
        sayfa.get_by_role("option", name=a.sahne, exact=True).click()
        sayfa.wait_for_timeout(500)
        if a.sahne_dosyasi:
            alan = sayfa.locator("[data-testid=stTextArea] textarea")
            alan.fill(open(a.sahne_dosyasi, encoding="utf-8").read())
            alan.press("Control+Enter")
            sayfa.wait_for_timeout(1000)
        kutu = sayfa.locator("[data-testid=stNumberInput] input")
        kutu.fill(a.maks_kare)
        kutu.press("Enter")
        sayfa.wait_for_timeout(1000)
        sayfa.get_by_role("button", name="Analiz et").click()
        t0 = time.time()
        # yeni isin bitmesini api'den bekliyorum, sayfa o sirada eski sonucu gosterebiliyor
        while True:
            yeni = [i for i in requests.get(f"{a.api}/analizler", timeout=30).json() if i["id"] not in onceki]
            if yeni and yeni[0]["durum"] in ("bitti", "hata"):
                break
            time.sleep(2)
        print("analiz", yeni[0]["id"], yeni[0]["durum"], round(time.time() - t0, 1), "sn")
        sayfa.get_by_text("bitti", exact=True).wait_for(timeout=120000)
        sayfa.wait_for_selector("video", timeout=60000)
        sayfa.wait_for_timeout(4000)
        yukseklik = sayfa.evaluate("document.querySelector('[data-testid=stMainBlockContainer]').scrollHeight")
        sayfa.set_viewport_size({"width": 1400, "height": int(yukseklik) + 40})
        sayfa.wait_for_timeout(2500)
        # uzun sayfada png cok buyuk oluyor, jpg verilirse kaliteyi biraz dusuruyorum
        ek = {"quality": 85} if a.cikti.lower().endswith(".jpg") else {}
        sayfa.screenshot(path=a.cikti, **ek)
        tarayici.close()


if __name__ == "__main__":
    main()
