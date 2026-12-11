from collections import defaultdict, deque

import cv2
import numpy as np


class HizOlcer:
    def __init__(self, goruntu_noktalari, dunya_noktalari, fps, pencere_sn=0.6, en_az_sn=0.4, bolge=None):
        g = np.float32(goruntu_noktalari)
        d = np.float32(dunya_noktalari)
        self.H, _ = cv2.findHomography(g, d)
        # olcum bolgesi verilmezse kalibrasyon dortgeninin kendisi
        self.bolge = (np.float32(bolge) if bolge is not None else g).reshape(-1, 1, 2)
        self.fps = fps
        self.pencere = max(2, int(round(pencere_sn * fps)))
        self.en_az = max(2, int(round(en_az_sn * fps)))
        self.gecmis = defaultdict(lambda: deque(maxlen=self.pencere + 1))
        self.olcumler = defaultdict(list)

    def dunyaya(self, noktalar):
        p = np.float32(noktalar).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(p, self.H).reshape(-1, 2)

    def bolgede(self, nokta):
        # kalibrasyon dortgeninin disinda olcek hatasi hizla buyuyor, orayi olcmuyorum
        return cv2.pointPolygonTest(self.bolge, (float(nokta[0]), float(nokta[1])), False) >= 0

    def guncelle(self, iz_id, nokta, kare_no):
        if not self.bolgede(nokta):
            return None
        xy = self.dunyaya([nokta])[0]
        g = self.gecmis[iz_id]
        if g and kare_no - g[-1][0] > self.pencere:
            g.clear()
        g.append((kare_no, xy[0], xy[1]))
        if len(g) < 2 or g[-1][0] - g[0][0] < self.en_az:
            return None
        k = np.array([s[0] for s in g], dtype=np.float64) / self.fps
        x = np.array([s[1] for s in g])
        y = np.array([s[2] for s in g])
        # uc noktalar yerine dogru uydurma, kutu titremesine daha az duyarli
        vx = np.polyfit(k, x, 1)[0]
        vy = np.polyfit(k, y, 1)[0]
        kmh = float(np.hypot(vx, vy) * 3.6)
        self.olcumler[iz_id].append(kmh)
        return kmh

    def iz_hizi(self, iz_id, en_az_olcum=5):
        o = self.olcumler.get(iz_id, [])
        if len(o) < en_az_olcum:
            return None
        return float(np.median(o))
