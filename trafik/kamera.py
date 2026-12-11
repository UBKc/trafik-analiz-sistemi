import cv2
import numpy as np


class KameraKaymasi:
    # elde ya da direkte titreyen kamerada noktalari ilk kareye gore duzeltiyorum,
    # yoksa sabit homografi ve cizgiler kayiyor
    def __init__(self, olcek=0.5):
        self.olcek = olcek
        self.referans = None
        self.pencere = None
        self.kayma = (0.0, 0.0)

    def _hazirla(self, kare):
        g = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, None, fx=self.olcek, fy=self.olcek, interpolation=cv2.INTER_AREA)
        return np.float32(g)

    def guncelle(self, kare):
        g = self._hazirla(kare)
        if self.referans is None:
            self.referans = g
            self.pencere = cv2.createHanningWindow(g.shape[::-1], cv2.CV_32F)
            return self.kayma
        (dx, dy), guven = cv2.phaseCorrelate(self.referans, g, self.pencere)
        if guven > 0.05:
            self.kayma = (dx / self.olcek, dy / self.olcek)
        return self.kayma

    def duzelt(self, nokta):
        return (nokta[0] - self.kayma[0], nokta[1] - self.kayma[1])
