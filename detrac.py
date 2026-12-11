import xml.etree.ElementTree as ET
from pathlib import Path

SINIFLAR = ["car", "bus", "van", "others"]


def xml_oku(yol):
    kok = ET.parse(yol).getroot()
    nit = kok.find("sequence_attribute")
    sonuc = {
        "ad": kok.get("name"),
        "hava": nit.get("sence_weather") if nit is not None else None,
        "kamera": nit.get("camera_state") if nit is not None else None,
        "ignore": [],
        "kareler": {},
    }
    ign = kok.find("ignored_region")
    if ign is not None:
        for b in ign.findall("box"):
            sonuc["ignore"].append(tuple(float(b.get(k)) for k in ("left", "top", "width", "height")))
    for kare in kok.findall("frame"):
        no = int(kare.get("num"))
        liste = []
        tl = kare.find("target_list")
        if tl is not None:
            for t in tl.findall("target"):
                b = t.find("box")
                a = t.find("attribute")
                kutu = tuple(float(b.get(k)) for k in ("left", "top", "width", "height"))
                liste.append({
                    "id": int(t.get("id")),
                    "kutu": kutu,
                    "tip": a.get("vehicle_type"),
                    "kesilme": float(a.get("truncation_ratio", 0)),
                })
        sonuc["kareler"][no] = liste
    return sonuc


def ignore_icinde(x, y, ignore):
    for l, t, w, h in ignore:
        if l <= x <= l + w and t <= y <= t + h:
            return True
    return False


def xml_listesi(klasor):
    return sorted(Path(klasor).glob("MVI_*.xml"))
