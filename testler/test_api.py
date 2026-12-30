import asyncio
import io
import sys
from pathlib import Path

import pytest
from fastapi import HTTPException, UploadFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.mark.parametrize("sahne", ["[1]", "5", "null", "{bozuk"])
def test_sahne_json_nesnesi_olmali(sahne, tmp_path, monkeypatch):
    # api import edilirken calisma klasorunu aciyor, repoya acmasin
    monkeypatch.setenv("TRAFIK_KLASOR", str(tmp_path))
    from api.main import analiz_baslat

    video = UploadFile(io.BytesIO(b""), filename="a.mp4")
    with pytest.raises(HTTPException) as h:
        asyncio.run(analiz_baslat(video, sahne, 0))
    assert h.value.status_code == 400
