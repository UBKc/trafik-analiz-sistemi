FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /uygulama

# gpu olmayan makinede de calissin diye torch'un cpu surumu
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

COPY trafik trafik
COPY api api
COPY pano pano
COPY sahneler sahneler

# coco agirligini imaja koyuyorum, ilk istekte indirmeye calismasin
RUN python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"

ENV TRAFIK_KLASOR=/veri YOLO_CONFIG_DIR=/tmp/ultralytics
EXPOSE 8000 8501
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
