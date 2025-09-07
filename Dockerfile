# syntax=docker/dockerfile:1
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# تسرکت + دیپندنسی‌های لازم برای اوپن‌سی‌وی
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr tesseract-ocr-eng tesseract-ocr-fas \
    libglib2.0-0 libgl1 ca-certificates && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# اگر می‌خوای از requirements.txt خودت استفاده کنی، مطمئن شو Flask داخلشه
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
 && pip install --no-cache-dir gunicorn

# کد اپ
COPY app.py ./app.py

EXPOSE 8000

# چون فایل اسمش app.py هست و داخلش app = Flask(__name__) داریم:
CMD ["gunicorn", "-b", "0.0.0.0:8000", "--workers", "2", "--threads", "4", "app:app"]