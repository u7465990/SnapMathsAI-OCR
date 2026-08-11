FROM python:3.10-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1 libgomp1 curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000
ENV OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
CMD ["sh","-c","uvicorn ocr_service:app --host 0.0.0.0 --port ${PORT:-8000} --workers ${WORKERS:-1}"]