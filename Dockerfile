FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY device_core /app/device_core
COPY iot50 /app/iot50
COPY unified /app/unified
COPY dashboard /app/dashboard
COPY scripts /app/scripts

ENV PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1
EXPOSE 8000

CMD ["python", "-m", "iot50.container_worker"]
