FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 GRECCAR_DATA_DIR=/data
WORKDIR /code
COPY requirements.txt .
# RECTA-SEG requires CPU PyTorch + MONAI. The first Docker build is larger/longer.
COPY requirements-vision.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch==2.6.0' && \
    pip install --no-cache-dir -r requirements-vision.txt
RUN pip install --no-cache-dir -r requirements.txt && useradd -u 10001 -m greccar && mkdir -p /data && chown greccar:greccar /data
COPY app ./app
COPY library_images ./library_images
USER greccar
EXPOSE 8000
HEALTHCHECK --interval=20s --timeout=4s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')"
CMD ["uvicorn","app.main:app","--host","0.0.0.0","--port","8000","--workers","1","--proxy-headers","--forwarded-allow-ips","*"]
