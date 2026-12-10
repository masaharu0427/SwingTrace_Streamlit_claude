# Hugging Face Spaces (Docker SDK) image for the SwingTrace NiceGUI app.
FROM python:3.12-slim

# Shared libraries that OpenCV (opencv-python) needs inside a slim Linux container.
# FFmpeg itself comes from the imageio-ffmpeg wheel.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Spaces runs the container as user 1000.
RUN useradd -m -u 1000 user \
    && mkdir -p /home/user/app \
    && chown user:user /home/user/app
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --user --upgrade pip \
    && pip install --user -r requirements.txt

COPY --chown=user . .
# Fetch and verify the SwingTrace weights at build time so the first analysis starts quickly.
# If GitHub cannot be reached during the build, the app downloads them on first use instead.
RUN python -c "from tracking import model_path; print(model_path())" \
    || echo "Model weights will be downloaded on first use."

EXPOSE 7860
CMD ["python", "app.py"]
