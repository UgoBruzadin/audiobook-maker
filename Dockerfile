# Audiobook Maker web app. GPU optional: run with --gpus all (NVIDIA Container Toolkit) to use CUDA.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg espeak-ng \
    && rm -rf /var/lib/apt/lists/*

ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
WORKDIR /app

# CUDA 12.6 wheels also run on CPU. For a smaller CPU-only image: --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu126
RUN pip install torch --index-url ${TORCH_INDEX}

COPY pyproject.toml README.md ./
COPY src ./src
# EXTRAS=app,xtts adds XTTS v2 (voice cloning; its model license is non-commercial)
ARG EXTRAS=app
RUN pip install ".[${EXTRAS}]" \
    && python -m spacy download en_core_web_sm \
    && python -m nltk.downloader -d /usr/share/nltk_data punkt_tab

ENV DATA_DIR=/data HF_HOME=/data/hf HOST=0.0.0.0 PORT=7860 COQUI_TOS_AGREED=1
VOLUME /data
EXPOSE 7860
CMD ["audiobook-maker-app"]
