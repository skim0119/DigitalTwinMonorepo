FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg g++ libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY numeric-rigidlink/requirements.txt /tmp/requirements.txt
COPY control_core /tmp/control_core
RUN pip install --no-cache-dir -r /tmp/requirements.txt 'viser>=1.1,<2' /tmp/control_core \
    && rm -rf /tmp/control_core
ENV PYTHONPATH=/repo/numeric-rigidlink:/repo/experiment-runner:/repo/debug-board:/repo/debug:/repo/digital-twin
WORKDIR /repo/numeric-rigidlink
ENTRYPOINT ["python", "-Bu", "-m", "twin"]
