FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg g++ libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY numeric-rigidlink/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt 'viser>=1.1,<2'
WORKDIR /repo/numeric-rigidlink
ENTRYPOINT ["python", "-Bu", "run.py", "--interactive"]
