FROM python:3.11-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg g++ libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY numeric-rigidlink/requirements.txt /tmp/requirements.txt
COPY control_core /tmp/control_core
RUN pip install --no-cache-dir -r /tmp/requirements.txt 'viser==1.1.1' /tmp/control_core \
    && rm -rf /tmp/control_core

# Build the matching Viser client with WebXR. Keep Node out of the runtime.
FROM node:24-bookworm AS viewer
WORKDIR /viser/client
COPY --from=runtime /usr/local/lib/python3.11/site-packages/viser/client/ ./
COPY --from=runtime /usr/local/lib/python3.11/site-packages/viser/_assets/ ../_assets/
RUN npm ci --no-audit --no-fund
COPY digital-twin/webxr/Immersion.tsx src/
COPY digital-twin/webxr/viser.patch /tmp/viser.patch
RUN patch -p0 --fuzz=0 < /tmp/viser.patch && npm run build

FROM runtime
COPY --from=viewer /viser/client/build/index.html /usr/local/lib/python3.11/site-packages/viser/client/build/
ENV PYTHONPATH=/repo/numeric-rigidlink:/repo/experiment-runner:/repo/debug-board:/repo/debug:/repo/digital-twin
WORKDIR /repo/numeric-rigidlink
ENTRYPOINT ["python", "-Bu", "-m", "twin"]
