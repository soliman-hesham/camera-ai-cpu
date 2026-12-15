FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install --no-cache-dir opencv-python-headless==4.10.0.84 onnxruntime==1.19.2 fastapi==0.115.0 uvicorn==0.30.6 requests==2.32.3
COPY . .
ENV CONFIG=config.json
# Public demo: the login screen is disabled so a visitor lands straight on the dashboard.
# The packaged version keeps HTTP basic auth on (config.json -> auth).
ENV DASH_AUTH=off
EXPOSE 7860
CMD ["sh","-c","python -m uvicorn main:app --host 0.0.0.0 --port ${PORT:-7860}"]
