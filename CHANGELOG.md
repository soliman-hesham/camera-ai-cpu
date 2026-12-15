# Changelog

## 1.0.0 — 2026-12-15

First public release.

- Per-camera worker thread reading RTSP, HTTP or a local video file, with a reconnect loop.
- MOG2 motion gate so the detector only runs on frames that changed.
- YOLOX-nano person detection on CPU through ONNX Runtime, with NMS and box mapping.
- Centroid tracking, zone polygon counting and line in/out counting.
- SQLite event log with kind, person count, confidence, bounding boxes and a JPEG snapshot.
- FastAPI dashboard: live annotated view, status and fps, 24-hour summary, hourly chart, event grid
  with a kind filter, and a rule-based Arabic/English question box.
- Optional OpenAI-compatible endpoint for rewriting the summary sentence.
- Webhook and Telegram alert hooks, retention cleanup, `SHARD` for spreading cameras over processes.
- Bundled YOLOX-nano model and OpenCV pedestrian test video so the demo runs without a camera.
