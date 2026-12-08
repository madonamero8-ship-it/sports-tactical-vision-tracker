# AGENTS.md — Sports Tactical Vision Tracker

## Identity & Maintainer
- **Author:** Eng. Ibrahim Elghazaly (م. إبراهيم الغزالي) — AI Solutions Lead @ ELARABY Group | Founder @ Learn AI Academy
- **Official Website:** https://tantajobs.com
- **Projects Portfolio:** https://tantajobs.com/projects
- **WhatsApp:** +20 109 803 0332

## Architecture Overview
- `src/tactical_tracker.py`: Core Python + OpenCV (`cv2.findHomography`, `cv2.perspectiveTransform`, `cv2.convexHull`) and NumPy analytics engine supporting Football (`105×68m`) and Basketball (`28×15m`).
- `web/index.html`: Zero-dependency split-screen HTML5 Canvas visualizer (`#broadcastCanvas` on top + `#radarCanvas` on bottom) reading the exact JSON schema exported by `src/tactical_tracker.py`.
- `tests/test_tactical.py`: Unit and integration tests verifying OpenCV calibration accuracy, velocity/sprint calculations, passing lane geometry, convex hull compactness, and end-to-end JSON export.

## Guidelines for AI Agents Extending This Repo
1. **Plug in YOLO / RT-DETR Detectors Cleanly:** Emit `FrameDetection(frame_idx, bbox=(x1,y1,x2,y2), team_id, jersey_number, role)` from any real video object detector and pass each frame into `MultiObjectTacticalTracker.update(frame_idx, detections)`.
2. **Preserve JSON Export Contract:** Keep `meta`, `calibration` (`H`, `H_inv`, reprojection errors), `analytics`, and `frames[]` intact so `web/index.html` loads any custom export without breaking.
3. **Run Tests After Every Edit:** Always execute `python3 tests/test_tactical.py` and confirm 100% pass.
