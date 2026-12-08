# Sports Tactical Vision Tracker (OpenCV Homography + 2D Radar) ⚽🏀📊

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-OpenCV%20%2B%20NumPy-3776AB.svg)](src/tactical_tracker.py)
[![Split-Screen Visualizer](https://img.shields.io/badge/HTML5%20Canvas-Broadcast%20%2B%202D%20Radar-06B6D4.svg)](web/index.html)
[![Tests Passing](https://img.shields.io/badge/Tests-Unittest%20Verified-10B981.svg)](tests/test_tactical.py)

**Real-time Football & Basketball Tactical Vision Analytics Engine** built with **Python + OpenCV RANSAC Homography (`cv2.findHomography` / `cv2.perspectiveTransform` / `cv2.convexHull`)** and an interactive **Split-Screen HTML5 Canvas Visualizer** combining perspective broadcast tracking boxes on top with a synchronized 2D metric tactical minimap radar on the bottom.

<div dir="rtl">

> **محرك تحليل وتتبع تكتيكي رياضي بالرؤية الحاسوبية (لكرة القدم وكرة السلة)** — يستخدم **OpenCV Homography** لتحويل إحداثيات كاميرا البث التلفزيوني إلى إحداثيات مترية حقيقية على الملعب، مع حساب **سرعة اللاعبين ومسافة الانطلاق (Sprint Distance)** و**نسبة الاستحواذ وتوزيع المناطق الـ 9** و**مسارات التمرير المفتوحة والمغلقة (Passing Lanes)** و**مساحة التماسك التكتيكي للفريق (`Convex Hull`)**، إلى جانب **واجهة عرض HTML5 Canvas تفاعلية مقسّمة** (كاميرا البث وصناديق التتبع بالأعلى + الرادار التكتيكي ثنائي الأبعاد المتزامن بالأسفل).

</div>

---

## ✨ Core Engineering Capabilities / القدرات التقنية الأساسية

| Module | What It Computes |
| :--- | :--- |
| **OpenCV RANSAC Homography (`HomographyCalibrator`)** | Projects broadcast camera player foot-points `(cx, y2)` into real-world metric coordinates (`105×68m` FIFA Football or `28×15m` FIBA Basketball) and verifies exact world (m) and pixel (px) reprojection error. |
| **Multi-Object Trajectory Tracker (`MultiObjectTacticalTracker`)** | Associates players & ball across frames with jersey + Euclidean metric gating, smooths velocities, tracks total distance (`m`), high-speed sprint distance (`≥ 19.8 km/h` football / `≥ 16.2 km/h` basketball), sprint episodes, and peak speed (`km/h`). |
| **9-Zone Possession & Spatial Control** | Splits the pitch/court into 3 longitudinal thirds × 3 lateral channels, attributes live ball possession, logs completed teammate passes, and outputs team possession percentages & ball-zone distributions. |
| **Passing Lane Geometry (`analyze_passing_lanes`)** | Evaluates perpendicular defender clearance against distance-adjusted interception corridors, scores lane openness (`0–100%`), identifies blocking defenders, and counts **line-breaking passes (`+N` bypassed defenders)**. |
| **Team Compactness (`cv2.convexHull`)** | Computes live team tactical shape polygon, compactness area (`m²`), centroid, tactical width, and tactical length for both teams on every frame. |
| **Split-Screen HTML5 Canvas Visualizer (`web/index.html`)** | Zero-build interactive visualizer with Broadcast Camera Tracking Boxes (Top) + Synchronized 2D Tactical Radar (Bottom), Football/Basketball presets, layer toggles, scrubber, speed control, and custom JSON upload. |

---

## 🚀 Quickstart / التشغيل السريع

```bash
git clone https://github.com/madonamero8-ship-it/sports-tactical-vision-tracker.git
cd sports-tactical-vision-tracker

# Install Python dependencies (OpenCV + NumPy)
pip install -r requirements.txt

# 1. Run full OpenCV homography, velocity, passing lane & pipeline tests
python3 tests/test_tactical.py

# 2. Generate fresh Football or Basketball tactical telemetry JSON
python3 -m src.tactical_tracker --sport football --frames 110 --fps 15 --output web/data/demo_football_tactical.json
python3 -m src.tactical_tracker --sport basketball --frames 110 --fps 15 --output web/data/demo_basketball_tactical.json

# 3. Launch the interactive Split-Screen Broadcast + 2D Radar Visualizer
python3 -m http.server 8080 --directory web
# Open http://localhost:8080 (or open web/index.html directly in your browser!)
```

---

## 📁 Project Structure

```text
sports-tactical-vision-tracker/
├── src/
│   ├── __init__.py
│   └── tactical_tracker.py          # OpenCV homography, tracking, passing lanes, compactness & CLI
├── web/
│   ├── index.html                   # Split-screen Broadcast + 2D Tactical Radar HTML5 Canvas app
│   └── data/
│       ├── demo_football_tactical.json
│       ├── demo_basketball_tactical.json
│       └── demo_bundle.js           # Offline zero-CORS bundle for instant browser preview
├── tests/
│   └── test_tactical.py             # Analytical & integration unittest suite
├── AGENTS.md                        # Instructions for AI coding & computer vision agents
├── requirements.txt
├── LICENSE                          # MIT
└── README.md
```

---

## 👤 Author & Learn AI Academy | المؤلف وأكاديمية تعلم الذكاء الاصطناعي

- **Author:** **Eng. Ibrahim Elghazaly (م. إبراهيم الغزالي)** — AI Solutions Lead @ ELARABY Group | Founder @ Learn AI Academy
- 🌐 **Official Website:** [https://tantajobs.com](https://tantajobs.com)
- 🧩 **Projects Portfolio:** [https://tantajobs.com/projects](https://tantajobs.com/projects)
- 💬 **WhatsApp:** [+20 109 803 0332](https://wa.me/201098030332)
- 📄 **License:** MIT ([LICENSE](LICENSE))
