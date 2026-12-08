"""Automated unit & integration tests for sports-tactical-vision-tracker.

Verifies:
1. OpenCV RANSAC homography round-trip calibration accuracy (< 0.05m & < 0.1px).
2. Deterministic velocity, cumulative distance, and high-speed sprint distance
   math on known synthetic linear trajectories.
3. Passing lane geometry (unobstructed lane -> open > 0.8; defender standing on
   passing vector -> blocked < 0.2; line-breaking defender count accuracy).
4. Team compactness convex hull computation via cv2.convexHull.
5. End-to-end Football & Basketball pipelines export valid telemetry schemas
   with possession summing to 100.0%.
6. Split-screen HTML5 Canvas visualizer exists with dual broadcast + radar canvases.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tactical_tracker import (
    BASKETBALL_CONFIG,
    FOOTBALL_CONFIG,
    FrameDetection,
    HomographyCalibrator,
    MultiObjectTacticalTracker,
    analyze_passing_lanes,
    build_default_calibrator,
    classify_tactical_zone,
    compute_team_shape,
    generate_demo_match_telemetry,
)


class TestSportsTacticalVisionTracker(unittest.TestCase):
    """Comprehensive tests for OpenCV homography & tactical analytics."""

    def test_homography_roundtrip_accuracy(self) -> None:
        for sport in ("football", "basketball"):
            with self.subTest(sport=sport):
                calibrator = build_default_calibrator(sport)
                self.assertLess(calibrator.world_reproj_error_m, 0.05)
                self.assertLess(calibrator.pixel_reproj_error_px, 0.1)

                # Test interior points round-trip world -> image -> world
                test_world = np.array([[10.0, 8.0], [20.0, 12.0], [15.0, 5.0]], dtype=np.float64)
                img_pts = calibrator.world_to_image(test_world)
                recovered = calibrator.image_to_world(img_pts)
                max_err = float(np.max(np.linalg.norm(recovered - test_world, axis=1)))
                self.assertLess(max_err, 1e-4)

    def test_homography_requires_four_points(self) -> None:
        with self.assertRaises(ValueError):
            HomographyCalibrator(
                np.array([[0, 0], [100, 0], [100, 100]]),
                np.array([[0, 0], [10, 0], [10, 10]]),
            )

    def test_known_velocity_and_sprint_distance(self) -> None:
        calibrator = build_default_calibrator("football")
        fps = 10.0
        tracker = MultiObjectTacticalTracker(
            calibrator=calibrator,
            config=FOOTBALL_CONFIG,
            fps=fps,
            velocity_alpha=1.0,  # disable smoothing for exact analytical check
        )

        # Player sprints at exact 7.0 m/s (> 5.5 m/s sprint threshold) for 2.0 seconds (21 frames)
        speed_mps = 7.0
        for f in range(21):
            wx = 20.0 + speed_mps * (f / fps)
            wy = 34.0
            px, py = calibrator.world_to_image([(wx, wy)])[0]
            det = FrameDetection(
                frame_idx=f,
                bbox=(px - 15.0, py - 60.0, px + 15.0, py),
                team_id="A",
                jersey_number=7,
            )
            tracker.update(f, [det])

        summary = tracker.export_summary()
        metrics = summary["analytics"]["player_metrics"][0]
        self.assertAlmostEqual(metrics["total_distance_m"], 14.0, delta=0.15)
        self.assertAlmostEqual(metrics["sprint_distance_m"], 14.0, delta=0.15)
        self.assertAlmostEqual(metrics["peak_speed_mps"], 7.0, delta=0.1)
        self.assertAlmostEqual(metrics["peak_speed_kmh"], 25.2, delta=0.4)
        self.assertEqual(metrics["sprint_episodes"], 1)

    def test_passing_lane_open_vs_blocked_and_line_breaking(self) -> None:
        carrier = {"track_id": 1, "jersey_number": 8, "world_x": 40.0, "world_y": 34.0}
        mate_open = {"track_id": 2, "jersey_number": 7, "world_x": 65.0, "world_y": 54.0}
        mate_blocked = {"track_id": 3, "jersey_number": 9, "world_x": 65.0, "world_y": 34.0}
        # Defender standing directly between carrier (40,34) and mate_blocked (65,34)
        defender = {"track_id": 10, "jersey_number": 5, "world_x": 52.0, "world_y": 34.2}

        lanes = analyze_passing_lanes(
            carrier=carrier,
            teammates=[mate_open, mate_blocked],
            opponents=[defender],
            config=FOOTBALL_CONFIG,
            attacking_direction=1.0,
        )
        by_target = {lane.to_track_id: lane for lane in lanes}

        self.assertTrue(by_target[2].is_open)
        self.assertGreater(by_target[2].openness_score, 0.85)
        self.assertEqual(by_target[2].lines_broken, 1)

        self.assertFalse(by_target[3].is_open)
        self.assertLess(by_target[3].openness_score, 0.2)
        self.assertEqual(by_target[3].blocking_defender_id, 10)

    def test_tactical_zone_classification_and_convex_hull(self) -> None:
        self.assertEqual(classify_tactical_zone(10.0, 5.0, FOOTBALL_CONFIG), "defensive_third:left_wing")
        self.assertEqual(classify_tactical_zone(52.5, 34.0, FOOTBALL_CONFIG), "middle_third:central_corridor")
        self.assertEqual(classify_tactical_zone(95.0, 62.0, FOOTBALL_CONFIG), "attacking_third:right_wing")

        # 10m x 10m square -> exact convex hull area = 100.0 m^2
        square_players = [
            {"world_x": 10.0, "world_y": 10.0},
            {"world_x": 20.0, "world_y": 10.0},
            {"world_x": 20.0, "world_y": 20.0},
            {"world_x": 10.0, "world_y": 20.0},
        ]
        shape = compute_team_shape(square_players)
        self.assertAlmostEqual(shape["compactness_area_m2"], 100.0, delta=0.1)
        self.assertEqual(shape["centroid"], [15.0, 15.0])

    def test_end_to_end_football_and_basketball_pipelines(self) -> None:
        for sport in ("football", "basketball"):
            with self.subTest(sport=sport):
                telemetry = generate_demo_match_telemetry(sport=sport, num_frames=90, fps=15.0)
                self.assertEqual(telemetry["meta"]["sport"], sport)
                self.assertEqual(len(telemetry["frames"]), 90)
                poss = telemetry["analytics"]["possession_pct"]
                self.assertAlmostEqual(poss["A"] + poss["B"], 100.0, delta=0.1)
                self.assertGreater(len(telemetry["analytics"]["player_metrics"]), 8)
                self.assertGreaterEqual(telemetry["analytics"]["completed_pass_count"], 1)
                self.assertIsNotNone(telemetry["analytics"]["top_sprinter"])

    def test_web_visualizer_and_exported_datasets_present(self) -> None:
        html_path = ROOT / "web" / "index.html"
        self.assertTrue(html_path.exists())
        html = html_path.read_text(encoding="utf-8")
        self.assertIn('id="broadcastCanvas"', html)
        self.assertIn('id="radarCanvas"', html)

        for filename in ("demo_football_tactical.json", "demo_basketball_tactical.json"):
            json_path = ROOT / "web" / "data" / filename
            self.assertTrue(json_path.exists(), f"Missing exported dataset: {filename}")
            parsed = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertIn("calibration", parsed)
            self.assertIn("analytics", parsed)
            self.assertIn("frames", parsed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
