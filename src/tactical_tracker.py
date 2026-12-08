"""Real-time Sports Tactical Vision Tracker with OpenCV Homography & 2D Analytics.

Transforms broadcast camera bounding-box detections (football/soccer or
basketball) into metric 2D pitch/court coordinates via OpenCV RANSAC homography,
tracks multi-object player trajectories, and computes:
  - Instantaneous & peak player velocities (m/s & km/h)
  - Total distance covered & high-speed sprint distance (m)
  - Team ball possession percentages & 9-zone spatial occupation heatmaps
  - Open passing lanes, interception clearance & line-breaking pass metrics
  - Team compactness convex hull area (`cv2.convexHull`), width, length & centroid
  - Synchronized JSON export for split-screen broadcast + 2D radar visualization

Author: Eng. Ibrahim Elghazaly (م. إبراهيم الغزالي)
        AI Solutions Lead @ ELARABY Group | Founder @ Learn AI Academy
        https://tantajobs.com | https://tantajobs.com/projects
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class SportConfig:
    """Metric geometry and tactical thresholds for a supported sport."""

    name: str
    length_m: float
    width_m: float
    sprint_speed_mps: float
    high_intensity_mps: float
    pass_corridor_radius_m: float
    possession_radius_m: float
    max_match_distance_m: float
    frame_width: int = 1280
    frame_height: int = 720
    team_a_name: str = "Home (Cyan)"
    team_b_name: str = "Away (Amber)"
    team_a_color: str = "#06B6D4"
    team_b_color: str = "#F59E0B"


FOOTBALL_CONFIG = SportConfig(
    name="football",
    length_m=105.0,
    width_m=68.0,
    sprint_speed_mps=5.5,  # 19.8 km/h
    high_intensity_mps=4.0,
    pass_corridor_radius_m=2.2,
    possession_radius_m=5.0,
    max_match_distance_m=3.5,
    team_a_name="Al-Ahly Tactical XI",
    team_b_name="Riyadh Press XI",
)

BASKETBALL_CONFIG = SportConfig(
    name="basketball",
    length_m=28.0,
    width_m=15.0,
    sprint_speed_mps=4.5,  # 16.2 km/h
    high_intensity_mps=3.2,
    pass_corridor_radius_m=1.1,
    possession_radius_m=2.4,
    max_match_distance_m=2.5,
    team_a_name="Cairo Falcons",
    team_b_name="Dubai Thunder",
)

SPORT_CONFIGS: dict[str, SportConfig] = {
    "football": FOOTBALL_CONFIG,
    "basketball": BASKETBALL_CONFIG,
}

LONGITUDINAL_ZONES = ("defensive_third", "middle_third", "attacking_third")
LATERAL_CHANNELS = ("left_wing", "central_corridor", "right_wing")


@dataclass
class FrameDetection:
    """Single object detection in broadcast camera pixel space."""

    frame_idx: int
    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2)
    team_id: str  # "A", "B", or "BALL"
    jersey_number: int | None = None
    role: str = "player"  # "player" or "ball"
    confidence: float = 0.95

    @property
    def foot_point(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        if self.role == "ball":
            return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        return ((x1 + x2) / 2.0, y2)


@dataclass
class PassingLane:
    """Geometric passing lane evaluation from ball-carrier to a teammate."""

    from_track_id: int
    to_track_id: int
    from_jersey: int | None
    to_jersey: int | None
    distance_m: float
    min_defender_clearance_m: float
    openness_score: float
    is_open: bool
    lines_broken: int
    blocking_defender_id: int | None
    start_world: tuple[float, float]
    end_world: tuple[float, float]


@dataclass
class TrackState:
    """Internal state for one active tracked player or ball."""

    track_id: int
    team_id: str
    jersey_number: int | None
    role: str
    last_frame_idx: int
    last_world: tuple[float, float]
    smooth_vx: float = 0.0
    smooth_vy: float = 0.0
    total_distance_m: float = 0.0
    sprint_distance_m: float = 0.0
    high_intensity_distance_m: float = 0.0
    peak_speed_mps: float = 0.0
    speed_samples_mps: list[float] = field(default_factory=list)
    sprint_episodes: int = 0
    in_sprint: bool = False
    trail: list[list[float]] = field(default_factory=list)


class HomographyCalibrator:
    """OpenCV RANSAC projective homography mapper between broadcast pixels and meters."""

    def __init__(
        self,
        image_points: np.ndarray,
        world_points: np.ndarray,
        ransac_threshold: float = 3.0,
    ) -> None:
        img_pts = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
        wld_pts = np.asarray(world_points, dtype=np.float64).reshape(-1, 2)

        if len(img_pts) < 4 or len(img_pts) != len(wld_pts):
            raise ValueError("Homography calibration requires >= 4 matched (image, world) pairs.")

        h_mat, inliers = cv2.findHomography(
            img_pts,
            wld_pts,
            method=cv2.RANSAC,
            ransacReprojThreshold=ransac_threshold,
        )
        if h_mat is None:
            raise RuntimeError("cv2.findHomography failed to estimate a valid projection matrix.")

        self.image_points = img_pts
        self.world_points = wld_pts
        self.H: np.ndarray = h_mat
        self.H_inv: np.ndarray = np.linalg.inv(h_mat)
        self.inlier_count: int = int(inliers.sum()) if inliers is not None else len(img_pts)

        # Compute quantitative reprojection quality in both world meters and camera pixels
        proj_world = self.image_to_world(img_pts)
        self.world_reproj_error_m: float = float(
            np.mean(np.linalg.norm(proj_world - wld_pts, axis=1))
        )
        proj_img = self.world_to_image(wld_pts)
        self.pixel_reproj_error_px: float = float(
            np.mean(np.linalg.norm(proj_img - img_pts, axis=1))
        )

    def image_to_world(self, points: np.ndarray | list[tuple[float, float]]) -> np.ndarray:
        """Project pixel points (Nx2) into metric pitch/court coordinates (Nx2)."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
        transformed = cv2.perspectiveTransform(pts, self.H)
        return transformed.reshape(-1, 2)

    def world_to_image(self, points: np.ndarray | list[tuple[float, float]]) -> np.ndarray:
        """Project metric pitch/court points (Nx2) back into camera pixel space (Nx2)."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
        transformed = cv2.perspectiveTransform(pts, self.H_inv)
        return transformed.reshape(-1, 2)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "H": [[round(float(v), 6) for v in row] for row in self.H.tolist()],
            "H_inv": [[round(float(v), 6) for v in row] for row in self.H_inv.tolist()],
            "calibration_points_count": len(self.image_points),
            "ransac_inliers": self.inlier_count,
            "world_reproj_error_m": round(self.world_reproj_error_m, 4),
            "pixel_reproj_error_px": round(self.pixel_reproj_error_px, 4),
            "image_keypoints": [[round(float(x), 2), round(float(y), 2)] for x, y in self.image_points],
            "world_keypoints": [[round(float(x), 2), round(float(y), 2)] for x, y in self.world_points],
        }


def build_default_calibrator(sport: str = "football") -> HomographyCalibrator:
    """Build a realistic broadcast sideline camera homography for football or basketball."""
    if sport not in SPORT_CONFIGS:
        raise ValueError(f"Unsupported sport '{sport}'. Choose from {list(SPORT_CONFIGS)}.")

    cfg = SPORT_CONFIGS[sport]
    L, W = cfg.length_m, cfg.width_m

    # Broadcast perspective trapezoid (top far sideline narrower than bottom near sideline)
    # 6 canonical keypoints (4 pitch corners + 2 halfway-line sidelines)
    world_pts = np.array(
        [
            [0.0, 0.0],
            [L / 2.0, 0.0],
            [L, 0.0],
            [L, W],
            [L / 2.0, W],
            [0.0, W],
        ],
        dtype=np.float64,
    )

    if sport == "football":
        img_pts = np.array(
            [
                [215.0, 155.0],
                [640.0, 155.0],
                [1065.0, 155.0],
                [1230.0, 650.0],
                [640.0, 650.0],
                [50.0, 650.0],
            ],
            dtype=np.float64,
        )
    else:
        img_pts = np.array(
            [
                [235.0, 175.0],
                [640.0, 175.0],
                [1045.0, 175.0],
                [1215.0, 645.0],
                [640.0, 645.0],
                [65.0, 645.0],
            ],
            dtype=np.float64,
        )

    return HomographyCalibrator(img_pts, world_pts)


def classify_tactical_zone(x_m: float, y_m: float, config: SportConfig) -> str:
    """Map metric coordinates (x_m, y_m) into one of 9 canonical tactical zones."""
    x_clamped = max(0.0, min(config.length_m - 1e-6, x_m))
    y_clamped = max(0.0, min(config.width_m - 1e-6, y_m))

    third_idx = min(2, int((x_clamped / config.length_m) * 3.0))
    channel_idx = min(2, int((y_clamped / config.width_m) * 3.0))
    return f"{LONGITUDINAL_ZONES[third_idx]}:{LATERAL_CHANNELS[channel_idx]}"


def _point_to_segment_distance(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> tuple[float, float]:
    """Return (perpendicular distance, projection scalar t in [0, 1]) from P to segment AB."""
    abx = bx - ax
    aby = by - ay
    ab_len_sq = abx * abx + aby * aby
    if ab_len_sq <= 1e-9:
        return math.hypot(px - ax, py - ay), 0.0
    t = ((px - ax) * abx + (py - ay) * aby) / ab_len_sq
    t_clamped = max(0.0, min(1.0, t))
    proj_x = ax + t_clamped * abx
    proj_y = ay + t_clamped * aby
    return math.hypot(px - proj_x, py - proj_y), t_clamped


def analyze_passing_lanes(
    carrier: dict[str, Any],
    teammates: list[dict[str, Any]],
    opponents: list[dict[str, Any]],
    config: SportConfig,
    attacking_direction: float = 1.0,
) -> list[PassingLane]:
    """Compute geometric openness and line-breaking value of every teammate pass option."""
    cx, cy = float(carrier["world_x"]), float(carrier["world_y"])
    lanes: list[PassingLane] = []

    for mate in teammates:
        if mate["track_id"] == carrier["track_id"]:
            continue
        mx, my = float(mate["world_x"]), float(mate["world_y"])
        pass_dist = math.hypot(mx - cx, my - cy)
        if pass_dist < 1.0:
            continue

        min_clearance = float("inf")
        blocking_defender_id: int | None = None
        lines_broken = 0

        for opp in opponents:
            ox, oy = float(opp["world_x"]), float(opp["world_y"])
            dist, t = _point_to_segment_distance(ox, oy, cx, cy, mx, my)
            # Only defenders between passer and receiver (0.06 <= t <= 0.96) threaten interception
            if 0.06 <= t <= 0.96:
                if dist < min_clearance:
                    min_clearance = dist
                    blocking_defender_id = int(opp["track_id"])

            # Count bypassed defenders along the attacking progression axis
            if attacking_direction > 0 and cx < ox < mx:
                lines_broken += 1
            elif attacking_direction < 0 and mx < ox < cx:
                lines_broken += 1

        if math.isinf(min_clearance):
            min_clearance = config.pass_corridor_radius_m * 3.0

        # Distance-adjusted interception corridor: longer passes give defenders more closing time
        effective_corridor = config.pass_corridor_radius_m + 0.04 * pass_dist
        raw_ratio = min_clearance / effective_corridor
        openness = max(0.0, min(1.0, raw_ratio / 1.8))

        lanes.append(
            PassingLane(
                from_track_id=int(carrier["track_id"]),
                to_track_id=int(mate["track_id"]),
                from_jersey=carrier.get("jersey_number"),
                to_jersey=mate.get("jersey_number"),
                distance_m=round(pass_dist, 2),
                min_defender_clearance_m=round(min_clearance, 2),
                openness_score=round(openness, 3),
                is_open=openness >= 0.55,
                lines_broken=lines_broken,
                blocking_defender_id=blocking_defender_id if openness < 0.55 else None,
                start_world=(round(cx, 2), round(cy, 2)),
                end_world=(round(mx, 2), round(my, 2)),
            )
        )

    lanes.sort(key=lambda lane: (lane.is_open, lane.openness_score, lane.lines_broken), reverse=True)
    return lanes


def compute_team_shape(players: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute team centroid, tactical width/length, and OpenCV convex hull area."""
    if not players:
        return {
            "centroid": [0.0, 0.0],
            "width_m": 0.0,
            "length_m": 0.0,
            "compactness_area_m2": 0.0,
            "hull_polygon": [],
        }

    pts = np.array([[p["world_x"], p["world_y"]] for p in players], dtype=np.float32)
    centroid = pts.mean(axis=0)
    length_m = float(pts[:, 0].max() - pts[:, 0].min())
    width_m = float(pts[:, 1].max() - pts[:, 1].min())

    hull_polygon: list[list[float]] = []
    area_m2 = 0.0
    if len(pts) >= 3:
        hull = cv2.convexHull(pts)
        area_m2 = float(cv2.contourArea(hull))
        hull_polygon = [[round(float(pt[0][0]), 2), round(float(pt[0][1]), 2)] for pt in hull]

    return {
        "centroid": [round(float(centroid[0]), 2), round(float(centroid[1]), 2)],
        "width_m": round(width_m, 2),
        "length_m": round(length_m, 2),
        "compactness_area_m2": round(area_m2, 2),
        "hull_polygon": hull_polygon,
    }


class MultiObjectTacticalTracker:
    """Tracks players & ball across broadcast frames and produces full tactical analytics."""

    def __init__(
        self,
        calibrator: HomographyCalibrator,
        config: SportConfig = FOOTBALL_CONFIG,
        fps: float = 15.0,
        velocity_alpha: float = 0.45,
        max_trail_length: int = 18,
    ) -> None:
        self.calibrator = calibrator
        self.config = config
        self.fps = float(fps)
        self.dt = 1.0 / self.fps
        self.velocity_alpha = velocity_alpha
        self.max_trail_length = max_trail_length

        self._next_track_id = 1
        self._tracks: dict[int, TrackState] = {}
        self.frame_records: list[dict[str, Any]] = []

        self._possession_frames: dict[str, int] = {"A": 0, "B": 0}
        self._last_possession_team: str | None = None
        self._last_carrier_id: int | None = None
        self._zone_ball_frames: dict[str, int] = {}
        self._zone_team_presence: dict[str, dict[str, int]] = {"A": {}, "B": {}}
        self._completed_passes: list[dict[str, Any]] = []

    def _clamp_world(self, wx: float, wy: float) -> tuple[float, float]:
        return (
            max(0.0, min(self.config.length_m, float(wx))),
            max(0.0, min(self.config.width_m, float(wy))),
        )

    def _match_detection(
        self,
        det: FrameDetection,
        world_xy: tuple[float, float],
        claimed_ids: set[int],
    ) -> TrackState:
        """Associate a projected detection to an existing track or spawn a new track."""
        # 1. Exact (team_id, jersey_number) match for players when jersey number is known
        if det.role == "player" and det.jersey_number is not None:
            for tid, track in self._tracks.items():
                if (
                    tid not in claimed_ids
                    and track.role == "player"
                    and track.team_id == det.team_id
                    and track.jersey_number == det.jersey_number
                ):
                    return track

        # 2. Match ball to existing ball track
        if det.role == "ball":
            for tid, track in self._tracks.items():
                if tid not in claimed_ids and track.role == "ball":
                    return track

        # 3. Nearest-neighbor metric distance association within gating threshold
        best_track: TrackState | None = None
        best_dist = float("inf")
        for tid, track in self._tracks.items():
            if tid in claimed_ids or track.role != det.role or track.team_id != det.team_id:
                continue
            frame_gap = max(1, det.frame_idx - track.last_frame_idx)
            max_allowed = self.config.max_match_distance_m * min(frame_gap, 5)
            dist = math.hypot(world_xy[0] - track.last_world[0], world_xy[1] - track.last_world[1])
            if dist <= max_allowed and dist < best_dist:
                best_dist = dist
                best_track = track

        if best_track is not None:
            return best_track

        # 4. Create new track
        track = TrackState(
            track_id=self._next_track_id,
            team_id=det.team_id,
            jersey_number=det.jersey_number,
            role=det.role,
            last_frame_idx=det.frame_idx,
            last_world=world_xy,
        )
        self._tracks[self._next_track_id] = track
        self._next_track_id += 1
        return track

    def update(self, frame_idx: int, detections: list[FrameDetection]) -> dict[str, Any]:
        """Process one frame of broadcast detections and return structured tactical telemetry."""
        if not detections:
            record = {
                "frame_idx": frame_idx,
                "timestamp_s": round(frame_idx * self.dt, 3),
                "players": [],
                "ball": None,
                "possession_team": self._last_possession_team,
                "ball_carrier_track_id": None,
                "ball_zone": None,
                "passing_lanes": [],
                "team_shapes": {"A": compute_team_shape([]), "B": compute_team_shape([])},
            }
            self.frame_records.append(record)
            return record

        foot_points = np.array([d.foot_point for d in detections], dtype=np.float64)
        world_points = self.calibrator.image_to_world(foot_points)

        claimed_ids: set[int] = set()
        frame_players: list[dict[str, Any]] = []
        ball_obj: dict[str, Any] | None = None

        for det, raw_world in zip(detections, world_points):
            wx, wy = self._clamp_world(float(raw_world[0]), float(raw_world[1]))
            track = self._match_detection(det, (wx, wy), claimed_ids)
            claimed_ids.add(track.track_id)

            frame_delta = det.frame_idx - track.last_frame_idx
            step_dist_m = 0.0
            speed_mps = 0.0

            if frame_delta > 0 and len(track.trail) > 0:
                elapsed_s = frame_delta * self.dt
                dx = wx - track.last_world[0]
                dy = wy - track.last_world[1]
                step_dist_m = math.hypot(dx, dy)
                inst_vx = dx / elapsed_s
                inst_vy = dy / elapsed_s

                # Exponential velocity smoothing reduces single-frame pixel jitter
                a = self.velocity_alpha
                if len(track.speed_samples_mps) == 0:
                    track.smooth_vx, track.smooth_vy = inst_vx, inst_vy
                else:
                    track.smooth_vx = a * inst_vx + (1.0 - a) * track.smooth_vx
                    track.smooth_vy = a * inst_vy + (1.0 - a) * track.smooth_vy

                speed_mps = math.hypot(track.smooth_vx, track.smooth_vy)
                # Cap physically impossible outlier spikes (> 13 m/s for players)
                if det.role == "player":
                    speed_mps = min(speed_mps, 12.5)
                    step_dist_m = min(step_dist_m, 12.5 * elapsed_s)

                track.total_distance_m += step_dist_m
                track.speed_samples_mps.append(speed_mps)
                if speed_mps > track.peak_speed_mps:
                    track.peak_speed_mps = speed_mps

                if det.role == "player":
                    if speed_mps >= self.config.high_intensity_mps:
                        track.high_intensity_distance_m += step_dist_m
                    if speed_mps >= self.config.sprint_speed_mps:
                        track.sprint_distance_m += step_dist_m
                        if not track.in_sprint:
                            track.sprint_episodes += 1
                            track.in_sprint = True
                    else:
                        track.in_sprint = False

            track.last_frame_idx = det.frame_idx
            track.last_world = (wx, wy)
            track.trail.append([round(wx, 2), round(wy, 2)])
            if len(track.trail) > self.max_trail_length:
                track.trail = track.trail[-self.max_trail_length :]

            zone = classify_tactical_zone(wx, wy, self.config)
            entry = {
                "track_id": track.track_id,
                "team_id": track.team_id,
                "jersey_number": track.jersey_number,
                "role": track.role,
                "bbox": [round(float(v), 1) for v in det.bbox],
                "foot_px": [round(float(det.foot_point[0]), 1), round(float(det.foot_point[1]), 1)],
                "world_x": round(wx, 2),
                "world_y": round(wy, 2),
                "speed_mps": round(speed_mps, 2),
                "speed_kmh": round(speed_mps * 3.6, 1),
                "is_sprinting": bool(det.role == "player" and speed_mps >= self.config.sprint_speed_mps),
                "zone": zone,
                "trail": list(track.trail),
            }

            if det.role == "ball":
                ball_obj = entry
            else:
                frame_players.append(entry)
                if track.team_id in self._zone_team_presence:
                    self._zone_team_presence[track.team_id][zone] = (
                        self._zone_team_presence[track.team_id].get(zone, 0) + 1
                    )

        # Ball possession attribution & completed pass detection
        carrier: dict[str, Any] | None = None
        ball_zone: str | None = None
        if ball_obj is not None and frame_players:
            bx, by = ball_obj["world_x"], ball_obj["world_y"]
            ball_zone = ball_obj["zone"]
            self._zone_ball_frames[ball_zone] = self._zone_ball_frames.get(ball_zone, 0) + 1

            nearest = min(
                frame_players,
                key=lambda p: math.hypot(p["world_x"] - bx, p["world_y"] - by),
            )
            nearest_dist = math.hypot(nearest["world_x"] - bx, nearest["world_y"] - by)

            if nearest_dist <= self.config.possession_radius_m:
                carrier = nearest
                prev_team = self._last_possession_team
                prev_carrier = self._last_carrier_id
                self._last_possession_team = nearest["team_id"]

                if (
                    prev_team == nearest["team_id"]
                    and prev_carrier is not None
                    and prev_carrier != nearest["track_id"]
                ):
                    prev_track = self._tracks.get(prev_carrier)
                    if prev_track is not None:
                        pass_len = math.hypot(
                            nearest["world_x"] - prev_track.last_world[0],
                            nearest["world_y"] - prev_track.last_world[1],
                        )
                        if pass_len >= 2.0:
                            self._completed_passes.append(
                                {
                                    "frame_idx": frame_idx,
                                    "timestamp_s": round(frame_idx * self.dt, 2),
                                    "team_id": nearest["team_id"],
                                    "from_track_id": prev_carrier,
                                    "from_jersey": prev_track.jersey_number,
                                    "to_track_id": nearest["track_id"],
                                    "to_jersey": nearest["jersey_number"],
                                    "distance_m": round(pass_len, 2),
                                }
                            )
                self._last_carrier_id = nearest["track_id"]

            if self._last_possession_team in self._possession_frames:
                self._possession_frames[self._last_possession_team] += 1

        # Passing lanes from active ball carrier
        team_a_players = [p for p in frame_players if p["team_id"] == "A"]
        team_b_players = [p for p in frame_players if p["team_id"] == "B"]
        lanes: list[dict[str, Any]] = []
        if carrier is not None:
            mates = team_a_players if carrier["team_id"] == "A" else team_b_players
            opps = team_b_players if carrier["team_id"] == "A" else team_a_players
            direction = 1.0 if carrier["team_id"] == "A" else -1.0
            lane_objs = analyze_passing_lanes(carrier, mates, opps, self.config, direction)
            lanes = [asdict(l) for l in lane_objs]

        record = {
            "frame_idx": frame_idx,
            "timestamp_s": round(frame_idx * self.dt, 3),
            "players": frame_players,
            "ball": ball_obj,
            "possession_team": self._last_possession_team,
            "ball_carrier_track_id": carrier["track_id"] if carrier else None,
            "ball_zone": ball_zone,
            "passing_lanes": lanes,
            "team_shapes": {
                "A": compute_team_shape(team_a_players),
                "B": compute_team_shape(team_b_players),
            },
        }
        self.frame_records.append(record)
        return record

    def export_summary(self) -> dict[str, Any]:
        """Export full match tactical analytics JSON ready for BI dashboards or HTML5 canvas."""
        total_poss_frames = self._possession_frames["A"] + self._possession_frames["B"]
        if total_poss_frames > 0:
            poss_a = round(100.0 * self._possession_frames["A"] / total_poss_frames, 1)
            poss_b = round(100.0 - poss_a, 1)
        else:
            poss_a, poss_b = 50.0, 50.0

        player_metrics: list[dict[str, Any]] = []
        for track in sorted(self._tracks.values(), key=lambda t: (t.team_id, t.jersey_number or t.track_id)):
            if track.role != "player":
                continue
            avg_speed = (
                sum(track.speed_samples_mps) / len(track.speed_samples_mps)
                if track.speed_samples_mps
                else 0.0
            )
            player_metrics.append(
                {
                    "track_id": track.track_id,
                    "team_id": track.team_id,
                    "jersey_number": track.jersey_number,
                    "total_distance_m": round(track.total_distance_m, 2),
                    "sprint_distance_m": round(track.sprint_distance_m, 2),
                    "high_intensity_distance_m": round(track.high_intensity_distance_m, 2),
                    "sprint_episodes": track.sprint_episodes,
                    "avg_speed_mps": round(avg_speed, 2),
                    "avg_speed_kmh": round(avg_speed * 3.6, 1),
                    "peak_speed_mps": round(track.peak_speed_mps, 2),
                    "peak_speed_kmh": round(track.peak_speed_mps * 3.6, 1),
                }
            )

        # Normalize ball zone shares to percentages
        total_ball_frames = sum(self._zone_ball_frames.values())
        ball_zone_pct = {
            zone: round(100.0 * count / total_ball_frames, 1)
            for zone, count in sorted(self._zone_ball_frames.items())
        } if total_ball_frames > 0 else {}

        return {
            "meta": {
                "project": "sports-tactical-vision-tracker",
                "author": "Eng. Ibrahim Elghazaly (م. إبراهيم الغزالي) — Learn AI Academy",
                "website": "https://tantajobs.com",
                "sport": self.config.name,
                "fps": self.fps,
                "frame_count": len(self.frame_records),
                "duration_s": round(len(self.frame_records) * self.dt, 2),
                "field": {
                    "length_m": self.config.length_m,
                    "width_m": self.config.width_m,
                    "frame_width": self.config.frame_width,
                    "frame_height": self.config.frame_height,
                    "team_a_name": self.config.team_a_name,
                    "team_b_name": self.config.team_b_name,
                    "team_a_color": self.config.team_a_color,
                    "team_b_color": self.config.team_b_color,
                    "sprint_speed_kmh": round(self.config.sprint_speed_mps * 3.6, 1),
                },
            },
            "calibration": self.calibrator.to_metadata(),
            "analytics": {
                "possession_pct": {"A": poss_a, "B": poss_b},
                "ball_zone_distribution_pct": ball_zone_pct,
                "team_zone_presence_frames": self._zone_team_presence,
                "completed_passes": self._completed_passes,
                "completed_pass_count": len(self._completed_passes),
                "player_metrics": player_metrics,
                "top_sprinter": max(
                    player_metrics,
                    key=lambda p: p["peak_speed_kmh"],
                    default=None,
                ),
            },
            "frames": self.frame_records,
        }


def _project_entity_to_bbox(
    calibrator: HomographyCalibrator,
    world_x: float,
    world_y: float,
    config: SportConfig,
    is_ball: bool = False,
) -> tuple[float, float, float, float]:
    """Project a metric ground position into a perspective-scaled broadcast bbox."""
    px, py = calibrator.world_to_image([(world_x, world_y)])[0]
    # Scale bbox height cleanly with vertical perspective depth on broadcast screen
    depth_scale = max(0.55, min(1.35, (py - 110.0) / 480.0))
    if is_ball:
        r = 7.0 * depth_scale
        return (px - r, py - r, px + r, py + r)
    h = (74.0 if config.name == "football" else 98.0) * depth_scale
    w = h * 0.44
    return (px - w / 2.0, py - h, px + w / 2.0, py)


def generate_demo_match_telemetry(
    sport: str = "football",
    num_frames: int = 120,
    fps: float = 15.0,
) -> dict[str, Any]:
    """Simulate a realistic tactical match sequence and run the full OpenCV tracker pipeline."""
    config = SPORT_CONFIGS[sport]
    calibrator = build_default_calibrator(sport)
    tracker = MultiObjectTacticalTracker(calibrator=calibrator, config=config, fps=fps)

    if sport == "football":
        # 6v6 attacking transition: CM (#8) -> RW (#7) overlapping sprint -> #10 half-space -> #9 finish
        team_a_specs = [
            (4, (24.0, 34.0), (42.0, 32.0), 1.5),
            (6, (36.0, 22.0), (58.0, 26.0), 2.0),
            (8, (44.0, 38.0), (70.0, 34.0), 2.2),
            (10, (54.0, 28.0), (84.0, 30.0), 2.8),
            (7, (46.0, 56.0), (92.0, 52.0), 3.6),  # High-speed winger sprint!
            (9, (64.0, 36.0), (94.0, 34.0), 2.4),
        ]
        team_b_specs = [
            (2, (58.0, 50.0), (86.0, 48.0), 2.0),
            (5, (68.0, 34.0), (92.0, 36.0), 1.8),
            (3, (64.0, 18.0), (88.0, 24.0), 1.6),
            (14, (50.0, 30.0), (74.0, 32.0), 1.5),
            (16, (52.0, 44.0), (78.0, 44.0), 1.7),
            (11, (40.0, 35.0), (58.0, 36.0), 1.2),
        ]
        # Ball scripted possession chain: Team B buildup (B#14 -> B#16) -> Team A press win -> A#8 -> A#7 sprint -> A#10 -> A#9
        pass_schedule = [
            (0, 14, "B", 14),
            (18, 28, "B", 16),
            (32, 48, "A", 8),
            (53, 72, "A", 7),
            (77, 94, "A", 10),
            (99, num_frames, "A", 9),
        ]
    else:
        # 5v5 Basketball: Team B half-court entry -> Team A steal -> fast-break pick-and-roll -> corner three!
        team_a_specs = [
            (1, (8.0, 7.5), (19.5, 6.2), 1.6),   # Point Guard driving off screen
            (2, (14.0, 1.8), (24.5, 1.4), 1.9),  # Weak-side wing sprinting to corner
            (3, (15.0, 13.2), (24.8, 13.4), 1.4),
            (4, (13.0, 8.8), (22.0, 9.8), 1.2),  # Screener rolling to rim
            (5, (18.5, 6.5), (25.2, 7.5), 1.1),
        ]
        team_b_specs = [
            (10, (10.5, 7.5), (20.8, 6.8), 1.3),
            (11, (16.2, 3.2), (23.6, 3.4), 1.2),
            (12, (16.5, 11.8), (24.0, 11.6), 1.1),
            (13, (17.5, 8.5), (23.8, 8.6), 1.0),
            (15, (21.0, 7.2), (25.8, 7.4), 0.9),
        ]
        pass_schedule = [
            (0, 18, "B", 10),
            (22, 34, "B", 11),
            (38, 60, "A", 1),
            (65, 86, "A", 4),
            (91, num_frames, "A", 2),
        ]

    def eval_pos(
        start: tuple[float, float],
        end: tuple[float, float],
        frac: float,
        wobble_amp: float,
        phase: float,
    ) -> tuple[float, float]:
        # Smoothstep easing for realistic acceleration + deceleration
        smooth = frac * frac * (3.0 - 2.0 * frac)
        wx = start[0] + (end[0] - start[0]) * smooth + math.sin(frac * math.pi * 2.0 + phase) * wobble_amp * 0.4
        wy = start[1] + (end[1] - start[1]) * smooth + math.cos(frac * math.pi * 1.5 + phase) * wobble_amp
        return (
            max(1.0, min(config.length_m - 1.0, wx)),
            max(1.0, min(config.width_m - 1.0, wy)),
        )

    for frame_idx in range(num_frames):
        frac = frame_idx / max(1, num_frames - 1)
        detections: list[FrameDetection] = []
        positions_lookup: dict[tuple[str, int], tuple[float, float]] = {}

        for idx, (jersey, start, end, wobble) in enumerate(team_a_specs):
            wx, wy = eval_pos(start, end, frac, wobble, phase=idx * 0.8)
            positions_lookup[("A", jersey)] = (wx, wy)
            bbox = _project_entity_to_bbox(calibrator, wx, wy, config, is_ball=False)
            detections.append(
                FrameDetection(frame_idx=frame_idx, bbox=bbox, team_id="A", jersey_number=jersey)
            )

        for idx, (jersey, start, end, wobble) in enumerate(team_b_specs):
            wx, wy = eval_pos(start, end, frac, wobble * 0.7, phase=idx * 1.1 + 1.4)
            positions_lookup[("B", jersey)] = (wx, wy)
            bbox = _project_entity_to_bbox(calibrator, wx, wy, config, is_ball=False)
            detections.append(
                FrameDetection(frame_idx=frame_idx, bbox=bbox, team_id="B", jersey_number=jersey)
            )

        # Compute ball world position (at carrier's feet or interpolating smoothly mid-pass)
        ball_wx, ball_wy = positions_lookup[(pass_schedule[0][2], pass_schedule[0][3])]
        placed = False
        for seg_idx, (f_start, f_end, team_id, jersey) in enumerate(pass_schedule):
            if f_start <= frame_idx <= f_end:
                cx, cy = positions_lookup[(team_id, jersey)]
                ball_wx, ball_wy = cx + 0.6, cy + 0.25
                placed = True
                break
            if seg_idx + 1 < len(pass_schedule):
                next_start, _, next_team, next_jersey = pass_schedule[seg_idx + 1]
                if f_end < frame_idx < next_start:
                    t_pass = (frame_idx - f_end) / max(1, next_start - f_end)
                    p0 = positions_lookup[(team_id, jersey)]
                    p1 = positions_lookup[(next_team, next_jersey)]
                    ball_wx = p0[0] + (p1[0] - p0[0]) * t_pass
                    ball_wy = p0[1] + (p1[1] - p0[1]) * t_pass
                    placed = True
                    break
        if not placed:
            last_team, last_jersey = pass_schedule[-1][2], pass_schedule[-1][3]
            ball_wx, ball_wy = positions_lookup[(last_team, last_jersey)]

        ball_bbox = _project_entity_to_bbox(calibrator, ball_wx, ball_wy, config, is_ball=True)
        detections.append(
            FrameDetection(frame_idx=frame_idx, bbox=ball_bbox, team_id="BALL", role="ball")
        )
        tracker.update(frame_idx, detections)

    return tracker.export_summary()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sports Tactical Vision Tracker — OpenCV Homography & 2D Analytics CLI"
    )
    parser.add_argument(
        "--sport",
        choices=("football", "basketball"),
        default="football",
        help="Target sport geometry preset.",
    )
    parser.add_argument("--frames", type=int, default=120, help="Number of frames to simulate.")
    parser.add_argument("--fps", type=float, default=15.0, help="Broadcast frame rate.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("web/data/demo_football_tactical.json"),
        help="Output JSON file path.",
    )
    args = parser.parse_args()

    telemetry = generate_demo_match_telemetry(
        sport=args.sport,
        num_frames=args.frames,
        fps=args.fps,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(telemetry, ensure_ascii=False, indent=2), encoding="utf-8")
    analytics = telemetry["analytics"]
    print(
        f"[OK] Exported {args.sport} telemetry ({args.frames} frames @ {args.fps} FPS) -> {args.output}\n"
        f"     Homography Reproj Error: {telemetry['calibration']['world_reproj_error_m']} m | "
        f"Possession A/B: {analytics['possession_pct']['A']}% / {analytics['possession_pct']['B']}% | "
        f"Completed Passes: {analytics['completed_pass_count']}"
    )


if __name__ == "__main__":
    main()
