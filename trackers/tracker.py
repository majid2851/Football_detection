import os
import pickle
import warnings

import cv2
import numpy as np
import pandas as pd
import supervision as sv
from ultralytics import YOLO

from utils.bbox_utils import bbox_center, bbox_foot, bbox_width


BALL_ID = 1


class Tracker:
    def __init__(self, model_path):
        self.model = YOLO(model_path)
        # supervision still ships ByteTrack, and warns that a future release will move it.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.tracker = sv.ByteTrack()

    def detect_frames(self, frames, batch_size=20, confidence=0.1):
        detections = []
        for start in range(0, len(frames), batch_size):
            batch = self.model.predict(frames[start : start + batch_size], conf=confidence, verbose=False)
            detections.extend(batch)
        return detections

    def get_object_tracks(self, frames, read_from_stub=False, stub_path=None):
        if read_from_stub and stub_path and os.path.exists(stub_path):
            with open(stub_path, "rb") as handle:
                return pickle.load(handle)

        detections = self.detect_frames(frames)
        tracks = {"players": [], "referees": [], "ball": []}

        for frame_index, detection in enumerate(detections):
            names = detection.names
            name_to_id = {str(label).lower(): class_id for class_id, label in names.items()}
            if frame_index == 0:
                print("detector classes:", names)

            parsed = sv.Detections.from_ultralytics(detection)
            player_id = name_to_id.get("player")
            keeper_id = name_to_id.get("goalkeeper")
            if player_id is not None and keeper_id is not None:
                parsed.class_id[parsed.class_id == keeper_id] = player_id

            followed = self.tracker.update_with_detections(parsed)
            tracks["players"].append({})
            tracks["referees"].append({})
            tracks["ball"].append({})

            referee_ids = {name_to_id[label] for label in ("ref", "referee") if label in name_to_id}
            for xyxy, _, _, class_id, track_id, *_ in followed:
                bbox = xyxy.tolist()
                if player_id is not None and class_id == player_id:
                    tracks["players"][frame_index][track_id] = {"bbox": bbox}
                elif class_id in referee_ids:
                    tracks["referees"][frame_index][track_id] = {"bbox": bbox}

            ball_box = self._choose_ball_box(detection, frames[frame_index].shape)
            if ball_box is not None:
                tracks["ball"][frame_index][BALL_ID] = {"bbox": ball_box}

        if stub_path:
            os.makedirs(os.path.dirname(stub_path) or ".", exist_ok=True)
            with open(stub_path, "wb") as handle:
                pickle.dump(tracks, handle)
        return tracks

    def refresh_ball_tracks(self, frames, tracks):
        """Replace ball boxes with the detection that actually sits on the pitch.

        The raw model also fires on boards and corner logos. Those boxes touch
        the bottom of the frame or are far too large for a ball, so they are dropped.
        """
        detections = self.detect_frames(frames)
        tracks["ball"] = []
        for frame, detection in zip(frames, detections):
            ball_box = self._choose_ball_box(detection, frame.shape)
            if ball_box is None:
                tracks["ball"].append({})
            else:
                tracks["ball"].append({BALL_ID: {"bbox": ball_box}})
        return tracks["ball"]

    def _choose_ball_box(self, detection, frame_shape):
        height, width = frame_shape[:2]
        names = {str(label).lower(): class_id for class_id, label in detection.names.items()}
        ball_class = names.get("ball")
        boxes = getattr(detection, "boxes", None)
        if ball_class is None or boxes is None or len(boxes) == 0:
            return None

        best_box = None
        best_confidence = 0.12
        for box in boxes:
            if int(box.cls[0]) != ball_class:
                continue
            x1, y1, x2, y2 = (float(value) for value in box.xyxy[0])
            box_width = x2 - x1
            box_height = y2 - y1
            if box_width < 6 or box_height < 6:
                continue
            if y2 >= height * 0.94 or x1 <= 1 or x2 >= width - 1:
                continue
            area = box_width * box_height
            if area < 70 or area > 1500:
                continue
            if max(box_width, box_height) / min(box_width, box_height) > 2.0:
                continue
            confidence = float(box.conf[0])
            if confidence > best_confidence:
                best_confidence = confidence
                best_box = [x1, y1, x2, y2]
        return best_box

    def interpolate_ball_positions(self, ball_tracks, max_gap=10):
        """Fill only short dropouts. A long miss stays empty instead of inventing a path."""
        rows = []
        for entry in ball_tracks:
            bbox = entry.get(BALL_ID, {}).get("bbox")
            rows.append(bbox if bbox else [np.nan, np.nan, np.nan, np.nan])

        frame = pd.DataFrame(rows, columns=["x1", "y1", "x2", "y2"])
        frame = frame.interpolate(limit=max_gap, limit_area="inside")

        filled = []
        for row in frame.itertuples(index=False):
            if np.isnan(row.x1):
                filled.append({})
            else:
                filled.append({BALL_ID: {"bbox": [row.x1, row.y1, row.x2, row.y2]}})
        return filled

    def add_pitch_anchors(self, tracks):
        for kind, series in tracks.items():
            for frame_tracks in series:
                for info in frame_tracks.values():
                    bbox = info["bbox"]
                    info["anchor"] = bbox_center(bbox) if kind == "ball" else bbox_foot(bbox)

    def draw_annotations(self, video_frames, tracks, possession=None):
        annotated = []
        for index, source in enumerate(video_frames):
            frame = source.copy()
            players = tracks["players"][index]
            referees = tracks["referees"][index]
            ball = tracks["ball"][index]

            for track_id, player in players.items():
                color = _as_bgr(player.get("team_color", (40, 40, 220)))
                self._draw_player(frame, player["bbox"], color, track_id, player.get("in_possession", False))

            for referee in referees.values():
                self._draw_player(frame, referee["bbox"], (0, 220, 220), None, False)

            for item in ball.values():
                self._draw_ball(frame, item["bbox"])

            if possession is not None:
                self._draw_possession(frame, index, possession, players)

            annotated.append(frame)
        return annotated

    def _draw_player(self, frame, bbox, color, track_id, in_possession):
        foot_x, foot_y = bbox_foot(bbox)
        width = max(bbox_width(bbox), 12.0)
        center = (int(foot_x), int(foot_y))
        axes = (int(width * 0.55), int(width * 0.16))
        cv2.ellipse(frame, center, axes, 0, 0, 360, color, 2, cv2.LINE_AA)
        if in_possession:
            cv2.ellipse(frame, center, (axes[0] + 6, axes[1] + 4), 0, 0, 360, (255, 255, 255), 2, cv2.LINE_AA)
        if track_id is None:
            return frame

        label = str(int(track_id))
        font = cv2.FONT_HERSHEY_SIMPLEX
        (text_w, text_h), _ = cv2.getTextSize(label, font, 0.45, 1)
        tx = int(foot_x - text_w / 2)
        ty = int(foot_y + axes[1] + text_h + 4)
        cv2.rectangle(frame, (tx - 3, ty - text_h - 3), (tx + text_w + 3, ty + 3), color, -1)
        cv2.putText(frame, label, (tx, ty), font, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        return frame

    def _draw_ball(self, frame, bbox):
        cx, cy = bbox_center(bbox)
        radius = max(int(bbox_width(bbox) / 2), 6)
        center = (int(cx), int(cy))
        cv2.circle(frame, center, radius, (80, 255, 120), 2, cv2.LINE_AA)
        cv2.circle(frame, center, 2, (255, 255, 255), -1, cv2.LINE_AA)
        return frame

    def _draw_possession(self, frame, frame_index, possession, players):
        window = np.asarray(possession[: frame_index + 1])
        known = window[window > 0]
        if known.size == 0:
            return frame

        colors = {}
        for player in players.values():
            team = player.get("team")
            if team in (1, 2) and "team_color" in player:
                colors[team] = _as_bgr(player["team_color"])

        shares = {team: float(np.mean(known == team)) for team in (1, 2)}
        height, width = frame.shape[:2]
        bar_w = min(420, width // 3)
        bar_h = 18
        left, top = 16, height - 36
        cv2.rectangle(frame, (left - 8, top - 22), (left + bar_w + 8, top + bar_h + 10), (16, 16, 16), -1)

        split = int(bar_w * shares[1])
        left_color = _bar_color(colors.get(1, (200, 200, 200)))
        right_color = _bar_color(colors.get(2, (40, 180, 40)))
        cv2.rectangle(frame, (left, top), (left + max(split, 0), top + bar_h), left_color, -1)
        cv2.rectangle(frame, (left + split, top), (left + bar_w, top + bar_h), right_color, -1)
        if 0 < split < bar_w:
            cv2.line(frame, (left + split, top), (left + split, top + bar_h), (0, 0, 0), 2)
        cv2.putText(
            frame,
            f"possession  {shares[1] * 100:.0f}%   {shares[2] * 100:.0f}%",
            (left, top - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        return frame


def _as_bgr(color):
    return tuple(int(max(0, min(255, channel))) for channel in color)


def _bar_color(color):
    """Make a kit colour readable on the dark possession bar."""
    pixel = np.uint8([[_as_bgr(color)]])
    hue, saturation, value = (int(channel) for channel in cv2.cvtColor(pixel, cv2.COLOR_BGR2HSV)[0, 0])
    if saturation > 30:
        saturation = max(saturation, 190)
        value = max(value, 190)
    painted = cv2.cvtColor(np.uint8([[[hue, saturation, value]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(int(channel) for channel in painted)
