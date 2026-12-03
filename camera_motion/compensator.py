import os
import pickle

import cv2
import numpy as np


class CameraMotionCompensator:
    """Remove broadcast-camera pan from tracked positions.

    Features are taken from the stands and advertising boards along the top
    of the frame, which stay still in the stadium. The median shift of those
    features is treated as the camera, then accumulated so every later frame
    can be expressed in the first frame's pixel coordinate system.
    """

    def __init__(self, frame):
        height = frame.shape[0]
        self.board_rows = max(40, int(height * 0.20))
        self.motion_floor = 0.4
        self.flow_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01),
        )
        self.feature_params = dict(
            maxCorners=180,
            qualityLevel=0.15,
            minDistance=7,
            blockSize=7,
        )

    def _feature_mask(self, gray):
        mask = np.zeros(gray.shape, dtype=np.uint8)
        mask[: self.board_rows, :] = 255
        return mask

    def _detect_features(self, gray):
        return cv2.goodFeaturesToTrack(gray, mask=self._feature_mask(gray), **self.feature_params)

    def estimate(self, frames, read_from_stub=False, stub_path=None):
        if read_from_stub and stub_path and os.path.exists(stub_path):
            with open(stub_path, "rb") as handle:
                return pickle.load(handle)

        shifts = [(0.0, 0.0)]
        if len(frames) < 2:
            return shifts

        previous = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
        points = self._detect_features(previous)
        cumulative = np.zeros(2, dtype=np.float64)

        for frame in frames[1:]:
            current = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            tracked = self._track(previous, current, points)
            if tracked is None:
                points = self._detect_features(current)
            else:
                median_shift, kept = tracked
                if np.linalg.norm(median_shift) >= self.motion_floor:
                    cumulative = cumulative + median_shift
                    points = self._detect_features(current)
                else:
                    points = kept
            shifts.append((float(cumulative[0]), float(cumulative[1])))
            previous = current

        if stub_path:
            os.makedirs(os.path.dirname(stub_path) or ".", exist_ok=True)
            with open(stub_path, "wb") as handle:
                pickle.dump(shifts, handle)
        return shifts

    def _track(self, previous, current, points):
        if points is None or len(points) < 8:
            return None
        moved, status, _ = cv2.calcOpticalFlowPyrLK(
            previous, current, points, None, **self.flow_params
        )
        if moved is None or status is None:
            return None
        alive = status.reshape(-1) == 1
        if int(alive.sum()) < 8:
            return None
        old = points.reshape(-1, 2)[alive]
        new = moved.reshape(-1, 2)[alive]
        median_shift = np.median(new - old, axis=0)
        kept = new.reshape(-1, 1, 2).astype(np.float32)
        return median_shift, kept

    def stabilize_tracks(self, tracks, shifts):
        for series in tracks.values():
            for frame_index, frame_tracks in enumerate(series):
                dx, dy = shifts[frame_index]
                for info in frame_tracks.values():
                    x, y = info["anchor"]
                    info["stable_px"] = (x - dx, y - dy)

    def draw_shift(self, frames, shifts):
        for frame, (dx, dy) in zip(frames, shifts):
            overlay = frame.copy()
            cv2.rectangle(overlay, (16, 16), (360, 78), (16, 16, 16), -1)
            cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
            cv2.putText(
                frame,
                f"pan  {dx:+.1f} px",
                (28, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"tilt {dy:+.1f} px",
                (28, 66),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        return frames
