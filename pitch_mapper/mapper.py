import cv2
import numpy as np

# FIFA pitch, metres. Length is measured from the halfway line toward the
# right-hand goal in this broadcast. Width is measured from the far touchline.
PITCH_WIDTH_M = 68.0
HALF_LENGTH_M = 52.5
PENALTY_DEPTH_M = 16.5
PENALTY_WIDTH_M = 40.32
CENTER_CIRCLE_RADIUS_M = 9.15

# Landmarks picked on the opening frame of video/video_sample.mp4.
# image (x, y) -> pitch (length_m, width_m)
REFERENCE_LANDMARKS = (
    ((427.0, 257.0), (0.0, 0.0)),  # halfway line meets the far touchline
    ((522.0, 990.0), (0.0, PITCH_WIDTH_M)),  # halfway line meets the near touchline
    ((88.0, 500.0), (-CENTER_CIRCLE_RADIUS_M, PITCH_WIDTH_M / 2.0)),  # left edge of the centre circle
    (
        (1504.0, 328.0),
        (HALF_LENGTH_M - PENALTY_DEPTH_M, (PITCH_WIDTH_M - PENALTY_WIDTH_M) / 2.0),
    ),  # far corner of the penalty area
)


class PitchMapper:
    """Map a point in the first frame's pixels onto the pitch, in metres."""

    def __init__(self, landmarks=REFERENCE_LANDMARKS):
        image_points = np.array([pair[0] for pair in landmarks], dtype=np.float32)
        pitch_points = np.array([pair[1] for pair in landmarks], dtype=np.float32)
        self.homography = cv2.getPerspectiveTransform(image_points, pitch_points)
        # Grass region of the reference frame. Outside it the homography is an
        # extrapolation, so those points are left unmeasured.
        self.image_bounds = np.array(
            [
                [0, 260],
                [1910, 220],
                [1910, 1030],
                [480, 1040],
                [0, 1000],
            ],
            dtype=np.float32,
        ).reshape(-1, 1, 2)

    def to_meters(self, point):
        if point is None:
            return None
        probe = (float(point[0]), float(point[1]))
        if cv2.pointPolygonTest(self.image_bounds, probe, False) < 0:
            return None
        sample = np.array([[probe]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(sample, self.homography).reshape(2)
        return float(mapped[0]), float(mapped[1])

    def project_tracks(self, tracks):
        for series in tracks.values():
            for frame_tracks in series:
                for info in frame_tracks.values():
                    info["pitch_m"] = self.to_meters(info.get("stable_px"))
