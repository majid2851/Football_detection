import cv2

from utils.bbox_utils import euclidean


class PlayerMetrics:
    """Speed and distance from pitch coordinates, sampled in short windows."""

    def __init__(self, frame_rate=25.0, window=5, max_speed_kmh=42.0):
        self.frame_rate = frame_rate
        self.window = window
        self.max_speed_kmh = max_speed_kmh

    def measure(self, tracks):
        series = tracks.get("players", [])
        totals = {}
        frame_count = len(series)

        for start in range(0, frame_count, self.window):
            end = min(start + self.window, frame_count - 1)
            elapsed = (end - start) / self.frame_rate
            if elapsed <= 0:
                continue

            for player_id, info in series[start].items():
                later = series[end].get(player_id)
                if later is None:
                    continue
                start_m = info.get("pitch_m")
                end_m = later.get("pitch_m")
                if start_m is None or end_m is None:
                    continue

                travelled = euclidean(start_m, end_m)
                speed_kmh = travelled / elapsed * 3.6
                if speed_kmh > self.max_speed_kmh:
                    continue

                totals[player_id] = totals.get(player_id, 0.0) + travelled
                for index in range(start, end + 1):
                    slot = series[index].get(player_id)
                    if slot is None:
                        continue
                    slot["speed_kmh"] = speed_kmh
                    slot["distance_m"] = totals[player_id]

    def draw(self, frames, tracks):
        series = tracks.get("players", [])
        for index, frame in enumerate(frames):
            for info in series[index].values():
                speed = info.get("speed_kmh")
                distance = info.get("distance_m")
                if speed is None or distance is None:
                    continue
                x2 = int(info["bbox"][2]) + 8
                y1 = int(info["bbox"][1]) + 4
                self._tag(frame, f"{speed:.1f} km/h", (x2, y1))
                self._tag(frame, f"{distance:.1f} m", (x2, y1 + 16))
        return frames

    def _tag(self, frame, text, origin):
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.42
        thickness = 1
        (width, height), baseline = cv2.getTextSize(text, font, scale, thickness)
        x, y = origin
        x = min(x, frame.shape[1] - width - 4)
        y = max(y, height + 2)
        cv2.rectangle(
            frame,
            (x - 2, y - height - 2),
            (x + width + 2, y + baseline),
            (20, 20, 20),
            -1,
        )
        cv2.putText(frame, text, (x, y), font, scale, (245, 245, 245), thickness, cv2.LINE_AA)
