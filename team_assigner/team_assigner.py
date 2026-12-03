import numpy as np
from sklearn.cluster import KMeans


class TeamAssigner:
    """Split players into two teams from the colour of the shirt.

    Each box is clustered into shirt versus background. The background is the
    colour that wins the corners of the torso crop. Those shirt colours are
    then clustered once, on the opening frame, into the two kits.
    """

    def __init__(self):
        self.team_colors = {}
        self.player_teams = {}
        self.kmeans = None

    def assign_teams(self, frame, player_detections):
        colours = []
        for player in player_detections.values():
            colour = self._shirt_colour(frame, player["bbox"])
            if colour is not None:
                colours.append(colour)
        if len(colours) < 2:
            raise ValueError("Need at least two visible players to separate the kits.")

        model = KMeans(n_clusters=2, init="k-means++", n_init=10)
        model.fit(np.vstack(colours))
        self.kmeans = model
        self.team_colors = {
            1: _bgr_tuple(model.cluster_centers_[0]),
            2: _bgr_tuple(model.cluster_centers_[1]),
        }

    def get_player_team(self, frame, player_bbox, player_id):
        cached = self.player_teams.get(player_id)
        if cached is not None:
            return cached

        colour = self._shirt_colour(frame, player_bbox)
        if colour is None or self.kmeans is None:
            team_id = 1
        else:
            team_id = int(self.kmeans.predict(colour.reshape(1, -1))[0]) + 1
        self.player_teams[player_id] = team_id
        return team_id

    def _shirt_colour(self, frame, bbox):
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = (int(round(value)) for value in bbox)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 - x1 < 2 or y2 - y1 < 4:
            return None

        crop = frame[y1:y2, x1:x2]
        torso = crop[: max(2, crop.shape[0] // 2)]
        pixels = torso.reshape(-1, 3).astype(np.float32)
        model = KMeans(n_clusters=2, init="k-means++", n_init=1)
        labels = model.fit_predict(pixels).reshape(torso.shape[:2])

        corners = (labels[0, 0], labels[0, -1], labels[-1, 0], labels[-1, -1])
        background = max(set(corners), key=corners.count)
        shirt = 1 - background
        return model.cluster_centers_[shirt]


def _bgr_tuple(colour):
    return tuple(int(max(0, min(255, channel))) for channel in colour)
