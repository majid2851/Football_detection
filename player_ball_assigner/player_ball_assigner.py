from utils.bbox_utils import bbox_center, euclidean


class PlayerBallAssigner:
    """Decide which player is in control of the ball on a single frame.

    The reach scales with how tall the player appears. A nearby player is a
    larger box, so the ball can sit further away in pixels and still be at
    their feet. A distant player gets a tighter radius.
    """

    def __init__(self, reach_ratio=1.15, minimum_reach=48.0):
        self.reach_ratio = reach_ratio
        self.minimum_reach = minimum_reach

    def assign_ball_to_player(self, players, ball_bbox):
        if ball_bbox is None:
            return None

        ball_point = bbox_center(ball_bbox)
        chosen_id = None
        closest = None

        for player_id, player in players.items():
            x1, y1, x2, y2 = player["bbox"]
            height = max(float(y2 - y1), 1.0)
            reach = max(self.minimum_reach, height * self.reach_ratio)
            feet = (
                (x1, y2),
                (x2, y2),
                ((x1 + x2) / 2.0, y2),
            )
            distance = min(euclidean(ball_point, foot) for foot in feet)
            if distance > reach:
                continue
            if closest is None or distance < closest:
                closest = distance
                chosen_id = player_id

        return chosen_id
