import math


def bbox_center(bbox):
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def bbox_width(bbox):
    return float(bbox[2] - bbox[0])


def bbox_foot(bbox):
    """Point where the player meets the grass: midpoint of the bottom edge."""
    x1, _, x2, y2 = bbox
    return (x1 + x2) / 2.0, float(y2)


def euclidean(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def delta(p1, p2):
    return p1[0] - p2[0], p1[1] - p2[1]


# Kept so older notebooks that import these names still run.
def get_center_of_bbox(bbox):
    x, y = bbox_center(bbox)
    return int(x), int(y)


def get_bbox_width(bbox):
    return bbox_width(bbox)


def get_foot_position(bbox):
    x, y = bbox_foot(bbox)
    return int(x), int(y)


def measure_distance(p1, p2):
    return euclidean(p1, p2)


def measure_xy_distance(p1, p2):
    return delta(p1, p2)
