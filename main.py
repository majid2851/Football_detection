import pickle

import numpy as np

from camera_motion import CameraMotionCompensator
from pitch_mapper import PitchMapper
from player_ball_assigner import PlayerBallAssigner
from player_metrics import PlayerMetrics
from team_assigner import TeamAssigner
from trackers import Tracker
from utils.video_utils import read_video, save_video, video_fps


def main():
    video_path = "video/video_sample.mp4"
    track_stub = "stubs/track_stubs.pkl"
    frames = read_video(video_path)
    fps = video_fps(video_path)

    tracker = Tracker("models/best.pt")
    tracks = tracker.get_object_tracks(
        frames,
        read_from_stub=True,
        stub_path=track_stub,
    )
    if _ball_track_is_off_pitch(tracks["ball"], frames[0].shape[0]):
        tracker.refresh_ball_tracks(frames, tracks)
        with open(track_stub, "wb") as handle:
            pickle.dump(tracks, handle)
    tracks["ball"] = tracker.interpolate_ball_positions(tracks["ball"])
    tracker.add_pitch_anchors(tracks)

    motion = CameraMotionCompensator(frames[0])
    camera_shift = motion.estimate(
        frames,
        read_from_stub=True,
        stub_path="stubs/camera_shift.pkl",
    )
    motion.stabilize_tracks(tracks, camera_shift)

    PitchMapper().project_tracks(tracks)

    metrics = PlayerMetrics(frame_rate=fps)
    metrics.measure(tracks)

    teams = TeamAssigner()
    teams.assign_teams(frames[0], tracks["players"][0])
    for frame_index, players in enumerate(tracks["players"]):
        image = frames[frame_index]
        for player_id, info in players.items():
            team_id = teams.get_player_team(image, info["bbox"], player_id)
            info["team"] = team_id
            info["team_color"] = teams.team_colors[team_id]

    possession = _mark_possession(tracks)
    annotated = tracker.draw_annotations(frames, tracks, possession)
    motion.draw_shift(annotated, camera_shift)
    metrics.draw(annotated, tracks)
    save_video(annotated, "output_videos/output_video.avi")


def _ball_track_is_off_pitch(ball_tracks, frame_height):
    boxes = [entry.get(1, {}).get("bbox") for entry in ball_tracks]
    boxes = [box for box in boxes if box]
    if len(boxes) < 8:
        return True
    clipped = sum(1 for box in boxes if box[3] >= frame_height * 0.94)
    return clipped / len(boxes) > 0.35


def _mark_possession(tracks, hold_frames=12):
    """Keep the last touch for a brief dropout, then clear it."""
    assigner = PlayerBallAssigner()
    possession = []
    last_team = 0
    missed = hold_frames + 1

    for frame_index, players in enumerate(tracks["players"]):
        ball_bbox = tracks["ball"][frame_index].get(1, {}).get("bbox")
        holder = assigner.assign_ball_to_player(players, ball_bbox) if ball_bbox is not None else None
        if holder is not None:
            players[holder]["in_possession"] = True
            last_team = players[holder].get("team", last_team)
            missed = 0
        else:
            missed += 1
            if missed > hold_frames:
                last_team = 0
        possession.append(last_team)

    return np.asarray(possession, dtype=np.int32)


if __name__ == "__main__":
    main()
