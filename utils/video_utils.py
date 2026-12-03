from pathlib import Path

import cv2


def read_video(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
    finally:
        cap.release()
    return frames


def video_fps(video_path, default=25.0):
    cap = cv2.VideoCapture(video_path)
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
    finally:
        cap.release()
    if fps != fps or fps < 1:
        return float(default)
    return fps


def save_video(output_video_frames, output_video_path):
    if not output_video_frames:
        raise ValueError("Cannot save a video without frames.")

    output_path = Path(output_video_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    height, width = output_video_frames[0].shape[:2]
    out = cv2.VideoWriter(str(output_path), fourcc, 24, (width, height))
    if not out.isOpened():
        raise OSError(f"Could not open video writer for '{output_path}'.")

    try:
        for frame in output_video_frames:
            out.write(frame)
    finally:
        out.release()










