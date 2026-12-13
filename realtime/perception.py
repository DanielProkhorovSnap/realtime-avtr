"""Camera estimates for the caller's tile and for the Realtime voice model."""

import math
from collections import deque

from .catalog import ROOT


def swings(values, threshold):
    """Count direction reversals larger than threshold degrees."""
    count, direction, anchor = 0, 0, values[0]
    for value in values[1:]:
        if abs(value - anchor) < threshold:
            continue
        step = 1 if value > anchor else -1
        count += direction not in (0, step)
        direction, anchor = step, value
    return count


def motion(poses):
    """Name the head movement in about two seconds of (yaw, pitch) samples."""
    if len(poses) < 4:
        return ""
    yaws, pitches = zip(*poses, strict=True)
    nods, shakes = swings(pitches, 4), swings(yaws, 5)
    if nods and nods >= shakes:
        return "Nodding"
    if shakes:
        return "Shaking head"
    if max(max(yaws) - min(yaws), max(pitches) - min(pitches)) > 15:
        return "Turning head"
    return ""


def describe(scores):
    def pair(name):
        return (scores.get(name + "Left", 0) + scores.get(name + "Right", 0)) / 2

    if pair("eyeBlink") > 0.56:
        gaze = "Eyes closed"
    elif (
        max(
            pair("eyeLookUp"),
            pair("eyeLookDown"),
            (scores.get("eyeLookOutLeft", 0) + scores.get("eyeLookInRight", 0)) / 2,
            (scores.get("eyeLookOutRight", 0) + scores.get("eyeLookInLeft", 0)) / 2,
        )
        > 0.42
    ):
        gaze = "Looking aside"
    else:
        gaze = "Facing forward"
    expression = "Neutral"
    if pair("mouthSmile") > 0.4:
        expression = "Smiling"
    elif scores.get("jawOpen", 0) > 0.32:
        expression = "Mouth open"
    elif scores.get("browInnerUp", 0) > 0.55:
        expression = "Brows raised"
    return f"{gaze} · {expression}"


class Observer:
    def __init__(self):
        import mediapipe as mp

        self.mp = mp
        vision = mp.tasks.vision
        self.detector = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(
                    model_asset_path=str(ROOT / "face_landmarker.task")
                ),
                num_faces=1,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
        )
        self.poses = deque(maxlen=8)  # About two seconds at the camera sampling rate

    def measure(self, frame):
        """Return the estimate and a JPEG of the frame, or (status, None) without a picture."""
        import cv2
        import numpy as np

        if isinstance(frame, bytes):
            bgr = cv2.imdecode(np.frombuffer(frame, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                return "Camera unavailable", None
            rgb, jpeg = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), frame
        else:
            rgb = frame.to_ndarray(format="rgb24")
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            jpeg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 72])[1].tobytes()
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self.detector.detect(image)
        if not result.face_blendshapes:
            self.poses.clear()
            return "No face detected", jpeg
        status = describe({v.category_name: v.score for v in result.face_blendshapes[0]})
        if result.facial_transformation_matrixes:
            r = np.asarray(result.facial_transformation_matrixes[0])[:3, :3]
            yaw = math.degrees(math.asin(max(-1.0, min(1.0, -r[2, 0]))))
            pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
            self.poses.append((yaw, pitch))
        moving = motion(self.poses)
        return (status + " · " + moving if moving else status), jpeg
