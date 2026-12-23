import logging
import os
import threading

import cv2
import numpy as np
from insightface.app import FaceAnalysis

logger = logging.getLogger("face-service.engine")

_lock = threading.Lock()
_app = None


def get_app() -> FaceAnalysis:
    global _app
    if _app is None:
        with _lock:
            if _app is None:
                app = FaceAnalysis(
                    name=os.getenv("FACE_MODEL_NAME", "buffalo_l"),
                    providers=["CPUExecutionProvider"],
                )
                app.prepare(ctx_id=-1, det_size=(640, 640))
                _app = app
    return _app


def decode(image_b64: str) -> np.ndarray:
    data = image_b64.split(",")[-1]
    import base64

    raw = base64.b64decode(data)
    array = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Unable to decode image")
    return image


def _largest(faces):
    if not faces:
        return None
    return max(faces, key=lambda face: float((face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1])))


def _quality(face, image) -> float:
    height, width = image.shape[:2]
    face_width = float(face.bbox[2] - face.bbox[0])
    ratio = max(0.0, min(face_width / max(width, 1) / 0.40, 1.0))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray)) / 255.0
    brightness_score = max(0.0, 1.0 - abs(brightness - 0.55) / 0.55)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    sharpness_score = max(0.0, min(sharpness / 220.0, 1.0))
    det = max(0.0, min(float(face.det_score), 1.0))
    return round(0.45 * det + 0.25 * ratio + 0.15 * brightness_score + 0.15 * sharpness_score, 4)


def detect(image_b64: str):
    image = decode(image_b64)
    faces = get_app().get(image)
    face = _largest(faces)
    if face is None:
        return {"detected": False, "quality": 0.0, "pose": None,
                "message": "No face detected. Look straight at the camera."}
    height, width = image.shape[:2]
    face_width = float(face.bbox[2] - face.bbox[0])
    center_x = float((face.bbox[0] + face.bbox[2]) / 2) / max(width, 1)
    center_y = float((face.bbox[1] + face.bbox[3]) / 2) / max(height, 1)
    quality = _quality(face, image)
    pose = getattr(face, "pose", None)
    pose_text = None
    if pose is not None:
        pose_text = f"yaw={float(pose[1]):.1f},pitch={float(pose[0]):.1f},roll={float(pose[2]):.1f}"
    message = None
    if len(faces) > 1:
        message = "Multiple faces detected. Only one person should be in frame."
    elif face_width / max(width, 1) < 0.18:
        message = "Move closer to the camera."
    elif abs(center_x - 0.5) > 0.28 or abs(center_y - 0.5) > 0.30:
        message = "Center your face inside the oval."
    elif quality < 0.5:
        message = "Image is not clear. Improve lighting and hold steady."
    return {"detected": True, "quality": quality, "pose": pose_text, "message": message}


def embed(image_b64: str):
    image = decode(image_b64)
    faces = get_app().get(image)
    face = _largest(faces)
    if face is None or face.normed_embedding is None:
        raise ValueError("No face detected in the image")
    embedding = np.asarray(face.normed_embedding, dtype=np.float64)
    return {
        "embedding": embedding.tolist(),
        "quality": _quality(face, image),
        "algorithm": "arcface",
        "modelVersion": os.getenv("FACE_MODEL_NAME", "buffalo_l"),
    }


def _cosine(a, b) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0.0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def verify(image_b64: str, embedding, threshold: float):
    result = embed(image_b64)
    score = _cosine(result["embedding"], embedding)
    return {"match": score >= threshold, "score": round(score, 4)}


def identify(image_b64: str, candidates, threshold: float):
    result = embed(image_b64)
    scores = []
    best_id = None
    best_score = -1.0
    for candidate in candidates:
        score = _cosine(result["embedding"], candidate["embedding"])
        scores.append({"studentId": candidate["studentId"], "score": round(score, 4)})
        if score > best_score:
            best_score = score
            best_id = candidate["studentId"]
    matched = best_score >= threshold
    scores.sort(key=lambda item: item["score"], reverse=True)
    return {
        "matched": matched,
        "studentId": best_id if matched else None,
        "score": round(max(best_score, 0.0), 4),
        "scores": scores[:5],
    }


_LIVENESS_CROP = 224


def _face_crop(face, image, margin: float = 0.15) -> np.ndarray:
    """Crop the face (with a small margin) and normalise it to a fixed size so the
    texture metrics below do not depend on camera resolution or JPEG settings."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in face.bbox]
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    x1, y1 = int(max(0, x1 - mx)), int(max(0, y1 - my))
    x2, y2 = int(min(width, x2 + mx)), int(min(height, y2 + my))
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        crop = image
    return cv2.resize(crop, (_LIVENESS_CROP, _LIVENESS_CROP), interpolation=cv2.INTER_AREA)


def liveness(image_b64: str, threshold: float):
    """Heuristic passive liveness on the face region.

    NOTE: this is not a trained anti-spoofing model; it rejects obviously flat,
    blurry, washed-out or low-confidence captures (typical of screen replays and
    printouts) while accepting normal phone-camera selfies.
    """
    image = decode(image_b64)
    faces = get_app().get(image)
    face = _largest(faces)
    if face is None:
        return {"live": False, "score": 0.0}

    crop = _face_crop(face, image)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    det_score = max(0.0, min(float(face.det_score), 1.0))

    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    sharpness_score = max(0.0, min(sharpness / 80.0, 1.0))

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    saturation = float(np.mean(hsv[:, :, 1]))
    saturation_score = max(0.0, min(saturation / 50.0, 1.0))

    brightness = float(np.mean(gray)) / 255.0
    brightness_score = max(0.0, min(1.0, 1.0 - (abs(brightness - 0.5) - 0.2) / 0.3))

    contrast = float(np.std(gray))
    contrast_score = max(0.0, min(contrast / 35.0, 1.0))

    score = (0.35 * det_score + 0.25 * sharpness_score + 0.15 * saturation_score
             + 0.10 * brightness_score + 0.15 * contrast_score)
    score = round(score, 4)
    logger.info(
        "liveness score=%.4f threshold=%.2f det=%.3f sharp=%.1f sat=%.1f bright=%.3f contrast=%.1f",
        score, threshold, det_score, sharpness, saturation, brightness, contrast,
    )
    return {"live": score >= threshold, "score": score}
