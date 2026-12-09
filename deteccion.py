"""Ajuste de los limites del carril y marcado azul para el video de salida."""

import math
from typing import Optional, Tuple

import cv2
import numpy as np


Line = Tuple[Tuple[int, int], Tuple[int, int]]


def fit_side_line(
    segments: Optional[np.ndarray], side: str, width: int, height: int
) -> Optional[Line]:
    """Agrupa segmentos compatibles y ajusta una recta para un lado del carril."""
    if segments is None or len(segments) == 0:
        return None
    if side not in ("left", "right"):
        raise ValueError("side debe ser 'left' o 'right'")

    if side == "left":
        slope_sign_ok = lambda slope: slope < -0.35
        x_min, x_max, target_x = width * 0.08, width * 0.50, width * 0.28
    else:
        slope_sign_ok = lambda slope: slope > 0.35
        x_min, x_max, target_x = width * 0.50, width * 0.98, width * 0.72

    candidates = []
    for raw_segment in segments.reshape(-1, 4):
        x1, y1, x2, y2 = (int(value) for value in raw_segment)
        dx = x2 - x1
        dy = y2 - y1
        if dx == 0:
            continue

        slope = dy / dx
        if not slope_sign_ok(slope) or abs(slope) > 4.0:
            continue

        intercept = y1 - slope * x1
        x_at_bottom = (height - 1 - intercept) / slope
        if not x_min <= x_at_bottom <= x_max:
            continue

        length = math.hypot(dx, dy)
        candidates.append(
            {
                "points": (x1, y1, x2, y2),
                "x_at_bottom": x_at_bottom,
                "length": length,
            }
        )

    if not candidates:
        return None

    tolerance = width * 0.06
    best_group = []
    best_score = -1.0
    for anchor in candidates:
        group = [
            candidate
            for candidate in candidates
            if abs(candidate["x_at_bottom"] - anchor["x_at_bottom"]) <= tolerance
        ]
        total_length = sum(candidate["length"] for candidate in group)
        center_x = sum(
            candidate["x_at_bottom"] * candidate["length"] for candidate in group
        ) / total_length
        distance = abs(center_x - target_x) / width
        score = total_length / (1.0 + 3.0 * distance)
        if score > best_score:
            best_group = group
            best_score = score

    points_x = []
    points_y = []
    weights = []
    for candidate in best_group:
        x1, y1, x2, y2 = candidate["points"]
        weight = math.sqrt(candidate["length"])
        points_x.extend((x1, x2))
        points_y.extend((y1, y2))
        weights.extend((weight, weight))

    try:
        slope, intercept = np.polyfit(
            np.asarray(points_x, dtype=np.float64),
            np.asarray(points_y, dtype=np.float64),
            1,
            w=np.asarray(weights, dtype=np.float64),
        )
    except (ValueError, np.linalg.LinAlgError):
        return None

    if not slope_sign_ok(float(slope)):
        return None

    y_bottom = height - 1
    y_top = int(height * 0.58)
    x_bottom = (y_bottom - intercept) / slope
    x_top = (y_top - intercept) / slope
    if not (0 <= x_bottom < width and 0 <= x_top < width):
        return None
    if side == "left" and x_bottom >= width / 2:
        return None
    if side == "right" and x_bottom <= width / 2:
        return None

    return (
        (int(round(x_bottom)), y_bottom),
        (int(round(x_top)), y_top),
    )


def detect_lane(frame: np.ndarray, segments: Optional[np.ndarray]) -> dict:
    """Detecta ambos lados y devuelve el cuadro limpio para guardar en el punto B."""
    height, width = frame.shape[:2]
    left_line = fit_side_line(segments, "left", width, height)
    right_line = fit_side_line(segments, "right", width, height)

    annotated = frame.copy()
    if left_line is not None:
        cv2.line(annotated, left_line[0], left_line[1], (255, 0, 0), 5)
    if right_line is not None:
        cv2.line(annotated, right_line[0], right_line[1], (255, 0, 0), 5)

    if left_line is not None and right_line is not None:
        status = "2 limites detectados"
        status_color = (0, 220, 0)
    elif left_line is not None or right_line is not None:
        status = "1 limite detectado"
        status_color = (0, 180, 255)
    else:
        status = "No se detectaron limites"
        status_color = (0, 0, 255)

    result_preview = annotated.copy()
    cv2.rectangle(result_preview, (0, 0), (width, 38), (0, 0, 0), -1)
    cv2.putText(
        result_preview,
        status,
        (10, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        status_color,
        2,
        cv2.LINE_AA,
    )

    return {
        "left_line": left_line,
        "right_line": right_line,
        "status": status,
        "annotated": annotated,
        "result_preview": result_preview,
    }
