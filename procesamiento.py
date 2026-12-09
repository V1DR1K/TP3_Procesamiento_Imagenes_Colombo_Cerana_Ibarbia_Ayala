"""Etapas de preprocesamiento, ROI y deteccion de segmentos HoughP."""

import cv2
import numpy as np


def roi_vertices(width: int, height: int) -> np.ndarray:
    """Devuelve el trapecio de la ruta usado como region de interes."""
    top_y = int(height * 0.56)
    return np.array(
        [[
            (int(width * 0.08), height - 1),
            (int(width * 0.42), top_y),
            (int(width * 0.58), top_y),
            (int(width * 0.92), height - 1),
        ]],
        dtype=np.int32,
    )


def process_stages(frame: np.ndarray) -> dict:
    """Calcula y devuelve el resultado visible de cada etapa del procesamiento."""
    height, width = frame.shape[:2]

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    canny_low = 50
    canny_high = 150
    edges = cv2.Canny(blurred, canny_low, canny_high)

    polygon = roi_vertices(width, height)
    roi_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(roi_mask, polygon, 255)
    roi_edges = cv2.bitwise_and(edges, roi_mask)

    rho = 1
    theta = np.pi / 180
    threshold = 45
    min_line_length = max(30, int(height * 0.04))
    max_line_gap = max(15, int(width * 0.02))

    # La consigna indica usar un array vacio en el argumento lines.
    lines = np.array([])
    segments = cv2.HoughLinesP(
        roi_edges.copy(),
        rho,
        theta,
        threshold,
        lines,
        min_line_length,
        max_line_gap,
    )

    segment_preview = cv2.cvtColor(roi_edges, cv2.COLOR_GRAY2BGR)
    if segments is not None:
        for segment in segments.reshape(-1, 4):
            x1, y1, x2, y2 = (int(value) for value in segment)
            cv2.line(segment_preview, (x1, y1), (x2, y2), (0, 255, 255), 2)

    return {
        "gray": gray,
        "blurred": blurred,
        "edges": edges,
        "roi_mask": roi_mask,
        "roi_edges": roi_edges,
        "segments": segments,
        "segment_preview": segment_preview,
        "roi_vertices": polygon,
        "canny_parameters": {
            "low": canny_low,
            "high": canny_high,
        },
        "hough_parameters": {
            "rho": rho,
            "theta": theta,
            "threshold": threshold,
            "min_line_length": min_line_length,
            "max_line_gap": max_line_gap,
        },
    }
