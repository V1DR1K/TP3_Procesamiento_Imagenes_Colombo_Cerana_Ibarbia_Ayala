"""Vista de las etapas y reporte cuantitativo por cuadro."""

from typing import Optional

import cv2
import numpy as np


def summarize_results(frame: np.ndarray, stages: dict, lane: dict) -> dict:
    """Calcula medidas legibles para informar el resultado de cada etapa."""
    height, width = frame.shape[:2]
    total_pixels = width * height
    canny_pixels = int(np.count_nonzero(stages["edges"]))
    roi_pixels = int(np.count_nonzero(stages["roi_mask"]))
    roi_edge_pixels = int(np.count_nonzero(stages["roi_edges"]))
    segment_count = 0 if stages["segments"] is None else len(stages["segments"])

    def intensity_stats(image: np.ndarray) -> tuple:
        return (
            int(image.min()),
            int(image.max()),
            float(image.mean()),
        )

    return {
        "width": width,
        "height": height,
        "total_pixels": total_pixels,
        "gray_stats": intensity_stats(stages["gray"]),
        "blurred_stats": intensity_stats(stages["blurred"]),
        "canny_pixels": canny_pixels,
        "canny_percent": 100.0 * canny_pixels / total_pixels,
        "roi_pixels": roi_pixels,
        "roi_percent": 100.0 * roi_pixels / total_pixels,
        "roi_edge_pixels": roi_edge_pixels,
        "segment_count": segment_count,
        "left_x": None if lane["left_line"] is None else lane["left_line"][0][0],
        "right_x": None if lane["right_line"] is None else lane["right_line"][0][0],
        "status": lane["status"],
        "canny_parameters": stages["canny_parameters"],
        "hough_parameters": stages["hough_parameters"],
    }


def format_console_report(
    video_name: str, frame_number: int, total_frames: int, metrics: dict
) -> str:
    """Prepara un informe legible en terminal con resultados de todas las etapas."""
    gray_min, gray_max, gray_mean = metrics["gray_stats"]
    blur_min, blur_max, blur_mean = metrics["blurred_stats"]
    canny = metrics["canny_parameters"]
    hough = metrics["hough_parameters"]
    left_x = "sin deteccion" if metrics["left_x"] is None else f"{metrics['left_x']} px"
    right_x = "sin deteccion" if metrics["right_x"] is None else f"{metrics['right_x']} px"

    return (
        f"\n{video_name} - cuadro {frame_number}/{total_frames}\n"
        f"  Original: {metrics['width']}x{metrics['height']} px; "
        f"gris: min={gray_min}, max={gray_max}, media={gray_mean:.1f}; "
        f"Gaussiano 5x5: min={blur_min}, max={blur_max}, media={blur_mean:.1f}\n"
        f"  Canny ({canny['low']}/{canny['high']}): "
        f"{metrics['canny_pixels']} bordes ({metrics['canny_percent']:.2f}%); "
        f"ROI: {metrics['roi_percent']:.1f}% de la imagen; "
        f"bordes en ROI: {metrics['roi_edge_pixels']}\n"
        f"  HoughP: {metrics['segment_count']} segmentos "
        f"(umbral={hough['threshold']}, longitud minima={hough['min_line_length']}, "
        f"gap maximo={hough['max_line_gap']}); "
        f"carril: {metrics['status']}; izquierda={left_x}; derecha={right_x}"
    )


def _make_panel(
    image: np.ndarray,
    title: str,
    detail: str,
    panel_width: int,
    panel_height: int,
) -> np.ndarray:
    """Ajusta una etapa y agrega titulo y dato principal."""
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    image_panel = cv2.resize(image, (panel_width, panel_height))
    header_height = 40
    header = np.full((header_height, panel_width, 3), (20, 20, 20), dtype=np.uint8)
    cv2.putText(
        header,
        title,
        (7, 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        header,
        detail,
        (7, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.31,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    return np.vstack((header, image_panel))


def _make_report_panel(
    metrics: dict, panel_width: int, panel_height: int
) -> np.ndarray:
    """Muestra el resumen textual de las mediciones del cuadro actual."""
    header_height = 40
    header = np.full((header_height, panel_width, 3), (20, 20, 20), dtype=np.uint8)
    cv2.putText(
        header,
        "9 - Resumen de resultados",
        (7, 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        header,
        "Mediciones del cuadro actual",
        (7, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.31,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )

    body = np.full((panel_height, panel_width, 3), (8, 8, 8), dtype=np.uint8)
    gray_mean = metrics["gray_stats"][2]
    blur_mean = metrics["blurred_stats"][2]
    left_x = "--" if metrics["left_x"] is None else str(metrics["left_x"])
    right_x = "--" if metrics["right_x"] is None else str(metrics["right_x"])
    hough = metrics["hough_parameters"]
    lines = [
        f"Original: {metrics['width']}x{metrics['height']} px",
        f"Gris: media {gray_mean:.1f}/255",
        f"Gaussiano 5x5: media {blur_mean:.1f}/255",
        f"Canny: {metrics['canny_pixels']} px ({metrics['canny_percent']:.2f}%)",
        f"ROI: {metrics['roi_percent']:.1f}% | bordes: {metrics['roi_edge_pixels']}",
        f"HoughP: {metrics['segment_count']} seg. | umbral {hough['threshold']}",
        f"Carril: {metrics['status']}",
        f"Base estimada: izquierda {left_x} px | derecha {right_x} px",
    ]
    line_height = max(17, (panel_height - 12) // len(lines))
    for index, line in enumerate(lines):
        y = 18 + index * line_height
        cv2.putText(
            body,
            line,
            (7, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
    return np.vstack((header, body))


def make_stage_view(
    frame: np.ndarray,
    stages: dict,
    lane: dict,
    metrics: Optional[dict] = None,
) -> np.ndarray:
    """Arma una grilla 3x3 que muestra cada etapa y sus resultados medidos."""
    height, width = frame.shape[:2]
    panel_width = min(360, max(320, width // 3))
    panel_height = max(150, int(panel_width * height / width))
    if metrics is None:
        metrics = summarize_results(frame, stages, lane)
    hough = stages["hough_parameters"]
    left_x = "--" if metrics["left_x"] is None else str(metrics["left_x"])
    right_x = "--" if metrics["right_x"] is None else str(metrics["right_x"])

    panels = [
        _make_panel(
            frame,
            "1 - Video original",
            f"{width}x{height} px",
            panel_width,
            panel_height,
        ),
        _make_panel(
            stages["gray"],
            "2 - Escala de grises",
            f"media {metrics['gray_stats'][2]:.1f}/255",
            panel_width,
            panel_height,
        ),
        _make_panel(
            stages["blurred"],
            "3 - Suavizado Gaussiano",
            f"kernel 5x5; media {metrics['blurred_stats'][2]:.1f}/255",
            panel_width,
            panel_height,
        ),
        _make_panel(
            stages["edges"],
            "4 - Bordes Canny",
            f"{metrics['canny_pixels']} px; {metrics['canny_percent']:.2f}%",
            panel_width,
            panel_height,
        ),
        _make_panel(
            stages["roi_mask"],
            "5 - Mascara de la ROI",
            f"{metrics['roi_percent']:.1f}% del cuadro",
            panel_width,
            panel_height,
        ),
        _make_panel(
            stages["roi_edges"],
            "6 - Bordes dentro de la ROI",
            f"{metrics['roi_edge_pixels']} px conservados",
            panel_width,
            panel_height,
        ),
        _make_panel(
            stages["segment_preview"],
            "7 - Segmentos HoughP",
            f"{metrics['segment_count']}; umbral {hough['threshold']}",
            panel_width,
            panel_height,
        ),
        _make_panel(
            lane["result_preview"],
            "8 - Limites del carril",
            f"{lane['status']}; base izq. {left_x} px; der. {right_x} px",
            panel_width,
            panel_height,
        ),
        _make_report_panel(metrics, panel_width, panel_height),
    ]

    return np.vstack(
        (
            np.hstack(panels[0:3]),
            np.hstack(panels[3:6]),
            np.hstack(panels[6:9]),
        )
    )
