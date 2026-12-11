"""Puntos 1A y 1B: detectar el carril y guardar los videos con limites azules."""

import argparse
import math
from pathlib import Path

import cv2

from deteccion import detect_lane
from procesamiento import process_stages
from visualizacion import format_console_report, make_stage_view, summarize_results


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_VIDEOS = (
    BASE_DIR / "Assets" / "ruta_1.mp4",
    BASE_DIR / "Assets" / "ruta_2.mp4",
)
WINDOW_NAME = "TP3 - Etapas, informe y carril"


def make_output_path(video_path: Path, output_dir: Path) -> Path:
    """Elige un nombre de salida sin pisar resultados existentes."""
    base_name = f"{video_path.stem}_procesada"
    output_path = output_dir / f"{base_name}.mp4"
    suffix = 2
    while output_path.exists():
        output_path = output_dir / f"{base_name}_{suffix}.mp4"
        suffix += 1
    return output_path


def process_video(
    video_path: Path,
    output_dir: Path,
    start_paused: bool = False,
    display: bool = True,
) -> bool:
    """Procesa y guarda un video; devuelve False cuando el usuario presiona q."""
    output_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        print(f"No se pudo abrir el video de entrada: {video_path}")
        capture.release()
        return True

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 0:
        fps = 30.0
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError(f"El video no informa una resolucion valida: {video_path}")

    report_every = max(1, int(round(fps)))
    wait_ms = max(1, int(1000 / fps))
    frame_number = 0
    reached_end = False
    stopped_by_user = False
    paused = start_paused
    advance_one = start_paused
    if display:
        try:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        except cv2.error as error:
            capture.release()
            cv2.destroyAllWindows()
            raise RuntimeError(
                "Este OpenCV no tiene soporte para ventanas. Instala "
                "opencv-python con GUI o ejecuta con --no-display."
            ) from error

    try:
        output_path = make_output_path(video_path, output_dir)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    except Exception:
        capture.release()
        if display:
            cv2.destroyAllWindows()
        raise

    if not writer.isOpened():
        writer.release()
        capture.release()
        if display:
            cv2.destroyAllWindows()
        raise RuntimeError(
            f"No se pudo crear el video de salida: {output_path}. "
            "Verifica que OpenCV tenga soporte para MP4."
        )

    print(
        f"\nProcesando {video_path.name}: {width}x{height}, "
        f"{fps:.2f} fps, {total_frames} cuadros."
    )
    print(f"Salida B: {output_path}")
    if display:
        print(
            "La ventana muestra las etapas y sus metricas: espacio pausa/reanuda, "
            "n avanza un cuadro mientras esta pausado, q termina."
        )
        if paused:
            print("Inicio pausado en el primer cuadro.")
    else:
        print("Modo sin ventana; el informe de cada etapa se escribe en la terminal.")

    try:
        while True:
            if not paused or advance_one:
                ok, frame = capture.read()
                if not ok:
                    reached_end = True
                    break

                frame_number += 1
                stages = process_stages(frame)
                lane = detect_lane(frame, stages["segments"])
                metrics = summarize_results(frame, stages, lane)

                # B: el archivo conserva el cuadro fuente y solo agrega las lineas.
                writer.write(lane["annotated"])
                if display:
                    cv2.imshow(
                        WINDOW_NAME, make_stage_view(frame, stages, lane, metrics)
                    )

                if frame_number == 1 or frame_number % report_every == 0:
                    print(
                        format_console_report(
                            video_path.name, frame_number, total_frames, metrics
                        )
                    )
                advance_one = False

            key = cv2.waitKey(0 if paused else wait_ms) & 0xFF if display else -1
            if key == ord("q"):
                stopped_by_user = True
                break
            if key == ord(" "):
                paused = not paused
                state = "Pausado" if paused else "Reanudado"
                print(
                    f"{state}: espacio pausa/reanuda, n avanza un cuadro "
                    "mientras esta pausado, q termina."
                )
            elif key == ord("n") and paused:
                advance_one = True

        if frame_number == 0:
            print(f"El video no contiene cuadros: {video_path}")
    finally:
        capture.release()
        writer.release()
        if display:
            cv2.destroyAllWindows()

    if frame_number == 0:
        if output_path.is_file():
            output_path.unlink()
        print(f"No se guardo una salida porque el video no tiene cuadros: {video_path}")
        return not stopped_by_user

    if output_path.is_file() and output_path.stat().st_size > 0:
        is_complete = reached_end or (
            total_frames > 0 and frame_number >= total_frames
        )
        completion = "completa" if is_complete else "parcial"
        print(
            f"\nSalida {completion} guardada: {output_path} "
            f"({frame_number} cuadros, {width}x{height}, {fps:.2f} fps)"
        )
    else:
        raise RuntimeError(f"OpenCV no genero una salida valida: {output_path}")

    return not stopped_by_user


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Detecta el carril, informa las etapas del procesamiento y guarda "
            "los videos con los limites resaltados en azul."
        )
    )
    parser.add_argument(
        "videos",
        nargs="*",
        type=Path,
        help=(
            "Videos a procesar. Si no se indica ninguno, usa ruta_1.mp4 "
            "y ruta_2.mp4 de la carpeta Assets."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BASE_DIR / "salidas",
        help="Carpeta de destino de los videos MP4 procesados (default: salidas).",
    )
    parser.add_argument(
        "--start-paused",
        action="store_true",
        help="Inicia pausado en el primer cuadro para revisar las etapas.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help=(
            "No abre una ventana; procesa y guarda videos e informa las etapas "
            "en la terminal."
        ),
    )
    args = parser.parse_args()
    if args.no_display and args.start_paused:
        parser.error("--start-paused no se puede combinar con --no-display.")
    return args


def main() -> None:
    args = parse_args()
    videos = args.videos or list(DEFAULT_VIDEOS)
    had_errors = False

    try:
        for video_path in videos:
            if not video_path.is_file():
                print(f"No existe el archivo de video: {video_path}")
                had_errors = True
                continue

            try:
                if not process_video(
                    video_path, args.output_dir, args.start_paused, not args.no_display
                ):
                    break
            except (OSError, RuntimeError, cv2.error) as error:
                print(f"Error al procesar {video_path}: {error}")
                had_errors = True
    finally:
        if not args.no_display:
            cv2.destroyAllWindows()

    if had_errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
