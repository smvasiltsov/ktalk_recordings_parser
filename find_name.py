from __future__ import annotations
"""Утилита для извлечения имени активного спикера из кадра записи Kontur Talk."""

import colorsys
import importlib.util
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import cv2
import numpy as np
import typer

app = typer.Typer(help="Извлекает кадр, вырезает необходимые плашки и распознаёт имя спикера")

DEFAULT_ADDITIONAL_CROPS = {
    "speaker_share_no_video": ((82, 871), (338, 896)),
    "speaker_not_sharer": ((1434, 42), (1580, 67)),
    "speaker_share_with_video": ((1360, 866), (1578, 887)),
}
DEFAULT_CROP_OFFSET_X = 250
DEFAULT_CROP_OFFSET_Y_TOP = 30
DEFAULT_CROP_OFFSET_Y_BOTTOM = 6
CROP_ORDER = [
    "speaker_blue_tile",
    "speaker_not_sharer",
    "speaker_share_with_video",
    "speaker_share_no_video",
]


def load_config_module() -> Tuple[Dict, int, int, int]:
    """Ищет и загружает модуль config.py из текущего проекта.

    Порядок поиска: стандартный импорт, затем файл рядом со скриптом и его родителем.
    Возвращает словарь с настройками и значения оффсетов.
    """

    candidates = []
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    candidates.append(script_dir / "config.py")
    candidates.append(project_root / "config.py")

    try:
        import config as cfg  # type: ignore
    except ModuleNotFoundError:
        cfg = None
    else:
        return (
            getattr(cfg, "ADDITIONAL_CROPS", DEFAULT_ADDITIONAL_CROPS),
            getattr(cfg, "CROP_OFFSET_X", DEFAULT_CROP_OFFSET_X),
            getattr(cfg, "CROP_OFFSET_Y_TOP", DEFAULT_CROP_OFFSET_Y_TOP),
            getattr(cfg, "CROP_OFFSET_Y_BOTTOM", DEFAULT_CROP_OFFSET_Y_BOTTOM),
        )

    for path in candidates:
        if path.exists():
            spec = importlib.util.spec_from_file_location("find_name_config", path)
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = module
                spec.loader.exec_module(module)
                return (
                    getattr(module, "ADDITIONAL_CROPS", DEFAULT_ADDITIONAL_CROPS),
                    getattr(module, "CROP_OFFSET_X", DEFAULT_CROP_OFFSET_X),
                    getattr(module, "CROP_OFFSET_Y_TOP", DEFAULT_CROP_OFFSET_Y_TOP),
                    getattr(module, "CROP_OFFSET_Y_BOTTOM", DEFAULT_CROP_OFFSET_Y_BOTTOM),
                )
    return (DEFAULT_ADDITIONAL_CROPS, DEFAULT_CROP_OFFSET_X, DEFAULT_CROP_OFFSET_Y_TOP, DEFAULT_CROP_OFFSET_Y_BOTTOM)


ADDITIONAL_CROPS, CROP_OFFSET_X, CROP_OFFSET_Y_TOP, CROP_OFFSET_Y_BOTTOM = load_config_module()
TARGET_HEX = "#008BFA"
NAME_TOKEN = re.compile(r"[А-ЯЁ][а-яё]+(?:-[А-ЯЁ][а-яё]+)?")


def hex_to_hue_deg(hex_value: str) -> float:
    """Преобразует HEX-цвет в градусы OpenCV HSV."""

    hex_value = hex_value.lstrip("#")
    r = int(hex_value[0:2], 16) / 255.0
    g = int(hex_value[2:4], 16) / 255.0
    b = int(hex_value[4:6], 16) / 255.0
    h, _, _ = colorsys.rgb_to_hsv(r, g, b)
    return h * 180


TARGET_HUE = hex_to_hue_deg(TARGET_HEX)


def extract_frame(video_path: Path, timestamp: float) -> np.ndarray:
    """Достаёт кадр с указанной позиции посредством OpenCV VideoCapture."""

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Не удалось открыть видео: {video_path}")
    cap.set(cv2.CAP_PROP_POS_MSEC, int(timestamp * 1000))
    success, frame = cap.read()
    cap.release()
    if not success or frame is None:
        raise RuntimeError("Не удалось извлечь кадр на указанном времени")
    return frame


def filter_blue(frame: np.ndarray, tolerance: int) -> Tuple[np.ndarray, np.ndarray]:
    """Оставляет на изображении только пиксели в окне голубого оттенка."""

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower = np.array([max(0, int(TARGET_HUE - tolerance)), 80, 80], dtype=np.uint8)
    upper = np.array([min(179, int(TARGET_HUE + tolerance)), 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)
    filtered = cv2.bitwise_and(frame, frame, mask=mask)
    return filtered, mask


def find_blue_rect(image: np.ndarray, min_area: float) -> Optional[Tuple[int, int, int, int]]:
    """Находит bounding-box голубой рамки по контурам."""

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < min_area:
        return None
    x, y, w, h = cv2.boundingRect(largest)
    if h == 0 or (w / h) > 3:
        return None
    return x, y, x + w, y + h


def draw_rect(image: np.ndarray, rect: Tuple[int, int, int, int]) -> np.ndarray:
    """Рисует прямоугольник на копии изображения."""

    x1, y1, x2, y2 = rect
    annotated = image.copy()
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
    return annotated


def save_image(image: np.ndarray, path: Path) -> None:
    """Сохраняет изображение в PNG, создавая директорию при необходимости."""

    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Не удалось сохранить изображение: {path}")


def save_crop(raw_frame: np.ndarray, rect: Tuple[int, int, int, int], path: Path) -> None:
    """Вырезает участник под подписью спикера в голубой плитке."""

    x1, _, _, y2 = rect
    height, width = raw_frame.shape[:2]
    crop_x1 = max(0, x1)
    crop_y1 = max(0, y2 - CROP_OFFSET_Y_TOP)
    crop_x2 = min(width, x1 + CROP_OFFSET_X)
    crop_y2 = min(height, y2 - CROP_OFFSET_Y_BOTTOM)
    if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
        return
    crop = raw_frame[crop_y1:crop_y2, crop_x1:crop_x2]
    if crop.size:
        save_image(crop, path)


def save_additional_crops(
    raw_frame: np.ndarray,
    output_dir: Path,
    keys: Optional[Iterable[str]] = None,
) -> Dict[str, Path]:
    """Вырезает дополнительные зоны по фиксированным координатам."""

    height, width = raw_frame.shape[:2]
    saved: Dict[str, Path] = {}
    crop_keys = list(keys) if keys is not None else list(ADDITIONAL_CROPS.keys())
    for name in crop_keys:
        if name not in ADDITIONAL_CROPS:
            continue
        ((x1_px, y1_px), (x2_px, y2_px)) = ADDITIONAL_CROPS[name]
        x1 = max(0, min(width, x1_px))
        x2 = max(0, min(width, x2_px))
        y1 = max(0, min(height, y1_px))
        y2 = max(0, min(height, y2_px))
        if x2 <= x1 or y2 <= y1:
            continue
        crop = raw_frame[y1:y2, x1:x2]
        path = output_dir / f"{name}.png"
        save_image(crop, path)
        saved[name] = path
    return saved


def extract_additional_crops(
    raw_frame: np.ndarray,
    keys: Optional[Iterable[str]] = None,
) -> Dict[str, np.ndarray]:
    """Возвращает дополнительные зоны как numpy-массивы без сохранения."""

    height, width = raw_frame.shape[:2]
    saved: Dict[str, np.ndarray] = {}
    crop_keys = list(keys) if keys is not None else list(ADDITIONAL_CROPS.keys())
    for name in crop_keys:
        if name not in ADDITIONAL_CROPS:
            continue
        ((x1_px, y1_px), (x2_px, y2_px)) = ADDITIONAL_CROPS[name]
        x1 = max(0, min(width, x1_px))
        x2 = max(0, min(width, x2_px))
        y1 = max(0, min(height, y1_px))
        y2 = max(0, min(height, y2_px))
        if x2 <= x1 or y2 <= y1:
            continue
        crop = raw_frame[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        saved[name] = crop.copy()
    return saved


def extract_blue_tile_crop(raw_frame: np.ndarray, rect: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
    """Возвращает кроп с подписью спикера из голубой плитки."""

    x1, _, _, y2 = rect
    height, width = raw_frame.shape[:2]
    crop_x1 = max(0, x1)
    crop_y1 = max(0, y2 - CROP_OFFSET_Y_TOP)
    crop_x2 = min(width, x1 + CROP_OFFSET_X)
    crop_y2 = min(height, y2 - CROP_OFFSET_Y_BOTTOM)
    if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
        return None
    crop = raw_frame[crop_y1:crop_y2, crop_x1:crop_x2]
    if crop.size == 0:
        return None
    return crop.copy()


def run_ocr(crop_path: Path) -> str:
    """Запускает pytesseract для конкретного кропа."""

    image = cv2.imread(str(crop_path))
    if image is None:
        raise RuntimeError(f"Не удалось загрузить кроп: {crop_path}")
    return run_ocr_on_image(image)


def run_ocr_on_image(image: np.ndarray) -> str:
    """Запускает pytesseract для массива изображения."""

    try:
        import pytesseract
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "pytesseract не установлен. Установите его и укажите путь к tesseract.exe при необходимости."
        ) from exc

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    text = pytesseract.image_to_string(gray, lang="rus")
    return text.strip()


def run_and_print_ocr(
    targets: Dict[str, Path],
    debug: bool = False,
    verbose: bool = False,
) -> Dict[str, Optional[str]]:
    """Запускает OCR для указанных зон и, при необходимости, печатает результаты."""

    label_map = {
        "speaker_blue_tile": "Спикер в голубой плитке",
        "speaker_share_no_video": "Спикер шарит. Без видео",
        "speaker_not_sharer": "Спикер не тот кто шарит. Без видео",
        "speaker_share_with_video": "Спикер шарит. С видео",
    }
    results: Dict[str, Optional[str]] = {}
    should_print = debug or verbose or len(targets) > 1
    if debug:
        typer.echo("[DEBUG] OCR результаты:")
    elif verbose and should_print:
        typer.echo("OCR результаты:")
    for key, path in targets.items():
        label = label_map.get(key, key)
        if not path.exists():
            if should_print:
                typer.echo(f"  {label}: [файл отсутствует]")
            results[key] = None
            continue
        try:
            text = run_ocr(path)
        except RuntimeError as exc:
            if should_print:
                typer.echo(f"  {label}: ошибка OCR ({exc})")
            results[key] = None
        else:
            normalized = extract_person_name(text)
            results[key] = normalized
            if should_print:
                typer.echo(f"  {label}: {normalized or '[пусто]'}")
    return results


def select_final_name(results: Dict[str, Optional[str]]) -> Optional[str]:
    """Возвращает первое валидное ФИО в порядке приоритетов."""

    for key in CROP_ORDER:
        name = results.get(key)
        if name:
            return name
    return None


def process_crops_in_order(
    raw_frame: np.ndarray,
    output_dir: Path,
    start_index: int,
    initial_paths: Dict[str, Path],
    debug: bool,
) -> Dict[str, Optional[str]]:
    """Пошагово вырезает плашки по приоритету и выполняет OCR."""

    results: Dict[str, Optional[str]] = {}
    paths_cache = dict(initial_paths)
    for idx in range(start_index, len(CROP_ORDER)):
        key = CROP_ORDER[idx]
        if key in paths_cache:
            paths = {key: paths_cache[key]}
        else:
            new_paths = save_additional_crops(raw_frame, output_dir, keys=[key])
            paths_cache.update(new_paths)
            paths = new_paths
        if not paths:
            results[key] = None
            continue
        verbose = debug or len(results) > 0
        ocr_res = run_and_print_ocr(paths, debug=debug, verbose=verbose)
        results.update(ocr_res)
        if not debug and select_final_name(results):
            break
    return results


def extract_person_name(text: str) -> Optional[str]:
    """Находит ФИО (минимум имя+фамилия) в распознанном тексте."""

    tokens = NAME_TOKEN.findall(text)
    if len(tokens) >= 3:
        return " ".join(tokens[:3])
    if len(tokens) == 2:
        return " ".join(tokens)
    return None


def detect_name_from_frame(
    raw_frame: np.ndarray,
    tolerance: int = 8,
    min_area: float = 2_000,
) -> Optional[str]:
    """Возвращает имя спикера, найденное в кадре, либо None."""

    filtered_frame, _ = filter_blue(raw_frame, tolerance)
    rect = find_blue_rect(filtered_frame, min_area=min_area)

    if rect:
        blue_crop = extract_blue_tile_crop(raw_frame, rect)
        if blue_crop is not None:
            text = run_ocr_on_image(blue_crop)
            name = extract_person_name(text)
            if name:
                return name

    additional_crops = extract_additional_crops(raw_frame)
    for key in CROP_ORDER:
        if key == "speaker_blue_tile":
            continue
        crop = additional_crops.get(key)
        if crop is None:
            continue
        text = run_ocr_on_image(crop)
        name = extract_person_name(text)
        if name:
            return name
    return None


@app.command()
def run(
    video_path: Path = typer.Argument(..., help="Путь к видео"),
    timestamp: float = typer.Argument(..., help="Время в секундах"),
    tolerance: int = typer.Option(8, help="Допуск по оттенку голубого"),
    min_area: float = typer.Option(2_000, help="Минимальная площадь контура"),
    output_dir: Path = typer.Option(Path("data/frames/blue_detect"), help="Каталог для сохранения"),
    recognize_text: bool = typer.Option(False, help="Распознавать имена через pytesseract"),
    debug: bool = typer.Option(False, help="В режиме debug всегда обрабатываются все плашки"),
) -> None:
    """CLI-точка входа."""

    output_dir.mkdir(parents=True, exist_ok=True)
    raw_frame = extract_frame(video_path, timestamp)
    filtered_frame, mask = filter_blue(raw_frame, tolerance)
    save_image(raw_frame, output_dir / "frame_raw.png")
    save_image(filtered_frame, output_dir / "frame_filtered.png")
    save_image(mask, output_dir / "frame_mask.png")

    precomputed_paths: Dict[str, Path] = {}
    if debug:
        precomputed_paths = save_additional_crops(raw_frame, output_dir)

    rect = find_blue_rect(filtered_frame, min_area=min_area)
    if rect is None:
        typer.echo("Голубая рамка не найдена")
        if recognize_text:
            if debug:
                results = run_and_print_ocr(precomputed_paths or save_additional_crops(raw_frame, output_dir), debug=True, verbose=True)
            else:
                results = process_crops_in_order(raw_frame, output_dir, 1, {}, debug)
            final = select_final_name(results)
            typer.echo(f"Финальное имя: {final or '[не найдено]'}")
        raise typer.Exit(code=1)

    debug_path = output_dir / "frame_debug.png"
    save_image(draw_rect(filtered_frame, rect), debug_path)
    crop_path = output_dir / "speaker_blue_tile.png"
    save_crop(raw_frame, rect, crop_path)

    if recognize_text:
        if debug:
            paths = {"speaker_blue_tile": crop_path}
            paths.update(precomputed_paths or save_additional_crops(raw_frame, output_dir))
            results = run_and_print_ocr(paths, debug=True, verbose=True)
        else:
            initial = {"speaker_blue_tile": crop_path}
            results = process_crops_in_order(raw_frame, output_dir, 0, initial, debug)
        final = select_final_name(results)
        typer.echo(f"Финальное имя: {final or '[не найдено]'}")

    x1, y1, x2, y2 = rect
    typer.echo(f"Координаты рамки: x1={x1}, y1={y1}, x2={x2}, y2={y2}")
    typer.echo(f"Артефакты сохранены в: {output_dir}")


if __name__ == "__main__":
    app()
