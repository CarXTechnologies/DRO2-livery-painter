"""
DRO2 Livery Painter - the program window (Qt / PySide6) for livery_gen.py.

Frameless game-styled window built from the designer's mock-ups (1920x1040 design units, the whole UI scales
with the window like a game HUD). Features: synced zoom / pan of the
two previews, Space = temporary hand, quality / low-detail / cut-out zones, time estimate that learns from previous runs,
early result before the analysis, layer-count table, copy to the game's Generated_Stickers folder, low video
memory warning. UI language: English / Russian.
"""
from __future__ import annotations

import html
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))   # the embedded Python doesn't look next to the script
import flat_palette as fpal
from PySide6.QtCore import QByteArray, QEvent, QPoint, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (QBrush, QColor, QFont, QFontDatabase, QFontMetricsF, QGuiApplication, QIcon, QImage,
                           QLinearGradient, QPainter, QPainterPath, QPen, QPixmap, QPolygonF, QTransform)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (QAbstractSpinBox, QApplication, QColorDialog, QFileDialog, QMenu, QMessageBox,
                               QPlainTextEdit, QSpinBox, QToolTip, QWidget, QWidgetAction)

APP = "DRO2 Livery Painter"
VERSION = "1.0.4"         # shown next to the logo; the installer and the release build take it from here
HERE = Path(__file__).resolve().parent
ICONS = HERE / "assets" / "icons"
FONTS = HERE / "assets" / "fonts"
GEN = HERE / "livery_gen.py"
CANVAS = 1400
GAME_DIR = Path(os.environ.get("USERPROFILE", "~")) / "AppData/LocalLow/CarX Technologies/CarX Drift Racing Online 2/Generated_Stickers"
SETTINGS = Path(os.environ.get("APPDATA", str(HERE))) / APP / "settings.json"
# technical files (previews, analysis variants, run logs) live in the user's folder: the program folder may be
# read-only (Program Files). Each window's session folder is wiped on close.
USER_DATA = Path(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()) / APP
TMP_ROOT = USER_DATA / "temp"
CRASH_LOG = USER_DATA / "crash_log.txt"
TMP_PREFIX = "session_"
IMG_EXT = {".png", ".webp", ".jpg", ".jpeg"}
IMG_FORMATS = ("PNG", "JPEG", "WEBP")    # the only decoders used for a player's picture, whatever its extension says

BG_TOLERANCE = 15           # starting tolerance of the background eyedropper, %
CRASH_CODES = (3221225477, 3221226505, -1073741819, -1073740791)   # access violation / fail-fast: a native crash
RECOVER_WAIT = 8            # seconds for the graphics driver to come back before the generator is started again
RECOVER_TRIES = 2           # crashes in a row; a run that then works for RECOVER_CALM seconds gets its tries back
RECOVER_CALM = 180

PRESET_ARGS = [
    ["--iters", "500", "--greedy-batch", "256", "--greedy-rounds", "1"],
    [],
    ["--iters", "2500", "--greedy-rounds", "3"],   # same memory as Balanced: only longer polishing
    ["--iters", "2500", "--greedy-batch", "1024", "--greedy-rounds", "3", "--overshoot", "1.5"],   # Max quality
]
PRESET_MASKS = [0, 16, 32, 64]    # starting "Max masks" per preset (Fast, Balanced, Quality, Max); the player can type any value
SHAPE_ARGS = ["ellipse", "ellipse,rect", "ellipse,rect,tri", "ellipse,rect,tri,line"]
METHOD_ICONS = [["Shape_Circle.svg"], ["Shape_Circle.svg", "Shape_Square.svg"],
                ["Shape_Circle.svg", "Shape_Square.svg", "Shape_Triangle.svg"],
                ["Shape_Circle.svg", "Shape_Square.svg", "Shape_Triangle.svg", "Shape_Line.svg"]]
# seconds per 900 layers measured on an RTX 5070 Ti: (preset, lines?) -> (generation, analysis)
# the window replaces these with its own measurements after each finished run (settings["timing"])
DEFAULT_TIMING = {
    "0|0": (85, 45), "1|0": (170, 55), "2|0": (280, 75), "3|0": (360, 75),
    "0|1": (125, 70), "1|1": (246, 87), "2|1": (400, 120), "3|1": (520, 120),
    "cpu|0": (505, 235), "cpu|1": (730, 340),   # Ryzen 7 7800X3D; a weaker processor corrects it after one run
}
# no usable graphics card: one light preset only (the generator caps heavier settings on the CPU by itself too)
CPU_ARGS = ["--device", "cpu", "--iters", "600", "--res", "384", "--greedy-batch", "256", "--greedy-rounds", "1",
            "--overshoot", "1.2"]
# the same presets for the processor engine (engine/LiveryEngine.cs), the default way: quick enough for longer polishing
ENGINE_ARGS = [["--device", "cpu", "--face-weight", "5", "--iters", it, "--overshoot", ov]
               for it, ov in (("800", "1.5"), ("2500", "1.8"), ("4000", "2.0"), ("6000", "2.4"))]


def engine_timing(preset, lines):
    """First guess of (generation, analysis) seconds per 900 layers; one run on this PC corrects it."""
    k = (0.45, 1.0, 1.6, 2.6)[preset] * (1.3 if lines else 1.0)
    threads = os.cpu_count() or 8
    return (10 + 480 / threads) * k, 4 + 80 / threads     # measured: 32 fast threads 17 + 7 s, 4 slow cores 130 + 24 s


CPU_MAX_SECONDS = 15 * 60    # above this estimate the CPU mode warns that there are too many layers
PHASES = [  # regex, progress start, span, status key
    (re.compile(r"greedy (\d+)/(\d+)"), 0.02, 0.30, "st_greedy"),   # ~a third of the time on big layer counts
    (re.compile(r"joint#1\s+(\d+)/(\d+)"), 0.32, 0.40, "st_joint1"),
    (re.compile(r"joint#2\s+(\d+)/(\d+)"), 0.74, 0.13, "st_joint2"),
]
RX_GREEDY_INIT = re.compile(r"greedy init: (\d+) layers")

# ------------------------------------------------------------------ palette (from the mock-ups)
C_WHITE = QColor("#ffffff")
C_MUTED = QColor("#b7c2cd")
C_PANEL = QColor("#252626")
C_CTRL = QColor(20, 20, 20, 230)
C_CTRL_HOVER = QColor(36, 40, 44, 240)
C_LIME = QColor("#d6f608")
C_GREEN = QColor("#96d700")
C_CYAN_A = QColor("#35f2ff")
C_CYAN_B = QColor("#30bdfa")
C_DARK_TEXT = QColor("#282828")
C_BAR = QColor("#292929")
C_HATCH = QColor("#404040")
C_LOG = QColor("#919da9")
C_DIM = QColor("#757e87")
C_WARN = QColor("#ffe600")
C_ERROR = QColor("#ff4a4a")
C_CUT = QColor("#ff8a5c")
C_DISABLED_BG = QColor(183, 194, 205, 51)

STRINGS = {
    "en": {
        "livery_painter": "LIVERY PAINTER",
        "preset": "Preset:", "presets": ["Fast", "Balanced", "Quality", "Max quality"],
        "method": "Shapes:", "device": "Generation method:", "devices": ["CPU", "GPU"],
        "methods": ["Ellipses only", "Ellipses + rectangles", "Ellipses + rectangles + triangles", "All + lines"],
        "layers": "Layers:", "masks": "Max masks", "lines_max": "Lines at most", "lines_pct": "% of layers",
        "no_lines": "No lines in quality zones", "analyze": "Analysis: how many it needs",
        "generate": "GENERATE", "left": "~{t} left", "done_in": "Finished in {t}", "stop": "STOP",
        "source": "SOURCE", "result": "RESULT", "pick": "Select picture", "drop": "Drop the picture here",
        "result_empty": "The result will be here after it's finished generating", "n_layers": "{n} layers",
        "bg": "Background", "zone_strength": "Zone strength", "flat": "Flat colors", "flat_merge": "Merge similar",
        "tip_flat": "For pictures with flat fills: every layer is opaque and takes exactly one "
                    "of the picture's own colors - no in-between shades or halos.\nThe strip shows the colors found; "
                    "the slider merges similar shades (more = fewer colors).",
        "cols": ["Layers", "Similarity, dB", "Contours", "Zones, dB", "Outside outline"],
        "rec": "Recommended: {n} layers", "two_fit": " - two such pictures fit on one car",
        "to_game": "COPY TO GENERATED_STICKERS", "save_as": "SAVE JSON AS...", "save_all": "SAVE ALL VARIANTS",
        "copied_btn": "COPIED ✓",
        "log": "Log", "show_all": "Show all", "no_warn": "No warnings or errors",
        "copy": "Copy", "copy_all": "Copy all",
        "st_start": "Starting...", "st_greedy": "Placing layers", "st_joint1": "Refining all layers",
        "st_joint2": "Refining after pruning", "st_analysis": "Analysing layer count",
        "tip_preset": "Fast - a quick draft. Balanced - the usual choice.\nQuality - about 1.5x longer, a little more accurate in fine details.\nMax quality - about 2x longer than Balanced, the most accurate.",
        "tip_method": "Which shapes to paint with. \"All + lines\" adds thin lines for dark outlines.",
        "tip_layers": "How many layers the sticker gets. The game allows 3000 layers per car.",
        "tip_masks": "Mask layers cut holes and notches out of the shapes below them. 0 - no masks.\n"
                     "Set by the preset (Fast 0, Balanced 16, Quality 32, Max quality 64); you can type your own. The game allows 128 masks per sticker.",
        "tip_analyze": "After generation, check how many layers the picture really needs:\n"
                       "the table gets smaller variants to choose from.",
        "tip_lines": "At most this share of the layers is spent on lines.",
        "tip_no_lines": "Don't put lines inside quality zones (faces and other fine details).",
        "tip_hand": "Hand - move the zoomed previews.\nHold Space for the hand with any tool. Wheel - zoom, double-click - reset the view.",
        "tip_hi": "Quality zone - circle faces and important details, they get more layers.\n"
                  "Click a zone to select and drag it, right-click or Delete removes it.\n"
                  "Right-click this button: ellipse or rectangle.",
        "tip_lo": "Low-detail zone - areas that may be simplified, frees layers for the rest.\n"
                  "Click a zone to select and drag it, right-click or Delete removes it.\n"
                  "Right-click this button: ellipse or rectangle.",
        "tip_cut": "Cut-out zone - everything inside becomes transparent and gets no layers. The picture file is not changed.\n"
                   "Click a zone to select and drag it, right-click or Delete removes it.\n"
                   "Right-click this button: ellipse, rectangle or lasso.\n"
                   "Lasso: click point by point, close it with a click on the first point or a double-click, Esc - cancel.",
        "tip_bg_tool": "Remove a plain background: click it, and everything of this colour connected to that point becomes transparent.\n"
                       "The same colour inside the character (eyes, clothes) stays. Gaps closed off by the character need a click of their own.\n"
                       "Too much or too little removed - move the tolerance slider. Right-click, Alt+click or Delete brings the background back.",
        "tolerance": "Tolerance",
        "cut_label": "Cut out", "cut_all": "Everything is cut out - there is nothing to paint",
        "tip_clear": "Remove all zones",
        "tip_bg": "Preview background colour - pick the colour of the car",
        "tip_path": "Choose another picture (or drop a file here)",
        "tip_generate": "Estimated time on this PC (learns from your previous runs)",
        "tip_stop": "Stop the generation. If the main result is ready it is kept.",
        "tip_table": "dB - similarity to the source, higher = more accurate, +1 dB is visible by eye.\n"
                     "Contours - % of the source's edges reproduced in place.\n"
                     "Zones - similarity inside the quality zones. Outside outline - paint spilled past the picture.",
        "tip_to_game": "Copy the selected variant (JSON + preview) to the game folder.\n"
                       "In the game: \"Import generated sticker\".",
        "tip_save_as": "Save the selected variant's JSON anywhere",
        "tip_save_all": "Save every variant of the table and the analysis sheet to a folder",
        "tip_show_all": "Show the whole log, not only warnings and errors",
        "tip_lang": "Interface language", "tip_min": "Minimise", "tip_max": "Maximise / restore", "tip_close": "Close",
        "result_saved": "Result saved: {path}", "st_stopped": "Stopped",
        "st_stopped_saved": "Stopped - the {n}-layer result is saved",
        "error_exit": "Generation failed (code {code}) - turn on \"Show all\" to see the details",
        "error_crash": "The generator crashed (code {code}) - usually a graphics driver or hardware hiccup. Try again; if it repeats, update the NVIDIA driver and turn off GPU / memory overclocking",
        "recovering": "The generator crashed (a graphics driver hiccup) - continuing from the last saved point in {s} s, attempt {i} of {n}",
        "recovered": "Generation continues",
        "st_recover": "Waiting for the graphics driver",
        "in_game": "Already in the game: {n} layers", "prev_result": "Previous generation: {n} layers, not copied to the game",
        "no_preview": "This result has no preview, but it can be copied and saved",
        "ask_copy": "Copy the {n}-layer result to the game before closing?",
        "vram_low": "Only {free:.1f} GB of video memory is free (another program, e.g. the game, is using it).\n\n"
                    "Generation may run many times slower. Close the game first?\n\nStart anyway?",
        "vram_log": "Another program (a game?) is using a lot of video memory - close it, otherwise generation can be many times slower",
        "vram_heavy": "These settings need almost all video memory - if generation gets slow, choose fewer layers or the Balanced preset",
        "vram_ok": "Video memory is free again - back to full speed",
        "not_square": "Not square {w}x{h} - it will be padded to a square with transparent margins",
        "no_alpha": "No transparent background - use background remover tool (eyedropper icon) or else the background will be generated with layers too.",
        "no_cuda": "NVIDIA graphics card (CUDA) not found - generation will be very slow",
        "presets_cpu": ["For CPU"],
        "tip_preset_cpu": "No suitable NVIDIA graphics card found - only the light CPU preset is available:\nfaster on the processor, a somewhat simpler result.",
        "engine_mode": "No suitable NVIDIA graphics card found - generation runs on the processor",
        "engine_off": "The processor engine doesn't start (an antivirus may be blocking it) - generation runs on the graphics card",
        "tip_device": "What does the work.\nCPU - the processor: fast, works on any PC and leaves the video memory to the game.\n"
                      "GPU - an NVIDIA graphics card: about the same quality, but usually slower and needs free video memory.\n"
                      "The time for the current settings is shown on the button below.",
        "tip_device_no_gpu": "Generation runs on the processor.\nGPU is not available: no suitable NVIDIA graphics card found.",
        "tip_device_no_cpu": "Generation runs on the graphics card.\nCPU is not available: the processor engine doesn't start, an antivirus may be blocking it.",
        "cpu_mode": "No suitable NVIDIA graphics card found - the light CPU preset is on: faster, but a somewhat simpler result",
        "cpu_too_many": "Too many layers for CPU generation: estimated time is ~{t}!",
        "load_fail": "Can't open the picture: {err}",
        "driver_old": "The NVIDIA driver is too old for this program - update it (nvidia.com/drivers or the NVIDIA App), "
                      "otherwise generation runs on the processor and is very slow",
        "gpu_unsupported": "This NVIDIA graphics card is too old for the installed PyTorch - generation can't use it",
        "oom_gpu": "Not enough video memory. Close the game and other heavy programs, or choose the \"Fast\" preset or fewer layers, and try again",
        "oom_ram": "Not enough memory (RAM). Close other programs, or choose the \"Fast\" preset or fewer layers, and try again",
        "write_fail": "Can't write {path}: {err}. Check that the folder is not read-only and the disk is not full",
        "save_hint": "The result is not lost - use \"Save as\" to put it into another folder",
        "crash": "Unexpected error. Details are saved to:\n{path}\n\nPlease send this file to the developers.",
        "open_title": "Picture for the livery", "images": "Images", "all_files": "All files",
        "exists": "\"{name}\" already exists in the Generated_Stickers folder. Replace it?",
        "copied": "Copied to {dir}: {a}, {b}",
        "save_all_title": "Folder for all variants", "saved_all": "Saved {n} files to {dir}",
        "yes": "Yes", "no": "No",
    },
    "ru": {
        "livery_painter": "LIVERY PAINTER",
        "preset": "Пресет:", "presets": ["Быстро", "Баланс", "Качество", "Макс. качество"],
        "method": "Формы:", "device": "Метод генерации:", "devices": ["ЦП", "ГПУ"],
        "methods": ["Только эллипсы", "Эллипсы + прямоугольники", "Эллипсы + прямоугольники + треугольники", "Все + линии"],
        "layers": "Слоев:", "masks": "Макс. масок", "lines_max": "Линии не больше", "lines_pct": "% слоев",
        "no_lines": "Без линий в зонах качества", "analyze": "Анализ: сколько слоев нужно",
        "generate": "СГЕНЕРИРОВАТЬ", "left": "~{t} осталось", "done_in": "Завершено за {t}", "stop": "СТОП",
        "source": "ИСХОДНИК", "result": "РЕЗУЛЬТАТ", "pick": "Выбрать картинку", "drop": "Отпустите картинку здесь",
        "result_empty": "Результат появится здесь после генерации", "n_layers": "{n} слоев",
        "bg": "Фон", "zone_strength": "Сила зоны", "flat": "Плоские цвета", "flat_merge": "Сведение похожих",
        "tip_flat": "Для картинок с плоскими заливками: каждый слой непрозрачный и берет "
                    "ровно один из цветов самой картинки - без промежуточных оттенков и ореолов.\nПолоска - найденные цвета, "
                    "ползунок сводит похожие оттенки (больше = меньше цветов).",
        "cols": ["Слоев", "Схожесть, dB", "Контуры", "Зоны, dB", "За контуром"],
        "rec": "Рекомендовано: {n} слоев", "two_fit": " - на машину влезут 2 такие картинки",
        "to_game": "КОПИРОВАТЬ В GENERATED_STICKERS", "save_as": "СОХРАНИТЬ JSON КАК...", "save_all": "СОХРАНИТЬ ВСЕ ВАРИАНТЫ",
        "copied_btn": "СКОПИРОВАНО ✓",
        "log": "Журнал", "show_all": "Показать все", "no_warn": "Предупреждений и ошибок нет",
        "copy": "Копировать", "copy_all": "Копировать все",
        "st_start": "Запуск...", "st_greedy": "Расстановка слоев", "st_joint1": "Доводка всех слоев",
        "st_joint2": "Доводка после урезания", "st_analysis": "Анализ числа слоев",
        "tip_preset": "Быстро - быстрый черновик. Баланс - обычный выбор.\nКачество - примерно в 1,5 раза дольше, чуть точнее в мелких деталях.\nМакс. качество - примерно в 2 раза дольше Баланса, самое точное.",
        "tip_method": "Какими фигурами рисовать. \"Все + линии\" добавляет тонкие линии для темной обводки.",
        "tip_layers": "Сколько слоев будет в стикере. В игре лимит - 3000 слоев на машину.",
        "tip_masks": "Слои-маски вырезают дыры и выемки в фигурах под ними. 0 - без масок.\n"
                     "Ставится пресетом (Быстро 0, Баланс 16, Качество 32, Макс. качество 64), можно вписать свое. В игре лимит - 128 масок на стикер.",
        "tip_analyze": "После генерации проверить, сколько слоев реально нужно:\n"
                       "в таблице появятся варианты поменьше.",
        "tip_lines": "Не больше этой доли слоев уйдет на линии.",
        "tip_no_lines": "Не ставить линии внутри зон качества (лица и другие мелкие детали).",
        "tip_hand": "Рука - сдвиг приближенного превью.\nЗажмите Пробел - рука при любом инструменте. Колесо - зум, двойной клик - сброс вида.",
        "tip_hi": "Зона качества - обведите лица и важные детали, там будет больше слоев.\n"
                  "Клик по зоне - выделить и перетащить, ПКМ или Delete - удалить.\n"
                  "ПКМ по этой кнопке - эллипс или прямоугольник.",
        "tip_lo": "Зона экономии - что можно не детализировать, освобождает слои для остального.\n"
                  "Клик по зоне - выделить и перетащить, ПКМ или Delete - удалить.\n"
                  "ПКМ по этой кнопке - эллипс или прямоугольник.",
        "tip_cut": "Зона отрезания - все внутри станет прозрачным, слои туда не уйдут. Файл картинки не меняется.\n"
                   "Клик по зоне - выделить и перетащить, ПКМ или Delete - удалить.\n"
                   "ПКМ по этой кнопке - эллипс, прямоугольник или лассо.\n"
                   "Лассо: ставьте точки кликами, замкните кликом по первой точке или двойным кликом, Esc - отмена.",
        "tip_bg_tool": "Убрать однотонный фон: щелкните по нему - все место этого цвета, связанное с точкой, станет прозрачным.\n"
                       "Такой же цвет внутри персонажа (глаза, одежда) останется. По просветам, замкнутым персонажем, щелкните отдельно.\n"
                       "Убралось лишнее или не все - подвиньте ползунок допуска. ПКМ, Alt+клик или Delete - вернуть фон.",
        "tolerance": "Допуск",
        "cut_label": "Отрезано", "cut_all": "Отрезана вся картинка - рисовать нечего",
        "tip_clear": "Удалить все зоны",
        "tip_bg": "Цвет фона превью - подберите под цвет машины",
        "tip_path": "Выбрать другую картинку (или перетащите файл сюда)",
        "tip_generate": "Оценка времени на этом ПК (уточняется по вашим прошлым генерациям)",
        "tip_stop": "Остановить генерацию. Если основной результат уже готов, он сохранится.",
        "tip_table": "dB - схожесть с исходником, выше = точнее, +1 dB заметно на глаз.\n"
                     "Контуры - % краев исходника, повторенных на своем месте.\n"
                     "Зоны - схожесть внутри зон качества. За контуром - краска, вылезшая за картинку.",
        "tip_to_game": "Скопировать выбранный вариант (JSON + превью) в папку игры.\n"
                       "В игре: \"Импорт сгенерированного стикера\".",
        "tip_save_as": "Сохранить JSON выбранного варианта в любую папку",
        "tip_save_all": "Сохранить все варианты из таблицы и лист анализа в папку",
        "tip_show_all": "Показывать весь журнал, а не только предупреждения и ошибки",
        "tip_lang": "Язык интерфейса", "tip_min": "Свернуть", "tip_max": "Развернуть / восстановить", "tip_close": "Закрыть",
        "result_saved": "Результат сохранен: {path}", "st_stopped": "Остановлено",
        "st_stopped_saved": "Остановлено - результат на {n} слоев сохранен",
        "error_exit": "Генерация завершилась с ошибкой (код {code}) - включите \"Показать все\", чтобы увидеть подробности",
        "error_crash": "Генератор аварийно завершился (код {code}) - обычно это сбой драйвера видеокарты или железа. Запустите ещё раз; если повторяется - обновите драйвер NVIDIA и отключите разгон видеокарты и памяти",
        "recovering": "Генератор аварийно завершился (сбой драйвера видеокарты) - продолжу с последней сохраненной точки через {s} с, попытка {i} из {n}",
        "recovered": "Генерация продолжается",
        "st_recover": "Ожидание драйвера видеокарты",
        "in_game": "Уже в игре: {n} слоев", "prev_result": "Прошлая генерация: {n} слоев, в игру не скопирована",
        "no_preview": "У этого результата нет превью, но его можно скопировать и сохранить",
        "ask_copy": "Скопировать результат на {n} слоев в игру перед закрытием?",
        "vram_low": "Свободно всего {free:.1f} ГБ видеопамяти (ее занимает другая программа, например игра).\n\n"
                    "Генерация может идти в разы медленнее. Лучше сначала закрыть игру.\n\nВсе равно запустить?",
        "vram_log": "Другая программа (игра?) занимает много видеопамяти - закройте её, иначе генерация может идти в разы медленнее",
        "vram_heavy": "Этим настройкам нужна почти вся видеопамять - если генерация пойдёт медленно, уменьшите число слоёв или выберите пресет «Баланс»",
        "vram_ok": "Видеопамять освободилась - скорость восстановлена",
        "not_square": "Не квадрат {w}x{h} - будет дополнен до квадрата прозрачными полями",
        "no_alpha": "Нет прозрачного фона - уберите его инструментом удаления фона (значок пипетки), иначе фон тоже будет нарисован слоями.",
        "no_cuda": "Видеокарта NVIDIA (CUDA) не найдена - генерация будет очень медленной",
        "presets_cpu": ["Для процессора"],
        "tip_preset_cpu": "Подходящая видеокарта NVIDIA не найдена - доступен только облегчённый режим для процессора:\nбыстрее, но результат немного проще.",
        "engine_mode": "Подходящая видеокарта NVIDIA не найдена - генерация идет на процессоре",
        "engine_off": "Движок для процессора не запускается (возможно, его блокирует антивирус) - генерация идет на видеокарте",
        "tip_device": "Что выполняет генерацию.\nЦП - процессор: быстро, работает на любом ПК и не занимает видеопамять, она остается игре.\n"
                      "ГПУ - видеокарта NVIDIA: качество примерно такое же, но обычно дольше и нужна свободная видеопамять.\n"
                      "Время для текущих настроек показано на кнопке ниже.",
        "tip_device_no_gpu": "Генерация идет на процессоре.\nГПУ недоступен: подходящая видеокарта NVIDIA не найдена.",
        "tip_device_no_cpu": "Генерация идет на видеокарте.\nЦП недоступен: движок для процессора не запускается, возможно, его блокирует антивирус.",
        "cpu_mode": "Подходящая видеокарта NVIDIA не найдена - включён облегчённый режим для процессора: быстрее, но результат немного проще",
        "cpu_too_many": "Слишком много слоёв для генерации на процессоре: примерно {t}!",
        "load_fail": "Не удалось открыть картинку: {err}",
        "driver_old": "Драйвер NVIDIA слишком старый для программы - обновите его (nvidia.ru/drivers или NVIDIA App), "
                      "иначе генерация пойдет на процессоре и будет очень медленной",
        "gpu_unsupported": "Эта видеокарта NVIDIA слишком старая для установленного PyTorch - генерация не сможет ее использовать",
        "oom_gpu": "Не хватило видеопамяти. Закройте игру и другие тяжелые программы или выберите пресет \"Быстро\" или меньше слоев и запустите снова",
        "oom_ram": "Не хватило оперативной памяти. Закройте другие программы или выберите пресет \"Быстро\" или меньше слоев и запустите снова",
        "write_fail": "Не удалось записать {path}: {err}. Проверьте, что папка доступна для записи и на диске есть место",
        "save_hint": "Результат не потерян - сохраните его в другую папку кнопкой \"Сохранить как\"",
        "crash": "Непредвиденная ошибка. Подробности сохранены в файл:\n{path}\n\nПожалуйста, отправьте его разработчикам.",
        "open_title": "Картинка для ливреи", "images": "Изображения", "all_files": "Все файлы",
        "exists": "В папке Generated_Stickers уже есть \"{name}\". Заменить?",
        "copied": "Скопировано в {dir}: {a}, {b}",
        "save_all_title": "Папка для всех вариантов", "saved_all": "Сохранено файлов: {n} в {dir}",
        "yes": "Да", "no": "Нет",
    },
}


def system_lang():
    try:
        import ctypes
        primary = ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3FF
        return "ru" if primary == 0x19 else "en"
    except Exception:
        return "en"


def load_settings():
    try:
        return json.loads(SETTINGS.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_settings(data):
    try:
        SETTINGS.parent.mkdir(parents=True, exist_ok=True)
        SETTINGS.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except OSError:
        pass


def copy_file(src, dst):
    """shutil.copy that is fine with copying a file onto itself."""
    if not (Path(dst).exists() and os.path.samefile(src, dst)):
        shutil.copy(src, dst)


def game_stem(name):
    """How a picture's results are named in the game folder (without the layer count)."""
    return name.replace(" ", "_")


def find_results(src: Path):
    """Earlier results of this picture: copied to the game and saved next to the picture, newest first."""
    found = []
    for folder, stem, sep, game in ((GAME_DIR, game_stem(src.stem), "_", True), (src.parent, src.stem, ".gen", False)):
        rx = re.compile(re.escape(stem + sep) + r"(\d+)\.json", re.IGNORECASE)
        try:
            for f in folder.iterdir():
                m = rx.fullmatch(f.name)
                if m:
                    found.append({"layers": int(m.group(1)), "json": str(f), "png": str(f.with_suffix(".png")),
                                  "game": game, "old": True, "time": f.stat().st_mtime})
        except OSError:
            pass
    found.sort(key=lambda r: -r["time"])
    rows, data = {}, {}
    for r in found:
        try:
            body = Path(r["json"]).read_bytes()
            if not json.loads(body).get("shapes"):
                continue
        except (OSError, ValueError, AttributeError):
            continue
        n = r["layers"]
        if n not in rows:
            rows[n], data[n] = r, body
        elif body == data[n]:          # the same result in both places
            rows[n]["game"] = rows[n]["game"] or r["game"]
            if not Path(rows[n]["png"]).exists():
                rows[n]["png"] = r["png"]
    return sorted(rows.values(), key=lambda r: -r["time"])


def fmt_time(sec):
    sec = int(max(0, sec))
    return f"{sec // 60}:{sec % 60:02d}"


# ------------------------------------------------------------------ scale, fonts, icons
K = 1.0   # window size / design size (1920x1040); every size below is in design units


def px(v):
    return int(round(v * K))


def pf(v):
    return v * K


FAMILIES = {}


def load_fonts():
    for key, fn in (("unb", "Unbounded-Bold.ttf"), ("b", "VelaSans-Bold.ttf"), ("xb", "VelaSans-ExtraBold.ttf")):
        fid = QFontDatabase.addApplicationFont(str(FONTS / fn))
        fams = QFontDatabase.applicationFontFamilies(fid) if fid >= 0 else []
        FAMILIES[key] = fams[0] if fams else "Segoe UI"
    app_font = QFont(FAMILIES["b"])          # default for everything not styled explicitly (dialogs, fallbacks)
    app_font.setPixelSize(13)
    app_font.setWeight(QFont.Weight.Bold)
    QApplication.setFont(app_font)


def font(kind, size):
    f = QFont(FAMILIES.get(kind, "Segoe UI"))
    f.setPixelSize(max(6, round(size * K)))
    f.setWeight(QFont.Weight.ExtraBold if kind == "xb" else QFont.Weight.Bold)
    return f


_icon_cache: dict = {}


def icon(name, color, w, h=None, dpr=1.0):
    """White SVG from assets/icons recoloured (every 'white' in the file becomes `color`)."""
    h = h or w
    c = QColor(color)
    key = (name, c.rgba(), int(w), int(h), dpr)
    pm = _icon_cache.get(key)
    if pm is None:
        data = (ICONS / name).read_text(encoding="utf-8").replace('"white"', f'"{c.name()}"')
        r = QSvgRenderer(QByteArray(data.encode("utf-8")))
        img = QImage(max(1, int(w * dpr)), max(1, int(h * dpr)), QImage.Format.Format_ARGB32_Premultiplied)
        img.fill(0)
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setOpacity(c.alphaF())
        r.render(p)
        p.end()
        pm = QPixmap.fromImage(img)
        pm.setDevicePixelRatio(dpr)
        _icon_cache[key] = pm
    return pm


def png(name, w, h, dpr=1.0):
    key = ("png", name, int(w), int(h), dpr)
    pm = _icon_cache.get(key)
    if pm is None:
        src = QPixmap(str(ICONS / name))
        pm = src.scaled(QSize(max(1, int(w * dpr)), max(1, int(h * dpr))), Qt.AspectRatioMode.IgnoreAspectRatio,
                        Qt.TransformationMode.SmoothTransformation)
        pm.setDevicePixelRatio(dpr)
        _icon_cache[key] = pm
    return pm


def text_w(text, fnt):
    return QFontMetricsF(fnt).horizontalAdvance(text)


def draw_text(p, rect, text, fnt, color, align=Qt.AlignmentFlag.AlignLeft, outline=None, ow=0.0):
    """Single line, caps centred vertically in `rect`. Optional outline (stroke under the fill)."""
    fm = QFontMetricsF(fnt)
    w = fm.horizontalAdvance(text)
    if align & Qt.AlignmentFlag.AlignHCenter:
        x = rect.center().x() - w / 2
    elif align & Qt.AlignmentFlag.AlignRight:
        x = rect.right() - w
    else:
        x = rect.left()
    y = rect.center().y() + fm.capHeight() / 2
    if outline is not None:
        path = QPainterPath()
        path.addText(QPointF(x, y), fnt, text)
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.strokePath(path, QPen(QColor(outline), ow, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.fillPath(path, QColor(color))
        p.restore()
    else:
        p.setFont(fnt)
        p.setPen(QColor(color))
        p.drawText(QPointF(x, y), text)
    return w


def chevron(p, cx, cy, color, up=False, size=1.0):
    """Small 'V' arrow like in the mock-ups (9x6 design units)."""
    w, h = pf(9) * size, pf(6) * size
    path = QPainterPath()
    if up:
        path.moveTo(cx - w / 2, cy + h / 2); path.lineTo(cx, cy - h / 2); path.lineTo(cx + w / 2, cy + h / 2)
    else:
        path.moveTo(cx - w / 2, cy - h / 2); path.lineTo(cx, cy + h / 2); path.lineTo(cx + w / 2, cy - h / 2)
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QPen(QColor(color), max(1.2, pf(1.8)), Qt.PenStyle.SolidLine, Qt.PenCapStyle.SquareCap, Qt.PenJoinStyle.MiterJoin))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(path)
    p.restore()


def luminance(c):
    return 0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()


def make_background(wl, hl, k, dpr):
    """Window background from the mock-up: dark fill, diagonal 10 % black stripes, dark + blue gradients at the
    bottom. Computed in float and dithered with light noise so the long gradients don't show banding."""
    W, H = max(1, int(wl * dpr)), max(1, int(hl * dpr))
    s = k * dpr                                             # physical px per design unit
    xd = (np.arange(W, dtype=np.float32) + 0.5) / s
    yd = (np.arange(H, dtype=np.float32) + 0.5) / s
    hd = H / s
    # '/' stripes: band i spans [x0_i, x0_i + 198] at the bottom of the 1080-high design frame and leans right going up
    u = xd[None, :] - 1.024 * (1080.0 - yd[:, None]) + 1421.0
    m = np.mod(u, 474.6)
    cover = np.clip(np.minimum(m, 198.0 - m) * s + 0.5, 0.0, 1.0)       # 1-px soft edges
    shade = 1.0 - 0.10 * cover
    yb = yd - hd + 1040.0                                   # gradients are anchored to the window bottom
    a_dark = np.clip((yb - 882.0) / 198.0, 0.0, 1.0)[:, None]
    a_blue = np.clip((yb - 441.0) / 639.0, 0.0, 1.0)[:, None] ** 2.5     # curve fitted to the mock-up render
    base = np.array([20.4, 22.2, 24.9], np.float32)
    img = base[None, None, :] * shade[:, :, None]
    img = img * (1 - a_dark[:, :, None]) + 20.0 * a_dark[:, :, None]
    img = img * (1 - a_blue[:, :, None]) + np.array([51, 94, 134], np.float32) * a_blue[:, :, None]
    rng = np.random.default_rng(7)
    img += (rng.random((H, W, 1), dtype=np.float32) + rng.random((H, W, 1), dtype=np.float32) - 1.0) * 1.2
    arr = np.ascontiguousarray(np.clip(img + 0.5, 0, 255).astype(np.uint8))
    qi = QImage(arr.data, W, H, 3 * W, QImage.Format.Format_RGB888).copy()
    pm = QPixmap.fromImage(qi)
    pm.setDevicePixelRatio(dpr)
    return pm


class TaskbarProgress:
    """Progress on the window's taskbar button (Windows ITaskbarList3), like Explorer when it copies files."""
    NONE, INDETERMINATE, NORMAL, ERROR, PAUSED = 0, 1, 2, 4, 8

    def __init__(self):
        self.ptr = None
        if os.name != "nt":
            return
        try:
            import ctypes
            import uuid
            from ctypes import wintypes

            class GUID(ctypes.Structure):
                _fields_ = [("data", ctypes.c_ubyte * 16)]
            guid = lambda txt: GUID.from_buffer_copy(uuid.UUID(txt).bytes_le)
            ctypes.windll.ole32.CoInitialize(None)          # already done by Qt: returns S_FALSE
            clsid, iid = guid("56FDF344-FD6D-11d0-958A-006097C9A090"), guid("c43dc798-95d1-4bea-9030-bb99e2983a1a")   # ITaskbarList4 (has the ITaskbarList3 progress calls)
            ptr = ctypes.c_void_p()
            ctypes.oledll.ole32.CoCreateInstance(ctypes.byref(clsid), None, 1, ctypes.byref(iid), ctypes.byref(ptr))
            vt = ctypes.cast(ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
            fn = ctypes.WINFUNCTYPE
            fn(ctypes.c_long, ctypes.c_void_p)(vt[3])(ptr)                        # HrInit
            self._value = fn(ctypes.c_long, ctypes.c_void_p, wintypes.HWND, ctypes.c_ulonglong, ctypes.c_ulonglong)(vt[9])
            self._state = fn(ctypes.c_long, ctypes.c_void_p, wintypes.HWND, ctypes.c_int)(vt[10])
            self.ptr = ptr
        except Exception:
            self.ptr = None

    def set(self, hwnd, value=None, state=NORMAL):
        if not self.ptr or not hwnd:
            return
        try:
            self._state(self.ptr, hwnd, state)
            if value is not None and state != self.NONE:
                self._value(self.ptr, hwnd, int(max(0.0, min(1.0, value)) * 1000), 1000)
        except Exception:
            pass


# ------------------------------------------------------------------ small widgets
class Hoverable(QWidget):
    clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.hover = False
        self.down = False
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def enterEvent(self, e):
        self.hover = True
        self.update()

    def leaveEvent(self, e):
        self.hover = False
        self.down = False
        self.update()

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.down = True
            self.update()
        else:
            e.ignore()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and self.down:
            self.down = False
            self.update()
            if self.rect().contains(e.position().toPoint()):
                self.clicked.emit()

    def changeEvent(self, e):
        if e.type() == QEvent.Type.EnabledChange:
            self.setCursor(Qt.CursorShape.PointingHandCursor if self.isEnabled() else Qt.CursorShape.ArrowCursor)
            self.update()
        super().changeEvent(e)

    def dpr(self):
        return self.devicePixelRatioF()


class Text(QWidget):
    def __init__(self, parent, get, kind="b", size=16, color=C_WHITE, upper=False):
        super().__init__(parent)
        self.get, self.kind, self.size, self.color, self.upper = get, kind, size, QColor(color), upper

    def text(self):
        s = self.get()
        return s.upper() if self.upper else s

    def want_w(self):
        return int(text_w(self.text(), font(self.kind, self.size))) + 2

    def paintEvent(self, e):
        p = QPainter(self)
        c = QColor(self.color)
        if not self.isEnabled():
            c.setAlpha(90)
        draw_text(p, QRectF(self.rect()), self.text(), font(self.kind, self.size), c)


class CheckBox(Hoverable):
    toggled = Signal(bool)

    def __init__(self, parent, get, checked=True, size=14):
        super().__init__(parent)
        self.get, self.checked, self.size = get, checked, size
        self.clicked.connect(self._toggle)

    def _toggle(self):
        self.checked = not self.checked
        self.update()
        self.toggled.emit(self.checked)

    def want_w(self):
        return px(29) + int(text_w(self.get().upper(), font("xb", self.size))) + 2

    def paintEvent(self, e):
        p = QPainter(self)
        if not self.isEnabled():
            p.setOpacity(0.35)
        b = px(20) if self.size >= 14 else px(17)
        y = (self.height() - b) / 2
        if self.checked:
            col = QColor("#b4f21a") if self.hover else C_GREEN
            p.drawPixmap(QPointF(0, y), icon("checkbox_full.svg", col, b, b, self.dpr()))
        else:
            col = C_WHITE if self.hover else C_MUTED
            p.drawPixmap(QPointF(0, y), icon("checkbox_empty.svg", col, b, b, self.dpr()))
        draw_text(p, QRectF(b + pf(9), 0, self.width(), self.height()), self.get().upper(), font("xb", self.size),
                  C_WHITE if self.hover else C_MUTED)


class Spin(QWidget):
    """White number box with small up / down arrows (mock-up 'Component 1127')."""
    valueChanged = Signal(int)

    def __init__(self, parent, lo, hi, step, val):
        super().__init__(parent)
        self.sb = QSpinBox(self)
        self.sb.setRange(lo, hi)
        self.sb.setSingleStep(step)
        self.sb.setValue(val)
        self.sb.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.sb.setFrame(False)
        self.sb.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.sb.setStyleSheet("QSpinBox{background:transparent;border:none;color:#000000;padding:0px;"
                              "selection-background-color:#30bdfa;selection-color:#000000;}"
                              "QSpinBox:disabled{color:rgba(0,0,0,110);}")
        self.sb.valueChanged.connect(self.valueChanged)
        self.hover_arrow = 0
        self.setMouseTracking(True)

    def value(self):
        return self.sb.value()

    def apply_scale(self):
        self.sb.setFont(font("b", 16))
        self.sb.lineEdit().setFont(font("b", 16))
        self.sb.lineEdit().setTextMargins(0, 0, 0, 0)
        self.sb.setGeometry(px(8), 0, max(10, self.width() - px(8) - px(17)), self.height())

    def resizeEvent(self, e):
        self.apply_scale()

    def _arrow_at(self, pos):
        if pos.x() < self.width() - px(17):
            return 0
        return 1 if pos.y() < self.height() / 2 else -1

    def mouseMoveEvent(self, e):
        a = self._arrow_at(e.position())
        if a != self.hover_arrow:
            self.hover_arrow = a
            self.setCursor(Qt.CursorShape.PointingHandCursor if a else Qt.CursorShape.ArrowCursor)
            self.update()

    def leaveEvent(self, e):
        self.hover_arrow = 0
        self.update()

    def mousePressEvent(self, e):
        a = self._arrow_at(e.position())
        if a > 0:
            self.sb.stepUp()
        elif a < 0:
            self.sb.stepDown()

    def wheelEvent(self, e):
        if self.isEnabled():
            (self.sb.stepUp if e.angleDelta().y() > 0 else self.sb.stepDown)()

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(255, 255, 255, 230 if self.isEnabled() else 80))
        cx = self.width() - pf(9)
        h = self.height()
        for up, cy in ((True, h * 0.31), (False, h * 0.69)):
            hot = self.isEnabled() and self.hover_arrow == (1 if up else -1)
            chevron(p, cx, cy, QColor("#1a8fd0") if hot else QColor(0, 0, 0, 255 if self.isEnabled() else 90), up=up)


class MenuRow(Hoverable):
    def __init__(self, parent, text, icons, selected, width, height):
        super().__init__(parent)
        self.text, self.icons, self.selected = text, icons, selected
        self.setFixedSize(width, height)

    def paintEvent(self, e):
        p = QPainter(self)
        if self.hover:
            p.fillRect(self.rect(), QColor(255, 255, 255, 22))
        if self.selected:
            p.fillRect(QRectF(0, 0, pf(3), self.height()), C_LIME)
        col = C_WHITE if (self.hover or self.selected) else C_MUTED
        w = draw_text(p, QRectF(pf(15), 0, self.width(), self.height()), self.text, font("b", 13), col)
        if self.icons:
            draw_shape_icons(p, pf(15) + w + pf(10), self.height() / 2, self.icons, col, self.dpr(), scale=0.8)


MENU_QSS = "QMenu{background:rgba(20,20,20,245);border:1px solid #33383d;padding:2px 0px;}"


def popup_menu(owner, entries, selected, width, global_pos):
    """entries: list of (text, icons); returns chosen index or None."""
    m = QMenu(owner)
    m.setStyleSheet(MENU_QSS)
    chosen = []
    h = px(34)
    for i, (txt, icons) in enumerate(entries):
        row = MenuRow(m, txt, icons, i == selected, width, h)
        act = QWidgetAction(m)
        act.setDefaultWidget(row)
        m.addAction(act)
        row.clicked.connect(lambda i=i: (chosen.append(i), m.close()))
    m.exec(global_pos)
    return chosen[0] if chosen else None


def draw_shape_icons(p, x, cy, names, color, dpr, scale=1.0):
    """Shape icons of a generation method: circle, square, triangle, line (22 design units high)."""
    s = pf(22) * scale
    for n in names:
        if n == "Shape_Triangle.svg":
            t = s * 29 / 22
            p.drawPixmap(QPointF(x, cy - s / 2 - (t - s) * 0.05), icon(n, color, t, t, dpr))
            x += t * 0.95 + pf(3) * scale
        else:
            p.drawPixmap(QPointF(x, cy - s / 2), icon(n, color, s, s, dpr))
            x += s + pf(3) * scale
    return x


class DropDown(Hoverable):
    changed = Signal(int)

    def __init__(self, parent, items, idx, icons=None, text_size=12, tip_menu_w=None):
        super().__init__(parent)
        self.items, self.idx, self.icons, self.text_size = items, idx, icons, text_size
        self.clicked.connect(self.open)

    def open(self):
        entries = [(t, self.icons[i] if self.icons else None) for i, t in enumerate(self.items())]
        wmax = max(self.width(), max(int(text_w(t, font("b", 13))) + px(40) + (px(110) if self.icons else 0)
                                     for t, _ in entries))
        i = popup_menu(self, entries, self.idx, wmax, self.mapToGlobal(QPoint(0, self.height() + px(2))))
        if i is not None and i != self.idx:
            self.idx = i
            self.update()
            self.changed.emit(i)

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), C_CTRL_HOVER if self.hover else C_CTRL)
        col = C_WHITE
        narrow = self.width() < px(60)
        x = pf(7) if narrow else pf(15)
        avail = self.width() - x - (pf(16) if narrow else pf(28))
        txt = self.items()[self.idx]
        fnt = font("b", self.text_size)
        if self.icons:      # closed: the icons alone say it, the names are in the list
            draw_shape_icons(p, x, self.height() / 2, self.icons[self.idx], col, self.dpr())
        else:
            draw_text(p, QRectF(x, 0, self.width(), self.height()),
                      QFontMetricsF(fnt).elidedText(txt, Qt.TextElideMode.ElideRight, avail), fnt, col)
        chevron(p, self.width() - (pf(11) if narrow else pf(14)), self.height() / 2, C_WHITE)


class Switch(Hoverable):
    """A few options side by side, one is on. An option that can't work on this PC is dimmed."""
    changed = Signal(int)

    def __init__(self, parent, items, idx, text_size=12):
        super().__init__(parent)
        self.items, self.idx, self.text_size = items, idx, text_size
        self.off = set()        # unavailable options
        self.at = -1            # option under the cursor

    def want_w(self):
        return len(self.items()) * (int(max(text_w(t, font("b", self.text_size)) for t in self.items())) + px(24))

    def _option(self, e):
        n = len(self.items())
        return max(0, min(n - 1, int(e.position().x() * n / max(1, self.width()))))

    def mouseMoveEvent(self, e):
        self.at = self._option(e)
        self.setCursor(Qt.CursorShape.ArrowCursor if self.at in self.off else Qt.CursorShape.PointingHandCursor)
        self.update()

    def mouseReleaseEvent(self, e):
        i = self._option(e)
        inside = self.down and self.rect().contains(e.position().toPoint())
        super().mouseReleaseEvent(e)
        if inside and i != self.idx and i not in self.off:
            self.idx = i
            self.update()
            self.changed.emit(i)

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), C_CTRL)
        w = self.width() / len(self.items())
        for i, t in enumerate(self.items()):
            cell = QRectF(i * w, 0, w, self.height())
            hover = self.hover and self.at == i and i not in self.off
            col = QColor(C_WHITE if hover else C_MUTED)
            if i == self.idx:
                p.fillRect(cell, C_GREEN)
                col = C_DARK_TEXT
            elif hover:
                p.fillRect(cell, C_CTRL_HOVER)
            if i in self.off:
                col.setAlpha(90)
            draw_text(p, cell, t, font("b", self.text_size), col, Qt.AlignmentFlag.AlignCenter)


class TitleButton(Hoverable):
    def __init__(self, parent, name, danger=False):
        super().__init__(parent)
        self.name, self.danger = name, danger

    def paintEvent(self, e):
        p = QPainter(self)
        col = (C_ERROR if self.danger else C_WHITE) if self.hover else C_MUTED
        s = px(25) if self.name != "App_Close.svg" else px(22)
        p.drawPixmap(QPointF((self.width() - s) / 2, (self.height() - s) / 2), icon(self.name, col, s, s, self.dpr()))


class ToolButton(Hoverable):
    menuRequested = Signal()

    def __init__(self, parent, icon_fn, corner=False):
        super().__init__(parent)
        self.icon_fn, self.corner, self.active = icon_fn, corner, False

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.RightButton and self.corner and self.isEnabled():
            self.menuRequested.emit()
            return
        super().mousePressEvent(e)

    def paintEvent(self, e):
        p = QPainter(self)
        if not self.isEnabled():
            col = QColor(183, 194, 205, 70)
        elif self.active:
            col = C_LIME
        else:
            col = C_WHITE if self.hover else C_MUTED
        s = px(38)
        p.drawPixmap(QPointF(0, (self.height() - s) / 2), icon(self.icon_fn(), col, s, s, self.dpr()))
        if self.corner:
            c = px(10)
            p.drawPixmap(QPointF(self.width() - c, self.height() - c), icon("Tool_Dropdown.svg", col, c, c, self.dpr()))


def zone_icon(kind, shape):
    base = {"hi": "Tool_Quality", "lo": "Tool_LowPriority", "cut": "Tool_Cut"}[kind]
    return base + {"ellipse": "", "rect": "_sqr", "lasso": "_lasso"}[shape] + ".svg"


def zone_limit(v):
    """Zones may stick out of the picture, but not too far."""
    return max(-CANVAS // 2, min(CANVAS * 3 // 2, int(round(v))))


def touches_canvas(r):
    return r[0] < CANVAS and r[2] > 0 and r[1] < CANVAS and r[3] > 0


def zone_path(z):
    """Outline of a zone in canvas coordinates (0..CANVAS)."""
    path = QPainterPath()
    x0, y0, x1, y1 = z["r"]
    if z["shape"] == "lasso":
        path.addPolygon(QPolygonF([QPointF(*q) for q in z["pts"]]))
        path.closeSubpath()
        path.setFillRule(Qt.FillRule.WindingFill)      # a self-crossing lasso has no holes
    elif z["shape"] == "ellipse":
        path.addEllipse(QRectF(x0, y0, x1 - x0, y1 - y0))
    else:
        path.addRect(QRectF(x0, y0, x1 - x0, y1 - y0))
    return path


def cut_out(im, zones):
    """Square RGBA picture with the insides of the cut-out zones made transparent (smooth edges)."""
    cuts = [z for z in zones if z["kind"] == "cut"]
    if not cuts:
        return im
    n = im.size[0]
    m = QImage(n, n, QImage.Format.Format_Grayscale8)
    m.fill(0)
    p = QPainter(m)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(n / CANVAS, n / CANVAS)
    for z in cuts:
        p.fillPath(zone_path(z), QColor(255, 255, 255))
    p.end()
    mask = np.frombuffer(m.constBits(), np.uint8).reshape(n, m.bytesPerLine())[:, :n]
    a = np.asarray(im.getchannel("A"), np.uint16)
    out = im.copy()
    out.putalpha(Image.fromarray(((a * (255 - mask.astype(np.uint16)) + 127) // 255).astype(np.uint8)))
    return out


class ShapeFlyout(QWidget):
    """Right-click menu of a zone tool: ellipse / rectangle, for the cut-out tool also the lasso."""
    def __init__(self, main, kind):
        super().__init__(None, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint | Qt.WindowType.NoDropShadowWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.main, self.kind, self.hot = main, kind, -1
        self.setMouseTracking(True)
        self.setFixedSize(px(37), px(8 + 31 * len(self._names())))

    def _names(self):
        return [(zone_icon(self.kind, s), s) for s in ("ellipse", "rect") + (("lasso",) if self.kind == "cut" else ())]

    def _cell(self, i):
        return QRectF(px(5), px(5) + i * px(31), px(27), px(27))

    def mouseMoveEvent(self, e):
        hot = next((i for i in range(len(self._names())) if self._cell(i).adjusted(-3, -3, 3, 3).contains(e.position())), -1)
        if hot != self.hot:
            self.hot = hot
            self.update()

    def mouseReleaseEvent(self, e):
        if e.button() != Qt.MouseButton.LeftButton:
            return                      # the right-button release that opened the menu must not close it
        if self.hot >= 0:
            self.main.set_zone_shape(self.kind, self._names()[self.hot][1])
            self.close()

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(20, 20, 20, 235))
        cur = self.main.zone_shape[self.kind]
        for i, (name, shp) in enumerate(self._names()):
            col = C_LIME if shp == cur else (C_WHITE if i == self.hot else C_MUTED)
            r = self._cell(i)
            p.drawPixmap(r.topLeft(), icon(name, col, r.width(), r.height(), self.devicePixelRatioF()))


class GenBar(Hoverable):
    """'Generate' button that turns into the progress bar while the generator runs."""
    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.state = "disabled"       # disabled | ready | running | done
        self.progress = 0.0
        self.label = ""               # timer text for running / done

    def set_state(self, st):
        self.state = st
        self.setCursor(Qt.CursorShape.PointingHandCursor if st in ("ready", "done") else Qt.CursorShape.ArrowCursor)
        self.update()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and self.down and self.state in ("ready", "done") \
                and self.rect().contains(e.position().toPoint()):
            self.down = False
            self.main.start()
            return
        super().mouseReleaseEvent(e)

    def _timer_label(self, p, rect, text, color, icon_color):
        fnt = font("b", 16)
        iw, ih = pf(15), pf(16)
        tw = text_w(text, fnt)
        x = rect.center().x() - (iw + pf(4) + tw) / 2
        p.drawPixmap(QPointF(x, rect.center().y() - ih / 2 - pf(1)), icon("Icon_Timer.svg", icon_color, iw, ih, self.dpr()))
        draw_text(p, QRectF(x + iw + pf(4), rect.y(), tw + 4, rect.height()), text, fnt, color)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect())
        st = self.state
        if st == "done" and self.hover:
            st = "ready"
        if st in ("disabled", "ready"):
            if st == "disabled":
                p.fillRect(r, C_DISABLED_BG)
                tcol = QColor(183, 194, 205, 150)
            else:
                g = QLinearGradient(r.topLeft(), r.topRight())
                a, b = QColor(C_CYAN_A), QColor(C_CYAN_B)
                if self.down:
                    a, b = a.darker(112), b.darker(112)
                elif self.hover:
                    a, b = a.lighter(110), b.lighter(112)
                g.setColorAt(0, a); g.setColorAt(0.5, b); g.setColorAt(1, a)
                path = QPainterPath()
                path.addRoundedRect(r, pf(4), pf(4))
                p.fillPath(path, g)
                if self.hover:   # soft inner highlight
                    p.fillPath(path, QColor(255, 255, 255, 18))
                tcol = C_DARK_TEXT
            fnt = font("xb", 20)
            word = self.main.t("generate")
            eta = "~" + fmt_time(self.main.estimate())
            ww = text_w(word, fnt)
            tw = text_w(eta, font("b", 16))
            total = ww + pf(21) + pf(15) + pf(4) + tw
            x = r.center().x() - total / 2
            draw_text(p, QRectF(x, 0, ww + 4, r.height()), word, fnt, tcol)
            self._timer_label(p, QRectF(x + ww + pf(21), 0, pf(15) + pf(4) + tw, r.height()), eta,
                              QColor(0, 0, 0) if st == "ready" else tcol, QColor(0, 0, 0) if st == "ready" else tcol)
            return
        # running / done: dark bar, lime fill, hatched empty part, timer in the middle
        p.fillRect(r, C_BAR)
        inner = r.adjusted(pf(12), pf(12), -pf(12), -pf(12))
        prog = 1.0 if st == "done" else max(0.0, min(1.0, self.progress))
        fill = QRectF(inner.x(), inner.y(), inner.width() * prog, inner.height())
        empty = QRectF(fill.right(), inner.y(), inner.right() - fill.right(), inner.height())
        if empty.width() > 0:
            p.save()
            p.setClipRect(empty)
            per, dw, sl = pf(29), pf(13), pf(7)
            x = inner.x() - per
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(C_HATCH)
            while x < inner.right() + per:
                p.drawPolygon(QPolygonF([QPointF(x, inner.bottom()), QPointF(x + dw, inner.bottom()),
                                         QPointF(x + dw + sl, inner.top()), QPointF(x + sl, inner.top())]))
                x += per
            p.restore()
        p.fillRect(fill, C_LIME)
        txt = self.label
        p.save()
        p.setClipRect(QRectF(r.x(), r.y(), fill.right() - r.x(), r.height()))
        self._timer_label(p, r, txt, QColor("#141414"), QColor("#141414"))
        p.restore()
        p.save()
        p.setClipRect(QRectF(fill.right(), r.y(), r.right() - fill.right(), r.height()))
        self._timer_label(p, r, txt, C_WHITE, C_WHITE)
        p.restore()


class StopButton(Hoverable):
    def __init__(self, main):
        super().__init__(main)
        self.main = main

    def want_w(self):
        return px(44) + px(11) + int(text_w(self.main.t("stop"), font("xb", 16))) + 4

    def paintEvent(self, e):
        p = QPainter(self)
        col = C_WHITE if self.hover else C_MUTED
        s = self.height()
        p.drawPixmap(QPointF(0, 0), icon("Button_Stop.svg", col, s, s, self.dpr()))
        draw_text(p, QRectF(s + pf(11), 0, self.width(), self.height()), self.main.t("stop"), font("xb", 16), col)


class ActionButton(Hoverable):
    def __init__(self, main, key, primary=False):
        super().__init__(main)
        self.main, self.key, self.primary = main, key, primary
        self.flash_until = 0.0

    def flash(self):
        self.flash_until = time.time() + 2.0
        self.update()
        QTimer.singleShot(2100, self.update)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect())
        if not self.isEnabled():
            p.fillRect(r, C_DISABLED_BG)
            tcol = C_MUTED
        elif self.primary:
            g = QLinearGradient(r.topLeft(), r.topRight())
            a, b = QColor(C_CYAN_A), QColor(C_CYAN_B)
            if self.down:
                a, b = a.darker(112), b.darker(112)
            elif self.hover:
                a, b = a.lighter(110), b.lighter(112)
            g.setColorAt(0, a); g.setColorAt(0.5, b); g.setColorAt(1, a)
            path = QPainterPath()
            path.addRoundedRect(r, pf(4), pf(4))
            p.fillPath(path, g)
            tcol = C_DARK_TEXT
        else:
            p.fillRect(r, QColor(40, 44, 48, 240) if self.hover else C_CTRL)
            tcol = C_WHITE if self.hover else C_MUTED
        txt = self.main.t("copied_btn") if time.time() < self.flash_until else self.main.t(self.key)
        draw_text(p, r, txt, font("xb", 20), tcol, Qt.AlignmentFlag.AlignHCenter)


# ------------------------------------------------------------------ previews
class ViewState:
    """Zoom and centre shared by both previews (centre in normalised image coordinates)."""
    def __init__(self):
        self.z = 1.0
        self.c = [0.5, 0.5]


class ImageView(QWidget):
    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.vs = main.vs
        self.press = None
        self._cache = (None, None)
        self.setMouseTracking(True)

    # ---- transform
    def content(self):
        return QRectF(self.rect()).adjusted(0, pf(46), 0, 0)

    def scale(self):
        c = self.content()
        return min(c.width(), c.height()) / CANVAS * self.vs.z

    def clamp(self):
        c, s = self.content(), self.scale()
        for i, span in enumerate((c.width(), c.height())):
            vis = span / (s * CANVAS)
            self.vs.c[i] = 0.5 if vis >= 1 else min(max(self.vs.c[i], vis / 2), 1 - vis / 2)

    def to_screen(self, x, y):
        c, s = self.content(), self.scale()
        return QPointF(c.center().x() + (x - self.vs.c[0] * CANVAS) * s, c.center().y() + (y - self.vs.c[1] * CANVAS) * s)

    def to_canvas(self, pt):
        c, s = self.content(), self.scale()
        return (pt.x() - c.center().x()) / s + self.vs.c[0] * CANVAS, (pt.y() - c.center().y()) / s + self.vs.c[1] * CANVAS

    def map_rect(self, z):
        a, b = self.to_screen(z[0], z[1]), self.to_screen(z[2], z[3])
        return QRectF(a, b).normalized()

    # ---- painting helpers
    def draw_image(self, p, pm):
        if pm is None:
            return
        self.clamp()
        s = self.scale()
        tl = self.to_screen(0, 0)
        target = QRectF(tl.x(), tl.y(), CANVAS * s, CANVAS * s)
        dpr = self.devicePixelRatioF()
        mag = target.width() * dpr / max(1, pm.width())
        if self.vs.z == 1.0 and mag < 1:          # cache the fitted, smoothly downscaled picture
            key = (pm.cacheKey(), int(target.width() * dpr))
            if self._cache[0] != key:
                sm = pm.scaled(QSize(key[1], key[1]), Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
                sm.setDevicePixelRatio(dpr)
                self._cache = (key, sm)
            p.drawPixmap(target.topLeft(), self._cache[1])
            return
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, mag <= 2.5)
        p.drawPixmap(target, pm, QRectF(pm.rect()))

    def draw_title(self, p, key, on_image):
        draw_text(p, QRectF(pf(13), pf(12), self.width(), pf(30)), self.main.t(key), font("unb", 20), C_WHITE,
                  outline=QColor(0, 0, 0) if on_image else None, ow=pf(3))

    def corner_text(self, p, text, bg):
        col = QColor(0, 0, 0, 200) if luminance(bg) > 70 else QColor(255, 255, 255, 220)
        draw_text(p, QRectF(0, pf(4), self.width() - pf(12), pf(22)), text, font("b", 12), col, Qt.AlignmentFlag.AlignRight)

    # ---- pan / zoom shared by both views
    def wheelEvent(self, e):
        if not self.main.has_image():
            return
        f = 1.25 ** (e.angleDelta().y() / 120)
        nz = min(max(self.vs.z * f, 1.0), 16.0)
        pos = e.position()
        cx, cy = self.to_canvas(pos)
        self.vs.z = nz
        s = self.scale()
        c = self.content()
        self.vs.c = [(cx - (pos.x() - c.center().x()) / s) / CANVAS, (cy - (pos.y() - c.center().y()) / s) / CANVAS]
        self.main.views_changed()

    def pan_to(self, start_pos, start_c, pos):
        s = self.scale()
        self.vs.c = [start_c[0] - (pos.x() - start_pos.x()) / s / CANVAS, start_c[1] - (pos.y() - start_pos.y()) / s / CANVAS]
        self.main.views_changed()

    def reset_view(self):
        self.vs.z, self.vs.c = 1.0, [0.5, 0.5]
        self.main.views_changed()


class BgButton(Hoverable):
    def __init__(self, view):
        super().__init__(view)
        self.main = view.main

    def want_w(self):
        return px(4) + int(text_w(self.main.t("bg"), font("b", 12))) + px(10) + px(30) + px(4)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self.isEnabled():
            p.setOpacity(0.45)
        r = QRectF(self.rect())
        p.fillRect(r, self.main.bg)
        if self.hover:
            p.setPen(QPen(QColor(255, 255, 255, 200), max(1.0, pf(1.5))))
            p.drawRect(r.adjusted(0.5, 0.5, -0.5, -0.5))
        draw_text(p, QRectF(pf(5), 0, r.width(), r.height()), self.main.t("bg"), font("b", 12), C_WHITE,
                  outline=QColor(0, 0, 0, 160), ow=pf(1.6))
        s = pf(25)
        p.drawPixmap(QPointF(r.width() - pf(4) - pf(27), (r.height() - s) / 2), png("Icon_Background_Color.png", s, s, self.dpr()))


class PathButton(Hoverable):
    def __init__(self, view):
        super().__init__(view)
        self.main = view.main

    def paintEvent(self, e):
        p = QPainter(self)
        bg = self.main.bg
        col = QColor(0, 0, 0, 255 if self.hover else 190) if luminance(bg) > 70 else QColor(255, 255, 255, 255 if self.hover else 200)
        s = pf(14)
        fnt = font("b", 12)
        txt = QFontMetricsF(fnt).elidedText(str(self.main.src_path or ""), Qt.TextElideMode.ElideMiddle, self.width() - s - pf(8))
        w = text_w(txt, fnt)
        x = self.width() - w
        draw_text(p, QRectF(x, 0, w + 2, self.height()), txt, fnt, col)
        p.drawPixmap(QPointF(x - s - pf(6), (self.height() - s) / 2), icon("Icon_Folder.svg", col, s, s, self.dpr()))


class StrengthPopup(QWidget):
    """'Zone strength' slider shown right on the selected zone."""
    def __init__(self, view):
        super().__init__(view)
        self.view, self.main = view, view.main
        self.drag = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def box(self):
        return QRectF(0, pf(20), self.width(), self.height() - pf(20))

    def track(self):
        b = self.box()
        return QRectF(pf(136), b.center().y() - pf(5), pf(150), pf(10))

    def _zone(self):
        return self.main.zones[self.main.sel] if self.main.sel is not None else None

    def _set_from(self, x):
        z = self._zone()
        if z is None:
            return
        t = self.track()
        f = min(max((x - t.x()) / t.width(), 0.0), 1.0)
        lo, step = self._range(z)
        z["st"] = max(lo, int(round((lo + f * (100 - lo)) / step) * step))
        self._changed(z)

    @staticmethod
    def _range(z):
        return (1, 1) if z["kind"] == "bg" else (10, 5)      # lowest value, step

    def _changed(self, z):
        if z["kind"] == "bg":
            self.main.bg_changed(40)
        self.update()
        self.view.update()

    def mousePressEvent(self, e):
        if self.box().contains(e.position()):
            self.drag = True
            self._set_from(e.position().x())

    def mouseMoveEvent(self, e):
        if self.drag:
            self._set_from(e.position().x())

    def mouseReleaseEvent(self, e):
        self.drag = False

    def wheelEvent(self, e):
        z = self._zone()
        if z:
            lo, step = self._range(z)
            z["st"] = min(100, max(lo, z["st"] + (step if e.angleDelta().y() > 0 else -step)))
            self._changed(z)

    def paintEvent(self, e):
        z = self._zone()
        if z is None:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        b = self.box()
        bg = QColor(20, 20, 20, 205)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(bg)
        p.drawPolygon(QPolygonF([QPointF(pf(0), b.top()), QPointF(pf(0), pf(0)), QPointF(pf(22), b.top())]))
        p.fillRect(b, bg)
        draw_text(p, QRectF(pf(15), b.y(), pf(120), b.height()), self.main.t("tolerance" if z["kind"] == "bg" else "zone_strength"), font("b", 15), C_MUTED)
        t = self.track()
        lo = self._range(z)[0]
        f = (z["st"] - lo) / (100 - lo)
        p.fillRect(t, QColor("#141414"))
        p.fillRect(QRectF(t.x(), t.y(), t.width() * f, t.height()), QColor(183, 194, 205, 128))
        p.setPen(QPen(QColor("#282828"), pf(2)))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(t)
        hx = t.x() + t.width() * f
        p.setPen(QPen(QColor("#292929"), pf(1.5)))
        p.setBrush(C_MUTED)
        p.drawRect(QRectF(hx - pf(2), t.center().y() - pf(10), pf(4), pf(20)))
        draw_text(p, QRectF(pf(295), b.y(), pf(40), b.height()), f"{z['st']}%", font("b", 15), C_MUTED)


class FlatPanel(QWidget):
    """'Flat colors' switch + 'merge similar' slider + the palette found, at the bottom of the source view."""
    def __init__(self, view):
        super().__init__(view)
        self.view, self.main = view, view.main
        self.drag = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def check_w(self):
        return pf(8) + pf(18) + pf(8) + text_w(self.main.t("flat").upper(), font("xb", 12)) + pf(14)

    def track(self):
        x = self.check_w() + text_w(self.main.t("flat_merge"), font("b", 12)) + pf(10)
        return QRectF(x, self.height() / 2 - pf(4), pf(110), pf(8))

    def _set_from(self, x):
        t = self.track()
        f = min(max((x - t.x()) / t.width(), 0.0), 1.0)
        v = int(round(f * 100 / 5) * 5)
        if v != self.main.flat_merge:
            self.main.set_flat(merge=v)
        self.update()

    def mousePressEvent(self, e):
        if self.main.running() or e.button() != Qt.MouseButton.LeftButton:
            return
        x = e.position().x()
        if x < self.check_w():
            self.main.set_flat(on=not self.main.flat_on)
        elif self.main.flat_on and self.track().adjusted(-pf(6), -pf(10), pf(6), pf(10)).contains(e.position()):
            self.drag = True
            self._set_from(x)

    def mouseMoveEvent(self, e):
        if self.drag:
            self._set_from(e.position().x())

    def mouseReleaseEvent(self, e):
        self.drag = False

    def wheelEvent(self, e):
        if self.main.flat_on and not self.main.running():
            self.main.set_flat(merge=min(100, max(0, self.main.flat_merge + (5 if e.angleDelta().y() > 0 else -5))))

    def paintEvent(self, e):
        m = self.main
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if m.running():
            p.setOpacity(0.45)
        r = QRectF(self.rect())
        p.fillRect(r, QColor(20, 20, 20, 205))
        b = pf(18)
        ic, col = ("checkbox_full.svg", C_GREEN) if m.flat_on else ("checkbox_empty.svg", C_MUTED)
        p.drawPixmap(QPointF(pf(8), (r.height() - b) / 2), icon(ic, col, b, b, self.devicePixelRatioF()))
        draw_text(p, QRectF(pf(8) + b + pf(8), 0, r.width(), r.height()), m.t("flat").upper(), font("xb", 12),
                  C_WHITE if m.flat_on else C_MUTED)
        if not m.flat_on:
            return
        x = self.check_w()
        draw_text(p, QRectF(x, 0, pf(200), r.height()), m.t("flat_merge"), font("b", 12), C_MUTED)
        t = self.track()
        f = m.flat_merge / 100
        p.fillRect(t, QColor("#141414"))
        p.fillRect(QRectF(t.x(), t.y(), t.width() * f, t.height()), QColor(183, 194, 205, 128))
        p.setPen(QPen(QColor("#282828"), pf(1.5)))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(t)
        hx = t.x() + t.width() * f
        p.setPen(QPen(QColor("#292929"), pf(1.2)))
        p.setBrush(C_MUTED)
        p.drawRect(QRectF(hx - pf(2), t.center().y() - pf(8), pf(4), pf(16)))
        draw_text(p, QRectF(t.right() + pf(8), 0, pf(44), r.height()), f"{m.flat_merge}%", font("b", 12), C_MUTED)
        # palette swatches (as many as fit)
        pal = m.flat_pal
        if pal is None:
            return
        sw, gap = pf(16), pf(3)
        x = t.right() + pf(52)
        draw_text(p, QRectF(x, 0, pf(30), r.height()), str(len(pal)), font("b", 12), C_WHITE)
        x += pf(24)
        p.setPen(QPen(QColor(255, 255, 255, 60), 1))
        for c in pal:
            if x + sw > r.width() - pf(6):
                break
            p.setBrush(QColor(*[int(v * 255 + 0.5) for v in c]))
            p.drawRect(QRectF(x, (r.height() - sw) / 2, sw, sw))
            x += sw + gap


class SourceView(ImageView):
    def __init__(self, main):
        super().__init__(main)
        self.setAcceptDrops(True)
        self.drag_over = False
        self.draw_rect = None
        self.lasso = None             # points of the lasso being drawn (canvas coordinates)
        self.lasso_pos = None         # mouse position: the line that follows the cursor
        self.hover = False
        self.bg_btn = BgButton(self)
        self.bg_btn.clicked.connect(main.pick_bg)
        self.path_btn = PathButton(self)
        self.path_btn.clicked.connect(main.pick)
        self.popup = StrengthPopup(self)
        self.popup.hide()
        self.flat_panel = FlatPanel(self)
        tile = QPixmap(10, 10)
        tile.fill(Qt.GlobalColor.transparent)
        tp = QPainter(tile)
        tp.fillRect(1, 1, 2, 2, QColor(235, 235, 235, 210))
        tp.fillRect(6, 6, 2, 2, QColor(235, 235, 235, 210))
        tp.end()
        self.dots = QBrush(tile)

    def relayout(self):
        self.bg_btn.setGeometry(px(13), self.height() - px(12) - px(35), self.bg_btn.want_w(), px(35))
        fx = px(13) + self.bg_btn.want_w() + px(8)
        self.flat_panel.setGeometry(fx, self.height() - px(12) - px(35), max(px(60), self.width() - fx - px(13)), px(35))
        self.flat_panel.setVisible(self.main.src_path is not None)
        self.path_btn.setGeometry(self.width() // 3, px(2), self.width() - self.width() // 3 - px(10), px(24))
        self.path_btn.setVisible(self.main.src_path is not None)
        self.update_popup()

    def resizeEvent(self, e):
        self.relayout()

    def update_popup(self):
        z = self.main.zones[self.main.sel] if self.main.sel is not None else None
        if z is None or z["kind"] == "cut" or self.main.running() or (self.press and self.press[0] == "move"):
            self.popup.hide()
            return
        r = self.map_rect(z["r"])
        w, h = px(335), px(60)
        x = min(max(r.left() + pf(16), pf(4)), self.width() - w - pf(4))
        y = r.bottom() + pf(2)
        if y + h > self.height() - pf(4):
            y = self.height() - h - pf(4)
        self.popup.setGeometry(int(x), int(y), w, h)
        self.popup.show()
        self.popup.raise_()
        self.popup.update()

    # ---- zones
    def zone_at(self, pos):
        x, y = self.to_canvas(pos)
        hits = []
        for i, z in enumerate(self.main.zones):
            if z["kind"] == "bg":     # a removed background is picked with its own tool, it must not block the others
                if self.main.tool == "bg" and self.main.in_removed(i, x, y):
                    hits.append((float("inf"), i))
                continue
            x0, y0, x1, y1 = z["r"]
            if zone_path(z).contains(QPointF(x, y)):
                hits.append(((x1 - x0) * (y1 - y0), i))
        return min(hits)[1] if hits else None

    # ---- lasso
    def _at_first_point(self, pos):
        if not self.lasso or len(self.lasso) < 3:
            return False
        d = self.to_screen(*self.lasso[0]) - pos
        return math.hypot(d.x(), d.y()) <= pf(10)

    def lasso_cancel(self):
        self.lasso = self.lasso_pos = None
        self.update()

    def lasso_close(self):
        pts, self.lasso, self.lasso_pos = self.lasso, None, None
        self.update()
        xs, ys = [q[0] for q in pts], [q[1] for q in pts]
        r = [min(xs), min(ys), max(xs), max(ys)]
        if len(pts) >= 3 and r[2] - r[0] >= 4 and r[3] - r[1] >= 4 and touches_canvas(r):
            self.main.add_zone(r, pts)

    def _canvas_point(self, pos):
        x, y = self.to_canvas(pos)
        return [zone_limit(x), zone_limit(y)]

    def _cursor(self, pos):
        if not self.main.has_image():
            self.setCursor(Qt.CursorShape.PointingHandCursor if not self.main.running() else Qt.CursorShape.ArrowCursor)
        elif self.main.tool_now() == "pan":
            self.setCursor(Qt.CursorShape.ClosedHandCursor if (self.press and self.press[0] == "pan") else Qt.CursorShape.OpenHandCursor)
        elif self.lasso:
            self.setCursor(Qt.CursorShape.PointingHandCursor if self._at_first_point(pos) else Qt.CursorShape.CrossCursor)
        elif not self.main.running() and (hit := self.zone_at(pos)) is not None:
            self.setCursor(Qt.CursorShape.PointingHandCursor if self.main.zones[hit]["kind"] == "bg" else Qt.CursorShape.SizeAllCursor)
        else:
            self.setCursor(Qt.CursorShape.CrossCursor)

    def enterEvent(self, e):
        self.hover = True
        self.update()

    def leaveEvent(self, e):
        self.hover = False
        self.update()

    def mousePressEvent(self, e):
        pos = e.position()
        busy = self.main.running()
        if not self.main.has_image():
            if e.button() == Qt.MouseButton.LeftButton and not busy:
                self.main.pick()
            return
        if e.button() == Qt.MouseButton.MiddleButton:
            self.press = ("pan", pos, list(self.vs.c), None, False)
            return
        if e.button() == Qt.MouseButton.RightButton:
            if not busy and not self.lasso:
                hit = self.zone_at(pos)
                if hit is not None:
                    self.main.delete_zone(hit)
            return
        if e.button() != Qt.MouseButton.LeftButton:
            return
        hit = None if busy else self.zone_at(pos)
        tool = self.main.tool_now()
        if tool == "pan":
            self.press = ("pan", pos, list(self.vs.c), hit, False)
        elif self.lasso:                      # next point (existing zones under the cursor don't matter)
            if self._at_first_point(pos):
                self.lasso_close()
            else:
                self.lasso.append(self._canvas_point(pos))
                self.update()
        elif hit is not None and self.main.zones[hit]["kind"] == "bg":
            if e.modifiers() & Qt.KeyboardModifier.AltModifier:
                self.main.delete_zone(hit)
            else:
                self.main.select_zone(hit)
        elif tool == "bg" and hit is None:
            self.main.add_background(*self.to_canvas(pos))
        elif hit is not None:
            self.main.select_zone(hit)
            self.press = ("move", self.to_canvas(pos), list(self.main.zones[hit]["r"]), hit, False)
            self.popup.hide()
        elif self.main.zone_shape.get(tool) == "lasso":
            self.main.select_zone(None)
            self.lasso, self.lasso_pos = [self._canvas_point(pos)], pos
            self.update()
        else:
            self.main.select_zone(None)
            self.press = ("draw", pos)
            self.draw_rect = None
        self._cursor(pos)

    def mouseMoveEvent(self, e):
        pos = e.position()
        pr = self.press
        if self.lasso:
            self.lasso_pos = pos
            self.update()
        if pr is None:
            self._cursor(pos)
            return
        if pr[0] == "pan":
            if (pos - pr[1]).manhattanLength() > 3:
                self.press = pr[:4] + (True,)
            self.pan_to(pr[1], pr[2], pos)
        elif pr[0] == "move":
            cx, cy = self.to_canvas(pos)
            x0, y0, x1, y1 = pr[2]
            # a zone may stick out of the picture (to circle something at the edge generously); its centre stays inside
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            dx = min(max(cx - pr[1][0], -mx), CANVAS - mx)
            dy = min(max(cy - pr[1][1], -my), CANVAS - my)
            z = self.main.zones[pr[3]]
            new = [int(round(x0 + dx)), int(round(y0 + dy)), int(round(x1 + dx)), int(round(y1 + dy))]
            if z["shape"] == "lasso":
                sx, sy = new[0] - z["r"][0], new[1] - z["r"][1]
                z["pts"] = [[q[0] + sx, q[1] + sy] for q in z["pts"]]
            z["r"] = new
            self.update()
        elif pr[0] == "draw":
            self.draw_rect = QRectF(pr[1], pos).normalized()
            self.update()

    def mouseReleaseEvent(self, e):
        pr, self.press = self.press, None
        pos = e.position()
        if pr is None:
            return
        if pr[0] == "pan":
            if not pr[4] and e.button() == Qt.MouseButton.LeftButton and not self.main.running() and not self.lasso:
                self.main.select_zone(pr[3])
        elif pr[0] == "move":
            self.update_popup()
            if self.main.zones[pr[3]]["kind"] == "cut":
                self.main.cuts_changed()
        elif pr[0] == "draw":
            r, self.draw_rect = self.draw_rect, None
            if r is not None and r.width() >= 6 and r.height() >= 6:
                a, b = self.to_canvas(r.topLeft()), self.to_canvas(r.bottomRight())
                z = [zone_limit(v) for v in (*a, *b)]
                if touches_canvas(z):
                    self.main.add_zone(z)
            self.update()
        self._cursor(pos)

    def mouseDoubleClickEvent(self, e):
        if self.main.has_image() and self.main.tool_now() == "pan":
            self.reset_view()
        elif self.lasso and e.button() == Qt.MouseButton.LeftButton and len(self.lasso) >= 3:
            self.lasso_close()
            self._cursor(e.position())

    # ---- drag and drop
    def _drop_path(self, e):
        if self.main.running() or not e.mimeData().hasUrls():
            return None
        for u in e.mimeData().urls():
            f = Path(u.toLocalFile())
            if f.suffix.lower() in IMG_EXT:
                return f
        return None

    def dragEnterEvent(self, e):
        if self._drop_path(e):
            e.acceptProposedAction()
            self.drag_over = True
            self.update()

    def dragLeaveEvent(self, e):
        self.drag_over = False
        self.update()

    def dropEvent(self, e):
        f = self._drop_path(e)
        self.drag_over = False
        self.update()
        if f:
            e.acceptProposedAction()
            self.main.load_file(f)

    # ---- painting
    def paintEvent(self, e):
        p = QPainter(self)
        p.setClipRect(self.rect())
        m = self.main
        has = m.has_image()
        if has:
            p.fillRect(self.rect(), m.bg)
            cuts = [self.canvas_to_screen().map(zone_path(z)) for z in m.zones if z["kind"] == "cut"]
            p.save()
            if cuts:                  # cut-out places show the background, like the transparent parts of the picture
                keep = QPainterPath()
                keep.addRect(QRectF(self.rect()))
                for c in cuts:
                    keep = keep.subtracted(c)
                p.setClipPath(keep)
            self.draw_image(p, m.flat_pix if (m.flat_on and m.flat_pix is not None) else (m.nobg_pix or m.src_pix))
            if m.bg_over is not None and m.tool == "bg" and not m.running():
                p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                p.drawPixmap(self.map_rect((0, 0, CANVAS, CANVAS)), m.bg_over, QRectF(m.bg_over.rect()))
            p.restore()
            self._draw_zones(p)
        else:
            p.fillRect(self.rect(), QColor("#2b2c2d") if (self.hover and not m.running()) else C_PANEL)
            col = C_WHITE if self.hover else C_MUTED
            s = px(64)
            c = QRectF(self.rect()).center()
            p.drawPixmap(QPointF(c.x() - s / 2, c.y() - pf(60)), icon("Icon_Folder.svg", col, s, s, self.devicePixelRatioF()))
            draw_text(p, QRectF(0, c.y() + pf(13), self.width(), pf(34)), m.t("pick"), font("b", 24),
                      C_WHITE, Qt.AlignmentFlag.AlignHCenter)
        if self.drag_over:
            p.fillRect(self.rect(), QColor(214, 246, 8, 28))
            pen = QPen(C_LIME, pf(3), Qt.PenStyle.DashLine)
            pen.setDashPattern([3, 2])
            p.setPen(pen)
            p.drawRect(QRectF(self.rect()).adjusted(pf(2), pf(2), -pf(2), -pf(2)))
        self.draw_title(p, "source", has)

    def canvas_to_screen(self):
        o, s = self.to_screen(0, 0), self.scale()
        return QTransform(s, 0, 0, s, o.x(), o.y())

    def _draw_zones(self, p):
        m = self.main
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        lows = QPainterPath()
        shapes = []
        tr = self.canvas_to_screen()
        for i, z in enumerate(m.zones):
            if z["kind"] == "bg":
                if m.tool == "bg" and not m.running():       # the clicked point
                    q = self.to_screen(z["r"][0], z["r"][1])
                    p.setPen(QPen(QColor(0, 0, 0, 200), max(1.0, pf(1.5))))
                    p.setBrush(C_LIME if i == m.sel else C_CUT)
                    p.drawEllipse(q, pf(5), pf(5))
                continue
            r = self.map_rect(z["r"])
            path = tr.map(zone_path(z))
            shapes.append((i, z, r, path))
            if z["kind"] == "lo":
                lows.addPath(path)
        if not lows.isEmpty():
            p.save()
            p.setBrushOrigin(0, 0)
            p.fillPath(lows, self.dots)
            p.restore()
        n = {"hi": 0, "lo": 0, "cut": 0}
        for i, z, r, path in shapes:
            n[z["kind"]] += 1
            sel = i == m.sel
            col = {"hi": C_LIME, "cut": C_CUT}.get(z["kind"], QColor("#e6ebf0"))
            if sel:
                pen = QPen(C_LIME, pf(4))
                pen.setDashPattern([2, 2])
            elif z["kind"] == "hi":
                pen = QPen(col, max(1.5, pf(2)))
            else:
                pen = QPen(col, max(1.5, pf(2)))
                pen.setDashPattern([3, 2])
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
            label = m.t("cut_label") if z["kind"] == "cut" else f"{n[z['kind']]} - {z['st']}%"
            draw_text(p, QRectF(r.left(), r.top() - pf(2), pf(120), pf(14)), label, font("b", 11),
                      C_LIME if (sel or z["kind"] == "hi") else col, outline=QColor(0, 0, 0, 170), ow=pf(2.5))
        if self.draw_rect is not None:
            kind = m.tool_now()
            col = {"hi": C_LIME, "cut": C_CUT}.get(kind, QColor("#e6ebf0"))
            pen = QPen(col, max(1.5, pf(2)))
            pen.setDashPattern([4, 2])
            p.setPen(pen)
            (p.drawEllipse if m.zone_shape.get(kind) == "ellipse" else p.drawRect)(self.draw_rect)
        if self.lasso:
            pts = [self.to_screen(*q) for q in self.lasso]
            closing = self.lasso_pos is not None and self._at_first_point(self.lasso_pos)
            line = pts + ([pts[0] if closing else self.lasso_pos] if self.lasso_pos is not None else [])
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(0, 0, 0, 150), max(3.0, pf(4))))
            p.drawPolyline(QPolygonF(line))
            p.setPen(QPen(C_CUT, max(1.5, pf(2))))
            p.drawPolyline(QPolygonF(line))
            p.setPen(QPen(QColor(0, 0, 0, 200), max(1.0, pf(1.5))))
            for i, q in enumerate(pts):
                p.setBrush(C_LIME if i == 0 and len(pts) >= 3 else C_CUT)      # lime: a click here closes the lasso
                rad = pf(8 if closing else 6) if i == 0 else pf(3.5)
                p.drawEllipse(q, rad, rad)


class ResultView(ImageView):
    def mousePressEvent(self, e):
        if e.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton) and self.main.res_pix is not None:
            self.press = (e.position(), list(self.vs.c))
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, e):
        if self.press:
            self.pan_to(self.press[0], self.press[1], e.position())
        else:
            self.setCursor(Qt.CursorShape.OpenHandCursor if self.main.res_pix is not None else Qt.CursorShape.ArrowCursor)

    def mouseReleaseEvent(self, e):
        self.press = None
        self.setCursor(Qt.CursorShape.OpenHandCursor if self.main.res_pix is not None else Qt.CursorShape.ArrowCursor)

    def mouseDoubleClickEvent(self, e):
        if self.main.res_pix is not None:
            self.reset_view()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setClipRect(self.rect())
        m = self.main
        if m.res_pix is not None:
            p.fillRect(self.rect(), m.run_bg)
            self.draw_image(p, m.res_pix)
            self.corner_text(p, m.result_caption(), m.run_bg)
        else:
            p.fillRect(self.rect(), C_PANEL)
            r = QRectF(self.rect()).center()
            box = QRectF(r.x() - pf(110), r.y() - pf(30), pf(220), pf(60))
            p.setFont(font("b", 15))
            p.setPen(C_DIM)
            p.drawText(box, int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap), m.t("no_preview" if m.rows else "result_empty"))
            if m.rows:
                self.corner_text(p, m.result_caption(), C_PANEL)
        self.draw_title(p, "result", m.res_pix is not None)


# ------------------------------------------------------------------ right column
class ResultsTable(QWidget):
    WIDTHS = (46, 84, 70, 67, 102)

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.hot = -1
        self.setMouseTracking(True)

    def _cols(self):
        x = pf(22)
        out = []
        for w in self.WIDTHS:
            out.append((x, pf(w)))
            x += pf(w) + pf(17)
        return out

    def _row_y(self, i):
        return pf(39) + i * pf(24)

    def _row_at(self, pos):
        rows = self.main.rows
        for i in range(len(rows)):
            y = self._row_y(i)
            if y - pf(1) <= pos.y() < y + pf(23):
                return i
        return -1

    def mouseMoveEvent(self, e):
        h = self._row_at(e.position())
        if h != self.hot:
            self.hot = h
            self.setCursor(Qt.CursorShape.PointingHandCursor if h >= 0 else Qt.CursorShape.ArrowCursor)
            self.update()

    def leaveEvent(self, e):
        self.hot = -1
        self.update()

    def mousePressEvent(self, e):
        i = self._row_at(e.position())
        if i >= 0 and e.button() == Qt.MouseButton.LeftButton:
            self.main.select_row(i)

    def event(self, e):
        if e.type() == QEvent.Type.ToolTip:
            if e.pos().y() < pf(32):
                QToolTip.showText(e.globalPos(), self.main.t("tip_table"), self)
            else:
                QToolTip.hideText()
                e.ignore()
            return True
        return super().event(e)

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), C_PANEL)
        m = self.main
        cols = self._cols()
        fnt = font("b", 13)
        for (x, w), title in zip(cols, m.t("cols")):
            draw_text(p, QRectF(x - pf(8), pf(15), w + pf(16), pf(13)), title, fnt, C_MUTED, Qt.AlignmentFlag.AlignHCenter)
        rows = m.rows
        if not rows:
            for x, w in cols:
                draw_text(p, QRectF(x, pf(39), w, pf(13)), "-", fnt, C_MUTED, Qt.AlignmentFlag.AlignHCenter)
            return
        for i, r in enumerate(rows):
            y = self._row_y(i)
            sel = i == m.sel_row
            if i == self.hot and not sel:
                p.fillRect(QRectF(pf(6), y - pf(5), self.width() - pf(12), pf(23)), QColor(255, 255, 255, 12))
            col = C_GREEN if sel else C_WHITE
            vals = [str(r["layers"]),
                    f"{r['object']:.2f}".replace(".", ",") if "object" in r else "—",
                    f"{r['contours'] * 100:.1f}%".replace(".", ",") if "contours" in r else "—",
                    f"{r['face']:.2f}".replace(".", ",") if "face" in r else "—",
                    f"{r['spill'] * 100:.1f}%".replace(".", ",") if "spill" in r else "—"]
            for (x, w), v in zip(cols, vals):
                draw_text(p, QRectF(x - pf(8), y, w + pf(16), pf(13)), v, fnt, col, Qt.AlignmentFlag.AlignHCenter)
            if sel:
                p.drawPixmap(QPointF(pf(9), y), icon_check(C_GREEN, self.devicePixelRatioF()))
            if r["layers"] == m.rec:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(C_LIME)
                p.setRenderHint(QPainter.RenderHint.Antialiasing)
                p.drawEllipse(QPointF(self.width() - pf(12), y + pf(6.5)), pf(3), pf(3))
        if m.rec is not None:
            note = m.t("rec", n=m.rec) + (m.t("two_fit") if m.rec * 2 <= rows[0]["layers"] else "")
            y = self._row_y(len(rows)) + pf(10)
            p.setFont(font("b", 13))
            p.setPen(C_MUTED)
            p.setBrush(C_LIME)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.drawEllipse(QPointF(pf(14), y + pf(7)), pf(3), pf(3))
            p.setPen(C_MUTED)
            p.drawText(QRectF(pf(22), y, self.width() - pf(40), pf(60)),
                       int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap), note)


def icon_check(color, dpr):
    """Green check mark of the selected table row (13x10 design units)."""
    key = ("check", QColor(color).rgba(), K, dpr)
    pm = _icon_cache.get(key)
    if pm is None:
        w, h = pf(13), pf(10)
        img = QImage(max(1, int(w * dpr)), max(1, int(h * dpr)), QImage.Format.Format_ARGB32_Premultiplied)
        img.fill(0)
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.scale(dpr, dpr)
        p.setPen(QPen(QColor(color), max(1.5, pf(2.4)), Qt.PenStyle.SolidLine, Qt.PenCapStyle.SquareCap, Qt.PenJoinStyle.MiterJoin))
        p.drawPolyline(QPolygonF([QPointF(w * 0.1, h * 0.5), QPointF(w * 0.4, h * 0.85), QPointF(w * 0.92, h * 0.12)]))
        p.end()
        pm = QPixmap.fromImage(img)
        pm.setDevicePixelRatio(dpr)
        _icon_cache[key] = pm
    return pm


class LogPanel(QWidget):
    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.entries: list[tuple[str, str]] = []
        self.show_all = CheckBox(self, lambda: main.t("show_all"), checked=False, size=12)
        self.show_all.toggled.connect(lambda _v: self.refill())
        self.edit = QPlainTextEdit(self)
        self.edit.setReadOnly(True)
        self.edit.setMaximumBlockCount(600)
        self.edit.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.edit.customContextMenuRequested.connect(self._menu)
        self.edit.setStyleSheet(
            "QPlainTextEdit{background:transparent;border:none;color:#919da9;selection-background-color:#3a5f80;}"
            "QScrollBar:vertical{background:transparent;width:8px;margin:0;}"
            "QScrollBar::handle:vertical{background:#3c4247;min-height:24px;border-radius:3px;}"
            "QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical{height:0;}"
            "QScrollBar::add-page:vertical,QScrollBar::sub-page:vertical{background:none;}")
        pal = self.edit.palette()
        pal.setColor(pal.ColorRole.PlaceholderText, C_DIM)
        self.edit.setPalette(pal)

    def relayout(self):
        f = font("b", 12)
        self.edit.setFont(f)
        self.edit.viewport().setFont(f)
        self.edit.document().setDefaultFont(f)
        self.edit.setPlaceholderText(self.main.t("no_warn"))
        w = self.show_all.want_w()
        self.show_all.setGeometry(self.width() - w - px(12), px(4), w, px(22))
        self.edit.setGeometry(px(14), px(26), self.width() - px(18), self.height() - px(30))

    def resizeEvent(self, e):
        self.relayout()

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), C_PANEL)
        draw_text(p, QRectF(pf(11), pf(4), pf(200), pf(20)), self.main.t("log"), font("b", 16), C_WHITE)

    @staticmethod
    def _color(level):
        return {"warn": C_WARN, "error": C_ERROR}.get(level, C_LOG).name()

    def _visible(self, level):
        return self.show_all.checked or level in ("warn", "error")

    def add(self, level, text):
        self.entries.append((level, text))
        del self.entries[:-600]
        if self._visible(level):
            self.edit.appendHtml(f'<span style="color:{self._color(level)}">{html.escape(text)}</span>')
            sb = self.edit.verticalScrollBar()
            sb.setValue(sb.maximum())

    def clear(self):
        self.entries = []
        self.edit.clear()

    def refill(self):
        self.edit.clear()
        for level, text in self.entries:
            if self._visible(level):
                self.edit.appendHtml(f'<span style="color:{self._color(level)}">{html.escape(text)}</span>')
        sb = self.edit.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _menu(self, pos):
        m = QMenu(self)
        m.setStyleSheet(MENU_QSS + "QMenu::item{color:#b7c2cd;padding:6px 18px;}QMenu::item:selected{background:#2a2e33;color:#fff;}")
        m.addAction(self.main.t("copy"), self.edit.copy)
        m.addAction(self.main.t("copy_all"), lambda: QGuiApplication.clipboard().setText("\n".join(t for _l, t in self.entries)))
        m.exec(self.edit.mapToGlobal(pos))


# ------------------------------------------------------------------ main window
class MainWindow(QWidget):
    poll_signal = Signal()

    def __init__(self):
        super().__init__(None, Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
        self.setWindowTitle(APP)
        self.setWindowIcon(QIcon(str(ICONS / "app_icon.png")))
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setMinimumSize(1100, 620)
        self.settings = load_settings()
        tm = self.settings.get("timing", {})
        if tm and not self.settings.get("timing_v2"):   # 1.0.x "Quality" (index 2) is now "Max quality" (index 3)
            for k in [k for k in tm if k.startswith("2|")]:
                tm["3|" + k[2:]] = tm.pop(k)
            self.settings["timing_v2"] = True
        self.lang = self.settings.get("lang") or system_lang()
        self.vs = ViewState()
        self.src_path: Path | None = None
        self.src_img: Image.Image | None = None
        self.src_pix: QPixmap | None = None
        self.res_pix: QPixmap | None = None
        self.res_n = 0
        self.bg = QColor(0x25, 0x26, 0x26)
        self.run_bg = QColor(self.bg)
        self.zones: list[dict] = []
        self.sel = None
        self.flat_on = False
        self.flat_merge = int(self.settings.get("flat_merge", 25))
        self.flat_pal = None        # palette found in the source (preview), np [K,3] 0..1
        self.flat_pix = None        # source snapped to that palette (preview)
        self.nobg = None            # square picture without the removed background (None = nothing removed)
        self.nobg_pix = None
        self.bg_masks = []          # removed area of every "bg" zone, in the order of the zones
        self.bg_over = None         # "transparent" checkerboard over all of them, shown while the eyedropper is on
        self._bg_src = None
        self.tool = "hi"
        self.space_pan = False
        self.zone_shape = {"hi": "ellipse", "lo": "ellipse", "cut": "lasso"}
        self.rows, self.rec, self.sel_row = [], None, None
        self.proc = None
        self.q: queue.Queue = queue.Queue()
        self.t_start = 0.0
        self.out_json: Path | None = None
        self.main_saved = False
        self.not_copied = False       # a result generated in this window has not been copied to the game yet
        self.run_log = None
        self._recover_timer = QTimer(self)
        self._recover_timer.setSingleShot(True)
        self._recover_timer.timeout.connect(self._recover)
        self.phase_key = "st_start"
        self._bg_pm = None
        self._bg_key = None
        self._cleanup_stale()
        TMP_ROOT.mkdir(parents=True, exist_ok=True)
        self.work = Path(tempfile.mkdtemp(prefix=TMP_PREFIX, dir=TMP_ROOT))
        self.run_no = 0
        self._build()
        self._bg_timer = QTimer(self)
        self._bg_timer.setSingleShot(True)
        self._bg_timer.timeout.connect(self._rebuild_bg)
        self._flat_timer = QTimer(self)
        self._flat_timer.setSingleShot(True)
        self._flat_timer.timeout.connect(self._flat_recompute)
        self._nobg_timer = QTimer(self)
        self._nobg_timer.setSingleShot(True)
        self._nobg_timer.timeout.connect(self._bg_recompute)
        self._poll_timer = QTimer(self)
        self._poll_timer.timeout.connect(self._poll)
        self._poll_timer.start(200)
        self.live, self._live_seen = None, 0              # the shown picture is unfinished work: layers in it, 0 = all of them (None: a finished one)
        self.live_file: Path | None = None
        self.cpu_mode, self._cpu_warned = False, None     # cpu_mode: no engine either - the slow one-preset mode
        self.gpu_ok = self.engine_ok = None               # what works on this PC (None: not known yet)
        self.device = "cpu"                               # the player's choice; the switch shows what is really used
        self._restore_ui()
        self._cpu_timer = QTimer(self)
        self._cpu_timer.setSingleShot(True)
        self._cpu_timer.timeout.connect(self._cpu_warn_check)
        threading.Thread(target=self._probe_device, daemon=True).start()
        self.taskbar = TaskbarProgress()
        self._tb_hold = False
        QApplication.instance().installEventFilter(self)

    def t(self, key, **kw):
        s = STRINGS[self.lang][key]
        return s.format(**kw) if kw else s

    # ---------------------------------------------------------------- build
    def _build(self):
        T = lambda key: (lambda: self.t(key))
        # title bar
        self.lang_cb = DropDown(self, lambda: ["RU", "EN"], 0 if self.lang == "ru" else 1, text_size=12)
        self.lang_cb.changed.connect(self._lang_changed)
        self.btn_min = TitleButton(self, "App_Minimize.svg")
        self.btn_max = TitleButton(self, "App_Maximize.svg")
        self.btn_close = TitleButton(self, "App_Close.svg", danger=True)
        self.btn_min.clicked.connect(self.showMinimized)
        self.btn_max.clicked.connect(self.toggle_max)
        self.btn_close.clicked.connect(self.close)
        # settings row
        self.lbl_preset = Text(self, T("preset"))
        self.cb_preset = DropDown(self, T("presets"), 1)
        self.lbl_method = Text(self, T("method"))
        self.cb_method = DropDown(self, T("methods"), 2, icons=METHOD_ICONS)
        self.lbl_device = Text(self, T("device"))
        self.sw_device = Switch(self, T("devices"), 0)
        self.lbl_layers = Text(self, T("layers"))
        self.sp_layers = Spin(self, 50, 3000, 50, 900)
        self.ck_analyze = CheckBox(self, T("analyze"), True)
        self.lbl_masks = Text(self, T("masks"))
        self.sp_masks = Spin(self, 0, 500, 16, PRESET_MASKS[self.cb_preset.idx])
        self.lbl_lines = Text(self, T("lines_max"))
        self.sp_lines = Spin(self, 5, 100, 5, 50)
        self.lbl_lines_pct = Text(self, T("lines_pct"))
        self.ck_no_lines = CheckBox(self, T("no_lines"), True)
        # generate / stop
        self.bar = GenBar(self)
        self.stop_btn = StopButton(self)
        self.stop_btn.clicked.connect(self.stop)
        self.stop_btn.hide()
        # previews and tools
        self.src_view = SourceView(self)
        self.res_view = ResultView(self)
        self.tool_btns = {
            "pan": ToolButton(self, lambda: "Tool_Hand.svg"),
            **{k: ToolButton(self, lambda k=k: zone_icon(k, self.zone_shape[k]), corner=True) for k in ("hi", "lo", "cut")},
            "bg": ToolButton(self, lambda: "Tool_Background.svg"),
            "clear": ToolButton(self, lambda: "Tool_Clear.svg"),
        }
        for k in ("pan", "hi", "lo", "cut", "bg"):
            self.tool_btns[k].clicked.connect(lambda k=k: self.set_tool(k))
        for k in ("hi", "lo", "cut"):
            self.tool_btns[k].menuRequested.connect(lambda k=k: self._shape_menu(k))
        self.tool_btns["clear"].clicked.connect(self.clear_zones)
        # right column
        self.table = ResultsTable(self)
        self.btn_game = ActionButton(self, "to_game", primary=True)
        self.btn_save = ActionButton(self, "save_as")
        self.btn_all = ActionButton(self, "save_all")
        self.btn_game.clicked.connect(self.to_game)
        self.btn_save.clicked.connect(self.save_as)
        self.btn_all.clicked.connect(self.save_all)
        self.log = LogPanel(self)
        # tooltips
        self.tips = [(self.cb_preset, "tip_preset"), (self.lbl_preset, "tip_preset"), (self.cb_method, "tip_method"),
                     (self.lbl_method, "tip_method"), (self.sw_device, "tip_device"),
                     (self.lbl_device, "tip_device"), (self.sp_layers, "tip_layers"), (self.lbl_layers, "tip_layers"),
                     (self.sp_masks, "tip_masks"), (self.lbl_masks, "tip_masks"), (self.ck_analyze, "tip_analyze"),
                     (self.sp_lines, "tip_lines"), (self.lbl_lines, "tip_lines"), (self.lbl_lines_pct, "tip_lines"),
                     (self.ck_no_lines, "tip_no_lines"), (self.tool_btns["pan"], "tip_hand"),
                     (self.tool_btns["hi"], "tip_hi"), (self.tool_btns["lo"], "tip_lo"), (self.tool_btns["cut"], "tip_cut"), (self.tool_btns["bg"], "tip_bg_tool"),
                     (self.tool_btns["clear"], "tip_clear"), (self.src_view.bg_btn, "tip_bg"),
                     (self.src_view.path_btn, "tip_path"), (self.bar, "tip_generate"), (self.stop_btn, "tip_stop"),
                     (self.btn_game, "tip_to_game"), (self.btn_save, "tip_save_as"), (self.btn_all, "tip_save_all"),
                     (self.log.show_all, "tip_show_all"), (self.lang_cb, "tip_lang"), (self.btn_min, "tip_min"),
                     (self.btn_max, "tip_max"), (self.btn_close, "tip_close"), (self.src_view.flat_panel, "tip_flat")]
        # reactions
        for w in (self.cb_preset, self.cb_method):
            w.changed.connect(lambda _i: self.settings_changed())
        self.cb_method.changed.connect(lambda _i: self._lines_state())
        self.sw_device.changed.connect(self._device_picked)
        self.cb_preset.changed.connect(lambda i: self.sp_masks.sb.setValue(PRESET_MASKS[i]))
        for w in (self.sp_layers, self.sp_masks, self.sp_lines):
            w.valueChanged.connect(lambda _v: self.settings_changed())
        for w in (self.ck_analyze, self.ck_no_lines):
            w.toggled.connect(lambda _v: self.settings_changed())
        self._lines_state()
        self.set_tool("hi")
        self._apply_tips()
        self._update_state()

    def _apply_tips(self):
        for w, key in self.tips:
            w.setToolTip(self.t(key))

    # ---------------------------------------------------------------- layout
    def resizeEvent(self, e):
        self.relayout()
        self._bg_timer.start(120)

    def showEvent(self, e):
        super().showEvent(e)
        if os.name == "nt":   # frameless window lacks the minimize style: a 2nd click on the taskbar icon would not minimize it
            try:
                import ctypes
                u32, hwnd = ctypes.windll.user32, int(self.winId())
                st = u32.GetWindowLongW(hwnd, -16)                      # GWL_STYLE
                u32.SetWindowLongW(hwnd, -16, st | 0x00020000 | 0x00080000)   # WS_MINIMIZEBOX | WS_SYSMENU
            except Exception:
                pass

    def relayout(self):
        global K
        W, H = self.width(), self.height()
        K = max(0.45, min(W / 1920, H / 1040))
        L, rw = px(72), px(480)
        rx = W - px(32) - rw
        lw = rx - px(29) - L
        # title bar
        self.btn_close.setGeometry(W - px(42), px(5), px(35), px(35))
        self.btn_max.setGeometry(W - px(82), px(5), px(35), px(35))
        self.btn_min.setGeometry(W - px(122), px(5), px(35), px(35))
        self.lang_cb.setGeometry(W - px(189), px(4), px(48), px(36))
        # settings row (left), vertically centred on y = 96
        cy = px(96)
        x = L + px(9)

        def place(w, width, height, gap):
            nonlocal x
            w.setGeometry(int(x), cy - height // 2, int(width), height)
            x += width + gap
        place(self.lbl_preset, self.lbl_preset.want_w(), px(24), px(8))
        place(self.cb_preset, max(px(120), int(max(text_w(t, font("b", 12)) for t in self.cb_preset.items())) + px(46)),
              px(34), px(24))
        place(self.lbl_method, self.lbl_method.want_w(), px(24), px(8))
        place(self.cb_method, px(160), px(34), px(24))
        place(self.lbl_device, self.lbl_device.want_w(), px(24), px(8))
        place(self.sw_device, self.sw_device.want_w(), px(34), px(24))
        place(self.lbl_layers, self.lbl_layers.want_w(), px(24), px(8))
        place(self.sp_layers, px(80), px(34), px(30))
        place(self.ck_analyze, self.ck_analyze.want_w(), px(24), 0)
        # settings (right column): masks + lines, checkbox under them
        cy = px(91)
        items = [(self.lbl_masks, self.lbl_masks.want_w(), px(24), px(7)), (self.sp_masks, px(70), px(34), px(28)),
                 (self.lbl_lines, self.lbl_lines.want_w(), px(24), px(7)), (self.sp_lines, px(70), px(34), px(9)),
                 (self.lbl_lines_pct, self.lbl_lines_pct.want_w(), px(24), 0)]
        x = W - px(33) - sum(i[1] + i[3] for i in items)
        for w, width, height, gap in items:
            place(w, width, height, gap)
        wck = self.ck_no_lines.want_w()
        self.ck_no_lines.setGeometry(W - px(35) - wck, px(124), wck, px(24))
        # generate bar, stop
        self.bar.setGeometry(L, px(137), lw, px(44))
        self.stop_btn.setGeometry(rx, px(137), self.stop_btn.want_w(), px(44))
        # previews
        top, bot = px(197), H - px(38)
        pw = (lw - px(13)) // 2
        self.src_view.setGeometry(L, top, pw, bot - top)
        self.res_view.setGeometry(L + pw + px(13), top, lw - pw - px(13), bot - top)
        for i, k in enumerate(("pan", "hi", "lo", "cut", "bg", "clear")):
            self.tool_btns[k].setGeometry(px(19), px(202) + i * px(45), px(40), px(40))
        # right column
        log_top = bot - px(168)
        self.log.setGeometry(rx, log_top, rw, px(168))
        y3 = log_top - px(23) - px(45)
        y2 = y3 - px(5) - px(45)
        y1 = y2 - px(5) - px(51)
        self.btn_all.setGeometry(rx, y3, rw, px(45))
        self.btn_save.setGeometry(rx, y2, rw, px(45))
        self.btn_game.setGeometry(rx, y1, rw, px(51))
        self.table.setGeometry(rx, top, rw, y1 - px(22) - top)
        for sp in (self.sp_layers, self.sp_masks, self.sp_lines):
            sp.apply_scale()
        self.src_view.relayout()
        self.log.relayout()
        QToolTip.setFont(font("b", 13))
        self.update()
        for w in self.findChildren(QWidget):
            w.update()

    def _rebuild_bg(self):
        key = (self.width(), self.height(), self.devicePixelRatioF())
        if key != self._bg_key:
            self._bg_pm = make_background(self.width(), self.height(), K, self.devicePixelRatioF())
            self._bg_key = key
            self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        if self._bg_pm is None:
            self._rebuild_bg()
        p.drawPixmap(self.rect(), self._bg_pm)
        # logo: DRO2 picture (has a 12-unit dark outline baked in) + "LIVERY PAINTER"
        dpr = self.devicePixelRatioF()
        lw, lh = pf(191), pf(74)
        x0 = 19
        if (ICONS / "CarX_Logo.svg").exists():      # optional white CarX logo (132x30) in front, as in the mock-up
            p.drawPixmap(QPointF(pf(19), pf(31)), icon("CarX_Logo.svg", C_WHITE, pf(132), pf(30), dpr))
            x0 = 163
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.drawPixmap(QPointF(pf(x0 - 12), pf(21 - 12)), png("DRO2_Logo.png", lw, lh, dpr))
        title_x, title_f = pf(x0 + 167 + 12), font("unb", 32)
        draw_text(p, QRectF(title_x, pf(27), pf(400), pf(38)), self.t("livery_painter"), title_f, C_WHITE)
        vx = title_x + QFontMetricsF(title_f).horizontalAdvance(self.t("livery_painter")) + pf(10)
        draw_text(p, QRectF(vx, pf(38), pf(80), pf(24)), "v" + VERSION, font("b", 13), C_DIM)
        if not self.isMaximized():
            p.setPen(QPen(QColor(255, 255, 255, 30), 1))
            p.drawRect(self.rect().adjusted(0, 0, -1, -1))

    # ---------------------------------------------------------------- frameless window: move / resize
    def _edges(self, pos):
        if self.isMaximized():
            return Qt.Edge(0)
        m = 6
        e = Qt.Edge(0)
        if pos.x() < m:
            e |= Qt.Edge.LeftEdge
        if pos.x() > self.width() - m:
            e |= Qt.Edge.RightEdge
        if pos.y() < m:
            e |= Qt.Edge.TopEdge
        if pos.y() > self.height() - m:
            e |= Qt.Edge.BottomEdge
        return e

    def mouseMoveEvent(self, e):
        ed = self._edges(e.position())
        shapes = {Qt.Edge.LeftEdge: Qt.CursorShape.SizeHorCursor, Qt.Edge.RightEdge: Qt.CursorShape.SizeHorCursor,
                  Qt.Edge.TopEdge: Qt.CursorShape.SizeVerCursor, Qt.Edge.BottomEdge: Qt.CursorShape.SizeVerCursor,
                  Qt.Edge.LeftEdge | Qt.Edge.TopEdge: Qt.CursorShape.SizeFDiagCursor,
                  Qt.Edge.RightEdge | Qt.Edge.BottomEdge: Qt.CursorShape.SizeFDiagCursor,
                  Qt.Edge.RightEdge | Qt.Edge.TopEdge: Qt.CursorShape.SizeBDiagCursor,
                  Qt.Edge.LeftEdge | Qt.Edge.BottomEdge: Qt.CursorShape.SizeBDiagCursor}
        if ed in shapes:
            self.setCursor(shapes[ed])
        else:
            self.unsetCursor()

    def mousePressEvent(self, e):
        if e.button() != Qt.MouseButton.LeftButton:
            return
        self.setFocus()                       # leave the number boxes so Space works as the hand again
        self.select_zone(None)
        ed = self._edges(e.position())
        if ed:
            self.windowHandle().startSystemResize(ed)
        elif e.position().y() < px(71):
            self.windowHandle().startSystemMove()

    def mouseDoubleClickEvent(self, e):
        if e.position().y() < px(71):
            self.toggle_max()

    def toggle_max(self):
        self.showNormal() if self.isMaximized() else self.showMaximized()

    def changeEvent(self, e):
        if e.type() == QEvent.Type.WindowStateChange:
            self.update()
        if e.type() == QEvent.Type.ActivationChange and self.isActiveWindow() and self._tb_hold:
            QTimer.singleShot(1500, self._tb_clear)      # the user came back: the finished bar has been seen
        super().changeEvent(e)

    # ---- taskbar button progress
    def _tb(self, value, state=TaskbarProgress.NORMAL):
        self.taskbar.set(int(self.winId()), value, state)

    def _tb_finish(self, state):
        """Full green (done) or red (error) bar on the taskbar button; stays until the window is looked at."""
        if state == TaskbarProgress.NONE:
            self._tb_clear()
            return
        self._tb(1.0, state)
        if self.isActiveWindow() and not self.isMinimized():
            QTimer.singleShot(2500, self._tb_clear)
        else:
            self._tb_hold = True
            QApplication.alert(self)                     # flash the taskbar button

    def _tb_clear(self):
        if not self.running():
            self._tb_hold = False
            self._tb(None, TaskbarProgress.NONE)

    # ---------------------------------------------------------------- keys: Space = hand, Delete, Esc
    @staticmethod
    def _typing():
        w = QApplication.focusWidget()
        return isinstance(w, (QAbstractSpinBox, QPlainTextEdit))

    def eventFilter(self, obj, e):
        t = e.type()
        if t in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease) and self.isActiveWindow():
            k = e.key()
            if k == Qt.Key.Key_Space and not self._typing():
                if not e.isAutoRepeat():
                    self.space_pan = t == QEvent.Type.KeyPress
                    self._tools_visual()
                return True
            if t == QEvent.Type.KeyPress and not self._typing():
                if k == Qt.Key.Key_Escape and self.src_view.lasso:
                    self.src_view.lasso_cancel()
                    return True
                if k == Qt.Key.Key_Delete and self.sel is not None and not self.running():
                    self.delete_zone(self.sel)
                    return True
                if k == Qt.Key.Key_Escape and self.sel is not None:
                    self.select_zone(None)
                    return True
        return super().eventFilter(obj, e)

    # ---------------------------------------------------------------- tools and zones
    def tool_now(self):
        return "pan" if (self.space_pan or self.running()) else self.tool

    def set_tool(self, k):
        self.tool = k
        self.src_view.lasso_cancel()
        if self.sel is not None and self.zones[self.sel]["kind"] == "bg" and k != "bg":
            self.select_zone(None)
        self._tools_visual()

    def _tools_visual(self):
        now = self.tool_now()
        busy = self.running()
        for k, b in self.tool_btns.items():
            b.active = k == now
            b.setEnabled(not busy or k == "pan")
            b.update()
        self.src_view.update()

    def _shape_menu(self, kind):
        fl = self._flyout = ShapeFlyout(self, kind)      # keep a reference, otherwise Python deletes it at once
        b = self.tool_btns[kind]
        fl.move(b.mapToGlobal(QPoint(b.width() + px(4), -px(15))))
        fl.show()

    def set_zone_shape(self, kind, shape):
        self.zone_shape[kind] = shape
        self.set_tool(kind)

    def add_zone(self, rect, pts=None):
        kind = self.tool_now()
        if kind not in ("hi", "lo", "cut"):
            return
        self.zones.append({"kind": kind, "shape": self.zone_shape[kind], "r": rect, "st": 100})
        if pts:
            self.zones[-1]["pts"] = pts
        self.select_zone(len(self.zones) - 1)
        if kind == "cut":
            self.cuts_changed()

    # ---- background removed by a click
    def add_background(self, x, y):
        """Eyedropper: remove everything of this colour that is connected to the clicked point."""
        if not (0 <= x < CANVAS and 0 <= y < CANVAS):
            return
        im = self._bg_source()
        if im[int(y / CANVAS * im.shape[0]), int(x / CANVAS * im.shape[1]), 3] <= 8:      # already transparent
            self.select_zone(None)
            return
        q = [int(x), int(y), int(x), int(y)]
        self.zones.append({"kind": "bg", "shape": "rect", "r": q, "st": BG_TOLERANCE, "at": (x / CANVAS, y / CANVAS)})
        self._bg_recompute()
        self.select_zone(len(self.zones) - 1)

    def _bg_source(self):
        """The square picture as the generator sees it (not larger than its canvas), uint8 RGBA."""
        if self._bg_src is None:
            sq = self._square(self.src_img)
            if sq.size[0] > CANVAS:
                sq = sq.resize((CANVAS, CANVAS), Image.LANCZOS)
            self._bg_src = np.asarray(sq, np.uint8)
        return self._bg_src

    def bg_changed(self, delay=0):
        self._nobg_timer.start(delay)

    def _bg_recompute(self):
        self._nobg_timer.stop()
        seeds = [(*z["at"], z["st"]) for z in self.zones if z["kind"] == "bg"]
        if not seeds:
            self.nobg, self.nobg_pix, self.bg_masks, self.bg_over = None, None, [], None
        else:
            src = self._bg_source()
            self.bg_masks = fpal.background_regions(src, seeds)
            mask = np.logical_or.reduce(self.bg_masks)
            out = fpal.erase(src, mask)
            self.nobg = Image.fromarray(out)
            h, w = mask.shape
            self.nobg_pix = QPixmap.fromImage(QImage(out.tobytes(), w, h, 4 * w, QImage.Format.Format_RGBA8888).copy())
            yy, xx = np.mgrid[0:h, 0:w] * 40 // max(h, w)
            over = np.empty((h, w, 4), np.uint8)
            over[..., :3] = np.where((yy + xx) % 2, 120, 165)[..., None]
            over[..., 3] = mask * 170
            self.bg_over = QPixmap.fromImage(QImage(over.tobytes(), w, h, 4 * w, QImage.Format.Format_RGBA8888).copy())
        self.cuts_changed()
        self.src_view.update()

    def in_removed(self, i, x, y):
        k = sum(z["kind"] == "bg" for z in self.zones[:i])
        if k >= len(self.bg_masks) or not (0 <= x < CANVAS and 0 <= y < CANVAS):
            return False
        m = self.bg_masks[k]
        return bool(m[int(y / CANVAS * m.shape[0]), int(x / CANVAS * m.shape[1])])

    def _painted(self):
        """The square picture that really gets painted: without the removed background and the cut-out zones."""
        if self._nobg_timer.isActive():
            self._bg_recompute()
        return cut_out(self.nobg if self.nobg is not None else self._square(self.src_img), self.zones)

    def cuts_changed(self):
        """The picture that gets painted has changed: find the flat colours again without the cut-out parts."""
        if self.flat_on:
            self._flat_timer.start(10)

    def select_zone(self, i):
        if self.running():
            i = None
        self.sel = i
        self.src_view.update_popup()
        self.src_view.update()

    def delete_zone(self, i):
        kind = self.zones.pop(i)["kind"]
        self.sel = None
        self.select_zone(None)
        if kind == "cut":
            self.cuts_changed()
        elif kind == "bg":
            self._bg_recompute()

    def clear_zones(self):
        self.zones = []
        self.src_view.lasso_cancel()
        self.select_zone(None)
        self._bg_recompute()

    def views_changed(self):
        self.src_view.update_popup()
        self.src_view.update()
        self.res_view.update()

    # ---------------------------------------------------------------- state
    def running(self):
        return self._recover_timer.isActive() or (self.proc is not None and self.proc.poll() is None)

    def has_image(self):
        return self.src_pix is not None

    def settings_changed(self):
        if not self.running() and self.bar.state == "done":
            self.bar.set_state("ready")
        self.bar.update()
        if self.cpu_mode:
            self._cpu_timer.start(700)   # warn once the player stops changing the layer count
        self._save_ui()

    # ---------------------------------------------------------------- settings row between sessions
    def _save_ui(self):
        if not hasattr(self, "cpu_mode") or getattr(self, "_restoring", False):   # building / restoring the window
            return
        ui = self.settings.get("ui", {})
        if not self.cpu_mode:               # the CPU mode shows its own one-item list: keep the real choice
            ui["preset"] = self.cb_preset.idx
        ui.update(method=self.cb_method.idx, device=self.device, layers=self.sp_layers.value(), analyze=self.ck_analyze.checked,
                  masks=self.sp_masks.value(), lines=self.sp_lines.value(), no_lines=self.ck_no_lines.checked)
        self.settings["ui"] = ui
        save_settings(self.settings)

    def _restore_ui(self):
        """Preset, method, layers, analysis, masks and line settings as they were when the window was last used."""
        ui = dict(self.settings.get("ui") or {})
        if not ui:
            return
        self._restoring = True
        try:
            if 0 <= ui.get("preset", -1) < len(PRESET_ARGS):
                self.cb_preset.idx = ui["preset"]
            if 0 <= ui.get("method", -1) < len(SHAPE_ARGS):
                self.cb_method.idx = ui["method"]
            if ui.get("device") in ("cpu", "gpu"):
                self.device = ui["device"]
            for sp, k in ((self.sp_layers, "layers"), (self.sp_masks, "masks"), (self.sp_lines, "lines")):
                if isinstance(ui.get(k), int):
                    sp.sb.setValue(ui[k])
            for ck, k in ((self.ck_analyze, "analyze"), (self.ck_no_lines, "no_lines")):
                if isinstance(ui.get(k), bool):
                    ck.checked = ui[k]
                    ck.update()
        except Exception:
            pass
        finally:
            self._restoring = False
        self.cb_preset.update(); self.cb_method.update()
        self._lines_state()
        self._device_state()

    # ---------------------------------------------------------------- processor or graphics card
    @property
    def engine(self):
        """The run goes to the processor engine (else: the graphics card, or the slow cpu_mode)."""
        return not self.cpu_mode and self.sw_device.idx == 0

    def _device_picked(self, i):
        self.device = "gpu" if i else "cpu"
        self.settings_changed()

    def _device_state(self):
        """The switch follows the player's choice as far as this PC allows it."""
        off = ({0} if self.engine_ok is False and self.gpu_ok is not False else set()) | ({1} if self.gpu_ok is False else set())
        self.sw_device.off = off
        self.sw_device.idx = 1 if 0 in off or (self.device == "gpu" and 1 not in off) else 0
        self.sw_device.update()
        tip = "tip_device_no_cpu" if 0 in off else "tip_device_no_gpu" if 1 in off else "tip_device"
        self.tips = [(w, tip if k.startswith("tip_device") else k) for w, k in self.tips]
        self._apply_tips()

    def _probe_device(self):
        """Background: ask the generator what really works here, the graphics card and the engine (a couple of seconds)."""
        try:
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            out = subprocess.run([sys.executable, str(GEN), "--probe"], capture_output=True, text=True, timeout=120,
                                 cwd=str(HERE), creationflags=flags).stdout
            found = dict(ln.split()[1:3] for ln in out.splitlines() if ln.startswith("probe "))
        except Exception:
            found = {}         # unknown: both ways stay open, the generator itself falls back to the processor
        if "--cpu" in sys.argv:   # testing on a PC with a graphics card as if it had none
            found["gpu"] = "no"
        self.q.put(("probe", {k: v == "yes" for k, v in found.items()}))

    def _on_probe(self, found):
        self.gpu_ok, self.engine_ok = found.get("gpu"), found.get("engine")
        self._device_state()
        if self.gpu_ok is False and self.engine_ok is False:
            self._apply_cpu_mode()
        elif self.gpu_ok is False and self.device == "gpu":
            self._log("info", self.t("engine_mode"))
        elif self.engine_ok is False and self.device == "cpu":
            self._log("warn", self.t("engine_off"))
        self.bar.update()

    def _apply_cpu_mode(self):
        self.cpu_mode = True
        self.cb_preset.items = lambda: self.t("presets_cpu")
        self.cb_preset.idx = 0
        self.cb_preset.setEnabled(False)
        self.sp_masks.sb.setValue(PRESET_MASKS[1])
        self.tips = [(w, "tip_preset_cpu" if k == "tip_preset" else k) for w, k in self.tips]
        self._apply_tips()
        self.relayout()
        self._log("warn", self.t("cpu_mode"))
        self.settings_changed()

    def _cpu_warn_check(self):
        """CPU mode: a red line in the log as soon as the layer count would take more than 15 minutes."""
        est = self.estimate()
        if est <= CPU_MAX_SECONDS:
            self._cpu_warned = None
            return
        key = (self.sp_layers.value(), self.cb_method.idx, self.ck_analyze.checked)
        if key != self._cpu_warned:
            self._cpu_warned = key
            self._log("error", self.t("cpu_too_many", t=fmt_time(est)))

    def set_flat(self, on=None, merge=None):
        if self.running():
            return
        if on is not None:
            self.flat_on = on
        if merge is not None:
            self.flat_merge = merge
            self.settings["flat_merge"] = merge
            save_settings(self.settings)
        self._flat_timer.start(10 if on is not None else 180)
        self.src_view.flat_panel.update()
        self.settings_changed()

    def _flat_recompute(self):
        """Palette + snapped preview of the source (the generator repeats the same on its canvas)."""
        if not self.flat_on or self.src_img is None:
            self.src_view.update()
            return
        sq = self.nobg if self.nobg is not None else self._square(self.src_img)
        if sq.size[0] != 1024:      # like the generator: smooth resize first (small pictures up), then snap colours
            sq = sq.resize((1024, 1024), Image.BOX if sq.size[0] > 1024 else Image.BICUBIC)
        sq = cut_out(sq, self.zones)
        a = np.asarray(sq, np.float32) / 255
        pal = fpal.extract_palette(a[..., :3], a[..., 3], fpal.merge_tol(self.flat_merge))
        snapped = fpal.snap(a[..., :3], pal, alpha=a[..., 3])
        rgba = np.concatenate([snapped, a[..., 3:4]], -1)
        im = (np.clip(rgba, 0, 1) * 255 + 0.5).astype(np.uint8)
        qi = QImage(im.tobytes(), im.shape[1], im.shape[0], 4 * im.shape[1], QImage.Format.Format_RGBA8888).copy()
        self.flat_pal, self.flat_pix = pal, QPixmap.fromImage(qi)
        self.src_view.flat_panel.update()
        self.src_view.update()

    def _lines_state(self):
        on = "line" in SHAPE_ARGS[self.cb_method.idx]
        for w in (self.lbl_lines, self.sp_lines, self.lbl_lines_pct, self.ck_no_lines):
            w.setEnabled(on)

    def _update_state(self):
        busy = self.running()
        if busy:
            self.bar.set_state("running")
        elif self.bar.state != "done" or not self.has_image():
            self.bar.set_state("ready" if self.has_image() else "disabled")
        self.stop_btn.setVisible(busy)
        self.src_view.bg_btn.setEnabled(not busy)
        self.src_view.path_btn.setEnabled(not busy)
        self.src_view.flat_panel.update()
        self.src_view.path_btn.setVisible(self.src_path is not None)
        has_rows = bool(self.rows)
        for b in (self.btn_game, self.btn_save, self.btn_all):
            b.setEnabled(has_rows)
        self._tools_visual()
        self.src_view.update_popup()

    def _lang_changed(self, i):
        self.lang = "ru" if i == 0 else "en"
        self.settings["lang"] = self.lang
        save_settings(self.settings)
        self._apply_tips()
        if self.bar.state == "done":
            self.bar.label = self.t("done_in", t=fmt_time(self._done_time))
        self.relayout()

    # ---------------------------------------------------------------- time estimate
    def _timing_key(self):
        return f"{'cpu' if self.cpu_mode else ('eng' if self.engine else '') + str(self.cb_preset.idx)}|{int('line' in SHAPE_ARGS[self.cb_method.idx])}"

    def _timing(self, key):
        known = self.settings.get("timing", {}).get(key) or DEFAULT_TIMING.get(key)
        return known or (engine_timing(int(key[3]), key.endswith("|1")) if key.startswith("eng") else (200, 80))

    def estimate(self, key=None, n=None, analyze=None):
        """Seconds for the current settings: per-900-layer timings scaled by the layer count."""
        key = key or self._timing_key()
        gen, ana = self._timing(key)
        n = n or max(50, self.sp_layers.value())
        analyze = self.ck_analyze.checked if analyze is None else analyze
        return (gen + (ana if analyze else 0)) * n / 900

    def _record_timing(self, seconds):
        """Remember how long this kind of run really took on this PC (smoothed), per 900 layers."""
        key, n, analyze = self._run_key, self._run_n, self._run_analyze
        gen, ana = self._timing(key)
        per900 = seconds * 900 / n
        if analyze:
            share = gen / (gen + ana)
            gen_new, ana_new = per900 * share, per900 * (1 - share)
        else:
            gen_new, ana_new = per900, ana
        mix = lambda old, new: round(0.5 * old + 0.5 * new)
        self.settings.setdefault("timing", {})[key] = (mix(gen, gen_new), mix(ana, ana_new))
        save_settings(self.settings)

    # ---------------------------------------------------------------- input
    def pick(self):
        if self.running():
            return
        # start in the folder of the last picture (remembered between sessions, like the old window did)
        start = str(self.src_path.parent) if self.src_path else self.settings.get("last_dir", "")
        if start and not Path(start).is_dir():
            start = ""
        f, _ = QFileDialog.getOpenFileName(self, self.t("open_title"), start,
                                           f"{self.t('images')} (*.png *.webp *.jpg *.jpeg);;{self.t('all_files')} (*.*)")
        if f:
            self.load_file(Path(f))

    def load_file(self, f: Path):
        if self.running():
            return
        try:
            img = Image.open(f, formats=IMG_FORMATS).convert("RGBA")
        except Exception as e:
            self._log("error", self.t("load_fail", err=e))
            return
        self.src_path, self.src_img = f, img
        self.log.clear()          # messages about the previous picture would look like they are about this one
        self.settings["last_dir"] = str(f.parent)
        save_settings(self.settings)
        sq = self._square(img)
        if sq.size[0] > 2048:
            sq = sq.resize((2048, 2048), Image.LANCZOS)
        data = sq.tobytes("raw", "RGBA")
        qi = QImage(data, sq.size[0], sq.size[1], 4 * sq.size[0], QImage.Format.Format_RGBA8888).copy()
        self.src_pix = QPixmap.fromImage(qi)
        w, h = img.size
        if w != h:
            self._log("info", self.t("not_square", w=w, h=h))
        if img.getchannel("A").getextrema()[0] == 255:
            self._log("warn", self.t("no_alpha"))
        self.rows, self.rec, self.sel_row = [], None, None
        self.res_pix = None
        self.not_copied = False
        self._show_previous()
        self.vs.z, self.vs.c = 1.0, [0.5, 0.5]
        self.zones, self.sel, self._bg_src = [], None, None
        self._bg_recompute()
        self.src_view.lasso_cancel()
        self.flat_pal, self.flat_pix = None, None
        if self.flat_on:
            self._flat_timer.start(10)
        self.bar.set_state("ready")
        self._update_state()
        self.src_view.relayout()
        self.views_changed()
        self.table.update()

    def _show_previous(self):
        """Results of earlier generations of this picture: the newest one is shown, the rest are in the table."""
        found = find_results(self.src_path)[:12]
        if not found:
            return
        self.rows, self.rec = sorted(found, key=lambda r: -r["layers"]), None
        self.sel_row = self.rows.index(found[0])
        self._show_result(Path(found[0]["png"]), found[0]["layers"])

    def result_caption(self):
        if self.live is not None:       # unfinished: what is going on
            return self.t("st_greedy" if self.live else "st_joint1" if self.phase_key == "st_greedy" else self.phase_key)
        r = self._sel()
        if r and r.get("game"):
            return self.t("in_game", n=r["layers"])
        if r and r.get("old"):
            return self.t("prev_result", n=r["layers"])
        return self.t("n_layers", n=self.res_n)

    @staticmethod
    def _square(im):
        w, h = im.size
        if w == h:
            return im
        s = max(w, h)
        sq = Image.new("RGBA", (s, s), (0, 0, 0, 0))
        sq.paste(im, ((s - w) // 2, (s - h) // 2))
        return sq

    def pick_bg(self):
        if self.running():
            return
        c = QColorDialog.getColor(self.bg, self, self.t("tip_bg"))
        if c.isValid():
            self.bg = QColor(c.red(), c.green(), c.blue())
            self.src_view.update()
            self.src_view.bg_btn.update()
            self.src_view.path_btn.update()

    # ---------------------------------------------------------------- run
    @staticmethod
    def _free_vram_gb():
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5,
                                 creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0).stdout
            return max(float(v) for v in out.split()) / 1024
        except Exception:
            return None

    def ask(self, text):
        box = QMessageBox(QMessageBox.Icon.Question, APP, text, parent=self)
        yes = box.addButton(self.t("yes"), QMessageBox.ButtonRole.YesRole)
        box.addButton(self.t("no"), QMessageBox.ButtonRole.NoRole)
        box.exec()
        return box.clickedButton() is yes

    def start(self):
        if self.src_path is None or self.running():
            return
        self.src_view.lasso_cancel()
        cuts = any(z["kind"] in ("cut", "bg") for z in self.zones)
        square = self._painted()
        if cuts and square.getchannel("A").getextrema()[1] == 0:
            self._log("error", self.t("cut_all"))
            return
        free = None if self.engine or self.cpu_mode else self._free_vram_gb()
        if free is not None and free < 3.0 and not self.ask(self.t("vram_low", free=free)):
            return
        n = self.sp_layers.value()
        self.run_no += 1
        run_dir = self.work / f"run{self.run_no}"
        run_dir.mkdir(parents=True, exist_ok=True)
        src = self.src_path
        if cuts or self.src_img.size[0] != self.src_img.size[1]:   # padded / cut out: a temp copy, the source is untouched
            sq = run_dir / (src.stem + ".square.png")
            square.save(sq)
            src = sq
        self.out_json = run_dir / f"{self.src_path.stem}.gen{n}.json"
        self.main_saved = False
        self.run_log = run_dir / "log.txt"
        shapes = SHAPE_ARGS[self.cb_method.idx]
        bg = (self.bg.red(), self.bg.green(), self.bg.blue())
        cmd = [sys.executable, "-u", str(GEN), str(src), "-n", str(n), "-o", str(self.out_json),
               "--preview-bg", ",".join(map(str, bg)), "--shapes", shapes]
        if "line" in shapes:
            cmd += ["--max-line-share", str(max(0.0, min(1.0, self.sp_lines.value() / 100)))]
            if self.ck_no_lines.checked:
                cmd += ["--no-lines-in-zones"]
        cmd += (CPU_ARGS if self.cpu_mode else (ENGINE_ARGS if self.engine else PRESET_ARGS)[self.cb_preset.idx]) + ["--masks", str(max(0, self.sp_masks.value()))]
        if self.flat_on:
            cmd += ["--flat-colors", str(self.flat_merge)]
        for z in self.zones:
            if z["kind"] in ("cut", "bg"):       # already applied to the picture
                continue
            flag = "--face" if z["kind"] == "hi" else "--low"
            # "--face=..." form: a zone sticking out of the picture starts with a minus, argparse would take it for an option
            cmd += [flag + "=" + ("ellipse:" if z["shape"] == "ellipse" else "") + ",".join(map(str, z["r"])) + f"@{z['st'] / 100:g}"]
        cmd += ["--stack-dump", str(run_dir / "stack_dump.txt")]
        levels = [int(n * f) // 10 * 10 for f in (5 / 6, 2 / 3, 1 / 2, 1 / 3)] if self.ck_analyze.checked else []
        cmd += ["--analyze", ",".join(map(str, levels))]
        self._log("info", "> " + " ".join(f'"{c}"' if " " in c else c for c in cmd[2:]))
        self.live_file = run_dir / "live.bin"
        cmd += ["--live", str(self.live_file)]
        self._cmd = cmd + ["--checkpoint", str(run_dir / "resume.pt")]
        self._crashes, self._recovered = 0, False
        self.not_copied = False
        self._launch(self._cmd)
        self.t_start = time.time()
        self._run_key, self._run_n, self._run_analyze = self._timing_key(), n, self.ck_analyze.checked
        self._run_estimate = self.estimate()
        self._stopped = False
        self.run_bg = QColor(self.bg)
        self.live, self._live_seen = None, 0
        self.bar.progress = 0.0
        self.bar.label = "~" + fmt_time(self._run_estimate)
        self.phase_key = "st_start"
        self.rows, self.rec, self.sel_row = [], None, None
        self.res_pix = None
        self.sel = None
        self._update_state()
        self.views_changed()
        self.table.update()

    def _launch(self, cmd):
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self._traceback = False
        self._oom = None
        self._gpu_lost = False
        self._gpu_unsupported = False
        self._t_launch = time.time()
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                     encoding="utf-8", errors="replace", env=env, cwd=str(HERE), creationflags=flags)
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()

    def _try_recover(self, code):
        """After a driver crash: wait for the driver, then go on from the last recovery point. False = give up."""
        if self._stopped or self._oom or self._run_key.startswith("eng") or not (code in CRASH_CODES or self._gpu_lost):
            return False
        if time.time() - self._t_launch > RECOVER_CALM:
            self._crashes = 0
        if self._crashes >= RECOVER_TRIES:
            return False
        self._crashes += 1
        self._recovered = True
        self.proc = None
        self.phase_key = "st_recover"
        self._log("warn", self.t("recovering", s=RECOVER_WAIT, i=self._crashes, n=RECOVER_TRIES) + f" ({code})")
        self._recover_timer.start(RECOVER_WAIT * 1000)
        return True

    def _recover(self):
        self._log("info", self.t("recovered"))
        self._launch(self._cmd + ["--resume"])

    def _reader(self, proc):
        for line in proc.stdout:
            self.q.put(("line", line.rstrip()))
        self.q.put(("done", proc.wait()))

    def stop(self):
        if self.running():
            self._stopped = True
            if self._recover_timer.isActive():     # stopped while waiting for the driver: there is no process to kill
                self._recover_timer.stop()
                self._on_done(1)
            else:
                self.proc.kill()

    def _poll(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "line":
                    self._on_line(val)
                elif kind == "probe":
                    self._on_probe(val)
                else:
                    self._on_done(val)
        except queue.Empty:
            pass
        if self.running():
            self._show_live()
            el = time.time() - self.t_start
            prog = self.bar.progress
            est = self._run_estimate
            if prog > 0.08:   # blend the up-front estimate with what the progress bar says so far
                est = 0.5 * est + 0.5 * el / prog
            self.bar.label = self.t("left", t=fmt_time(max(0, est - el)))
            self.bar.setToolTip(f"{self.t(self.phase_key)} - {fmt_time(el)}")
            self.bar.update()
            self._tb(max(0.01, self.bar.progress))

    def _show_live(self):
        """The generator's unfinished work in the result view, until the finished picture is there."""
        if self.main_saved or self.live_file is None:
            return
        try:
            seen = self.live_file.stat().st_mtime_ns
            if seen == self._live_seen:
                return
            raw = self.live_file.read_bytes()
        except OSError:         # not there yet / being replaced right now
            return
        w, h, shown = np.frombuffer(raw, np.int32, 3).tolist() if len(raw) >= 12 else (0, 0, 0)
        if not w or len(raw) != 12 + 4 * w * h:
            return
        self._live_seen, self.live = seen, shown
        self.res_pix = QPixmap.fromImage(QImage(raw[12:], w, h, 4 * w, QImage.Format.Format_RGBA8888_Premultiplied))
        self.res_view.update()

    def _on_line(self, line):
        low = line.lower()
        if "driver on your system is too old" in low:
            self._log("warn", self.t("driver_old"))
            self._gpu_unsupported = True     # the reason is explained: no generic "no NVIDIA" line after it
        elif "is not compatible with the current pytorch" in low or "no kernel image is available" in low:
            if not self._gpu_unsupported:
                self._log("warn", self.t("gpu_unsupported"))
            self._gpu_unsupported = True
        if "outofmemoryerror" in low or "cuda out of memory" in low or "cuda error: out of memory" in low:
            self._oom = "oom_gpu"
        elif ("cuda error" in low or "cudnn_status" in low) and "device-side assert" not in low:
            self._gpu_lost = True       # the driver was reset, but Python survived to report it
        elif "not enough memory" in low or "memoryerror" in low:
            self._oom = self._oom or "oom_ram"
        if "Warning" in line or "warnings.warn" in line or "torch.as_tensor" in line:
            return
        if line.startswith("Traceback"):
            self._traceback = True
        level = "error" if (self._traceback or re.search(r"\b(Error|Exception)\b|error:", line)) else "info"
        self._log(level, line)
        m = RX_GREEDY_INIT.search(line)
        if m:   # greedy runs in passes (layers under the masks, then the rest): count them as one phase
            self._g_total, self._g_off, self._g_last = int(m.group(1)), 0, None
        for rx, a, span, key in PHASES:
            m = rx.search(line)
            if m:
                done, total = int(m.group(1)), max(int(m.group(2)), 1)
                if key == "st_greedy" and getattr(self, "_g_total", 0):
                    if self._g_last is not None and total != self._g_last:
                        self._g_off += self._g_last
                    self._g_last = total
                    done, total = self._g_off + done, max(self._g_total, self._g_off + total)
                self.bar.progress = max(self.bar.progress, a + span * done / total)   # a resumed run never goes back
                self.phase_key = key
        if "pruned" in line:
            self.bar.progress = max(self.bar.progress, 0.72)
        if line.startswith("saved"):
            self.bar.progress = 0.88
            self.phase_key = "st_analysis"
            self._show_result(self.out_json.with_suffix(".png"), self._run_n)
            self._publish_main_result()
        if line.startswith("LOW VRAM"):
            self._log("warn", self.t("vram_log"))
        if line.startswith("HEAVY VRAM"):
            self._log("warn", self.t("vram_heavy"))
        if line.startswith("video memory is free again"):
            self._log("info", self.t("vram_ok"))
        if line.startswith("device cpu") and not self._gpu_unsupported and not self._run_key.startswith(("cpu", "eng")):
            self._log("warn", self.t("no_cuda"))

    def _publish_main_result(self):
        """The main result is final before the analysis starts: save it next to the source and enable the buttons."""
        if self.main_saved or not self.out_json.exists():
            return
        self.main_saved = True
        self.not_copied = True
        final = self.src_path.with_name(self.out_json.name)          # e.g. picture.gen900.json
        try:
            shutil.copy(self.out_json, final)
            preview = self.out_json.with_suffix(".png")
            if preview.exists():      # shown when the picture is opened again
                shutil.copy(preview, final.with_suffix(".png"))
            self._log("info", self.t("result_saved", path=final))
        except OSError as e:
            self._log("error", self.t("write_fail", path=final, err=e.strerror or e))
            self._log("warn", self.t("save_hint"))
        if not self.rows:
            self.rows = [{"layers": self._run_n, "json": str(self.out_json), "png": str(self.out_json.with_suffix(".png"))}]
            self.rec, self.sel_row = None, 0
        self._update_state()
        self.table.update()

    def _on_done(self, code):
        el = time.time() - self.t_start
        self.proc_code = code
        if code != 0 and self._try_recover(code):
            return
        self.bar.setToolTip(self.t("tip_generate"))
        if code != 0:
            self.bar.state = "ready"
            if self._oom and not self._stopped:
                self._log("error", self.t(self._oom))
            if self.main_saved:   # stopped / failed during the analysis: the main result stays usable
                self._log("warn", self.t("st_stopped_saved", n=self._run_n))
            elif self._stopped:
                self._log("info", self.t("st_stopped"))
            elif (code in CRASH_CODES or self._gpu_lost) and not self._run_key.startswith("eng"):
                self._log("error", self.t("error_crash", code=code))
            else:
                self._log("error", self.t("error_exit", code=code))
            self.proc = None
            if not self.main_saved:      # nothing new: bring back the earlier results of this picture
                self.res_pix = self.live = None
                self._show_previous()
                self.views_changed()
                self.table.update()
            self._update_state()
            self._tb_finish(TaskbarProgress.ERROR if not (self._stopped or self.main_saved) else TaskbarProgress.NONE)
            return
        self.proc = None
        self._publish_main_result()
        if not self._recovered:      # waiting and repeated steps would spoil the time estimate
            self._record_timing(el)
        self.bar.progress = 1.0
        self._done_time = el
        self.bar.label = self.t("done_in", t=fmt_time(el))
        self.bar.set_state("done")
        self._tb_finish(TaskbarProgress.NORMAL)
        summ = self.out_json.with_name(self.out_json.stem + ".analysis.json")
        data = None
        try:
            data = json.loads(summ.read_text(encoding="utf-8")) if summ.exists() else None
        except (OSError, ValueError):
            pass
        copied = {r["layers"] for r in self.rows if r.get("game")}      # copied while the analysis was still running
        if data:
            self.rows, self.rec = data["rows"], data["recommended"]
        else:  # analysis off (or its summary is unreadable)
            self.rows = [{"layers": self._run_n, "json": str(self.out_json), "png": str(self.out_json.with_suffix(".png"))}]
            self.rec = None
        for r in self.rows:
            r["game"] = r["layers"] in copied
        self.sel_row = next((i for i, r in enumerate(self.rows) if r["layers"] == self.rec), 0)
        self._show_result(Path(self.rows[self.sel_row]["png"]), self.rows[self.sel_row]["layers"])
        self._update_state()
        self.table.update()

    def select_row(self, i):
        if 0 <= i < len(self.rows):
            self.sel_row = i
            r = self.rows[i]
            self._show_result(Path(r["png"]), r["layers"])
            self.table.update()

    def _show_result(self, png_path: Path, n):
        self.live = None
        self.res_n = n
        if not png_path or not Path(png_path).exists():
            self.res_pix = None
            self.res_view.update()
            return
        self.res_pix = QPixmap(str(png_path))
        r = self._sel()
        if r and r.get("old"):        # an earlier result was painted over its own background colour
            c = self.res_pix.copy(0, 0, 1, 1).toImage().pixelColor(0, 0)
            self.run_bg = QColor(c.red(), c.green(), c.blue())
        self.res_view.update()

    def _sel(self):
        return self.rows[self.sel_row] if self.rows and self.sel_row is not None else None

    # ---------------------------------------------------------------- output
    def to_game(self):
        """Copy the selected JSON + a preview of that result (same name) into the game's Generated_Stickers folder.
        False = it could not be written."""
        r = self._sel()
        if not r:
            return True
        stem = f"{game_stem(self.src_path.stem)}_{r['layers']}"
        dst_json = GAME_DIR / (stem + ".json")
        dst_img = GAME_DIR / (stem + ".png")          # preview of the generated result, to judge the file later
        try:
            same = dst_json.exists() and dst_json.read_bytes() == Path(r["json"]).read_bytes()
        except OSError:
            same = False
        if same and dst_img.exists():       # this very result is already there
            self._copied(r)
            return True
        if not same and (dst_json.exists() or dst_img.exists()) and not self.ask(self.t("exists", name=stem)):
            return True
        try:
            GAME_DIR.mkdir(parents=True, exist_ok=True)
            copy_file(r["json"], dst_json)
            src_png = Path(r["png"])
            if src_png.exists():
                shutil.copy(src_png, dst_img)
            else:                                      # no preview (should not happen) -> fall back to the source picture
                dst_img = GAME_DIR / (stem + self.src_path.suffix.lower())
                shutil.copy(self.src_path, dst_img)
        except OSError as e:
            self._log("error", self.t("write_fail", path=GAME_DIR, err=e.strerror or e))
            return False
        self._log("info", self.t("copied", dir=GAME_DIR, a=dst_json.name, b=dst_img.name))
        self._copied(r)
        return True

    def _copied(self, r):
        r["game"] = True
        self.not_copied = False
        self.btn_game.flash()
        self.res_view.update()

    def save_as(self):
        r = self._sel()
        if not r:
            return
        start = str((self.src_path.parent if self.src_path else HERE) / Path(r["json"]).name)
        f, _ = QFileDialog.getSaveFileName(self, self.t("save_as").title(), start, "JSON (*.json)")
        if f:
            try:
                copy_file(r["json"], f)
            except OSError as e:
                self._log("error", self.t("write_fail", path=f, err=e.strerror or e))
                return
            self._log("info", self.t("result_saved", path=f))
            self.btn_save.flash()

    def save_all(self):
        """Save every variant of the table (json + preview png) and the analysis sheet into a chosen folder."""
        if not self.rows:
            return
        d = QFileDialog.getExistingDirectory(self, self.t("save_all_title"), str(self.src_path.parent if self.src_path else HERE))
        if not d:
            return
        files = []
        for r in self.rows:
            files += [Path(r["json"]), Path(r["png"])]
        if self.out_json and not self.rows[0].get("old"):
            files.append(self.out_json.with_name(self.out_json.stem + ".analysis.png"))
        n = 0
        for f in files:
            if f.exists():
                try:
                    copy_file(f, Path(d) / f.name)
                except OSError as e:
                    self._log("error", self.t("write_fail", path=Path(d) / f.name, err=e.strerror or e))
                    return
                n += 1
        self._log("info", self.t("saved_all", n=n, dir=d))
        self.btn_all.flash()
        if os.name == "nt":
            os.startfile(d)

    def _log(self, level, s):
        self.log.add(level, s)
        if self.run_log:           # full log of the current run, kept with its files
            try:
                with open(self.run_log, "a", encoding="utf-8") as f:
                    f.write(time.strftime("%H:%M:%S ") + s + "\n")
            except OSError:
                pass

    # ---------------------------------------------------------------- lifetime
    @staticmethod
    def _cleanup_stale():
        """Remove temp folders left by windows that were not closed normally (older than a day)."""
        for d in TMP_ROOT.glob(TMP_PREFIX + "*"):
            try:
                if d.is_dir() and time.time() - d.stat().st_mtime > 86400:
                    shutil.rmtree(d, ignore_errors=True)
            except OSError:
                pass

    def closeEvent(self, e):
        if self.not_copied and self._sel() and self.ask(self.t("ask_copy", n=self._sel()["layers"])) and not self.to_game():
            e.ignore()          # could not be written: the reason is in the log, nothing is lost yet
            return
        self._stopped = True
        self._recover_timer.stop()
        self._poll_timer.stop()
        if self.running():
            self.proc.kill()
            try:
                self.proc.wait(timeout=5)
            except Exception:
                pass
        shutil.rmtree(self.work, ignore_errors=True)
        super().closeEvent(e)


APP_QSS = """
QToolTip { background-color: #141414; color: #dfe5eb; border: 1px solid #3a3f44; padding: 6px 8px; }
QMessageBox { background-color: #1b1d1f; }
QMessageBox QLabel { color: #e6ebf0; font-size: 14px; }
QMessageBox QPushButton { background-color: #2a2d30; color: #e6ebf0; border: none; padding: 7px 18px; min-width: 70px; }
QMessageBox QPushButton:hover { background-color: #3a3f44; }
"""


def report_crash(exc_type, exc, tb):
    """Last-resort handler: under pythonw an unhandled error would vanish without a trace."""
    import traceback
    text = "".join(traceback.format_exception(exc_type, exc, tb))
    try:
        CRASH_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(CRASH_LOG, "a", encoding="utf-8") as f:
            f.write(time.strftime("\n=== %Y-%m-%d %H:%M:%S ") + f"v{VERSION} ===\n" + text)
    except OSError:
        pass
    lang = load_settings().get("lang") or system_lang()
    msg = STRINGS.get(lang, STRINGS["en"])["crash"].format(path=CRASH_LOG) + "\n\n" + str(exc)
    try:
        if QApplication.instance() is not None:
            QMessageBox.critical(None, APP, msg)
        elif os.name == "nt":
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, msg, APP, 0x10)
    except Exception:
        pass


def main():
    sys.excepthook = report_crash
    if os.name == "nt":
        try:   # own taskbar icon instead of python's
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("CarX.DRO2LiveryPainter")
        except Exception:
            pass
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setStyleSheet(APP_QSS)
    load_fonts()
    w = MainWindow()
    scr = app.primaryScreen().availableGeometry()
    w.resize(int(scr.width() * 0.82), int(scr.height() * 0.85))
    w.move(scr.center() - w.rect().center())
    w.showMaximized()
    w.setFocus()
    # command line: picture ("Open with"), optional --flat=N (flat colours, merge N %) and --run (start at once)
    args = sys.argv[1:]
    pics = [a for a in args if not a.startswith("--") and Path(a).is_file()]
    flat = next((a.split("=", 1)[1] for a in args if a.startswith("--flat=")), None)

    def autostart():
        w.load_file(Path(pics[0]))
        if flat is not None:
            w.set_flat(on=True, merge=int(flat))
        if "--run" in args:
            QTimer.singleShot(300, w.start)
    if pics:
        QTimer.singleShot(0, autostart)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
