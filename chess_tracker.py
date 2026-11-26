"""Запись очной шахматной партии по видео. Справка: python chess_tracker.py -h"""
import argparse
import base64
import binascii
import re
from contextlib import ExitStack
from collections import deque
from datetime import datetime
from pathlib import Path
from time import monotonic

import chess
import chess.pgn
import cv2
import numpy as np


# Фиксированная кривая для тёмного кадра: одна и та же на всех ходах.
LIGHT_LUT = np.rint(255 * (np.arange(256) / 255) ** 0.57).astype(np.uint8)
CELL = 32
SIDE = 8 * CELL
CORNERS = ("a8", "h8", "h1", "a1")


def sensor_coordinates(rectified):
    """Пиксели выпрямленного вида -> исходные пиксели этой TrackingCam3, 640×480."""
    focal = np.array([441.943164, 441.956250])
    center = np.array([323.656604, 235.420468])
    rays = (rectified - center) / (0.78 * focal)
    radius = np.linalg.norm(rays, axis=-1)
    angle = np.arctan(radius)
    k1, k2 = -0.163265528, 0.0326557183
    distorted = angle * (1 + angle**2 * (k1 + k2 * angle**2))
    scale = np.divide(distorted, radius, out=np.ones_like(radius), where=radius > 0)
    return np.ascontiguousarray(center + focal * rays * scale[..., None], dtype=np.float32)


def calibration_map(matrix, offsets):
    """Обратное отображение: ровная сетка -> координаты камеры."""
    axis = np.linspace(0, 4, SIDE)
    idx = np.minimum(axis.astype(int), 3)
    t = (axis - idx)[:, None]
    horizontal = offsets[:, idx] * (1-t) + offsets[:, idx+1] * t
    correction = horizontal[idx] * (1-t[:, None]) + horizontal[idx+1] * t[:, None]
    y, x = np.indices((SIDE, SIDE), dtype=np.float32)
    uv = np.stack((x, y), axis=-1)
    raw = cv2.perspectiveTransform(uv, np.linalg.inv(matrix))
    return np.ascontiguousarray(raw + correction, dtype=np.float32)


def grid(view):
    height, width = view.shape[:2]
    for i in range(1, 8):
        x, y = i * width // 8, i * height // 8
        cv2.line(view, (x, 0), (x, height-1), (105, 147, 128), 1)
        cv2.line(view, (0, y), (width-1, y), (105, 147, 128), 1)
    return view


def refine(frame, matrix, scale):
    """Ручная коррекция по узлам через каждые две клетки."""
    ticks = np.linspace(0, SIDE-1, 5, dtype=np.float32)
    ideal = np.stack(np.meshgrid(ticks, ticks), axis=-1)
    original = cv2.perspectiveTransform(ideal, np.linalg.inv(matrix))
    offsets = np.zeros_like(original)
    small = cv2.resize(frame, None, fx=scale, fy=scale)
    window = "Adjust grid"
    cv2.namedWindow(window)
    selected = None

    def drag(event, x, y, flags, param):
        nonlocal selected
        if event == cv2.EVENT_LBUTTONDOWN and x < small.shape[1]:
            distance = np.linalg.norm((original+offsets)*scale - (x, y), axis=2)
            if distance.min() <= 14:
                selected = np.unravel_index(distance.argmin(), distance.shape)
        if selected is not None and event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP):
            target = np.clip((x, y), (0, 0), (small.shape[1]-1, small.shape[0]-1))
            offsets[selected] = target / scale - original[selected]
        if event == cv2.EVENT_LBUTTONUP:
            selected = None

    cv2.setMouseCallback(window, drag)
    while True:
        mapping = calibration_map(matrix, offsets)
        left = small.copy()
        nodes = np.rint((original + offsets) * scale).astype(np.int32)
        for line in [*nodes, *nodes.transpose(1, 0, 2)]:
            contour = np.ascontiguousarray(line, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(left, [contour], False, (75, 170, 140), 1)
        for point in nodes.reshape(-1, 2):
            cv2.circle(left, tuple(point), 4, (0, 190, 255), -1)
        right = cv2.remap(frame, mapping, None, cv2.INTER_LINEAR)
        side = min(400, left.shape[0])
        right = grid(cv2.resize(right, (side, side)))
        canvas = np.zeros((left.shape[0]+35, left.shape[1]+side, 3), np.uint8)
        canvas[:left.shape[0], :left.shape[1]] = left
        canvas[:side, left.shape[1]:] = right
        cv2.putText(canvas, "Drag nodes | Enter: accept | R: reset | Esc: back",
                    (6, left.shape[0]+24), 0, .53, (245, 245, 245), 1)
        cv2.imshow(window, canvas)
        key = cv2.waitKey(25) & 255
        if key in (10, 13, 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            cv2.destroyWindow(window)
            return mapping if key in (10, 13) else None
        if key in (ord("r"), ord("R")):
            offsets.fill(0)


def square_contrast(light):
    """Усиливаем отклонение от фона каждой клетки, плавно убывая у границ."""
    tiles = light.reshape(8, CELL, 8, CELL).transpose(0, 2, 1, 3)
    bands = [tiles[..., 2:5, 4:-4], tiles[..., -5:-2, 4:-4],
             tiles[..., 4:-4, 2:5], tiles[..., 4:-4, -5:-2]]
    rim = np.concatenate([band.reshape(8, 8, -1) for band in bands], axis=2)
    background = np.median(rim, axis=2)[..., None, None]
    edge = np.minimum(np.arange(CELL), np.arange(CELL)[::-1])
    weight = np.clip(np.minimum.outer(edge, edge) / 5, 0, 1)
    detail = tiles.astype(np.float32) - background
    enhanced = tiles + weight * np.clip(detail * 1.35, -46, 46)
    return enhanced.clip(0, 255).astype(np.uint8).transpose(0, 2, 1, 3).reshape(SIDE, SIDE)


def calibrate(frame):
    """Четыре клика по внешним углам клеток задают и границу, и ориентацию."""
    scale = min(1, 1000 / frame.shape[1], 650 / frame.shape[0])
    small = cv2.resize(frame, None, fx=scale, fy=scale)
    points = []
    window = "Board corners"
    cv2.namedWindow(window)

    def click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))

    cv2.setMouseCallback(window, click)
    while True:
        view = small.copy()
        for pt, label in zip(points, CORNERS):
            cv2.circle(view, pt, 4, (0, 255, 0), -1)
            cv2.putText(view, label, pt, 0, 0.6, (0, 255, 0), 2)
        tip = "Click " + CORNERS[len(points)] if len(points) < 4 else "ENTER: accept"
        cv2.putText(view, tip + "   R: reset   Esc: quit", (8, 24), 0, .65, (0, 140, 255), 2)
        cv2.imshow(window, view)
        key = cv2.waitKey(25) & 255
        if key == 27:
            return None
        if key == ord("r"):
            points.clear()
        if key in (10, 13) and len(points) == 4:
            src = np.asarray(points, np.float32) / scale
            if cv2.isContourConvex(src) and cv2.contourArea(src) > 256:
                dst = np.float32([(0, 0), (SIDE-1, 0), (SIDE-1, SIDE-1), (0, SIDE-1)])
                matrix = cv2.getPerspectiveTransform(src, dst)
                mapping = refine(frame, matrix, scale)
                if mapping is not None:
                    cv2.destroyWindow(window)
                    return mapping
                points.clear()
                continue
            print("Углы должны идти по периметру поля. Повторите выбор.")
            points.clear()


def changes(before, after, threshold):
    """Доля заметно изменившихся пикселей в центральной части каждой клетки."""
    delta = after.astype(np.int16) - before.astype(np.int16)
    # Убираем общий сдвиг яркости отдельно для каждого цветового канала.
    shift = np.median(delta[::4, ::4], axis=(0, 1))
    mask = np.max(np.abs(delta - shift), axis=2) >= threshold
    cells = mask.reshape(8, CELL, 8, CELL)[:, 4:-4, :, 4:-4]
    return cells.mean(axis=(1, 3))


def weak_changes(before, after, pixel):
    """Площадь локального изменения яркости с поправкой на шум других клеток."""
    delta = (after.astype(np.float32) - before).mean(axis=2)
    cells = delta.reshape(8, CELL, 8, CELL).transpose(0, 2, 1, 3)
    core = cells[:, :, 4:-4, 4:-4]
    # Вычитаем изменение фона по периферии клетки. Контур пешки сохраняется.
    rim = np.concatenate((cells[:, :, 2:4, 4:-4], cells[:, :, -4:-2, 4:-4],
                          cells[:, :, 4:-4, 2:4].swapaxes(2, 3),
                          cells[:, :, 4:-4, -4:-2].swapaxes(2, 3)), axis=2)
    detail = np.abs(core - np.median(rim, axis=(2, 3), keepdims=True))
    noise = np.median(detail)
    return (detail >= max(3., pixel * .32, noise * 4)).mean(axis=(2, 3))


def settled_position(samples, pixel, area):
    """Сравнить две последовательные тройки кадров и вернуть устойчивую позицию."""
    if len(samples) < 6:
        return False, samples[-1][1]
    frames = [frame for _, frame in samples]
    previous, current = [np.median(group, axis=0).astype(np.uint8)
                         for group in (frames[:3], frames[3:])]
    motion = changes(previous, current, pixel)
    # Умеренный шум в одной клетке допустим; крупное локальное движение — нет.
    stable = np.count_nonzero(motion >= area) <= 1 and motion.max() < max(.30, area)
    return stable, current


def draw_piece_labels(view, board):
    """Подписи к последней записанной позиции, поверх готового изображения."""
    cell = view.shape[0] // 8
    for square, piece in board.piece_map().items():
        x = chess.square_file(square) * cell + 4
        y = (7 - chess.square_rank(square)) * cell + 4
        dark, light = (22, 25, 28), (248, 248, 248)
        fill, ink = (light, dark) if piece.color == chess.WHITE else (dark, light)
        cv2.rectangle(view, (x, y), (x + 15, y + 16), ink, -1)
        cv2.rectangle(view, (x + 1, y + 1), (x + 14, y + 15), fill, -1)
        cv2.putText(view, piece.symbol().upper(), (x + 3, y + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, .42, ink, 1, cv2.LINE_AA)


def signature(board, move):
    """Клетки, на которых после хода изменится цвет или тип фигуры."""
    after = board.copy(stack=False)
    after.push(move)
    return frozenset(sq for sq in chess.SQUARES if board.piece_at(sq) != after.piece_at(sq))


def image_packet(payload):
    """JPEG/PNG из бинарного сообщения или строки Base64 (в т. ч. внутри JSON)."""
    if isinstance(payload, bytes):
        for marker, end in ((b"\xff\xd8\xff", b"\xff\xd9"),
                            (b"\x89PNG\r\n\x1a\n", b"IEND\xaeB\x60\x82")):
            start = payload.find(marker)
            stop = payload.find(end, start + len(marker))
            if start >= 0 and stop >= 0:
                return payload[start:stop + len(end)]
        if not payload.isascii():
            return None
        payload = payload.decode("ascii")
    match = re.search(r"(?:/9j/|iVBORw0KGgo)[A-Za-z0-9+/]*={0,2}", payload)
    if match:
        try:
            return base64.b64decode(match.group(), validate=True)
        except binascii.Error:
            pass
    return None


def trackingcam_reader(stack, url):
    # Штатный клиент прошивки сам открывает сокет и согласует передачу.
    # Читаем входящие сетевые сообщения до отрисовки страницы.
    from playwright.sync_api import sync_playwright, Error

    api = stack.enter_context(sync_playwright())
    try:
        browser = api.chromium.launch(headless=True)
        stack.callback(browser.close)
        page = browser.new_page()
        latest = None

        def receive(payload):
            nonlocal latest
            packet = image_packet(payload)
            if packet is not None:
                latest = packet

        page.on("websocket", lambda ws: ws.on("framereceived", receive))
        page.goto(url, wait_until="domcontentloaded", timeout=15000)
    except Error as exc:
        raise RuntimeError(f"Не удалось открыть интерфейс камеры {url}: {exc}") from exc

    def read():
        nonlocal latest
        deadline = monotonic() + 10
        # Обслуживаем события даже при уже накопленном кадре после калибровки.
        while monotonic() < deadline:
            page.wait_for_timeout(15)
            if latest is not None:
                packet, latest = latest, None
                frame = cv2.imdecode(np.frombuffer(packet, np.uint8), cv2.IMREAD_COLOR)
                if frame is not None:
                    return frame
        raise RuntimeError(f"Страница {url} открылась, но за 10 с не пришёл кадр JPEG/PNG "
                           "по WebSocket. Проверьте, что по этому адресу доступно живое видео. "
                           "Для другой страницы камеры укажите --camera-page URL.")

    return read


def run(args):
    with ExitStack() as stack:
        stack.callback(cv2.destroyAllWindows)
        if args.source == "trackingcam":
            read = trackingcam_reader(stack, args.camera_page)
        else:
            source = int(args.source) if args.source.isdecimal() else args.source
            cap = cv2.VideoCapture(source)
            stack.callback(cap.release)

            def read():
                ok, image = cap.read()
                if not ok:
                    raise RuntimeError(f"Нет кадра от источника {source}.")
                return image

        first = read()
        apply_lens = args.source == "trackingcam" and not args.no_lens
        if apply_lens and first.shape[:2] != (480, 640):
            print("Профиль объектива рассчитан для 640×480. Используется ручная сетка.")
            apply_lens = False
        if apply_lens:
            y, x = np.indices((480, 640), dtype=np.float32)
            lens_map = sensor_coordinates(np.stack((x, y), axis=-1))
            first = cv2.remap(first, lens_map, None, cv2.INTER_LINEAR)
            print("Включена коррекция объектива TrackingCam3 для 640×480.")
        mapping = calibrate(first)
        if mapping is not None and apply_lens:
            # Объединяем поправку линзы и сетку: живой кадр пересчитывается один раз.
            mapping = sensor_coordinates(mapping)
        if mapping is None:
            return
        board = chess.Board()
        path = Path("game_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".pgn")
        candidates = {}
        baseline = None
        # Храним кадры за весь интервал покоя, чтобы отсеять медленное движение.
        samples = deque(maxlen=6)
        window = "Chess tracker"
        buttons = [("Record", 32), ("Undo", ord("u")), ("Reset", ord("r")), ("Rotate", ord("t"))]
        contrast = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        clicks = deque()
        turns = 0
        prompt = "Set starting position, then Record"
        notice = ""
        notice_until = 0

        def on_click(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONUP and 445 <= y < 480 and 0 <= x < 384:
                clicks.append(buttons[x // 96][1])

        cv2.namedWindow(window)
        cv2.setMouseCallback(window, on_click)
        print("Уберите руку. Нажмите пробел в окне трекера для записи начальной позиции.")
        while True:
            image = cv2.remap(read(), mapping, None, cv2.INTER_LINEAR)
            image = np.ascontiguousarray(np.rot90(image, -turns))
            bright = cv2.LUT(image, LIGHT_LUT)
            image = cv2.GaussianBlur(bright, (3, 3), 0)
            now = monotonic()
            if not samples or now - samples[-1][0] >= .1:
                samples.append((now, image))
            stable, image = settled_position(samples, args.pixel, args.area)
            changed = set()
            moves = []
            status = prompt
            if baseline is not None:
                rows, cols = np.where(changes(baseline, image, args.pixel) >= args.area)
                changed = {chess.square(int(c), 7-int(r)) for r, c in zip(rows, cols)}
                moves = candidates.get(frozenset(changed), [])
                if stable and not moves and len(changed) <= 2:
                    weak = weak_changes(baseline, image, args.pixel)
                    floor = np.median(weak)
                    limit = max(args.area * .75, floor + 5 * np.median(np.abs(weak - floor)) + .035)
                    rr, cc = np.where(weak >= limit)
                    supported = changed | {chess.square(int(c), 7-int(r)) for r, c in zip(rr, cc)}
                    # Требуем свидетельство на обеих клетках, включая клетку назначения.
                    inferred = candidates.get(frozenset(supported), [])
                    if len(supported) == 2 and inferred:
                        moves, changed = inferred, supported
                status = "Waiting for " + ("White" if board.turn else "Black")
                if changed:
                    status = "No legal match"
                if moves:
                    status = ("Promotion: Q R B N" if len(moves) > 1 else
                              board.san(moves[0]) + ("   SPACE: record" if args.confirm else ""))
                if board.is_game_over():
                    status = "Game over: " + board.result()
            if not stable:
                status = "Waiting for still image"
            # Локальный контраст только для просмотра. Так шум усиленного
            # изображения не создаёт дополнительные изменившиеся клетки.
            lab = cv2.cvtColor(bright, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = square_contrast(contrast.apply(lab[:, :, 0]))
            view = grid(cv2.resize(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), (384, 384)))
            for sq in (changed if stable else ()):
                x, y = chess.square_file(sq)*48, (7-chess.square_rank(sq))*48
                cv2.rectangle(view, (x, y), (x+47, y+47), (0, 185, 255), 2)
            if baseline is not None:
                draw_piece_labels(view, board)
            view = cv2.copyMakeBorder(view, 0, 96, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(view, status, (5, 405), 0, .58, (255, 255, 255), 1)
            last = board.peek().uci() if board.move_stack else "-"
            cv2.putText(view, notice if now < notice_until else f"Last: {last}   Esc: quit", (5, 428), 0, .52, (190, 190, 190), 1)
            for index, (label, _) in enumerate(buttons):
                left = index * 96
                cv2.rectangle(view, (left + 1, 445), (left + 94, 479), (85, 72, 54), -1)
                cv2.putText(view, label, (left + 10, 468), 0, .55, (255, 255, 255), 1)
            cv2.imshow(window, view)
            key = cv2.waitKey(15) & 255
            if key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            clicked = bool(clicks)
            if clicked:
                key = clicks.popleft()
            elif 65 <= key <= 90:
                key += 32
            promoting = len(moves) > 1 and all(m.promotion for m in moves)
            if key == ord("t") or (key == ord("r") and (clicked or not promoting)):
                if key == ord("t"):
                    turns = (turns + 1) % 4
                baseline = None
                samples.clear()
                prompt = "Restore saved position, then Record"
                candidates.clear()
                continue
            if key == ord("u") and not board.move_stack:
                notice = "Undo: no move recorded yet"
                notice_until = now + 3
                continue
            if key == ord("u") and board.move_stack:
                undone = board.pop()
                prompt = f"Take back {undone.uci()}, then Record"
                samples.clear()
                print("Ход отменён. Верните фигуры в предыдущую позицию и нажмите пробел.")
                baseline = None
                candidates.clear()
            elif key == 32 and not stable:
                notice = "Hold still, then press Record again"
                notice_until = now + 2
                continue
            elif baseline is None and stable and key == 32:
                baseline = image.copy()
            elif baseline is not None and stable and moves and not board.is_game_over():
                move = None
                if len(moves) == 1 and (not args.confirm or key == 32):
                    move = moves[0]
                elif chr(key) in "qrbn":
                    move = next((m for m in moves if m.promotion and
                                 chess.piece_symbol(m.promotion) == chr(key)), None)
                if move is None:
                    continue
                print(board.fullmove_number, board.san(move), move.uci(), flush=True)
                board.push(move)
                baseline = image.copy()
            else:
                continue

            candidates.clear()
            for legal in board.legal_moves:
                candidates.setdefault(signature(board, legal), []).append(legal)
            game = chess.pgn.Game.from_board(board)
            game.headers["Date"] = datetime.now().strftime("%Y.%m.%d")
            temp = path.with_suffix(".tmp")
            temp.write_text(str(game) + "\n\n", encoding="utf-8")
            temp.replace(path)
            if not board.move_stack:
                print("PGN:", path.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="trackingcam", help="trackingcam, индекс веб-камеры или URL видеопотока")
    parser.add_argument("--camera-page", default="http://trackingcam3.local/screens/0ee67caf-be78-48a1-931c-28d971f8bfab?project=e14870qw&grid=detection.grid",
                        help="Адрес страницы с видео TrackingCam3 при подключении по USB или Wi-Fi")
    parser.add_argument("--no-lens", action="store_true", help="Отключить профиль объектива этой TrackingCam3")
    parser.add_argument("--confirm", action="store_true", help="Записывать предложенный ход по пробелу")
    parser.add_argument("--pixel", type=int, default=22, help="Порог разницы цвета (1–255)")
    parser.add_argument("--area", type=float, default=.12, help="Минимальная доля изменившейся клетки")
    args = parser.parse_args()
    if not 1 <= args.pixel <= 255 or not 0 < args.area <= 1:
        parser.error("Требуется --pixel от 1 до 255 и --area в интервале (0, 1].")
    try:
        run(args)
    except (RuntimeError, OSError, cv2.error) as error:
        raise SystemExit(str(error))
