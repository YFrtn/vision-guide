"""
Vision Guide — прототип голосового помощника для незрячих.

Камера -> YOLO26 depth (расстояние до каждой точки) + YOLO26 detection (что это)
-> выбираем ОДНО главное препятствие на пути -> короткая фраза голосом macOS в наушник.

Запуск (в Терминале, чтобы macOS спросила доступ к камере):
    cd ~/Projects/vision-guide && ./run.sh            # веб-камера + окно с картой глубины
    ./run.sh --source video.mp4                       # видеофайл вместо камеры
    ./run.sh --no-window                              # только голос
Выход: клавиша Esc или q в окне, либо Ctrl+C в Терминале.

ВАЖНО: учебный прототип. Не заменяет трость или собаку-поводыря.
Оценка глубины по одной камере плохо видит стекло, зеркала, ступени вниз и ямы.
"""
import argparse
import subprocess
import time
from dataclasses import dataclass

import cv2
import numpy as np
from ultralytics import YOLO

# Классы COCO, о которых имеет смысл предупреждать, по-русски
NAMES_RU = {
    "person": "человек", "bicycle": "велосипед", "car": "машина", "motorcycle": "мотоцикл",
    "bus": "автобус", "truck": "грузовик", "dog": "собака", "cat": "кошка",
    "chair": "стул", "couch": "диван", "bed": "кровать", "dining table": "стол",
    "bench": "скамейка", "potted plant": "цветок в горшке", "tv": "телевизор",
    "refrigerator": "холодильник", "suitcase": "чемодан", "fire hydrant": "гидрант",
    "stop sign": "знак стоп", "traffic light": "светофор", "toilet": "унитаз",
    "backpack": "рюкзак", "umbrella": "зонт", "door": "дверь",
}
VEHICLES = {"car", "bus", "truck", "motorcycle", "bicycle"}

# Пороги (метры)
OBJ_WARN = 3.0        # предупреждать о предметах ближе этого
VEHICLE_WARN = 8.0    # о транспорте раньше
OBSTACLE_WARN = 1.5   # безымянное препятствие (стена, шкаф...) ближе этого
URGENT = 0.8          # срочно, перебиваем текущую фразу

# Тайминги (секунды)
MIN_GAP = 1.6         # пауза между любыми фразами
REPEAT_GAP = 4.0      # ту же самую фразу не чаще
CLEAR_AFTER = 3.0     # «свободно», если 3 с ничего нет после предупреждений
URGENT_GAP = 1.0      # даже срочные фразы не чаще раза в секунду
STABLE_FRAMES = 3     # событие должно держаться 3 из последних 5 кадров (убирает мигание)
OTHER_CONF = 0.6      # для предметов кроме людей и транспорта нужна большая уверенность
DET_CONF = 0.45       # порог детектора без трекинга; с трекингом — порог для НОВОГО трека

# Трекинг (те же числа, что в ios/VisionGuideiOS/GuideLogic.swift)
TRACK_LOW_CONF = 0.25     # детектор отдаёт всё от 0,25: слабые рамки поддерживают уже идущие треки
TRACK_MAX_MISSED = 15     # трек живёт столько пропущенных кадров
TRACK_CONFIRM_HITS = 3    # новый трек подтверждается после 3 кадров
TRACK_SMOOTHING = 0.4     # сглаживание расстояния (EMA)
TRACK_HISTORY = 1.5       # сколько секунд истории хранить
SPEED_WINDOW = 1.0        # окно для скорости сближения, с
SPEED_MIN_POINTS = 5
SPEED_MIN_SPAN = 0.5      # и не меньше полсекунды наблюдения
APPROACH_SPEED = 0.4      # м/с: приближается / удаляется
APPROACH_DROP = 0.3       # м: на столько должно сократиться расстояние
FAST_SPEED = 2.0          # м/с: «быстро приближается»
TTC_URGENT = 2.0          # с до столкновения: срочно
TTC_URGENT_VEHICLE = 4.0  # для транспорта
REPEAT_DISTANCE = 1.0     # о стоящем повторяем, если расстояние изменилось на метр
SETTLE_TIME = 0.7         # ждём, пока станет понятно, движется ли предмет


@dataclass
class Event:
    key: str        # для подавления повторов: "person:left"
    text: str       # что сказать
    dist: float
    urgent: bool
    prio: float     # меньше = важнее


def say_dist(d: float) -> str:
    if d < 0.75:
        return "совсем близко"
    if d < 1.25:
        return "метр"
    if d < 1.75:
        return "полтора метра"
    n = int(round(d))
    if n in (2, 3, 4):
        return f"{['', '', 'два', 'три', 'четыре'][n]} метра"
    return f"{n} метров"


ZONES = ["слева", "прямо", "справа"]


def zone_of(xc: float, w: int) -> int:
    return 0 if xc < w / 3 else (2 if xc > 2 * w / 3 else 1)


class Speaker:
    def __init__(self, voice="Milena", rate=230, enabled=True):
        self.voice, self.rate, self.enabled = voice, rate, enabled
        self.proc = None
        self.last_time = 0.0
        self.last_said = {}

    def busy(self):
        return self.proc is not None and self.proc.poll() is None

    def say(self, text, key, urgent=False):
        now = time.time()
        if now - self.last_said.get(key, 0) < REPEAT_GAP and not urgent:
            return False
        if not urgent and (self.busy() or now - self.last_time < MIN_GAP):
            return False
        if urgent and now - self.last_time < URGENT_GAP:
            return False
        if urgent and self.busy():
            if now - self.last_said.get(key, 0) < 1.2:
                return False
            self.proc.terminate()
        print(f"[{time.strftime('%H:%M:%S')}] 🔊 {text}", flush=True)
        if self.enabled:
            self.proc = subprocess.Popen(["say", "-v", self.voice, "-r", str(self.rate), text])
        self.last_time = now
        self.last_said[key] = now
        return True


def box_distance(depth, box):
    """Расстояние до предмета: медиана глубины в центральной половине рамки. None, если глубины нет."""
    x1, y1, x2, y2 = box.astype(int)
    # берём центральную часть рамки, чтобы не цеплять фон
    cx1, cx2 = x1 + (x2 - x1) // 4, x2 - (x2 - x1) // 4
    cy1, cy2 = y1 + (y2 - y1) // 4, y2 - (y2 - y1) // 4
    patch = depth[max(cy1, 0):max(cy2, 1), max(cx1, 0):max(cx2, 1)]
    patch = patch[patch > 0]
    if patch.size == 0:
        return None
    return float(np.median(patch))


def zone_obstacles(depth):
    """Безымянные препятствия по трём зонам: полоса кадра на уровне корпуса. None — в зоне свободно."""
    h = depth.shape[0]
    band = depth[int(h * 0.25):int(h * 0.85)]
    bw = band.shape[1] // 3
    result = [None, None, None]
    for z in range(3):
        zone = band[:, z * bw:(z + 1) * bw]
        zone = zone[zone > 0]
        if zone.size == 0:
            continue
        near = float(np.percentile(zone, 10))  # ближайшее, но устойчиво к шуму
        if near > OBSTACLE_WARN:
            continue
        # «стена»: если почти вся зона примерно на одном близком расстоянии
        flat = np.mean(np.abs(zone - np.median(zone)) < 0.35) > 0.7 and np.median(zone) < OBSTACLE_WARN + 0.3
        what = "Стена" if flat else "Препятствие"
        prio = near + (0 if z == 1 else 0.7)
        result[z] = Event(f"obst:{z}", f"{what} {ZONES[z]}, {say_dist(near)}", near, near < URGENT, prio)
    return result


def get_depth(frame, depth_model, imgsz, device):
    h, w = frame.shape[:2]
    depth = depth_model(frame, imgsz=imgsz, device=device, verbose=False)[0].depth.data.cpu().numpy()
    if depth.shape != (h, w):
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
    return depth


def analyze(frame, depth_model, det_model, imgsz, device):
    """Разбор одного кадра без трекинга."""
    h, w = frame.shape[:2]
    depth = get_depth(frame, depth_model, imgsz, device)
    det = det_model(frame, imgsz=imgsz, device=device, conf=DET_CONF, verbose=False)[0]

    events = []
    covered = [False, False, False]

    # 1) Названные предметы
    for box, cls, conf in zip(det.boxes.xyxy.cpu().numpy(), det.boxes.cls.cpu().numpy(), det.boxes.conf.cpu().numpy()):
        name = det.names[int(cls)]
        if name not in NAMES_RU:
            continue
        if name != "person" and name not in VEHICLES and conf < OTHER_CONF:
            continue
        d = box_distance(depth, box)
        if d is None:
            continue
        limit = VEHICLE_WARN if name in VEHICLES else OBJ_WARN
        if d > limit:
            continue
        x1, _, x2, _ = box.astype(int)
        z = zone_of((x1 + x2) / 2, w)
        covered[z] = covered[z] or d < OBSTACLE_WARN + 0.3
        prio = d - (3.0 if name in VEHICLES else 0) + (0 if z == 1 else 0.7)
        events.append(Event(f"{name}:{z}", f"{NAMES_RU[name].capitalize()} {ZONES[z]}, {say_dist(d)}",
                            d, d < URGENT or (name in VEHICLES and d < 3), prio))

    # 2) Безымянные препятствия по зонам
    obstacles = zone_obstacles(depth)
    for z in range(3):
        if not covered[z] and obstacles[z] is not None:
            events.append(obstacles[z])

    events.sort(key=lambda e: e.prio)
    return depth, det, events


# ───────────────────────── Трекинг ─────────────────────────
# Номера предметов даёт встроенный трекер Ultralytics (ByteTrack). Дальше — та же логика,
# что в приложении для iPhone (Tracker.swift): сглаженное расстояние, скорость сближения,
# «приближается», время до столкновения и правило «о стоящем — один раз».

class Track:
    def __init__(self, tid, name, box, conf, dist, now):
        self.id, self.name, self.box, self.conf, self.dist = tid, name, box, conf, dist
        self.history = [(now, dist)]
        self.born, self.missed, self.hits = now, 0, 1
        self.velocity, self.motion = None, "unknown"   # unknown / still / approaching / fast / receding

    confirmed = property(lambda self: self.hits >= TRACK_CONFIRM_HITS)
    is_vehicle = property(lambda self: self.name in VEHICLES)
    approaching = property(lambda self: self.motion in ("approaching", "fast"))

    def zone(self, w):
        return zone_of((int(self.box[0]) + int(self.box[2])) / 2, w)

    @property
    def ttc(self):
        """Время до столкновения, с. Есть только у приближающихся."""
        if self.approaching and self.velocity is not None and self.velocity < 0:
            return self.dist / -self.velocity
        return None

    def update(self, box, conf, dist, now):
        self.box, self.conf, self.missed = box, conf, 0
        self.hits += 1
        self.dist += TRACK_SMOOTHING * (dist - self.dist)
        self.history.append((now, self.dist))
        self.history = [p for p in self.history if p[0] >= now - TRACK_HISTORY]
        # скорость сближения — наклон линейной регрессии расстояния за последнюю секунду
        recent = [p for p in self.history if p[0] >= now - SPEED_WINDOW]
        if len(recent) < SPEED_MIN_POINTS or recent[-1][0] - recent[0][0] < SPEED_MIN_SPAN:
            self.velocity, self.motion = None, "unknown"
            return
        t = np.array([p[0] for p in recent]) - recent[0][0]
        d = np.array([p[1] for p in recent])
        den = float(((t - t.mean()) ** 2).sum())
        v = float(((t - t.mean()) * (d - d.mean())).sum() / den) if den > 0 else 0.0
        self.velocity = v
        if v <= -APPROACH_SPEED and recent[0][1] - recent[-1][1] >= APPROACH_DROP:
            self.motion = "fast" if v <= -FAST_SPEED else "approaching"
        elif v >= APPROACH_SPEED:
            self.motion = "receding"
        else:
            self.motion = "still"


def start_conf(name):
    return DET_CONF if name == "person" or name in VEHICLES else OTHER_CONF


def update_tracks(tracks, det, depth, now):
    """tracks: словарь id → Track. Обновляет его рамками нового кадра."""
    seen = set()
    if det.boxes.id is not None:
        ids = det.boxes.id.cpu().numpy().astype(int)
        for box, cls, conf, tid in zip(det.boxes.xyxy.cpu().numpy(), det.boxes.cls.cpu().numpy(),
                                       det.boxes.conf.cpu().numpy(), ids):
            name = det.names[int(cls)]
            if name not in NAMES_RU:
                continue
            d = box_distance(depth, box)
            if d is None:
                continue
            tid = int(tid)
            track = tracks.get(tid)
            if track is not None and track.name == name:
                track.update(box, float(conf), d, now)
            elif conf >= start_conf(name):   # новый трек — только из достаточно уверенной рамки
                tracks[tid] = Track(tid, name, box, float(conf), d, now)
            else:
                continue
            seen.add(tid)
    for tid in list(tracks):
        if tid not in seen:
            tracks[tid].missed += 1
            if tracks[tid].missed > TRACK_MAX_MISSED:
                del tracks[tid]


def summarize(tracks, w, now):
    """События по трекам: [(id, зона, приближается, Event)], занятые зоны, есть ли кто рядом."""
    objects, covered, present = [], [False, False, False], False
    for track in tracks.values():
        d, z = track.dist, track.zone(w)
        if d < OBSTACLE_WARN + 0.3:
            covered[z] = True
        if not track.confirmed or d > (VEHICLE_WARN if track.is_vehicle else OBJ_WARN):
            continue
        present = True
        # говорим только о том, что видим прямо сейчас; удаляющихся пропускаем
        if track.missed != 0 or track.motion == "receding":
            continue
        close_urgent = d < URGENT or (track.is_vehicle and d < 3)
        ttc = track.ttc
        ttc_urgent = ttc is not None and ttc < (TTC_URGENT_VEHICLE if track.is_vehicle else TTC_URGENT)
        # пока непонятно, движется ли предмет, не торопимся — кроме случая «совсем близко»
        if track.motion == "unknown" and not close_urgent and now - track.born < SETTLE_TIME:
            continue
        name = NAMES_RU[track.name].capitalize()
        prio = d - (3.0 if track.is_vehicle else 0) + (0 if z == 1 else 0.7)
        if track.motion == "fast":
            text = f"{name} {ZONES[z]} быстро приближается"
        elif track.motion == "approaching":
            text = f"{name} {ZONES[z]} приближается, {say_dist(d)}"
        else:
            text = f"{name} {ZONES[z]}, {say_dist(d)}"
        # приближающийся транспорт → приближающийся человек или предмет → ближайшее на пути
        if track.approaching:
            prio = d - (200 if track.is_vehicle else 100)
        key = f"{track.name}#{track.id}:{'approach' if track.approaching else 'static'}"
        objects.append((track.id, z, track.approaching, Event(key, text, d, close_urgent or ttc_urgent, prio)))
    return objects, covered, present


class TrackSession:
    """Выбор одной фразы с трекингом (GuideSession.step в приложении для iPhone)."""

    def __init__(self, speaker):
        self.speaker = speaker
        self.said_about = {}   # id трека → что о нём сказали последний раз
        self.history = []      # ключи безымянных препятствий за последние кадры
        self.last_warning, self.said_clear = time.time(), True

    def worth_saying(self, tid, z, approaching, e):
        last = self.said_about.get(tid)
        if last is None:
            return True
        return ((approaching and not last["approaching"])            # начал приближаться
                or z != last["zone"]                                  # сменил зону
                or abs(e.dist - last["dist"]) >= REPEAT_DISTANCE     # расстояние изменилось на метр
                or (e.urgent and not last["urgent"]))                 # стало срочным

    def step(self, objects, obstacles, present, live_ids):
        self.said_about = {k: v for k, v in self.said_about.items() if k in live_ids}
        self.history.append({e.key for e in obstacles})
        self.history = self.history[-5:]
        stable = [e for e in obstacles if sum(e.key in h for h in self.history) >= STABLE_FRAMES]
        for tid, _, approaching, _ in objects:   # перестал приближаться — запоминаем молча
            if not approaching and tid in self.said_about:
                self.said_about[tid]["approaching"] = False
        fresh = [o for o in objects if self.worth_saying(*o)]
        by_key = {o[3].key: o for o in fresh}
        queue = sorted([o[3] for o in fresh] + stable, key=lambda e: e.prio)
        if queue:
            e = queue[0]
            if self.speaker.say(e.text, e.key, e.urgent):
                self.said_clear = False
                if e.key in by_key:
                    tid, z, approaching, _ = by_key[e.key]
                    self.said_about[tid] = {"zone": z, "dist": e.dist, "approaching": approaching, "urgent": e.urgent}
            self.last_warning = time.time()
        elif present or obstacles:
            self.last_warning = time.time()
        elif not self.said_clear and time.time() - self.last_warning > CLEAR_AFTER:
            self.speaker.say("Свободно", "clear")
            self.said_clear = True
        return queue


def analyze_tracked(frame, depth_model, det_model, imgsz, device, tracks, now):
    """Разбор кадра с трекингом. Возвращает карту глубины, результат детектора и данные для TrackSession."""
    w = frame.shape[1]
    depth = get_depth(frame, depth_model, imgsz, device)
    det = det_model.track(frame, persist=True, tracker="bytetrack.yaml", conf=TRACK_LOW_CONF,
                          imgsz=imgsz, device=device, verbose=False)[0]
    update_tracks(tracks, det, depth, now)
    objects, covered, present = summarize(tracks, w, now)
    obstacles = [e for z, e in enumerate(zone_obstacles(depth)) if e is not None and not covered[z]]
    return depth, det, objects, obstacles, present


def track_label(track):
    """Подпись для консоли: «человек #3 1,5 м ↓ −0,8 м/с ttc 1,9 с»."""
    num = lambda v: f"{v:.1f}".replace(".", ",")
    label = f"{NAMES_RU[track.name]} #{track.id} {num(track.dist)} м"
    if track.velocity is not None and track.approaching:
        label += f" ↓ −{num(-track.velocity)} м/с"
    elif track.velocity is not None and track.motion == "receding":
        label += f" ↑ +{num(track.velocity)} м/с"
    if track.ttc is not None:
        label += f" ttc {num(track.ttc)} с"
    return label


def draw(frame, depth, det, events):
    from ultralytics.utils.plotting import colorize_depth  # noqa
    try:
        vis = colorize_depth(depth)
        if vis.shape[:2] != frame.shape[:2]:
            vis = cv2.resize(vis, (frame.shape[1], frame.shape[0]))
    except Exception:
        d = np.clip(depth / 5.0, 0, 1)
        vis = cv2.applyColorMap((255 * (1 - d)).astype(np.uint8), cv2.COLORMAP_TURBO)
    out = cv2.addWeighted(det.plot(), 0.55, vis, 0.45, 0)
    h, w = out.shape[:2]
    for x in (w // 3, 2 * w // 3):
        cv2.line(out, (x, 0), (x, h), (255, 255, 255), 1)
    if events:
        cv2.putText(out, events[0].key + f" {events[0].dist:.1f}m", (12, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="0 = веб-камера, или путь к видео/картинке")
    ap.add_argument("--size", default="n", choices=list("nsmlx"), help="размер моделей: n самая быстрая")
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--no-voice", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0, help="для теста: остановиться после N кадров")
    ap.add_argument("--no-track", action="store_true", help="старый режим: каждый кадр отдельно, без трекинга")
    args = ap.parse_args()

    depth_model = YOLO(f"yolo26{args.size}-depth.pt")
    det_model = YOLO(f"yolo26{args.size}.pt")
    speaker = Speaker(enabled=not args.no_voice)

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit("Не удалось открыть камеру/файл. Проверьте доступ: Настройки → Конфиденциальность → Камера.")

    speaker.say("Помощник запущен", "start", urgent=True)
    last_warning, said_clear, n, t0 = time.time(), True, 0, time.time()
    history = []  # ключи событий за последние кадры
    tracks, session = {}, TrackSession(speaker)
    # видеофайл показываем в его настоящем темпе, чтобы скорости и паузы были как в жизни
    is_file = not isinstance(src, int)
    video_fps = (cap.get(cv2.CAP_PROP_FPS) or 30.0) if is_file else 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        if is_file:
            ahead = t0 + (n - 1) / video_fps - time.time()
            if ahead > 0:
                time.sleep(ahead)
        t = time.time()
        if args.no_track:
            depth, det, events = analyze(frame, depth_model, det_model, args.imgsz, args.device)
        else:
            now = (n - 1) / video_fps if is_file else t
            depth, det, objects, obstacles, present = analyze_tracked(
                frame, depth_model, det_model, args.imgsz, args.device, tracks, now)
        ms = (time.time() - t) * 1000

        if not args.no_track:
            events = session.step(objects, obstacles, present, set(tracks))
        else:
            history.append({e.key for e in events})
            history = history[-5:]
            stable = [e for e in events if sum(e.key in h for h in history) >= STABLE_FRAMES]
            if stable:
                e = stable[0]
                if speaker.say(e.text, e.key, e.urgent):
                    said_clear = False
                last_warning = time.time()
            elif events:
                last_warning = time.time()
            elif not said_clear and time.time() - last_warning > CLEAR_AFTER:
                speaker.say("Свободно", "clear")
                said_clear = True

        if n % 30 == 0:
            seen = "; ".join(track_label(tr) for tr in tracks.values() if tr.missed == 0)
            print(f"кадр {n}: {ms:.0f} мс на кадр, {n / (time.time() - t0):.1f} кадров/с"
                  + (f" | треков {len(tracks)}: {seen}" if not args.no_track else ""), flush=True)

        if not args.no_window:
            cv2.imshow("Vision Guide (Esc — выход)", draw(frame, depth, det, events))
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
        if args.max_frames and n >= args.max_frames:
            break

    cap.release()
    cv2.destroyAllWindows()
    while speaker.busy():
        time.sleep(0.1)


if __name__ == "__main__":
    main()
