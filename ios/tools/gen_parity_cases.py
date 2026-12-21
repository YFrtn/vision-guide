"""
Готовит эталон для юнит-теста iOS: прогоняет НАСТОЯЩИЕ функции из guide.py
(analyze, say_dist, Speaker) на искусственных картах глубины и сохраняет,
что они ответили. Swift-тест читает этот файл и обязан получить то же самое.

Запуск:  cd ~/Projects/vision-guide && .venv/bin/python ios/tools/gen_parity_cases.py
"""
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import guide  # noqa: E402

W = H = 60


class _T:
    """Заглушка тензора: .cpu().numpy()"""
    def __init__(self, a): self.a = np.asarray(a, dtype=np.float32)
    def cpu(self): return self
    def numpy(self): return self.a


class FakeDepthModel:
    def __init__(self, depth): self.depth = depth
    def __call__(self, frame, **kw):
        r = type("R", (), {})(); r.depth = type("D", (), {})(); r.depth.data = _T(self.depth)
        return [r]


class FakeDetModel:
    def __init__(self, dets): self.dets = dets
    def __call__(self, frame, **kw):
        names = sorted({d["name"] for d in self.dets})
        r = type("R", (), {})(); r.names = dict(enumerate(names)); r.boxes = type("B", (), {})()
        r.boxes.xyxy = _T(np.array([[d["x1"], d["y1"], d["x2"], d["y2"]] for d in self.dets]).reshape(-1, 4))
        r.boxes.cls = _T([names.index(d["name"]) for d in self.dets])
        r.boxes.conf = _T([d["conf"] for d in self.dets])
        return [r]


def flat(v):
    return np.full((H, W), v, dtype=np.float32)


def det(name, conf, x1, y1, x2, y2):
    return {"name": name, "conf": conf, "x1": x1, "y1": y1, "x2": x2, "y2": y2}


def build_cases():
    cases = []

    def add(title, depth, dets=()):
        cases.append({"title": title, "depth": np.round(depth, 3).astype(np.float32), "dets": list(dets)})

    add("пусто: всё далеко", flat(5.0))

    d = flat(5.0); d[:, 20:40] = 1.0
    add("стена прямо, метр", d)

    add("стена везде вплотную", flat(0.6))

    d = flat(4.0); d[20:27, 40:60] = 1.2
    add("препятствие справа", d)

    d = flat(5.0); d[10:50, 22:38] = 1.5
    add("человек прямо, полтора метра", d, [det("person", 0.9, 22, 10, 38, 50)])

    d = flat(5.0); d[5:55, 2:18] = 0.6
    add("человек слева вплотную (срочно)", d, [det("person", 0.8, 2, 5, 18, 55)])

    d = flat(9.0); d[20:40, 0:18] = 6.4
    add("машина слева, 6 метров", d, [det("car", 0.5, 0, 20, 18, 40)])

    d = flat(9.0); d[15:45, 42:60] = 2.6
    add("автобус справа ближе 3 м (срочно)", d, [det("bus", 0.7, 42, 15, 60, 45)])

    d = flat(5.0); d[30:50, 24:36] = 2.0
    add("стул с низкой уверенностью пропускаем", d, [det("chair", 0.5, 24, 30, 36, 50)])
    add("стул с высокой уверенностью", d, [det("chair", 0.7, 24, 30, 36, 50)])
    add("неизвестный класс пропускаем", d, [det("airplane", 0.95, 24, 30, 36, 50)])

    d = flat(1.4); d[:, :20] = 5.0; d[:, 40:] = 5.0; d[10:50, 22:38] = 1.6
    add("человек закрывает зону: стену не называем", d, [det("person", 0.9, 22, 10, 38, 50)])

    d = flat(5.0); d[10:50, 24:36] = 2.5; d[40:50, 20:40] = 1.0
    d[20:40, 26:34] = 2.5
    add("человек 2,5 м и препятствие ближе", d, [det("person", 0.9, 24, 10, 36, 50)])

    d = flat(5.0); d[20:40, 2:18] = 2.5; d[20:40, 22:38] = 2.9; d[20:40, 42:58] = 7.0
    add("несколько предметов: порядок по важности", d, [
        det("person", 0.9, 2.7, 16.2, 18.9, 44.8), det("dog", 0.65, 22.4, 16.0, 38.6, 44.0),
        det("truck", 0.6, 42.1, 15.5, 58.9, 45.2)])

    d = flat(5.0); d[10:50, 22:38] = 0.0
    add("нулевая глубина в рамке и зоне", d, [det("person", 0.9, 22, 10, 38, 50)])

    d = flat(5.0); d[:, 50:] = 1.1
    add("рамка выходит за кадр", d, [det("person", 0.9, 48.5, -6.0, 71.0, 66.0)])

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = 1.6 + 0.9 * np.sin(xx * 0.37) * np.cos(yy * 0.23) + 0.02 * ((xx * 7 + yy * 13) % 11)
    add("волнистая карта: проверка перцентиля", d.astype(np.float32))

    d = (0.5 + xx / W * 3.0).astype(np.float32)
    add("наклонная плоскость", d)

    d = flat(1.5); d[:, :20] = 1.25; d[:, 40:] = 1.75
    add("границы порогов", d)
    return cases


def run_case(c):
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    _, _, events = guide.analyze(frame, FakeDepthModel(c["depth"]), FakeDetModel(c["dets"]), 512, "cpu")
    return events


def simulate(cases, events_by_case, frames):
    """Главный цикл из guide.main() (строки с history/stable/«Свободно») с подставными часами."""
    clock = [1000.0]
    real_time = guide.time.time
    guide.time.time = lambda: clock[0]
    try:
        speaker = guide.Speaker(enabled=False)
        said = []
        if speaker.say("Помощник запущен", "start", urgent=True):
            said.append({"t": 0.0, "text": "Помощник запущен"})
        last_warning, said_clear, history = guide.time.time(), True, []
        for t, idx in frames:
            clock[0] = 1000.0 + t
            events = events_by_case[idx]
            history.append({e.key for e in events})
            history = history[-5:]
            stable = [e for e in events if sum(e.key in h for h in history) >= guide.STABLE_FRAMES]
            if stable:
                e = stable[0]
                if speaker.say(e.text, e.key, e.urgent):
                    said_clear = False
                    said.append({"t": round(t, 4), "text": e.text})
                last_warning = guide.time.time()
            elif events:
                last_warning = guide.time.time()
            elif not said_clear and guide.time.time() - last_warning > guide.CLEAR_AFTER:
                if speaker.say("Свободно", "clear"):
                    said.append({"t": round(t, 4), "text": "Свободно"})
                said_clear = True
        return said
    finally:
        guide.time.time = real_time


def main():
    cases = build_cases()
    events_by_case = [run_case(c) for c in cases]
    title_index = {c["title"]: i for i, c in enumerate(cases)}

    def script(plan, fps=30.0):
        frames, t = [], 0.1
        for title, seconds in plan:
            for _ in range(int(round(seconds * fps))):
                frames.append((round(t, 4), title_index[title]))
                t += 1.0 / fps
        return frames

    timelines = {
        "подошли к стене, постояли, отошли": script([
            ("пусто: всё далеко", 1.0), ("стена прямо, метр", 9.0), ("пусто: всё далеко", 6.0)]),
        "человек, потом срочная стена, потом свободно": script([
            ("человек прямо, полтора метра", 3.0), ("стена везде вплотную", 5.0),
            ("человек слева вплотную (срочно)", 3.0), ("пусто: всё далеко", 5.0)]),
        "мигание: событие в 1 кадре из 5 не озвучиваем": script(
            [("пусто: всё далеко", 0.5)] + [("стена прямо, метр", 1 / 30), ("пусто: всё далеко", 4 / 30)] * 30),
        "медленная камера 10 кадров в секунду": script([
            ("машина слева, 6 метров", 5.0), ("автобус справа ближе 3 м (срочно)", 4.0),
            ("пусто: всё далеко", 4.0)], fps=10.0),
    }

    dist_values = [round(0.05 * i, 2) for i in range(0, 201)]
    out = {
        "width": W, "height": H,
        "sayDist": [{"d": d, "text": guide.say_dist(d)} for d in dist_values],
        "cases": [{
            "title": c["title"],
            "depth": [round(float(v), 3) for v in c["depth"].flatten()],
            "dets": c["dets"],
            "events": [{"key": e.key, "text": e.text, "dist": float(e.dist), "urgent": bool(e.urgent),
                        "prio": float(e.prio)} for e in ev],
        } for c, ev in zip(cases, events_by_case)],
        "timelines": [{"title": k, "frames": [{"t": t, "case": i} for t, i in v],
                       "said": simulate(cases, events_by_case, v)} for k, v in timelines.items()],
    }
    assert all(math.isfinite(e["dist"]) for c in out["cases"] for e in c["events"])
    path = os.path.join(ROOT, "ios", "VisionGuideiOSTests", "parity_cases.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
    for c in out["cases"]:
        print(f"{c['title']:48s} → {[e['text'] for e in c['events']]}")
    for tl in out["timelines"]:
        print(f"\n{tl['title']}:")
        for s in tl["said"]:
            print(f"   {s['t']:6.2f} с  {s['text']}")
    print(f"\nсохранено: {path} ({os.path.getsize(path) // 1024} КБ)")


if __name__ == "__main__":
    main()
