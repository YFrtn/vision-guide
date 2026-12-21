import Foundation

// Логика перенесена из guide.py один в один: те же константы, правила и тексты фраз.
// Файл не зависит от камеры и моделей, поэтому проверяется юнит-тестами.

/// Найденный предмет. Координаты рамки — в пикселях карты глубины (как в guide.py до astype(int)).
struct Detection: Equatable {
    let name: String
    let conf: Float
    let x1: Double
    let y1: Double
    let x2: Double
    let y2: Double
}

struct GuideEvent: Equatable {
    let key: String     // для подавления повторов: "person:0"
    let text: String    // что сказать
    let dist: Double
    let urgent: Bool
    let prio: Double    // меньше = важнее
}

enum GuideLogic {
    // Классы COCO, о которых имеет смысл предупреждать, по-русски
    static let namesRu: [String: String] = [
        "person": "человек", "bicycle": "велосипед", "car": "машина", "motorcycle": "мотоцикл",
        "bus": "автобус", "truck": "грузовик", "dog": "собака", "cat": "кошка",
        "chair": "стул", "couch": "диван", "bed": "кровать", "dining table": "стол",
        "bench": "скамейка", "potted plant": "цветок в горшке", "tv": "телевизор",
        "refrigerator": "холодильник", "suitcase": "чемодан", "fire hydrant": "гидрант",
        "stop sign": "знак стоп", "traffic light": "светофор", "toilet": "унитаз",
        "backpack": "рюкзак", "umbrella": "зонт", "door": "дверь",
    ]
    static let vehicles: Set<String> = ["car", "bus", "truck", "motorcycle", "bicycle"]

    // Пороги (метры)
    static let objWarn = 3.0        // предупреждать о предметах ближе этого
    static let vehicleWarn = 8.0    // о транспорте раньше
    static let obstacleWarn = 1.5   // безымянное препятствие (стена, шкаф...) ближе этого
    static let urgent = 0.8         // срочно, перебиваем текущую фразу

    // Тайминги (секунды)
    static let minGap = 1.6         // пауза между любыми фразами
    static let repeatGap = 4.0      // ту же самую фразу не чаще
    static let clearAfter = 3.0     // «свободно», если 3 с ничего нет после предупреждений
    static let urgentGap = 1.0      // даже срочные фразы не чаще раза в секунду
    static let stableFrames = 3     // событие должно держаться 3 из последних 5 кадров
    static let historyFrames = 5
    static let otherConf: Float = 0.6   // для предметов кроме людей и транспорта
    static let detConf = 0.45       // порог детектора (conf=0.45 в guide.py)

    // Трекинг
    static let trackLowConf = 0.25      // детектор отдаёт всё от 0,25: слабые рамки поддерживают уже идущие треки
    static let trackHighConf: Float = 0.5   // первый проход сопоставления
    static let trackIoU = 0.3           // минимальное перекрытие рамок
    static let trackMaxMissed = 15      // трек живёт столько пропущенных кадров (~0,5 с)
    static let trackConfirmHits = 3     // новый трек подтверждается после 3 кадров
    static let trackSmoothing = 0.4     // сглаживание расстояния (EMA)
    static let trackHistory = 1.5       // сколько секунд истории хранить
    static let speedWindow = 1.0        // окно для скорости сближения, с
    static let speedMinPoints = 5
    static let speedMinSpan = 0.5       // и не меньше полсекунды наблюдения
    static let approachSpeed = 0.4      // м/с: приближается / удаляется
    static let approachDrop = 0.3       // м: на столько должно сократиться расстояние
    static let fastSpeed = 2.0          // м/с: «быстро приближается»
    static let ttcUrgent = 2.0          // с до столкновения: срочно
    static let ttcUrgentVehicle = 4.0   // для транспорта
    static let repeatDistance = 1.0     // о стоящем повторяем, если расстояние изменилось на метр
    static let settleTime = 0.7         // ждём, пока станет понятно, движется ли предмет

    static let zones = ["слева", "прямо", "справа"]

    static func sayDist(_ d: Double) -> String {
        if d < 0.75 { return "совсем близко" }
        if d < 1.25 { return "метр" }
        if d < 1.75 { return "полтора метра" }
        // Python round() округляет половинки к чётному
        let n = Int(d.rounded(.toNearestOrEven))
        if (2...4).contains(n) {
            return "\(["", "", "два", "три", "четыре"][n]) метра"
        }
        return "\(n) метров"
    }

    static func zoneOf(xc: Double, width w: Int) -> Int {
        if xc < Double(w) / 3 { return 0 }
        return xc > 2 * Double(w) / 3 ? 2 : 1
    }

    /// Как str.capitalize() в Python: первая буква заглавная, остальные строчные.
    static func capitalized(_ s: String) -> String {
        guard let first = s.first else { return s }
        return first.uppercased() + s.dropFirst().lowercased()
    }

    private static func median(sorted v: [Float]) -> Float {
        let n = v.count
        return n % 2 == 1 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2
    }

    /// np.percentile(..., q) с линейной интерполяцией.
    private static func percentile(sorted v: [Float], _ q: Double) -> Float {
        let pos = q / 100 * Double(v.count - 1)
        let lo = Int(pos.rounded(.down))
        let hi = min(lo + 1, v.count - 1)
        let t = Float(pos - Double(lo))
        return v[lo] + (v[hi] - v[lo]) * t
    }

    static func analyze(depth: [Float], width w: Int, height h: Int, detections: [Detection]) -> [GuideEvent] {
        depth.withUnsafeBufferPointer { analyze(depth: $0, width: w, height: h, detections: detections) }
    }

    /// Предмет с измеренным расстоянием (метры — медиана глубины в центральной половине рамки).
    struct MeasuredObject {
        let det: Detection
        let dist: Double
        let zone: Int
        let isVehicle: Bool
    }

    /// Стартовый порог уверенности: 0,45 для людей и транспорта, 0,6 для остального.
    static func startConfidence(for name: String) -> Float {
        name == "person" || vehicles.contains(name) ? Float(detConf) : otherConf
    }

    /// Расстояние до каждого названного предмета. Без фильтра по уверенности и по порогам.
    static func measure(depth: UnsafeBufferPointer<Float>, width w: Int, height h: Int,
                        detections: [Detection]) -> [MeasuredObject] {
        precondition(depth.count >= w * h)
        var result: [MeasuredObject] = []
        for det in detections {
            guard namesRu[det.name] != nil else { continue }
            let x1 = Int(det.x1), y1 = Int(det.y1), x2 = Int(det.x2), y2 = Int(det.y2)
            // берём центральную часть рамки, чтобы не цеплять фон
            let qx = Int((Double(x2 - x1) / 4).rounded(.down))
            let qy = Int((Double(y2 - y1) / 4).rounded(.down))
            let cx1 = x1 + qx, cx2 = x2 - qx
            let cy1 = y1 + qy, cy2 = y2 - qy
            let r0 = max(cy1, 0), r1 = min(max(cy2, 1), h)
            let c0 = max(cx1, 0), c1 = min(max(cx2, 1), w)
            var patch: [Float] = []
            if r0 < r1 && c0 < c1 {
                patch.reserveCapacity((r1 - r0) * (c1 - c0))
                for r in r0..<r1 {
                    let row = r * w
                    for c in c0..<c1 {
                        let v = depth[row + c]
                        if v > 0 { patch.append(v) }
                    }
                }
            }
            if patch.isEmpty { continue }
            patch.sort()
            result.append(MeasuredObject(det: det, dist: Double(median(sorted: patch)),
                                         zone: zoneOf(xc: Double(x1 + x2) / 2, width: w),
                                         isVehicle: vehicles.contains(det.name)))
        }
        return result
    }

    /// Безымянные препятствия по трём зонам (полоса кадра на уровне корпуса). nil — в зоне свободно.
    static func zoneObstacles(depth: UnsafeBufferPointer<Float>, width w: Int, height h: Int) -> [GuideEvent?] {
        precondition(depth.count >= w * h)
        let bandTop = Int(Double(h) * 0.25), bandBottom = Int(Double(h) * 0.85)
        let bw = w / 3
        var result: [GuideEvent?] = [nil, nil, nil]
        for z in 0..<3 {
            var zone: [Float] = []
            zone.reserveCapacity(max(0, bandBottom - bandTop) * bw)
            for r in bandTop..<bandBottom {
                let row = r * w
                for c in (z * bw)..<((z + 1) * bw) {
                    let v = depth[row + c]
                    if v > 0 { zone.append(v) }
                }
            }
            if zone.isEmpty { continue }
            zone.sort()
            let near = Double(percentile(sorted: zone, 10))  // ближайшее, но устойчиво к шуму
            if near > obstacleWarn { continue }
            // «стена»: если почти вся зона примерно на одном близком расстоянии
            let med = median(sorted: zone)
            var close = 0
            for v in zone where abs(v - med) < 0.35 { close += 1 }
            let flat = Double(close) / Double(zone.count) > 0.7 && Double(med) < obstacleWarn + 0.3
            let what = flat ? "Стена" : "Препятствие"
            let prio = near + (z == 1 ? 0 : 0.7)
            result[z] = GuideEvent(key: "obst:\(z)", text: "\(what) \(zones[z]), \(sayDist(near))",
                                   dist: near, urgent: near < urgent, prio: prio)
        }
        return result
    }

    /// Сортировка по важности, устойчивая, как list.sort в Python.
    static func sortedByPriority(_ events: [GuideEvent]) -> [GuideEvent] {
        events.enumerated()
            .sorted { $0.element.prio != $1.element.prio ? $0.element.prio < $1.element.prio : $0.offset < $1.offset }
            .map(\.element)
    }

    /// Разбор одного кадра без трекинга — как analyze() в guide.py.
    /// depth — карта расстояний в метрах, построчно, w×h.
    static func analyze(depth: UnsafeBufferPointer<Float>, width w: Int, height h: Int,
                        detections: [Detection]) -> [GuideEvent] {
        frameEvents(objects: measure(depth: depth, width: w, height: h, detections: detections),
                    obstacles: zoneObstacles(depth: depth, width: w, height: h))
    }

    /// События одного кадра из уже измеренных предметов и препятствий по зонам.
    static func frameEvents(objects: [MeasuredObject], obstacles: [GuideEvent?]) -> [GuideEvent] {
        var events: [GuideEvent] = []
        var covered = [false, false, false]

        // 1) Названные предметы
        for object in objects {
            let name = object.det.name
            if name != "person" && !object.isVehicle && object.det.conf < otherConf { continue }
            let d = object.dist, z = object.zone
            if d > (object.isVehicle ? vehicleWarn : objWarn) { continue }
            covered[z] = covered[z] || d < obstacleWarn + 0.3
            let prio = d - (object.isVehicle ? 3.0 : 0) + (z == 1 ? 0 : 0.7)
            events.append(GuideEvent(key: "\(name):\(z)",
                                     text: "\(capitalized(namesRu[name] ?? name)) \(zones[z]), \(sayDist(d))",
                                     dist: d,
                                     urgent: d < urgent || (object.isVehicle && d < 3),
                                     prio: prio))
        }

        // 2) Безымянные препятствия по зонам
        for z in 0..<3 where !covered[z] {
            if let event = obstacles[z] { events.append(event) }
        }
        return sortedByPriority(events)
    }
}

/// Защита от «болтовни» — правила класса Speaker из guide.py.
struct SpeechGate {
    enum Decision: Equatable { case skip, speak, interruptAndSpeak }

    private(set) var lastTime = 0.0
    private(set) var lastSaid: [String: Double] = [:]

    mutating func say(key: String, urgent: Bool, now: Double, busy: Bool) -> Decision {
        let sinceSame = now - (lastSaid[key] ?? 0)
        if sinceSame < GuideLogic.repeatGap && !urgent { return .skip }
        if !urgent && (busy || now - lastTime < GuideLogic.minGap) { return .skip }
        if urgent && now - lastTime < GuideLogic.urgentGap { return .skip }
        var decision = Decision.speak
        if urgent && busy {
            if sinceSame < 1.2 { return .skip }
            decision = .interruptAndSpeak
        }
        lastTime = now
        lastSaid[key] = now
        return decision
    }
}

struct Utterance: Equatable {
    let text: String
    let key: String
    let urgent: Bool
    let interrupt: Bool
}

/// Главный цикл из guide.py: история кадров, выбор одной фразы, «Свободно».
struct GuideSession {
    static let startText = "Помощник запущен"
    static let stopText = "Помощник остановлен"
    static let clearText = "Свободно"

    private(set) var gate = SpeechGate()
    private var history: [Set<String>] = []
    private var lastWarning: Double
    private var saidClear = true

    init(now: Double) { lastWarning = now }

    mutating func start(now: Double, busy: Bool) -> Utterance? {
        utter(GuideSession.startText, key: "start", urgent: true, now: now, busy: busy)
    }

    mutating func step(events: [GuideEvent], now: Double, busy: Bool) -> Utterance? {
        history.append(Set(events.map(\.key)))
        if history.count > GuideLogic.historyFrames { history.removeFirst(history.count - GuideLogic.historyFrames) }
        let stable = events.first { e in
            history.reduce(0) { $0 + ($1.contains(e.key) ? 1 : 0) } >= GuideLogic.stableFrames
        }
        var result: Utterance?
        if let e = stable {
            result = utter(e.text, key: e.key, urgent: e.urgent, now: now, busy: busy)
            if result != nil { saidClear = false }
            lastWarning = now
        } else if !events.isEmpty {
            lastWarning = now
        } else if !saidClear && now - lastWarning > GuideLogic.clearAfter {
            result = utter(GuideSession.clearText, key: "clear", urgent: false, now: now, busy: busy)
            saidClear = true
        }
        return result
    }

    // MARK: с трекингом

    /// Что мы последний раз сказали о треке — чтобы не повторяться про стоящий предмет.
    private struct Said {
        var zone: Int
        var dist: Double
        var approaching: Bool
        var urgent: Bool
    }
    private var saidAbout: [Int: Said] = [:]

    /// Нужно ли говорить о треке (правило «о стоящем — один раз»).
    private func worthSaying(_ e: TrackEvent) -> Bool {
        guard let last = saidAbout[e.trackID] else { return true }
        if e.approaching && !last.approaching { return true }          // начал приближаться
        if e.zone != last.zone { return true }                           // сменил зону
        if abs(e.event.dist - last.dist) >= GuideLogic.repeatDistance { return true }   // расстояние изменилось на метр
        if e.event.urgent && !last.urgent { return true }                // стало срочным
        return false
    }

    /// Шаг с трекингом. objects — события подтверждённых треков, obstacles — безымянные препятствия
    /// этого кадра (для них остаётся правило «3 из 5»), present — есть ли рядом хоть что-то.
    mutating func step(objects: [TrackEvent], obstacles: [GuideEvent], present: Bool,
                       liveTrackIDs: Set<Int>, now: Double, busy: Bool) -> Utterance? {
        saidAbout = saidAbout.filter { liveTrackIDs.contains($0.key) }
        history.append(Set(obstacles.map(\.key)))
        if history.count > GuideLogic.historyFrames { history.removeFirst(history.count - GuideLogic.historyFrames) }
        let stableObstacles = obstacles.filter { e in
            history.reduce(0) { $0 + ($1.contains(e.key) ? 1 : 0) } >= GuideLogic.stableFrames
        }
        // перестал приближаться — запоминаем молча, чтобы новое сближение прозвучало
        for e in objects where !e.approaching {
            if saidAbout[e.trackID]?.approaching == true { saidAbout[e.trackID]?.approaching = false }
        }
        let fresh = objects.filter(worthSaying)
        let byTrack = Dictionary(fresh.map { ($0.event.key, $0) }, uniquingKeysWith: { a, _ in a })
        let queue = GuideLogic.sortedByPriority(fresh.map(\.event) + stableObstacles)

        var result: Utterance?
        if let e = queue.first {
            result = utter(e.text, key: e.key, urgent: e.urgent, now: now, busy: busy)
            if result != nil {
                saidClear = false
                if let t = byTrack[e.key] {
                    saidAbout[t.trackID] = Said(zone: t.zone, dist: e.dist, approaching: t.approaching, urgent: e.urgent)
                }
            }
            lastWarning = now
        } else if present || !obstacles.isEmpty {
            lastWarning = now
        } else if !saidClear && now - lastWarning > GuideLogic.clearAfter {
            result = utter(GuideSession.clearText, key: "clear", urgent: false, now: now, busy: busy)
            saidClear = true
        }
        return result
    }

    private mutating func utter(_ text: String, key: String, urgent: Bool, now: Double, busy: Bool) -> Utterance? {
        switch gate.say(key: key, urgent: urgent, now: now, busy: busy) {
        case .skip: return nil
        case .speak: return Utterance(text: text, key: key, urgent: urgent, interrupt: false)
        case .interruptAndSpeak: return Utterance(text: text, key: key, urgent: urgent, interrupt: true)
        }
    }
}
