import Foundation

// Простой трекер в духе ByteTrack: один и тот же предмет на соседних кадрах получает
// постоянный номер, а по истории расстояний видно, приближается ли он.
// Без сторонних библиотек; не зависит от камеры, поэтому проверяется тестами.

/// Рамка в долях кадра (0…1), начало в левом верхнем углу.
struct TrackBox: Equatable {
    var x1: Double
    var y1: Double
    var x2: Double
    var y2: Double

    var centerX: Double { (x1 + x2) / 2 }

    func iou(_ o: TrackBox) -> Double {
        let w = min(x2, o.x2) - max(x1, o.x1), h = min(y2, o.y2) - max(y1, o.y1)
        guard w > 0, h > 0 else { return 0 }
        let inter = w * h
        let union = (x2 - x1) * (y2 - y1) + (o.x2 - o.x1) * (o.y2 - o.y1) - inter
        return union > 0 ? inter / union : 0
    }
}

/// Одна рамка детектора с измеренным расстоянием.
struct TrackInput {
    let name: String
    let conf: Float
    let box: TrackBox
    let dist: Double
}

enum Motion: Equatable {
    case unknown            // ещё мало наблюдений
    case still
    case approaching
    case fastApproaching
    case receding
}

struct Track {
    let id: Int
    let name: String
    var box: TrackBox
    var conf: Float
    var dist: Double                 // сглаженное расстояние, м
    var history: [(t: Double, d: Double)]
    var missed = 0                   // сколько кадров подряд не видели
    var hits = 1
    let born: Double
    var velocity: Double?            // м/с; минус — приближается
    var motion = Motion.unknown

    var confirmed: Bool { hits >= GuideLogic.trackConfirmHits }
    var isVehicle: Bool { GuideLogic.vehicles.contains(name) }
    var zone: Int { box.centerX < 1.0 / 3 ? 0 : (box.centerX > 2.0 / 3 ? 2 : 1) }
    var isApproaching: Bool { motion == .approaching || motion == .fastApproaching }

    /// Время до столкновения, с. Есть только у приближающихся.
    var ttc: Double? {
        guard isApproaching, let v = velocity, v < 0 else { return nil }
        return dist / -v
    }

    /// Скорость сближения — наклон линейной регрессии расстояния за последнюю секунду.
    fileprivate mutating func updateMotion(now: Double) {
        let recent = history.filter { $0.t >= now - GuideLogic.speedWindow }
        guard recent.count >= GuideLogic.speedMinPoints,
              let first = recent.first, let last = recent.last,
              last.t - first.t >= GuideLogic.speedMinSpan else {
            velocity = nil
            motion = .unknown
            return
        }
        let n = Double(recent.count)
        let meanT = recent.reduce(0) { $0 + $1.t } / n
        let meanD = recent.reduce(0) { $0 + $1.d } / n
        var num = 0.0, den = 0.0
        for p in recent {
            num += (p.t - meanT) * (p.d - meanD)
            den += (p.t - meanT) * (p.t - meanT)
        }
        let v = den > 0 ? num / den : 0
        velocity = v
        if v <= -GuideLogic.approachSpeed && first.d - last.d >= GuideLogic.approachDrop {
            motion = v <= -GuideLogic.fastSpeed ? .fastApproaching : .approaching
        } else if v >= GuideLogic.approachSpeed {
            motion = .receding
        } else {
            motion = .still
        }
    }
}

struct Tracker {
    private(set) var tracks: [Track] = []
    private var nextID = 1

    /// Обновить треки рамками нового кадра. Возвращает все живые треки.
    @discardableResult
    mutating func update(_ detections: [TrackInput], now: Double) -> [Track] {
        var freeTracks = Set(tracks.indices)
        var freeDets = Set(detections.indices)

        // Жадное сопоставление по убыванию перекрытия рамок, только внутри одного класса
        func match(_ dets: [Int]) -> [(track: Int, det: Int)] {
            var pairs: [(iou: Double, track: Int, det: Int)] = []
            for t in freeTracks {
                for d in dets where detections[d].name == tracks[t].name {
                    let iou = tracks[t].box.iou(detections[d].box)
                    if iou >= GuideLogic.trackIoU { pairs.append((iou, t, d)) }
                }
            }
            pairs.sort { $0.iou != $1.iou ? $0.iou > $1.iou : ($0.track, $0.det) < ($1.track, $1.det) }
            var result: [(Int, Int)] = []
            for p in pairs where freeTracks.contains(p.track) && freeDets.contains(p.det) {
                freeTracks.remove(p.track)
                freeDets.remove(p.det)
                result.append((p.track, p.det))
            }
            return result
        }

        // Два прохода, как в ByteTrack: сначала уверенные рамки, потом слабые —
        // так предмет не теряется, когда модель на кадр «сомневается»
        let high = detections.indices.filter { detections[$0].conf >= GuideLogic.trackHighConf }
        let low = detections.indices.filter { detections[$0].conf < GuideLogic.trackHighConf }
        let matched = match(high) + match(low)

        for (t, d) in matched {
            let det = detections[d]
            tracks[t].box = det.box
            tracks[t].conf = det.conf
            tracks[t].missed = 0
            tracks[t].hits += 1
            tracks[t].dist += GuideLogic.trackSmoothing * (det.dist - tracks[t].dist)
            tracks[t].history.append((now, tracks[t].dist))
            tracks[t].history.removeAll { $0.t < now - GuideLogic.trackHistory }
            tracks[t].updateMotion(now: now)
        }
        for t in freeTracks { tracks[t].missed += 1 }
        tracks.removeAll { $0.missed > GuideLogic.trackMaxMissed }

        // Новые треки — только из достаточно уверенных рамок (старые пороги 0,45 / 0,6)
        for d in freeDets.sorted() {
            let det = detections[d]
            guard det.conf >= GuideLogic.startConfidence(for: det.name) else { continue }
            tracks.append(Track(id: nextID, name: det.name, box: det.box, conf: det.conf, dist: det.dist,
                                history: [(now, det.dist)], born: now))
            nextID += 1
        }
        return tracks
    }
}

/// Событие по треку: что сказать и данные для правила «о стоящем — один раз».
struct TrackEvent: Equatable {
    let trackID: Int
    let zone: Int
    let approaching: Bool
    let event: GuideEvent
}

/// Итог разбора треков одного кадра.
struct TrackSummary {
    var objects: [TrackEvent] = []
    var covered = [false, false, false]   // в зоне уже есть названный предмет — «стену» не называем
    var present = false                   // рядом есть хоть один предмет: «Свободно» говорить рано
    var liveIDs = Set<Int>()
}

extension GuideLogic {
    static func summarize(tracks: [Track], now: Double) -> TrackSummary {
        var summary = TrackSummary()
        for track in tracks {
            summary.liveIDs.insert(track.id)
            let d = track.dist, z = track.zone
            if d < obstacleWarn + 0.3 { summary.covered[z] = true }
            guard track.confirmed, d <= (track.isVehicle ? vehicleWarn : objWarn) else { continue }
            summary.present = true
            // говорим только о том, что видим прямо сейчас; удаляющихся пропускаем
            guard track.missed == 0, track.motion != .receding else { continue }

            let ttcLimit = track.isVehicle ? ttcUrgentVehicle : ttcUrgent
            let closeUrgent = d < urgent || (track.isVehicle && d < 3)
            let ttcIsUrgent = track.ttc.map { $0 < ttcLimit } ?? false
            // пока непонятно, движется ли предмет, не торопимся — кроме случая «совсем близко»
            if track.motion == .unknown && !closeUrgent && now - track.born < settleTime { continue }

            let name = capitalized(namesRu[track.name] ?? track.name)
            let text: String
            var prio = d - (track.isVehicle ? 3.0 : 0) + (z == 1 ? 0 : 0.7)
            switch track.motion {
            case .fastApproaching:
                text = "\(name) \(zones[z]) быстро приближается"
            case .approaching:
                text = "\(name) \(zones[z]) приближается, \(sayDist(d))"
            default:
                text = "\(name) \(zones[z]), \(sayDist(d))"
            }
            // приближающийся транспорт → приближающийся человек или предмет → ближайшее на пути
            if track.isApproaching { prio = d - (track.isVehicle ? 200 : 100) }
            summary.objects.append(TrackEvent(
                trackID: track.id, zone: z, approaching: track.isApproaching,
                event: GuideEvent(key: "\(track.name)#\(track.id):\(track.isApproaching ? "approach" : "static")",
                                  text: text, dist: d, urgent: closeUrgent || ttcIsUrgent, prio: prio)))
        }
        return summary
    }

    /// Подпись для отладочного экрана: «человек #3 1,5 м ↓ −0,8 м/с ttc 1,9 с».
    static func debugLabel(for track: Track) -> String {
        func num(_ v: Double) -> String { String(format: "%.1f", v).replacingOccurrences(of: ".", with: ",") }
        var label = "\(namesRu[track.name] ?? track.name) #\(track.id) \(num(track.dist)) м"
        if let v = track.velocity {
            switch track.motion {
            case .approaching, .fastApproaching: label += " ↓ −\(num(-v)) м/с"
            case .receding: label += " ↑ +\(num(v)) м/с"
            default: break
            }
        }
        if let ttc = track.ttc { label += " ttc \(num(ttc)) с" }
        return label
    }
}
