import XCTest
@testable import VisionGuideiOS

/// Трекинг на искусственных кадрах, без камеры и моделей.
final class TrackerTests: XCTestCase {
    static let fps = 30.0
    static let center = TrackBox(x1: 0.4, y1: 0.2, x2: 0.6, y2: 0.9)
    static let left = TrackBox(x1: 0.05, y1: 0.3, x2: 0.28, y2: 0.8)

    struct Spoken {
        let t: Double
        let utterance: Utterance
        let dist: Double
    }

    /// Прогон: кадры → трекер → события → сессия. Возвращает сказанное и номера треков по кадрам.
    struct Run {
        var tracker = Tracker()
        var session = GuideSession(now: 1000)
        var spoken: [Spoken] = []
        var idsPerFrame: [[Int]] = []
        var frame = 0

        mutating func feed(_ detections: [TrackInput], busy: Bool = false) {
            let t = Double(frame) / TrackerTests.fps
            frame += 1
            let tracks = tracker.update(detections, now: 1000 + t)
            idsPerFrame.append(tracks.map(\.id).sorted())
            let summary = GuideLogic.summarize(tracks: tracks, now: 1000 + t)
            if let u = session.step(objects: summary.objects, obstacles: [], present: summary.present,
                                    liveTrackIDs: summary.liveIDs, now: 1000 + t, busy: busy) {
                let dist = summary.objects.first { $0.event.key == u.key }?.event.dist ?? 0
                spoken.append(Spoken(t: t, utterance: u, dist: dist))
            }
        }

        var texts: [String] { spoken.map(\.utterance.text) }
        var allIDs: Set<Int> { Set(idsPerFrame.flatMap { $0 }) }
    }

    private func person(_ dist: Double, box: TrackBox = TrackerTests.center, conf: Float = 0.9) -> TrackInput {
        TrackInput(name: "person", conf: conf, box: box, dist: dist)
    }

    // MARK: сценарии из задания

    func testApproachingPersonSaidOnceWithStableID() {
        var run = Run()
        for i in 0..<30 { run.feed([person(3.0 - 1.5 * Double(i) / 30)]) }   // 3,0 → 1,5 м за секунду
        for _ in 0..<60 { run.feed([person(1.5)]) }                            // остановился
        XCTAssertEqual(run.texts.filter { $0.contains("приближается") }.count, 1, "\(run.texts)")
        XCTAssertEqual(run.texts.count, 1, "\(run.texts)")
        XCTAssertTrue(run.texts[0].hasPrefix("Человек прямо приближается, "), run.texts[0])
        XCTAssertEqual(run.allIDs, [1], "номер не должен меняться")
    }

    func testStandingPersonSaidExactlyOnce() {
        var run = Run()
        for _ in 0..<150 { run.feed([person(2.0)]) }   // 5 секунд на двух метрах
        XCTAssertEqual(run.texts, ["Человек прямо, два метра"])
        XCTAssertEqual(run.allIDs, [1])
    }

    func testPersonLostForFiveFramesKeepsID() {
        var run = Run()
        for _ in 0..<20 { run.feed([person(2.0)]) }
        for _ in 0..<5 { run.feed([]) }
        for _ in 0..<20 { run.feed([person(2.0)]) }
        XCTAssertEqual(run.allIDs, [1])
        XCTAssertEqual(run.texts, ["Человек прямо, два метра"], "о вернувшемся не говорим заново")
    }

    func testTwoPeopleSideBySideKeepTheirIDs() {
        var tracker = Tracker()
        for i in 0..<60 {
            let shift = 0.004 * Double(i)   // оба идут вправо
            let a = TrackBox(x1: 0.10 + shift, y1: 0.2, x2: 0.30 + shift, y2: 0.9)
            let b = TrackBox(x1: 0.33 + shift, y1: 0.2, x2: 0.53 + shift, y2: 0.9)
            // порядок рамок от детектора меняется от кадра к кадру
            let dets = i % 2 == 0 ? [person(2.0, box: a), person(2.6, box: b)] : [person(2.6, box: b), person(2.0, box: a)]
            let tracks = tracker.update(dets, now: Double(i) / 30)
            XCTAssertEqual(tracks.map(\.id).sorted(), [1, 2], "кадр \(i)")
            let first = tracks.first { $0.id == 1 }!, second = tracks.first { $0.id == 2 }!
            XCTAssertEqual(first.box, a, "кадр \(i)")
            XCTAssertEqual(second.box, b, "кадр \(i)")
            XCTAssertEqual(first.dist, 2.0, accuracy: 0.01)
            XCTAssertEqual(second.dist, 2.6, accuracy: 0.01)
        }
    }

    func testDepthNoiseDoesNotLookLikeApproach() {
        var run = Run()
        var seed: UInt64 = 42
        for _ in 0..<150 {
            seed = seed &* 6364136223846793005 &+ 1442695040888963407
            let noise = (Double(seed >> 33) / Double(1 << 31) - 0.5) * 0.4   // ±0,2 м
            run.feed([person(2.0 + noise)])
            XCTAssertFalse(run.tracker.tracks[0].isApproaching)
        }
        XCTAssertEqual(run.texts, ["Человек прямо, два метра"])
    }

    func testTimeToCollisionMakesEventUrgentAndInterrupts() {
        var run = Run()
        for _ in 0..<30 { run.feed([person(3.0)]) }   // стоит на трёх метрах
        XCTAssertEqual(run.texts, ["Человек прямо, три метра"])
        // идёт на нас 1,2 м/с; голос в это время занят другой фразой
        for i in 0..<45 { run.feed([person(3.0 - 1.2 * Double(i) / 30)], busy: true) }
        XCTAssertEqual(run.spoken.count, 2, "\(run.texts)")
        let urgent = run.spoken[1]
        XCTAssertTrue(urgent.utterance.text.contains("приближается"), urgent.utterance.text)
        XCTAssertTrue(urgent.utterance.urgent)
        XCTAssertTrue(urgent.utterance.interrupt, "срочная фраза перебивает текущую")
        XCTAssertGreaterThan(urgent.dist, GuideLogic.urgent, "срочно из-за скорости, а не из-за близости")
        XCTAssertEqual(run.allIDs, [1])
    }

    // MARK: дополнительные проверки

    func testFastVehicle() {
        var run = Run()
        for i in 0..<36 {
            run.feed([TrackInput(name: "car", conf: 0.8, box: TrackerTests.left, dist: 7.5 - 3.0 * Double(i) / 30)])
        }
        XCTAssertEqual(run.texts.first, "Машина слева быстро приближается")
        XCTAssertTrue(run.spoken[0].utterance.urgent)
    }

    func testRecedingPersonIsNotAnnounced() {
        var run = Run()
        for i in 0..<45 { run.feed([person(1.6 + 1.0 * Double(i) / 30)]) }   // уходит от нас
        XCTAssertEqual(run.texts, [])
    }

    func testWeakDetectionsKeepTrackButDoNotStartOne() {
        var tracker = Tracker()
        // слабая рамка сама трек не создаёт
        XCTAssertTrue(tracker.update([person(2.0, conf: 0.3)], now: 0).isEmpty)
        // уверенная создаёт, слабые потом поддерживают
        tracker.update([person(2.0, conf: 0.9)], now: 0.03)
        for i in 2..<20 {
            let tracks = tracker.update([person(2.0, conf: 0.3)], now: Double(i) * 0.033)
            XCTAssertEqual(tracks.map(\.id), [1])
            XCTAssertEqual(tracks[0].missed, 0)
        }
        // стул с уверенностью 0,5 не начинает трек (нужно 0,6), человек 0,47 — начинает
        tracker = Tracker()
        tracker.update([TrackInput(name: "chair", conf: 0.5, box: TrackerTests.left, dist: 2),
                        person(2.0, conf: 0.47)], now: 0)
        XCTAssertEqual(tracker.tracks.map(\.name), ["person"])
    }

    func testTrackDiesAfterMissedFramesAndNewOneGetsNewID() {
        var run = Run()
        for _ in 0..<30 { run.feed([person(2.0)]) }
        for _ in 0..<(GuideLogic.trackMaxMissed + 1) { run.feed([]) }
        XCTAssertTrue(run.tracker.tracks.isEmpty)
        for _ in 0..<150 { run.feed([]) }
        XCTAssertEqual(run.texts, ["Человек прямо, два метра", "Свободно"])
        for _ in 0..<30 { run.feed([person(2.0)]) }
        XCTAssertEqual(run.allIDs, [1, 2])
    }

    func testStandingPersonRepeatedAfterZoneOrDistanceChange() {
        var run = Run()
        for _ in 0..<150 { run.feed([person(2.9)]) }
        for _ in 0..<150 { run.feed([person(2.9, box: TrackBox(x1: 0.42, y1: 0.2, x2: 0.62, y2: 0.9))]) }
        XCTAssertEqual(run.texts, ["Человек прямо, три метра"], "небольшой сдвиг — молчим")
        // перешёл в правую зону небольшими шагами (трек тот же)
        for i in 0..<40 {
            let x = 0.42 + 0.01 * Double(i)
            run.feed([person(2.9, box: TrackBox(x1: x, y1: 0.2, x2: x + 0.2, y2: 0.9))])
        }
        for _ in 0..<150 { run.feed([person(2.9, box: TrackBox(x1: 0.81, y1: 0.2, x2: 1.0, y2: 0.9))]) }
        XCTAssertEqual(run.texts, ["Человек прямо, три метра", "Человек справа, три метра"])
        XCTAssertEqual(run.allIDs, [1])
    }

    func testIoU() {
        let a = TrackBox(x1: 0, y1: 0, x2: 0.5, y2: 0.5)
        XCTAssertEqual(a.iou(a), 1, accuracy: 1e-9)
        XCTAssertEqual(a.iou(TrackBox(x1: 0.25, y1: 0, x2: 0.75, y2: 0.5)), 1.0 / 3, accuracy: 1e-9)
        XCTAssertEqual(a.iou(TrackBox(x1: 0.6, y1: 0.6, x2: 1, y2: 1)), 0)
    }
}
