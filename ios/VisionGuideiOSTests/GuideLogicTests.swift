import XCTest
@testable import VisionGuideiOS

/// Эталон parity_cases.json получен прогоном настоящего guide.py
/// (см. ios/tools/gen_parity_cases.py). Swift обязан отвечать так же.
final class GuideLogicTests: XCTestCase {
    struct Parity: Decodable {
        struct Dist: Decodable { let d: Double; let text: String }
        struct Det: Decodable { let name: String; let conf: Float; let x1, y1, x2, y2: Double }
        struct Event: Decodable { let key: String; let text: String; let dist: Double; let urgent: Bool; let prio: Double }
        struct Case: Decodable { let title: String; let depth: [Float]; let dets: [Det]; let events: [Event] }
        struct Frame: Decodable { let t: Double; let `case`: Int }
        struct Said: Decodable { let t: Double; let text: String }
        struct Timeline: Decodable { let title: String; let frames: [Frame]; let said: [Said] }
        let width: Int
        let height: Int
        let sayDist: [Dist]
        let cases: [Case]
        let timelines: [Timeline]
    }

    static let parity: Parity = {
        let url = Bundle(for: GuideLogicTests.self).url(forResource: "parity_cases", withExtension: "json")!
        return try! JSONDecoder().decode(Parity.self, from: Data(contentsOf: url))
    }()

    private func events(for c: Parity.Case) -> [GuideEvent] {
        let p = Self.parity
        let dets = c.dets.map { Detection(name: $0.name, conf: $0.conf, x1: $0.x1, y1: $0.y1, x2: $0.x2, y2: $0.y2) }
        return GuideLogic.analyze(depth: c.depth, width: p.width, height: p.height, detections: dets)
    }

    // MARK: сравнение с guide.py

    func testSayDistMatchesPython() {
        XCTAssertEqual(Self.parity.sayDist.count, 201)
        for item in Self.parity.sayDist {
            XCTAssertEqual(GuideLogic.sayDist(item.d), item.text, "расстояние \(item.d)")
        }
    }

    func testAnalyzeMatchesPython() {
        XCTAssertGreaterThanOrEqual(Self.parity.cases.count, 19)
        for c in Self.parity.cases {
            let got = events(for: c)
            XCTAssertEqual(got.map(\.text), c.events.map(\.text), c.title)
            XCTAssertEqual(got.map(\.key), c.events.map(\.key), c.title)
            XCTAssertEqual(got.map(\.urgent), c.events.map(\.urgent), c.title)
            for (g, e) in zip(got, c.events) {
                XCTAssertEqual(g.dist, e.dist, accuracy: 1e-4, c.title)
                XCTAssertEqual(g.prio, e.prio, accuracy: 1e-4, c.title)
            }
        }
    }

    func testTimelinesMatchPython() {
        let p = Self.parity
        let perCase = p.cases.map(events(for:))
        for timeline in p.timelines {
            var session = GuideSession(now: 1000)
            var said: [(Double, String)] = []
            if let u = session.start(now: 1000, busy: false) { said.append((0, u.text)) }
            for frame in timeline.frames {
                if let u = session.step(events: perCase[frame.case], now: 1000 + frame.t, busy: false) {
                    said.append((frame.t, u.text))
                }
            }
            XCTAssertEqual(said.map(\.1), timeline.said.map(\.text), timeline.title)
            for (g, e) in zip(said, timeline.said) {
                XCTAssertEqual(g.0, e.t, accuracy: 1e-3, timeline.title)
            }
        }
    }

    // MARK: правила «не болтать», включая случай «голос ещё занят»

    func testSayDistWords() {
        XCTAssertEqual(GuideLogic.sayDist(0.5), "совсем близко")
        XCTAssertEqual(GuideLogic.sayDist(1.0), "метр")
        XCTAssertEqual(GuideLogic.sayDist(1.5), "полтора метра")
        XCTAssertEqual(GuideLogic.sayDist(2.0), "два метра")
        XCTAssertEqual(GuideLogic.sayDist(2.5), "два метра")   // как round() в Python
        XCTAssertEqual(GuideLogic.sayDist(3.4), "три метра")
        XCTAssertEqual(GuideLogic.sayDist(4.2), "четыре метра")
        XCTAssertEqual(GuideLogic.sayDist(6.0), "6 метров")
    }

    func testZones() {
        XCTAssertEqual(GuideLogic.zoneOf(xc: 10, width: 512), 0)
        XCTAssertEqual(GuideLogic.zoneOf(xc: 256, width: 512), 1)
        XCTAssertEqual(GuideLogic.zoneOf(xc: 500, width: 512), 2)
    }

    func testGateRepeatAndMinGap() {
        var gate = SpeechGate()
        XCTAssertEqual(gate.say(key: "a", urgent: false, now: 100, busy: false), .speak)
        XCTAssertEqual(gate.say(key: "b", urgent: false, now: 101, busy: false), .skip, "пауза 1,6 с")
        XCTAssertEqual(gate.say(key: "b", urgent: false, now: 101.7, busy: false), .speak)
        XCTAssertEqual(gate.say(key: "a", urgent: false, now: 103.5, busy: false), .skip, "повтор не чаще 4 с")
        XCTAssertEqual(gate.say(key: "a", urgent: false, now: 104.1, busy: false), .speak)
    }

    func testGateBusyBlocksOrdinaryButNotUrgent() {
        var gate = SpeechGate()
        XCTAssertEqual(gate.say(key: "a", urgent: false, now: 100, busy: false), .speak)
        XCTAssertEqual(gate.say(key: "b", urgent: false, now: 105, busy: true), .skip, "голос занят")
        XCTAssertEqual(gate.say(key: "u", urgent: true, now: 105, busy: true), .interruptAndSpeak, "срочная перебивает")
        XCTAssertEqual(gate.say(key: "u2", urgent: true, now: 105.5, busy: false), .skip, "срочные не чаще раза в секунду")
        XCTAssertEqual(gate.say(key: "u", urgent: true, now: 106.1, busy: true), .skip, "ту же срочную не обрываем")
        XCTAssertEqual(gate.say(key: "u", urgent: true, now: 106.3, busy: true), .interruptAndSpeak)
    }

    func testClearOnlyAfterWarning() {
        var session = GuideSession(now: 0)
        // предупреждений не было — «Свободно» не говорим
        for i in 0..<200 {
            XCTAssertNil(session.step(events: [], now: 10 + Double(i) * 0.05, busy: false))
        }
    }

    func testRealModelGridSizePerformance() {
        // карта 512×512, как у модели на телефоне: стена прямо в метре
        let n = 512
        var depth = [Float](repeating: 5, count: n * n)
        for r in 0..<n { for c in 170..<340 { depth[r * n + c] = 1.0 } }
        let events = GuideLogic.analyze(depth: depth, width: n, height: n, detections: [])
        XCTAssertEqual(events.map(\.text), ["Стена прямо, метр"])
    }
}
