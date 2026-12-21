import AVFoundation
import SwiftUI
import UIKit

/// Связывает камеру, логику и голос. Живёт на главном потоке.
final class GuideEngine: ObservableObject {
    static let disclaimer = "Это учебный прототип. Он не заменяет трость. Стекло, ступени вниз и ямы может не видеть"

    @Published private(set) var isRunning = false
    @Published private(set) var lastPhrase = ""
    @Published private(set) var errorText: String?
    @Published var debug = false { didSet { pipeline.debugEnabled = debug } }

    // Только для отладочного экрана
    @Published private(set) var depthImage: CGImage?
    @Published private(set) var boxes: [DebugBox] = []
    @Published private(set) var stats = ""
    @Published private(set) var topEvent = ""
    @Published private(set) var trackStats = ""

    let pipeline = CameraPipeline()
    private let speaker = Speaker()
    private let haptic = UIImpactFeedbackGenerator(style: .heavy)
    private var session = GuideSession(now: 0)
    private var lastFrameTime = 0.0
    private var fps = 0.0

    private var isUnderTest: Bool { NSClassFromString("XCTestCase") != nil }

    init() {
        pipeline.onFrame = { [weak self] result in
            DispatchQueue.main.async { self?.handle(result) }
        }
        pipeline.onError = { [weak self] error in
            DispatchQueue.main.async { self?.fail(error.localizedDescription) }
        }
    }

    /// При самом первом запуске — одно предупреждение голосом.
    func sayDisclaimerOnce() {
        let key = "disclaimerSaid"
        guard !isUnderTest, !UserDefaults.standard.bool(forKey: key) else { return }
        UserDefaults.standard.set(true, forKey: key)
        speaker.activateSession()
        speaker.speak(GuideEngine.disclaimer)
    }

    func toggle() {
        isRunning ? stop() : start()
    }

    func start() {
        guard !isRunning else { return }
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            begin()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { granted in
                DispatchQueue.main.async { granted ? self.begin() : self.fail("Нет доступа к камере. Разрешите его в Настройках") }
            }
        default:
            fail("Нет доступа к камере. Разрешите его в Настройках")
        }
    }

    private func begin() {
        guard !isRunning else { return }
        errorText = nil
        isRunning = true
        UIApplication.shared.isIdleTimerDisabled = true   // экран не гаснет
        speaker.keepSessionActive = true
        speaker.activateSession()
        haptic.prepare()
        let now = Date().timeIntervalSince1970
        session = GuideSession(now: now)
        // Стартовую фразу ставим в очередь и не обрываем ею предупреждение первого запуска
        if let phrase = session.start(now: now, busy: false) {
            speaker.speak(phrase.text)
            lastPhrase = phrase.text
        }
        pipeline.start()
    }

    func stop() {
        guard isRunning else { return }
        isRunning = false
        pipeline.stop()
        UIApplication.shared.isIdleTimerDisabled = false
        speaker.keepSessionActive = false
        speaker.speak(GuideSession.stopText, interrupt: true)
        lastPhrase = GuideSession.stopText
        depthImage = nil
        boxes = []
        stats = ""
        trackStats = ""
        topEvent = ""
    }

    private func fail(_ message: String) {
        if isRunning {
            isRunning = false
            pipeline.stop()
            UIApplication.shared.isIdleTimerDisabled = false
            speaker.keepSessionActive = false
        }
        errorText = message
        lastPhrase = message
        speaker.activateSession()
        speaker.speak(message, interrupt: true)
    }

    private func handle(_ result: FrameResult) {
        guard isRunning else { return }
        let now = Date().timeIntervalSince1970
        if let phrase = session.step(objects: result.objects, obstacles: result.obstacles,
                                     present: result.present, liveTrackIDs: result.liveTrackIDs,
                                     now: now, busy: speaker.isBusy) {
            speaker.speak(phrase.text, interrupt: phrase.interrupt)
            lastPhrase = phrase.text
            if phrase.urgent {
                haptic.impactOccurred()
                haptic.prepare()
            }
        }

        guard debug else { return }
        if lastFrameTime > 0 {
            let instant = 1 / max(now - lastFrameTime, 0.001)
            fps = fps == 0 ? instant : fps * 0.9 + instant * 0.1
        }
        lastFrameTime = now
        depthImage = result.depthImage
        boxes = result.boxes
        stats = String(format: "%.0f мс на кадр · %.0f кадров/с", result.milliseconds, fps)
        trackStats = String(format: "треков: %d · трекер %.2f мс", result.liveTrackIDs.count, result.trackerMilliseconds)
        let top = GuideLogic.sortedByPriority(result.objects.map(\.event) + result.obstacles).first
        topEvent = top.map { String(format: "%@  %.1f м", $0.key, $0.dist) } ?? ""
    }
}
