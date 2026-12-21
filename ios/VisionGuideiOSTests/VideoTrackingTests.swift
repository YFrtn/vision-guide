import AVFoundation
import Vision
import XCTest
@testable import VisionGuideiOS

/// Настоящие модели + трекер на видео test.mp4: что прозвучит с трекингом и без него.
/// Без трекинга о втором человеке приложение молчало: оба считались одним событием «человек прямо».
final class VideoTrackingTests: XCTestCase {
    func testVideo() throws {
        let url = try XCTUnwrap(Bundle(for: VideoTrackingTests.self).url(forResource: "test", withExtension: "mp4"))
        let asset = AVURLAsset(url: url)
        let track = try XCTUnwrap(asset.tracks(withMediaType: .video).first)
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
        reader.add(output)
        reader.startReading()

        let pipeline = CameraPipeline()
        try pipeline.loadModels()
        var tracked = GuideSession(now: 1000), legacy = GuideSession(now: 1000)
        var saidTracked: [String] = [], saidLegacy: [String] = []
        var ids = Set<Int>(), frames = 0, trackerMs = 0.0
        while let sample = output.copyNextSampleBuffer(), let buffer = CMSampleBufferGetImageBuffer(sample) {
            let t = CMSampleBufferGetPresentationTimeStamp(sample).seconds
            let r = try pipeline.analyze(VNImageRequestHandler(cvPixelBuffer: buffer, orientation: .up), debug: true, time: t)
            frames += 1
            trackerMs += r.trackerMilliseconds
            ids.formUnion(r.liveTrackIDs)
            if let u = tracked.step(objects: r.objects, obstacles: r.obstacles, present: r.present,
                                    liveTrackIDs: r.liveTrackIDs, now: 1000 + t, busy: false) {
                saidTracked.append(String(format: "%.1f с %@%@", t, u.text, u.urgent ? " (срочно)" : ""))
            }
            if let u = legacy.step(events: r.events, now: 1000 + t, busy: false) {
                saidLegacy.append(String(format: "%.1f с %@", t, u.text))
            }
            if frames % 30 == 1 { print("VIDEO кадр \(frames) \(String(format: "%.1f", t)) с: \(r.boxes.map(\.label))") }
        }
        print("VIDEO кадров \(frames), треков всего \(ids.count), трекер \(String(format: "%.3f", trackerMs / Double(max(frames, 1)))) мс на кадр")
        print("VIDEO С ТРЕКИНГОМ (\(saidTracked.count)): \(saidTracked)")
        print("VIDEO БЕЗ ТРЕКИНГА (\(saidLegacy.count)): \(saidLegacy)")
        XCTAssertGreaterThan(frames, 30)
        // В test.mp4 две неподвижные сцены по 3 секунды: 2 человека, затем 4 человека и автобус.
        XCTAssertEqual(ids.count, 7, "каждый предмет получил один номер и не потерял его")
        XCTAssertEqual(saidTracked.map { String($0.split(separator: " ", maxSplits: 2)[2]) },
                       ["Человек прямо, полтора метра", "Человек справа, два метра", "Автобус прямо, 7 метров"],
                       "о каждом стоящем предмете — один раз")
        XCTAssertFalse(saidTracked.contains { $0.contains("приближается") }, "на неподвижной сцене никто не приближается")
    }
}
