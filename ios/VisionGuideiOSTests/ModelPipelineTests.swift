import Vision
import XCTest
@testable import VisionGuideiOS

/// Настоящие модели CoreML на тестовых кадрах — тот же путь, что у камеры.
/// Ожидания взяты из прогона guide.py на этих же файлах:
///   demo.jpg          — медиана глубины 1,97 м, главная фраза «Человек прямо, полтора метра»
///   demo_portrait.jpg — медиана 1,56 м, главная фраза «Стена прямо, полтора метра» (кадр 9:16, как у iPhone)
final class ModelPipelineTests: XCTestCase {
    private func run(_ name: String) throws -> FrameResult {
        let url = try XCTUnwrap(Bundle(for: ModelPipelineTests.self).url(forResource: name, withExtension: "jpg"))
        let image = try XCTUnwrap(UIImage(contentsOfFile: url.path)?.cgImage)
        let pipeline = CameraPipeline()
        try pipeline.loadModels()
        let result = try pipeline.analyze(VNImageRequestHandler(cgImage: image, orientation: .up), debug: true)
        print("DEMO \(name): медиана \(result.medianDepth) м; \(result.boxes.map(\.label)); \(result.events.map(\.text))")
        return result
    }

    func testDemoImageMatchesMac() throws {
        let result = try run("demo")
        XCTAssertEqual(result.medianDepth, 1.97, accuracy: 0.05)
        XCTAssertNotNil(result.depthImage)
        XCTAssertGreaterThanOrEqual(result.boxes.filter { $0.label.hasPrefix("человек") }.count, 4)
        XCTAssertEqual(result.events.first?.text, "Человек прямо, полтора метра")
    }

    func testPortraitImageMatchesMac() throws {
        let result = try run("demo_portrait")
        XCTAssertEqual(result.medianDepth, 1.56, accuracy: 0.05)
        XCTAssertGreaterThanOrEqual(result.boxes.filter { $0.label.hasPrefix("человек") }.count, 3)
        XCTAssertEqual(result.events.first?.text, "Стена прямо, полтора метра")
        XCTAssertTrue(result.events.contains { $0.text == "Человек справа, полтора метра" })
    }
}
