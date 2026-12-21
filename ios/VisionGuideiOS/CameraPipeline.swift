import AVFoundation
import CoreML
import QuartzCore
import Vision

/// Рамка предмета для отладочного экрана. Координаты 0…1, начало в левом верхнем углу.
struct DebugBox: Identifiable {
    let id = UUID()
    let rect: CGRect
    let label: String
}

struct FrameResult {
    let events: [GuideEvent]        // разбор кадра без трекинга (как guide.py)
    let objects: [TrackEvent]       // события по трекам
    let obstacles: [GuideEvent]     // безымянные препятствия в зонах, где нет названных предметов
    let present: Bool               // рядом есть хоть один предмет
    let liveTrackIDs: Set<Int>
    let trackerMilliseconds: Double
    let medianDepth: Double
    let milliseconds: Double
    let depthImage: CGImage?
    let boxes: [DebugBox]
}

enum PipelineError: LocalizedError {
    case noCamera
    case modelMissing(String)
    case unexpectedOutput(String)

    var errorDescription: String? {
        switch self {
        case .noCamera: return "Камера не найдена"
        case .modelMissing(let name): return "Модель \(name) не найдена в приложении"
        case .unexpectedOutput(let what): return "Модель вернула неожиданный результат: \(what)"
        }
    }
}

/// Камера → две модели CoreML → события. Вся работа идёт в фоновой очереди.
final class CameraPipeline: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    static let gridSize = 512   // обе модели работают с кадром 512×512

    let session = AVCaptureSession()
    var onFrame: ((FrameResult) -> Void)?
    var onError: ((Error) -> Void)?

    private let queue = DispatchQueue(label: "visionguide.video", qos: .userInitiated)
    private var depthRequest: VNCoreMLRequest?
    private var detRequest: VNCoreMLRequest?
    private var tracker = Tracker()
    private var configured = false
    private var reportedError = false

    private let lock = NSLock()
    private var _debug = false
    var debugEnabled: Bool {
        get { lock.lock(); defer { lock.unlock() }; return _debug }
        set { lock.lock(); _debug = newValue; lock.unlock() }
    }

    func start() {
        queue.async {
            do {
                try self.configureIfNeeded()
                self.reportedError = false
                self.tracker = Tracker()
                if !self.session.isRunning { self.session.startRunning() }
            } catch {
                self.onError?(error)
            }
        }
    }

    func stop() {
        queue.async {
            if self.session.isRunning { self.session.stopRunning() }
        }
    }

    private func loadRequest(_ name: String, scale: VNImageCropAndScaleOption,
                             extraInputs: [String: Any] = [:]) throws -> VNCoreMLRequest {
        guard let url = Bundle.main.url(forResource: name, withExtension: "mlmodelc") else {
            throw PipelineError.modelMissing(name)
        }
        let config = MLModelConfiguration()
        config.computeUnits = .all   // Neural Engine, если доступен
        let model = try VNCoreMLModel(for: MLModel(contentsOf: url, configuration: config))
        if !extraInputs.isEmpty {
            model.featureProvider = try MLDictionaryFeatureProvider(dictionary: extraInputs)
        }
        let request = VNCoreMLRequest(model: model)
        request.imageCropAndScaleOption = scale
        return request
    }

    func loadModels() throws {
        guard depthRequest == nil || detRequest == nil else { return }
        // Глубина обучена на кадре, растянутом в квадрат (.scaleFill): метры совпадают с guide.py.
        // Детектор на растянутом кадре 9:16 теряет предметы (проверено на test.mp4), поэтому ему
        // даём кадр с полями (.scaleFit), как на Mac. Рамки Vision сам возвращает в координатах кадра.
        depthRequest = try loadRequest("yolo26n-depth", scale: .scaleFill)
        detRequest = try loadRequest("yolo26n", scale: .scaleFit, extraInputs: [
            "confidenceThreshold": GuideLogic.trackLowConf,   // слабые рамки нужны трекеру
            "iouThreshold": 0.7,
        ])
    }

    /// Прогон обеих моделей на одном кадре. Используется камерой и тестом на картинке.
    /// time — момент съёмки кадра в секундах (для скорости сближения); без него берём текущее время.
    func analyze(_ handler: VNImageRequestHandler, debug: Bool, time: Double? = nil) throws -> FrameResult {
        guard let depthRequest, let detRequest else { throw PipelineError.modelMissing("yolo26n") }
        let started = CACurrentMediaTime()
        try handler.perform([depthRequest, detRequest])
        return try process(depthRequest: depthRequest, detRequest: detRequest, started: started,
                           debug: debug, time: time ?? started)
    }

    private func configureIfNeeded() throws {
        guard !configured else { return }
        try loadModels()

        guard let camera = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) else {
            throw PipelineError.noCamera
        }
        let input = try AVCaptureDeviceInput(device: camera)
        session.beginConfiguration()
        session.sessionPreset = .hd1280x720
        if session.canAddInput(input) { session.addInput(input) }
        let output = AVCaptureVideoDataOutput()
        output.alwaysDiscardsLateVideoFrames = true   // обрабатываем только свежий кадр
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        output.setSampleBufferDelegate(self, queue: queue)
        if session.canAddOutput(output) { session.addOutput(output) }
        session.commitConfiguration()

        try? camera.lockForConfiguration()
        camera.activeVideoMinFrameDuration = CMTime(value: 1, timescale: 30)
        camera.activeVideoMaxFrameDuration = CMTime(value: 1, timescale: 30)
        camera.unlockForConfiguration()
        configured = true
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        do {
            // Кадр с камеры лежит на боку: портрет → .right
            let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .right)
            let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer).seconds
            onFrame?(try analyze(handler, debug: debugEnabled, time: pts.isFinite ? pts : nil))
        } catch {
            if !reportedError {
                reportedError = true
                onError?(error)
            }
        }
    }

    private func process(depthRequest: VNCoreMLRequest, detRequest: VNCoreMLRequest,
                         started: CFTimeInterval, debug: Bool, time: Double) throws -> FrameResult {
        let size = CameraPipeline.gridSize
        guard let array = (depthRequest.results?.first as? VNCoreMLFeatureValueObservation)?
            .featureValue.multiArrayValue else {
            throw PipelineError.unexpectedOutput("нет карты глубины")
        }
        guard array.count == size * size, array.dataType == .float32 else {
            throw PipelineError.unexpectedOutput("карта глубины \(array.shape), тип \(array.dataType.rawValue)")
        }

        var detections: [Detection] = []
        for case let obs as VNRecognizedObjectObservation in detRequest.results ?? [] {
            guard let label = obs.labels.first else { continue }
            let box = obs.boundingBox   // 0…1, начало в левом нижнем углу
            let top = 1 - box.maxY, bottom = 1 - box.minY
            detections.append(Detection(name: label.identifier, conf: obs.confidence,
                                        x1: box.minX * Double(size), y1: top * Double(size),
                                        x2: box.maxX * Double(size), y2: bottom * Double(size)))
        }

        var image: CGImage?
        var medianDepth = 0.0
        var measured: [GuideLogic.MeasuredObject] = []
        var zoneObstacles: [GuideEvent?] = [nil, nil, nil]
        array.withUnsafeBufferPointer(ofType: Float.self) { depth in
            if debug {
                image = DepthColorizer.image(depth: depth, width: size, height: size)
                medianDepth = Double(depth.sorted()[depth.count / 2])
            }
            measured = GuideLogic.measure(depth: depth, width: size, height: size, detections: detections)
            zoneObstacles = GuideLogic.zoneObstacles(depth: depth, width: size, height: size)
        }

        // Трекинг: постоянные номера предметов и скорость сближения
        let trackerStarted = CACurrentMediaTime()
        let scale = Double(size)
        let tracks = tracker.update(measured.map {
            TrackInput(name: $0.det.name, conf: $0.det.conf,
                       box: TrackBox(x1: $0.det.x1 / scale, y1: $0.det.y1 / scale,
                                     x2: $0.det.x2 / scale, y2: $0.det.y2 / scale),
                       dist: $0.dist)
        }, now: time)
        let summary = GuideLogic.summarize(tracks: tracks, now: time)
        let trackerMs = (CACurrentMediaTime() - trackerStarted) * 1000

        var boxes: [DebugBox] = []
        if debug {
            for track in tracks where track.missed == 0 {
                let b = track.box
                boxes.append(DebugBox(rect: CGRect(x: b.x1, y: b.y1, width: b.x2 - b.x1, height: b.y2 - b.y1),
                                      label: GuideLogic.debugLabel(for: track)))
            }
        }
        let legacy = GuideLogic.frameEvents(
            objects: measured.filter { Double($0.det.conf) >= GuideLogic.detConf }, obstacles: zoneObstacles)
        return FrameResult(events: legacy,
                           objects: summary.objects,
                           obstacles: (0..<3).compactMap { summary.covered[$0] ? nil : zoneObstacles[$0] },
                           present: summary.present,
                           liveTrackIDs: summary.liveIDs,
                           trackerMilliseconds: trackerMs,
                           medianDepth: medianDepth,
                           milliseconds: (CACurrentMediaTime() - started) * 1000,
                           depthImage: image,
                           boxes: boxes)
    }
}

/// Цветная карта глубины: близко — красное, далеко — синее (как в окне guide.py).
enum DepthColorizer {
    private static let lut: [UInt8] = {
        var table = [UInt8](repeating: 255, count: 256 * 4)
        for i in 0..<256 {
            let t = Double(i) / 255
            let r = 0.13572138 + t * (4.61539260 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))))
            let g = 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))))
            let b = 0.10667330 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))))
            table[i * 4] = UInt8(max(0, min(255, r * 255)))
            table[i * 4 + 1] = UInt8(max(0, min(255, g * 255)))
            table[i * 4 + 2] = UInt8(max(0, min(255, b * 255)))
        }
        return table
    }()

    static func image(depth: UnsafeBufferPointer<Float>, width: Int, height: Int) -> CGImage? {
        var pixels = [UInt8](repeating: 255, count: width * height * 4)
        for i in 0..<(width * height) {
            let d = depth[i]
            let near = 1 - max(0, min(1, (d.isFinite ? d : 0) / 5))   // 0…5 м
            let index = Int(near * 255) * 4
            pixels[i * 4] = lut[index]
            pixels[i * 4 + 1] = lut[index + 1]
            pixels[i * 4 + 2] = lut[index + 2]
        }
        guard let provider = CGDataProvider(data: Data(pixels) as CFData) else { return nil }
        return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                       bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }
}
