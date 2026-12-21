import AVFoundation
import SwiftUI

/// Весь экран — одна кнопка «Старт / Стоп». Долгое нажатие открывает отладочный режим.
struct ContentView: View {
    @StateObject private var engine = GuideEngine()
    @Environment(\.scenePhase) private var scenePhase

    var body: some View {
        ZStack {
            (engine.isRunning ? Color(red: 0.55, green: 0.05, blue: 0.05) : Color.black)
                .ignoresSafeArea()

            if engine.debug {
                DebugView(engine: engine)
            }

            VStack(spacing: 24) {
                if engine.debug { Spacer() }
                Text(engine.isRunning ? "Стоп" : "Старт")
                    .font(.system(size: engine.debug ? 44 : 110, weight: .heavy, design: .rounded))
                    .foregroundStyle(.white)
                    .shadow(radius: 6)
                if !engine.lastPhrase.isEmpty {
                    Text(engine.lastPhrase)
                        .font(.system(size: 30, weight: .semibold))
                        .foregroundStyle(.yellow)
                        .multilineTextAlignment(.center)
                        .shadow(radius: 6)
                }
                if !engine.debug && !engine.isRunning {
                    Text(GuideEngine.disclaimer)
                        .font(.footnote)
                        .foregroundStyle(.gray)
                        .multilineTextAlignment(.center)
                }
            }
            .padding(24)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .contentShape(Rectangle())
        .onTapGesture { engine.toggle() }
        .onLongPressGesture(minimumDuration: 1.5) { engine.debug.toggle() }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(engine.isRunning ? "Остановить помощника" : "Запустить помощника")
        .accessibilityValue(engine.isRunning ? "Помощник работает" : "Помощник остановлен")
        .accessibilityHint(engine.isRunning
            ? "Коснитесь дважды, чтобы остановить"
            : "Коснитесь дважды. Держите телефон камерой вперёд на уровне груди")
        .accessibilityAddTraits([.isButton, .startsMediaSession])
        .accessibilityAction { engine.toggle() }
        .accessibilityAction(named: "Отладочный режим") { engine.debug.toggle() }
        .statusBarHidden()
        .persistentSystemOverlays(.hidden)
        .onAppear { engine.sayDisclaimerOnce() }
        .onChange(of: scenePhase) { _, phase in
            if phase != .active { engine.stop() }
        }
    }
}

/// Отладочный экран для показа на семинаре: камера, цветная карта глубины, рамки, скорость.
struct DebugView: View {
    @ObservedObject var engine: GuideEngine

    var body: some View {
        VStack(spacing: 8) {
            ZStack {
                CameraPreview(session: engine.pipeline.session)
                if let image = engine.depthImage {
                    Image(decorative: image, scale: 1)
                        .resizable()
                        .opacity(0.45)
                }
                GeometryReader { geo in
                    let w = geo.size.width, h = geo.size.height
                    // границы зон «слева / прямо / справа»
                    Path { p in
                        for x in [w / 3, 2 * w / 3] {
                            p.move(to: CGPoint(x: x, y: 0))
                            p.addLine(to: CGPoint(x: x, y: h))
                        }
                    }
                    .stroke(.white.opacity(0.8), lineWidth: 1)
                    ForEach(engine.boxes) { box in
                        let r = CGRect(x: box.rect.minX * w, y: box.rect.minY * h,
                                       width: box.rect.width * w, height: box.rect.height * h)
                        Rectangle()
                            .stroke(.green, lineWidth: 2)
                            .frame(width: r.width, height: r.height)
                            .position(x: r.midX, y: r.midY)
                        Text(box.label)
                            .font(.caption2.bold())
                            .padding(2)
                            .background(.green)
                            .foregroundStyle(.black)
                            .position(x: r.midX, y: max(8, r.minY - 8))
                    }
                }
                VStack(alignment: .leading, spacing: 2) {
                    Text(engine.topEvent)
                    Text(engine.stats)
                }
                .font(.caption.monospaced().bold())
                .foregroundStyle(.white)
                .padding(6)
                .background(.black.opacity(0.5))
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)

                Text(engine.trackStats)
                    .font(.caption.monospaced().bold())
                    .foregroundStyle(.white)
                    .padding(6)
                    .background(.black.opacity(0.5))
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottomLeading)

                if !engine.isRunning {
                    Text("Отладочный режим.\nНажмите, чтобы запустить.\nДолгое нажатие — выйти")
                        .multilineTextAlignment(.center)
                        .foregroundStyle(.white)
                }
            }
            .aspectRatio(9.0 / 16.0, contentMode: .fit)   // кадр камеры 720×1280
            .clipped()
            Spacer(minLength: 0)
        }
    }
}

/// Живая картинка с камеры.
struct CameraPreview: UIViewRepresentable {
    let session: AVCaptureSession

    final class PreviewView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }

        override func layoutSubviews() {
            super.layoutSubviews()
            if let connection = previewLayer.connection, connection.isVideoRotationAngleSupported(90) {
                connection.videoRotationAngle = 90
            }
        }
    }

    func makeUIView(context: Context) -> PreviewView {
        let view = PreviewView()
        view.previewLayer.session = session
        view.previewLayer.videoGravity = .resize   // растягиваем так же, как карту глубины
        view.backgroundColor = .black
        return view
    }

    func updateUIView(_ uiView: PreviewView, context: Context) {
        uiView.setNeedsLayout()
    }
}
