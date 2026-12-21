import AVFoundation

/// Русский голос через AVSpeechSynthesizer. Работать только с главного потока.
final class Speaker: NSObject, AVSpeechSynthesizerDelegate, @unchecked Sendable {
    private let synth = AVSpeechSynthesizer()
    private let voice: AVSpeechSynthesisVoice?
    private var pending = 0
    /// Держать ли звуковую сессию активной после окончания фразы.
    var keepSessionActive = false

    /// Говорит ли помощник прямо сейчас (аналог Speaker.busy() в guide.py).
    var isBusy: Bool { pending > 0 }

    override init() {
        let russian = AVSpeechSynthesisVoice.speechVoices().filter { $0.language == "ru-RU" }
        let milena = russian.filter { $0.name.localizedCaseInsensitiveContains("milena") }
            .max { $0.quality.rawValue < $1.quality.rawValue }
        voice = milena
            ?? russian.max { $0.quality.rawValue < $1.quality.rawValue }
            ?? AVSpeechSynthesisVoice(language: "ru-RU")
        super.init()
        synth.delegate = self
    }

    func activateSession() {
        let session = AVAudioSession.sharedInstance()
        // .duckOthers приглушает музыку, .mixWithOthers не глушит VoiceOver
        try? session.setCategory(.playback, mode: .voicePrompt, options: [.duckOthers, .mixWithOthers])
        try? session.setActive(true)
    }

    func speak(_ text: String, interrupt: Bool = false) {
        if interrupt, synth.isSpeaking {
            synth.stopSpeaking(at: .immediate)
        }
        let utterance = AVSpeechUtterance(string: text)
        utterance.voice = voice
        utterance.rate = 0.55   // близко к `say -r 230`
        pending += 1
        synth.speak(utterance)
    }

    private func finished() {
        pending = max(0, pending - 1)
        if pending == 0 && !keepSessionActive {
            try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        }
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        finished()
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        finished()
    }
}
