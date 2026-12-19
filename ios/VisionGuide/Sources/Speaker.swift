import AVFoundation
import UIKit

/// Korean TTS + haptics.
/// - critical: warning haptic + interrupts whatever is being said;
/// - interrupt: interrupts without the warning haptic (answer to the user's own request);
/// - otherwise: dropped while something else is being said (never queues behind old speech).
/// Audio session .playback → speaks even when the ring/silent switch is on silent.
final class Speaker: NSObject, AVSpeechSynthesizerDelegate {
    private let synth = AVSpeechSynthesizer()
    private let voice = AVSpeechSynthesisVoice(language: "ko-KR")
    private var lastText = ""
    private var lastTime = Date.distantPast
    private let warn = UINotificationFeedbackGenerator()
    var muted = false
    var rate: Float = 0.52

    override init() {
        super.init()
        synth.delegate = self
        try? AVAudioSession.sharedInstance().setCategory(.playback, mode: .spokenAudio, options: [.duckOthers])
        try? AVAudioSession.sharedInstance().setActive(true)
    }

    var hasKoreanVoice: Bool { voice != nil }
    var isSpeaking: Bool { synth.isSpeaking }

    func say(_ text: String, critical: Bool, interrupt: Bool = false) {
        guard !muted, !text.isEmpty else { return }
        let now = Date()
        if !critical && !interrupt && text == lastText && now.timeIntervalSince(lastTime) < 4 { return }
        if critical { warn.notificationOccurred(.warning) }
        if critical || interrupt {
            if synth.isSpeaking { synth.stopSpeaking(at: .immediate) }
        } else if synth.isSpeaking {
            return
        }
        let u = AVSpeechUtterance(string: text)
        u.voice = voice
        u.rate = rate
        u.volume = 1.0
        synth.speak(u)
        lastText = text
        lastTime = now
    }

    func stop() { synth.stopSpeaking(at: .immediate) }
}
