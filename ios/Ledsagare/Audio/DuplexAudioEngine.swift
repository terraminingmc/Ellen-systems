import AVFoundation
import Foundation
import UIKit

/// Native iOS full-duplex audio engine using Apple's hardware VoiceProcessingIO (AEC),
/// AVAudioPlayerNode synthesized chimes/beeps (echo-cancelled and VoiceOver-safe),
/// Taptic Engine haptics, and zero-network local Swedish speech alerts.
final class DuplexAudioEngine: NSObject, AVSpeechSynthesizerDelegate {
    private let audioEngine = AVAudioEngine()
    private let playerNode = AVAudioPlayerNode()
    private let toneFormat = AVAudioFormat(standardFormatWithSampleRate: 44_100, channels: 1)!
    private let speechSynthesizer = AVSpeechSynthesizer()

    private let stopHaptic = UIImpactFeedbackGenerator(style: .heavy)
    private let startHaptic = UINotificationFeedbackGenerator()
    private let cautionHaptic = UINotificationFeedbackGenerator()

    private var isRunning = false
    private var isPlayerAttached = false
    private(set) var voiceProcessingEnabled = false

    var onMicLevel: ((Float) -> Void)?
    var onAudioDiagnostic: ((String, String) -> Void)?

    override init() {
        super.init()
        speechSynthesizer.delegate = self
        speechSynthesizer.usesApplicationAudioSession = true
        stopHaptic.prepare()
        startHaptic.prepare()
        cautionHaptic.prepare()
    }

    func currentAudioRouteDescription() -> String {
        let outputs = AVAudioSession.sharedInstance().currentRoute.outputs
        if outputs.isEmpty { return "Ingen utgång" }
        return outputs.map { "\($0.portType.rawValue):\($0.portName)" }.joined(separator: ", ")
    }

    func start() throws {
        if isRunning { return }

        let session = AVAudioSession.sharedInstance()
        try session.setCategory(
            .playAndRecord,
            mode: .voiceChat,
            options: [.defaultToSpeaker, .allowBluetooth, .allowBluetoothA2DP, .mixWithOthers]
        )
        try session.setPreferredSampleRate(16_000)
        try session.setPreferredIOBufferDuration(0.02)
        try session.setActive(true, options: [])

        // Force loudspeaker if iOS routed voiceChat to the quiet earpiece (keep Bluetooth/wired headphones intact)
        let usesEarpiece = session.currentRoute.outputs.contains { $0.portType == .builtInReceiver }
        if usesEarpiece {
            try? session.overrideOutputAudioPort(.speaker)
        }

        let inputNode = audioEngine.inputNode
        do {
            try inputNode.setVoiceProcessingEnabled(true)
            voiceProcessingEnabled = true
        } catch {
            voiceProcessingEnabled = false
        }

        if !isPlayerAttached {
            audioEngine.attach(playerNode)
            audioEngine.connect(playerNode, to: audioEngine.mainMixerNode, format: toneFormat)
            isPlayerAttached = true
        }

        inputNode.removeTap(onBus: 0)
        inputNode.installTap(onBus: 0, bufferSize: 1024, format: nil) { [weak self] buffer, _ in
            guard let self, let channelData = buffer.floatChannelData?[0] else { return }
            let frameCount = Int(buffer.frameLength)
            guard frameCount > 0 else { return }

            var sumSq: Float = 0
            for i in 0..<frameCount {
                let s = channelData[i]
                sumSq += s * s
            }
            let rms = sqrt(sumSq / Float(frameCount))
            self.onMicLevel?(rms)
        }

        audioEngine.prepare()
        try audioEngine.start()
        if !playerNode.isPlaying {
            playerNode.play()
        }
        isRunning = true

        onAudioDiagnostic?("audio_route", currentAudioRouteDescription())
    }

    func stop() {
        speechSynthesizer.stopSpeaking(at: .immediate)
        if isRunning {
            playerNode.stop()
            audioEngine.inputNode.removeTap(onBus: 0)
            audioEngine.stop()
            isRunning = false
        }
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }

    /// Plays a clear ascending 2-tone chime through AVAudioEngine (always audible + AEC-cancelled).
    func playStartChime() {
        playToneSequence([(660, 0.09, 0.45), (0, 0.03, 0.0), (880, 0.12, 0.50)], label: "start_chime")
    }

    /// Plays an unmistakable sharp double-beep through AVAudioEngine for acute stop alerts.
    func playStopAlertTone() {
        playToneSequence([(1100, 0.08, 0.70), (0, 0.05, 0.0), (1100, 0.11, 0.75)], label: "stop_alert_tone")
    }

    /// Plays a short descending tone when stopping the session.
    func playShutdownChime() {
        playToneSequence([(660, 0.08, 0.40), (0, 0.03, 0.0), (440, 0.10, 0.40)], label: "shutdown_chime")
    }

    /// Instant local Swedish voice feedback (100% offline).
    /// When urgent == true, interrupts immediately; non-urgent can use a small delay to avoid VoiceOver button overlap.
    func speakLocal(_ text: String, urgent: Bool, delaySeconds: TimeInterval = 0) {
        let execute: () -> Void = { [weak self] in
            guard let self else { return }
            if urgent || self.speechSynthesizer.isSpeaking {
                self.speechSynthesizer.stopSpeaking(at: .immediate)
            }
            let utterance = AVSpeechUtterance(string: text)
            utterance.voice = AVSpeechSynthesisVoice(language: "sv-SE")
            utterance.rate = urgent ? 0.55 : 0.50
            utterance.pitchMultiplier = urgent ? 1.05 : 1.0
            utterance.volume = 1.0
            self.onAudioDiagnostic?("speech_queued", "urgent=\(urgent) text=\(text.prefix(40))")
            self.speechSynthesizer.speak(utterance)
        }

        if delaySeconds > 0 && !urgent {
            DispatchQueue.main.asyncAfter(deadline: .now() + delaySeconds, execute: execute)
        } else {
            DispatchQueue.main.async(execute: execute)
        }
    }

    func triggerStartHaptic() {
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.startHaptic.prepare()
            self.startHaptic.notificationOccurred(.success)
        }
    }

    func triggerStopHaptic() {
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.stopHaptic.prepare()
            self.stopHaptic.impactOccurred(intensity: 1.0)
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.14) {
                self.stopHaptic.impactOccurred(intensity: 1.0)
            }
        }
    }

    func triggerCautionHaptic() {
        DispatchQueue.main.async { [weak self] in
            self?.cautionHaptic.notificationOccurred(.warning)
        }
    }

    private func playToneSequence(_ segments: [(freqHz: Double, durationSec: Double, gain: Float)], label: String) {
        guard isRunning else { return }
        let sampleRate = toneFormat.sampleRate
        let totalFrames = segments.reduce(0) { $0 + Int(sampleRate * $1.durationSec) }
        guard totalFrames > 0,
              let buffer = AVAudioPCMBuffer(pcmFormat: toneFormat, frameCapacity: AVAudioFrameCount(totalFrames)),
              let channel = buffer.floatChannelData?[0]
        else { return }

        buffer.frameLength = AVAudioFrameCount(totalFrames)
        var offset = 0
        for seg in segments {
            let count = Int(sampleRate * seg.durationSec)
            let fadeFrames = min(220, count / 4)
            for i in 0..<count {
                var env: Float = 1.0
                if i < fadeFrames {
                    env = Float(i) / Float(max(1, fadeFrames))
                } else if i > count - fadeFrames {
                    env = Float(count - i) / Float(max(1, fadeFrames))
                }
                if seg.freqHz > 0 {
                    let phase = 2.0 * Double.pi * seg.freqHz * Double(i) / sampleRate
                    channel[offset + i] = Float(sin(phase)) * seg.gain * env
                } else {
                    channel[offset + i] = 0
                }
            }
            offset += count
        }

        if !playerNode.isPlaying {
            playerNode.play()
        }
        playerNode.scheduleBuffer(buffer, at: nil, options: [], completionHandler: nil)
        onAudioDiagnostic?("tone_played", label)
    }

    // MARK: - AVSpeechSynthesizerDelegate

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didStart utterance: AVSpeechUtterance) {
        onAudioDiagnostic?("speech_started", String(utterance.speechString.prefix(40)))
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        onAudioDiagnostic?("speech_finished", String(utterance.speechString.prefix(40)))
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        onAudioDiagnostic?("speech_cancelled", String(utterance.speechString.prefix(40)))
    }
}
