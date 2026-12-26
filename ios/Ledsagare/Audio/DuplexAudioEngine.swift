import AVFoundation
import Foundation
import UIKit

/// Native iOS full-duplex audio engine using Apple's hardware VoiceProcessingIO (AEC),
/// Taptic Engine haptics, and zero-network local Swedish speech alerts.
final class DuplexAudioEngine: NSObject {
    private let audioEngine = AVAudioEngine()
    private let speechSynthesizer = AVSpeechSynthesizer()
    private let stopHaptic = UIImpactFeedbackGenerator(style: .heavy)
    private let cautionHaptic = UINotificationFeedbackGenerator()

    private var isRunning = false
    private(set) var voiceProcessingEnabled = false

    var onMicLevel: ((Float) -> Void)?

    override init() {
        super.init()
        stopHaptic.prepare()
        cautionHaptic.prepare()
    }

    func start() throws {
        if isRunning { return }

        let session = AVAudioSession.sharedInstance()
        try session.setCategory(
            .playAndRecord,
            mode: .voiceChat,
            options: [.defaultToSpeaker, .allowBluetooth, .allowBluetoothA2DP]
        )
        try session.setPreferredSampleRate(16_000)
        try session.setPreferredIOBufferDuration(0.02)
        try session.setActive(true, options: [])

        let inputNode = audioEngine.inputNode
        do {
            try inputNode.setVoiceProcessingEnabled(true)
            voiceProcessingEnabled = true
        } catch {
            // Simulator or unsupported route fallback
            voiceProcessingEnabled = false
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
        isRunning = true
    }

    func stop() {
        speechSynthesizer.stopSpeaking(at: .immediate)
        if isRunning {
            audioEngine.inputNode.removeTap(onBus: 0)
            audioEngine.stop()
            isRunning = false
        }
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }

    /// Instant local Swedish voice feedback (100% offline).
    /// When urgent == true, immediately interrupts any ongoing utterance.
    func speakLocal(_ text: String, urgent: Bool) {
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            if urgent || self.speechSynthesizer.isSpeaking {
                self.speechSynthesizer.stopSpeaking(at: .immediate)
            }
            let utterance = AVSpeechUtterance(string: text)
            utterance.voice = AVSpeechSynthesisVoice(language: "sv-SE")
            utterance.rate = urgent ? 0.56 : 0.50
            utterance.pitchMultiplier = urgent ? 1.05 : 1.0
            utterance.volume = 1.0
            self.speechSynthesizer.speak(utterance)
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
}
