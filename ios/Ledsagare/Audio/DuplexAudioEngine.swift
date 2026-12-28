import AVFoundation
import Foundation
import UIKit

/// Native iOS full-duplex audio engine using Apple's hardware VoiceProcessingIO (AEC),
/// native-rate AVAudioPlayerNode chimes & PCM-rendered Swedish speech (echo-cancelled and VoiceOver-safe),
/// plus Taptic Engine haptics and automatic direct-speech fallback.
final class DuplexAudioEngine: NSObject, AVSpeechSynthesizerDelegate {
    private let audioEngine = AVAudioEngine()
    private let tonePlayerNode = AVAudioPlayerNode()
    private let speechPlayerNode = AVAudioPlayerNode()

    /// Synthesizer used to render Swedish speech into PCM buffers played directly inside AVAudioEngine (AEC-aware).
    private let bufferSynthesizer = AVSpeechSynthesizer()
    /// Fallback synthesizer that does NOT hijack our AVAudioSession if write() yields zero frames.
    private let directSynthesizer = AVSpeechSynthesizer()

    private let speechQueue = DispatchQueue(label: "se.ledsagare.audio.speech")
    private let stopHaptic = UIImpactFeedbackGenerator(style: .heavy)
    private let startHaptic = UINotificationFeedbackGenerator()
    private let cautionHaptic = UINotificationFeedbackGenerator()

    private var renderFormat = AVAudioFormat(standardFormatWithSampleRate: 48_000, channels: 1)!
    private var isRunning = false
    private var areNodesAttached = false
    private var speechGeneration: UInt64 = 0
    private(set) var voiceProcessingEnabled = false

    var onMicLevel: ((Float) -> Void)?
    var onAudioDiagnostic: ((String, String) -> Void)?

    override init() {
        super.init()
        directSynthesizer.delegate = self
        directSynthesizer.usesApplicationAudioSession = false
        stopHaptic.prepare()
        startHaptic.prepare()
        cautionHaptic.prepare()
    }

    func currentAudioRouteDescription() -> String {
        let session = AVAudioSession.sharedInstance()
        let outputs = session.currentRoute.outputs
        let routeStr = outputs.isEmpty
            ? "Ingen utgång"
            : outputs.map { "\($0.portType.rawValue):\($0.portName)" }.joined(separator: ", ")
        let volPct = Int((session.outputVolume * 100.0).rounded())
        return "\(routeStr) vol=\(volPct)%"
    }

    func start() throws {
        if isRunning { return }

        let session = AVAudioSession.sharedInstance()
        try session.setCategory(
            .playAndRecord,
            mode: .voiceChat,
            options: [.defaultToSpeaker, .allowBluetooth, .allowBluetoothA2DP, .mixWithOthers]
        )
        // Do NOT force 16 kHz sample rate here; VoiceProcessingIO runs cleanly at native hardware rate (typically 48 kHz).
        try session.setPreferredIOBufferDuration(0.02)
        try session.setActive(true, options: [])

        // Force loudspeaker if iOS routed voiceChat to the quiet earpiece (keep Bluetooth/wired headphones intact).
        let usesEarpiece = session.currentRoute.outputs.contains { $0.portType == .builtInReceiver }
        if usesEarpiece {
            try? session.overrideOutputAudioPort(.speaker)
        }

        let inputNode = audioEngine.inputNode
        do {
            try inputNode.setVoiceProcessingEnabled(true)
            voiceProcessingEnabled = true
            if #available(iOS 17.0, *) {
                let ducking = AVAudioVoiceProcessingOtherAudioDuckingConfiguration(
                    enableAdvancedDucking: true,
                    duckingLevel: .min
                )
                inputNode.voiceProcessingOtherAudioDuckingConfiguration = ducking
            }
        } catch {
            voiceProcessingEnabled = false
        }

        let hwOutFormat = audioEngine.outputNode.outputFormat(forBus: 0)
        let hwInFormat = inputNode.outputFormat(forBus: 0)
        let targetSampleRate: Double
        if hwOutFormat.sampleRate >= 8_000 {
            targetSampleRate = hwOutFormat.sampleRate
        } else if session.sampleRate >= 8_000 {
            targetSampleRate = session.sampleRate
        } else {
            targetSampleRate = 48_000
        }

        guard let fmt = AVAudioFormat(standardFormatWithSampleRate: targetSampleRate, channels: 1) else {
            throw NSError(domain: "DuplexAudioEngine", code: -1, userInfo: [NSLocalizedDescriptionKey: "Kunde inte skapa ljudformat."])
        }
        renderFormat = fmt

        if !areNodesAttached {
            audioEngine.attach(tonePlayerNode)
            audioEngine.attach(speechPlayerNode)
            areNodesAttached = true
        } else {
            audioEngine.disconnectNodeOutput(tonePlayerNode)
            audioEngine.disconnectNodeOutput(speechPlayerNode)
        }

        // Connect both player nodes using the exact native VPIO sample rate so nothing is muted or resampled incorrectly.
        audioEngine.connect(tonePlayerNode, to: audioEngine.mainMixerNode, format: renderFormat)
        audioEngine.connect(speechPlayerNode, to: audioEngine.mainMixerNode, format: renderFormat)
        audioEngine.connect(audioEngine.mainMixerNode, to: audioEngine.outputNode, format: nil)
        audioEngine.mainMixerNode.outputVolume = 1.0
        tonePlayerNode.volume = 1.0
        speechPlayerNode.volume = 1.0

        inputNode.removeTap(onBus: 0)
        inputNode.installTap(onBus: 0, bufferSize: 1024, format: nil) { [weak self] buffer, _ in
            guard let self else { return }
            let frameCount = Int(buffer.frameLength)
            guard frameCount > 0 else { return }

            var rms: Float = 0
            if let floatData = buffer.floatChannelData?[0] {
                var sumSq: Float = 0
                for i in 0..<frameCount {
                    let s = floatData[i]
                    sumSq += s * s
                }
                rms = sqrt(sumSq / Float(frameCount))
            } else if let int16Data = buffer.int16ChannelData?[0] {
                var sumSq: Float = 0
                for i in 0..<frameCount {
                    let s = Float(int16Data[i]) / 32768.0
                    sumSq += s * s
                }
                rms = sqrt(sumSq / Float(frameCount))
            }
            self.onMicLevel?(rms)
        }

        audioEngine.prepare()
        try audioEngine.start()
        tonePlayerNode.play()
        speechPlayerNode.play()
        isRunning = true

        let routeDetail = "\(currentAudioRouteDescription()) inSR=\(Int(hwInFormat.sampleRate)) outSR=\(Int(targetSampleRate))"
        onAudioDiagnostic?("audio_route", routeDetail)
    }

    func stop() {
        speechQueue.sync {
            speechGeneration &+= 1
        }
        bufferSynthesizer.stopSpeaking(at: .immediate)
        directSynthesizer.stopSpeaking(at: .immediate)

        if isRunning {
            tonePlayerNode.stop()
            speechPlayerNode.stop()
            audioEngine.inputNode.removeTap(onBus: 0)
            audioEngine.stop()
            isRunning = false
        }
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }

    /// Plays a clear ascending 2-tone chime through AVAudioEngine (always audible + AEC-cancelled).
    func playStartChime() {
        playToneSequence([(660, 0.10, 0.65), (0, 0.03, 0.0), (880, 0.14, 0.72)], label: "start_chime")
    }

    /// Plays an unmistakable sharp double-beep through AVAudioEngine for acute stop alerts.
    func playStopAlertTone() {
        playToneSequence([(1100, 0.09, 0.88), (0, 0.05, 0.0), (1100, 0.12, 0.92)], label: "stop_alert_tone")
    }

    /// Plays a short descending tone when stopping the session.
    func playShutdownChime() {
        playToneSequence([(660, 0.09, 0.55), (0, 0.03, 0.0), (440, 0.12, 0.55)], label: "shutdown_chime")
    }

    /// Instant local Swedish voice feedback (100% offline).
    /// Primary path renders speech to PCM buffers played directly through AVAudioEngine (echo-cancelled + VoiceOver-safe).
    /// Automatic fallback uses directSynthesizer (usesApplicationAudioSession = false) if PCM synthesis produces zero frames.
    func speakLocal(_ text: String, urgent: Bool, delaySeconds: TimeInterval = 0) {
        let execute: () -> Void = { [weak self] in
            guard let self else { return }

            var gen: UInt64 = 0
            self.speechQueue.sync {
                self.speechGeneration &+= 1
                gen = self.speechGeneration
            }

            if urgent || self.speechPlayerNode.isPlaying {
                self.speechPlayerNode.stop()
                if self.isRunning {
                    self.speechPlayerNode.play()
                }
            }
            self.bufferSynthesizer.stopSpeaking(at: .immediate)
            self.directSynthesizer.stopSpeaking(at: .immediate)

            self.onAudioDiagnostic?("speech_queued", "urgent=\(urgent) text=\(text.prefix(40))")

            guard self.isRunning else {
                self.speakDirectFallback(text: text, urgent: urgent)
                return
            }

            let utterance = self.makeSwedishUtterance(text: text, urgent: urgent)
            let targetFmt = self.renderFormat
            var totalFramesScheduled: Int = 0
            var didReportStart = false
            var didFallback = false

            // Watchdog: if AVSpeechSynthesizer.write yields no PCM within 0.65s, fall back to direct playback.
            self.speechQueue.asyncAfter(deadline: .now() + 0.65) { [weak self] in
                guard let self, self.speechGeneration == gen, totalFramesScheduled == 0, !didFallback else { return }
                didFallback = true
                self.onAudioDiagnostic?("speech_fallback_direct", String(text.prefix(32)))
                DispatchQueue.main.async {
                    self.speakDirectFallback(text: text, urgent: urgent)
                }
            }

            self.bufferSynthesizer.write(utterance) { [weak self] buffer in
                guard let self else { return }
                self.speechQueue.async {
                    guard self.speechGeneration == gen, self.isRunning, !didFallback else { return }
                    guard let pcm = buffer as? AVAudioPCMBuffer else { return }

                    if pcm.frameLength == 0 {
                        if totalFramesScheduled > 0 {
                            self.onAudioDiagnostic?("speech_pcm_done", "frames=\(totalFramesScheduled) text=\(text.prefix(24))")
                        }
                        return
                    }

                    guard let converted = Self.convertToRenderFormat(pcm, targetFormat: targetFmt) else {
                        return
                    }

                    totalFramesScheduled += Int(converted.frameLength)
                    if !didReportStart {
                        didReportStart = true
                        self.onAudioDiagnostic?("speech_pcm_started", "srcSR=\(Int(pcm.format.sampleRate)) ch=\(pcm.format.channelCount) text=\(text.prefix(24))")
                    }

                    if !self.speechPlayerNode.isPlaying {
                        self.speechPlayerNode.play()
                    }
                    self.speechPlayerNode.scheduleBuffer(converted, at: nil, options: [], completionHandler: nil)
                }
            }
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

    private func makeSwedishUtterance(text: String, urgent: Bool) -> AVSpeechUtterance {
        let utterance = AVSpeechUtterance(string: text)
        utterance.voice = AVSpeechSynthesisVoice(language: "sv-SE")
        utterance.rate = urgent ? 0.54 : 0.49
        utterance.pitchMultiplier = urgent ? 1.04 : 1.0
        utterance.volume = 1.0
        return utterance
    }

    private func speakDirectFallback(text: String, urgent: Bool) {
        let utterance = makeSwedishUtterance(text: text, urgent: urgent)
        directSynthesizer.speak(utterance)
    }

    private func playToneSequence(_ segments: [(freqHz: Double, durationSec: Double, gain: Float)], label: String) {
        guard isRunning else { return }
        let sampleRate = renderFormat.sampleRate
        let totalFrames = segments.reduce(0) { $0 + Int(sampleRate * $1.durationSec) }
        guard totalFrames > 0,
              let buffer = AVAudioPCMBuffer(pcmFormat: renderFormat, frameCapacity: AVAudioFrameCount(totalFrames)),
              let channel = buffer.floatChannelData?[0]
        else { return }

        buffer.frameLength = AVAudioFrameCount(totalFrames)
        var offset = 0
        for seg in segments {
            let count = Int(sampleRate * seg.durationSec)
            let fadeFrames = min(Int(sampleRate * 0.005), count / 4)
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

        if !tonePlayerNode.isPlaying {
            tonePlayerNode.play()
        }
        tonePlayerNode.scheduleBuffer(buffer, at: nil, options: [], completionHandler: nil)
        onAudioDiagnostic?("tone_played", "\(label) sr=\(Int(sampleRate))")
    }

    private static func convertToRenderFormat(_ source: AVAudioPCMBuffer, targetFormat: AVAudioFormat) -> AVAudioPCMBuffer? {
        if source.format == targetFormat {
            return source
        }
        guard let converter = AVAudioConverter(from: source.format, to: targetFormat) else {
            return nil
        }
        let ratio = targetFormat.sampleRate / max(1.0, source.format.sampleRate)
        let capacity = AVAudioFrameCount(ceil(Double(source.frameLength) * ratio)) + 64
        guard let output = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: capacity) else {
            return nil
        }

        var didProvide = false
        var convError: NSError?
        let status = converter.convert(to: output, error: &convError) { _, outStatus in
            if didProvide {
                outStatus.pointee = .noDataNow
                return nil
            }
            didProvide = true
            outStatus.pointee = .haveData
            return source
        }
        if status == .error || output.frameLength == 0 {
            return nil
        }
        return output
    }

    // MARK: - AVSpeechSynthesizerDelegate (fallback path)

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didStart utterance: AVSpeechUtterance) {
        onAudioDiagnostic?("speech_direct_started", String(utterance.speechString.prefix(36)))
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        onAudioDiagnostic?("speech_direct_finished", String(utterance.speechString.prefix(36)))
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        onAudioDiagnostic?("speech_direct_cancelled", String(utterance.speechString.prefix(36)))
    }
}
