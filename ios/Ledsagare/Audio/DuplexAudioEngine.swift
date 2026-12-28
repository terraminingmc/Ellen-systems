import AVFoundation
import Foundation
import UIKit

/// Native iOS full-duplex audio engine using Apple's hardware VoiceProcessingIO (AEC) on BOTH input and output nodes,
/// AVAudioSession .videoChat mode (built for camera + loudspeaker), config/interruption auto-recovery,
/// PCM-rendered Swedish speech played inside AVAudioEngine, and an independent standalone speaker test.
final class DuplexAudioEngine: NSObject, AVSpeechSynthesizerDelegate {
    private let audioEngine = AVAudioEngine()
    private let tonePlayerNode = AVAudioPlayerNode()
    private let speechPlayerNode = AVAudioPlayerNode()
    private var standalonePlayer: AVAudioPlayer?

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
    private var observersInstalled = false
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
        installObserversIfNeeded()
    }

    deinit {
        NotificationCenter.default.removeObserver(self)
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

    /// Independent diagnostic chime + Swedish phrase using plain AVAudioPlayer (.playback),
    /// with ZERO VoiceProcessingIO and ZERO AVCaptureSession, to verify speaker hardware & VoiceOver coexistence.
    func playStandaloneSpeakerTest() {
        guard !isRunning else {
            playStartChime()
            speakLocal("Högtalartest under aktiv session.", urgent: true)
            return
        }

        let session = AVAudioSession.sharedInstance()
        do {
            try session.setCategory(.playback, mode: .default, options: [.mixWithOthers])
            try session.setActive(true, options: [])
        } catch {
            onAudioDiagnostic?("standalone_session_err", error.localizedDescription)
        }

        if let wavData = Self.makeWavData(segments: [(523.25, 0.14, 0.80), (659.25, 0.14, 0.85), (783.99, 0.22, 0.90)], sampleRate: 44_100) {
            do {
                let player = try AVAudioPlayer(data: wavData)
                player.volume = 1.0
                player.prepareToPlay()
                let started = player.play()
                standalonePlayer = player
                onAudioDiagnostic?("standalone_wav", "ok=\(started) \(currentAudioRouteDescription())")
            } catch {
                onAudioDiagnostic?("standalone_wav_err", error.localizedDescription)
            }
        }

        DispatchQueue.main.asyncAfter(deadline: .now() + 0.55) { [weak self] in
            guard let self, !self.isRunning else { return }
            self.directSynthesizer.stopSpeaking(at: .immediate)
            self.directSynthesizer.speak(self.makeSwedishUtterance(text: "Högtalartest utan kamera fungerar.", urgent: true))
        }
    }

    func start() throws {
        if isRunning { return }
        standalonePlayer?.stop()
        standalonePlayer = nil

        try configureAudioSession()
        try buildAndStartGraph()
        isRunning = true

        let hwInFormat = audioEngine.inputNode.outputFormat(forBus: 0)
        let session = AVAudioSession.sharedInstance()
        let routeDetail = "\(currentAudioRouteDescription()) inSR=\(Int(hwInFormat.sampleRate)) outSR=\(Int(renderFormat.sampleRate)) mode=\(session.mode.rawValue) eng=\(audioEngine.isRunning)"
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
        playToneSequence([(660, 0.12, 0.75), (0, 0.04, 0.0), (880, 0.16, 0.82)], label: "start_chime")
    }

    /// Plays an unmistakable sharp double-beep through AVAudioEngine for acute stop alerts.
    func playStopAlertTone() {
        playToneSequence([(1100, 0.10, 0.92), (0, 0.05, 0.0), (1100, 0.14, 0.95)], label: "stop_alert_tone")
    }

    /// Plays a short descending tone when stopping the session.
    func playShutdownChime() {
        playToneSequence([(660, 0.09, 0.65), (0, 0.03, 0.0), (440, 0.12, 0.65)], label: "shutdown_chime")
    }

    /// Instant local Swedish voice feedback (100% offline).
    func speakLocal(_ text: String, urgent: Bool, delaySeconds: TimeInterval = 0) {
        let execute: () -> Void = { [weak self] in
            guard let self else { return }

            var gen: UInt64 = 0
            self.speechQueue.sync {
                self.speechGeneration &+= 1
                gen = self.speechGeneration
            }

            if self.isRunning && !self.audioEngine.isRunning {
                self.recoverEngineIfNeeded(reason: "speakLocal_stopped")
            }

            if urgent || self.speechPlayerNode.isPlaying {
                self.speechPlayerNode.stop()
                if self.isRunning && self.audioEngine.isRunning {
                    self.speechPlayerNode.play()
                }
            }
            self.bufferSynthesizer.stopSpeaking(at: .immediate)
            self.directSynthesizer.stopSpeaking(at: .immediate)

            self.onAudioDiagnostic?("speech_queued", "urgent=\(urgent) eng=\(self.audioEngine.isRunning) text=\(text.prefix(36))")

            guard self.isRunning else {
                self.speakDirectFallback(text: text, urgent: urgent)
                return
            }

            let utterance = self.makeSwedishUtterance(text: text, urgent: urgent)
            let targetFmt = self.renderFormat
            var totalFramesScheduled: Int = 0
            var didReportStart = false
            var didFallback = false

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
                            self.onAudioDiagnostic?("speech_pcm_done", "frames=\(totalFramesScheduled) eng=\(self.audioEngine.isRunning)")
                        }
                        return
                    }

                    guard let converted = Self.convertToRenderFormat(pcm, targetFormat: targetFmt) else {
                        return
                    }

                    totalFramesScheduled += Int(converted.frameLength)
                    if !didReportStart {
                        didReportStart = true
                        self.onAudioDiagnostic?("speech_pcm_started", "srcSR=\(Int(pcm.format.sampleRate)) eng=\(self.audioEngine.isRunning) text=\(text.prefix(20))")
                    }

                    if !self.audioEngine.isRunning {
                        try? self.audioEngine.start()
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

    // MARK: - Private Graph & Session Management

    private func configureAudioSession() throws {
        let session = AVAudioSession.sharedInstance()
        // .videoChat is designed for simultaneous camera + loudspeaker two-way audio on iOS.
        try session.setCategory(
            .playAndRecord,
            mode: .videoChat,
            options: [.defaultToSpeaker, .allowBluetooth, .allowBluetoothA2DP, .mixWithOthers]
        )
        try session.setPreferredIOBufferDuration(0.02)
        try session.setActive(true, options: [])

        let usesEarpiece = session.currentRoute.outputs.contains { $0.portType == .builtInReceiver }
        if usesEarpiece {
            try? session.overrideOutputAudioPort(.speaker)
        }
    }

    private func buildAndStartGraph() throws {
        let inputNode = audioEngine.inputNode
        let outputNode = audioEngine.outputNode

        if !areNodesAttached {
            audioEngine.attach(tonePlayerNode)
            audioEngine.attach(speechPlayerNode)
            areNodesAttached = true
        } else {
            tonePlayerNode.stop()
            speechPlayerNode.stop()
            audioEngine.disconnectNodeOutput(tonePlayerNode)
            audioEngine.disconnectNodeOutput(speechPlayerNode)
        }

        // Apple requires enabling Voice Processing on BOTH inputNode and outputNode while stopped, BEFORE connecting!
        do {
            try inputNode.setVoiceProcessingEnabled(true)
            try outputNode.setVoiceProcessingEnabled(true)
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
            onAudioDiagnostic?("vpio_enable_err", error.localizedDescription)
        }

        let session = AVAudioSession.sharedInstance()
        let hwOutFormat = outputNode.outputFormat(forBus: 0)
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

        audioEngine.connect(tonePlayerNode, to: audioEngine.mainMixerNode, format: renderFormat)
        audioEngine.connect(speechPlayerNode, to: audioEngine.mainMixerNode, format: renderFormat)
        audioEngine.connect(audioEngine.mainMixerNode, to: outputNode, format: nil)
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
    }

    private func installObserversIfNeeded() {
        guard !observersInstalled else { return }
        observersInstalled = true
        let nc = NotificationCenter.default
        nc.addObserver(self, selector: #selector(handleEngineConfigChange(_:)), name: .AVAudioEngineConfigurationChange, object: audioEngine)
        nc.addObserver(self, selector: #selector(handleAudioInterruption(_:)), name: AVAudioSession.interruptionNotification, object: nil)
        nc.addObserver(self, selector: #selector(handleRouteChange(_:)), name: AVAudioSession.routeChangeNotification, object: nil)
    }

    @objc private func handleEngineConfigChange(_ notification: Notification) {
        onAudioDiagnostic?("audio_cfg_change", "running=\(isRunning) eng=\(audioEngine.isRunning)")
        guard isRunning else { return }
        DispatchQueue.main.async { [weak self] in
            self?.recoverEngineIfNeeded(reason: "cfg_change")
        }
    }

    @objc private func handleAudioInterruption(_ notification: Notification) {
        let typeRaw = notification.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt ?? 99
        onAudioDiagnostic?("audio_interruption", "type=\(typeRaw) eng=\(audioEngine.isRunning)")
        if typeRaw == AVAudioSession.InterruptionType.ended.rawValue, isRunning {
            DispatchQueue.main.async { [weak self] in
                self?.recoverEngineIfNeeded(reason: "interruption_ended")
            }
        }
    }

    @objc private func handleRouteChange(_ notification: Notification) {
        let reasonRaw = notification.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt ?? 99
        onAudioDiagnostic?("audio_route_change", "reason=\(reasonRaw) \(currentAudioRouteDescription())")
    }

    private func recoverEngineIfNeeded(reason: String) {
        guard isRunning else { return }
        do {
            try configureAudioSession()
            if !audioEngine.isRunning {
                try buildAndStartGraph()
            }
            onAudioDiagnostic?("audio_recovered", "reason=\(reason) eng=\(audioEngine.isRunning)")
        } catch {
            onAudioDiagnostic?("audio_recover_err", "\(reason): \(error.localizedDescription)")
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
        if !audioEngine.isRunning {
            recoverEngineIfNeeded(reason: "tone_stopped")
        }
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
        onAudioDiagnostic?("tone_played", "\(label) sr=\(Int(sampleRate)) eng=\(audioEngine.isRunning) pl=\(tonePlayerNode.isPlaying)")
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
                outStatus.pointee = .endOfStream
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

    /// Generates an uncompressed 16-bit mono PCM WAV in memory for standalone AVAudioPlayer testing.
    private static func makeWavData(segments: [(freqHz: Double, durationSec: Double, gain: Float)], sampleRate: Int) -> Data? {
        var samples: [Int16] = []
        for seg in segments {
            let count = Int(Double(sampleRate) * seg.durationSec)
            let fadeFrames = min(sampleRate / 200, count / 4)
            for i in 0..<count {
                var env: Float = 1.0
                if i < fadeFrames {
                    env = Float(i) / Float(max(1, fadeFrames))
                } else if i > count - fadeFrames {
                    env = Float(count - i) / Float(max(1, fadeFrames))
                }
                let val: Float = seg.freqHz > 0
                    ? Float(sin(2.0 * Double.pi * seg.freqHz * Double(i) / Double(sampleRate))) * seg.gain * env
                    : 0
                let clamped = max(-1.0, min(1.0, val))
                samples.append(Int16(clamped * 32767.0))
            }
        }
        guard !samples.isEmpty else { return nil }

        let dataSize = UInt32(samples.count * 2)
        let riffSize = UInt32(36) + dataSize
        var data = Data()
        data.append(contentsOf: "RIFF".utf8)
        var le = riffSize.littleEndian
        data.append(Data(bytes: &le, count: 4))
        data.append(contentsOf: "WAVE".utf8)
        data.append(contentsOf: "fmt ".utf8)
        var fmtSize = UInt32(16).littleEndian
        data.append(Data(bytes: &fmtSize, count: 4))
        var audioFmt = UInt16(1).littleEndian
        data.append(Data(bytes: &audioFmt, count: 2))
        var numCh = UInt16(1).littleEndian
        data.append(Data(bytes: &numCh, count: 2))
        var sr = UInt32(sampleRate).littleEndian
        data.append(Data(bytes: &sr, count: 4))
        var byteRate = UInt32(sampleRate * 2).littleEndian
        data.append(Data(bytes: &byteRate, count: 4))
        var blockAlign = UInt16(2).littleEndian
        data.append(Data(bytes: &blockAlign, count: 2))
        var bitsPerSample = UInt16(16).littleEndian
        data.append(Data(bytes: &bitsPerSample, count: 2))
        data.append(contentsOf: "data".utf8)
        var dSize = dataSize.littleEndian
        data.append(Data(bytes: &dSize, count: 4))
        samples.withUnsafeBytes { rawBuf in
            data.append(contentsOf: rawBuf)
        }
        return data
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
