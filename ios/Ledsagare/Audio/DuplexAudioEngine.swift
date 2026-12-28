import AVFoundation
import Foundation
import QuartzCore
import UIKit

/// Native iOS full-duplex audio engine using Apple's hardware VoiceProcessingIO (AEC) on BOTH input and output nodes,
/// AVAudioSession .videoChat mode (built for camera + loudspeaker), config/interruption auto-recovery,
/// synchronous PCM extraction + linear resampling from AVSpeechSynthesizer.write() into AVAudioEngine,
/// loudness peak verification, and automatic fallback to direct synthesizer / VoiceOver if PCM is silent.
final class DuplexAudioEngine: NSObject, AVSpeechSynthesizerDelegate {
    private let audioEngine = AVAudioEngine()
    private let tonePlayerNode = AVAudioPlayerNode()
    private let speechPlayerNode = AVAudioPlayerNode()
    private let cloudPlayerNode = AVAudioPlayerNode()
    private var standalonePlayer: AVAudioPlayer?
    private var standaloneSpeechPlayer: AVAudioPlayer?

    /// Synthesizer used to render Swedish speech into PCM buffers played directly inside AVAudioEngine (AEC-aware).
    private var bufferSynthesizer = AVSpeechSynthesizer()
    /// Fallback synthesizer sharing our active loudspeaker AVAudioSession (ignores hardware silent switch).
    private let directSynthesizer = AVSpeechSynthesizer()

    private let speechQueue = DispatchQueue(label: "se.ledsagare.audio.speech")
    private let cloudStateLock = NSLock()
    private let stopHaptic = UIImpactFeedbackGenerator(style: .heavy)
    private let startHaptic = UINotificationFeedbackGenerator()
    private let cautionHaptic = UINotificationFeedbackGenerator()

    private var renderFormat = AVAudioFormat(standardFormatWithSampleRate: 48_000, channels: 1)!
    private var isRunning = false
    private var areNodesAttached = false
    private var observersInstalled = false
    private var speechGeneration: UInt64 = 0
    private var cloudPreemptGeneration: UInt64 = 0
    private var cloudScheduledEndTime: Double = 0
    private var lastUrgentSpeechTime: Double = 0
    private var directDidStartCurrent = false
    private(set) var voiceProcessingEnabled = false

    // 16 kHz Int16 mono mic streaming resampler state (owned exclusively by inputNode tap thread)
    private var micResampleAccum: [Int16] = []
    private var micResamplePhase: Double = 0

    var onMicLevel: ((Float) -> Void)?
    /// Emits ~100 ms chunks of 16 kHz signed 16-bit LE mono PCM + chunk RMS for Gemini Live voice input.
    var onMicPcm16kChunk: ((Data, Float) -> Void)?
    var onAudioDiagnostic: ((String, String) -> Void)?

    override init() {
        super.init()
        directSynthesizer.delegate = self
        // Share our active .playAndRecord / .playback session so speech plays through loudspeaker
        // and is NEVER muted by the physical Ring/Silent switch on iPhone 13 mini.
        directSynthesizer.usesApplicationAudioSession = true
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

        if let wavData = Self.makeToneWavData(segments: [(523.25, 0.14, 0.80), (659.25, 0.14, 0.85), (783.99, 0.22, 0.90)], sampleRate: 44_100) {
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

        // Synthesize Swedish voice synchronously to WAV and play on the exact same AVAudioPlayer path as the chime.
        let phrase = "Högtalartest utan kamera fungerar."
        let (utterance, voiceLabel) = makeSwedishUtterance(text: phrase, urgent: true)
        var collectedSamples: [Float] = []
        var srcSampleRate: Int = 22_050
        var maxPeak: Float = 0
        var didComplete = false

        if bufferSynthesizer.isSpeaking {
            bufferSynthesizer.stopSpeaking(at: .immediate)
            bufferSynthesizer = AVSpeechSynthesizer()
        }
        if directSynthesizer.isSpeaking {
            directSynthesizer.stopSpeaking(at: .immediate)
        }

        DispatchQueue.main.asyncAfter(deadline: .now() + 0.55) { [weak self] in
            guard let self, !self.isRunning else { return }
            self.bufferSynthesizer.write(utterance) { [weak self] buffer in
                guard let self, let pcm = buffer as? AVAudioPCMBuffer else { return }
                if pcm.frameLength == 0 {
                    self.speechQueue.async {
                        guard !didComplete else { return }
                        didComplete = true
                        let samplesSnapshot = collectedSamples
                        let srSnapshot = srcSampleRate
                        let pkSnapshot = maxPeak
                        DispatchQueue.main.async {
                            guard !self.isRunning else { return }
                            if pkSnapshot >= 0.002,
                               let wav = Self.makePcmWavData(samples: samplesSnapshot, sampleRate: srSnapshot, gain: 1.65) {
                                do {
                                    let sp = try AVAudioPlayer(data: wav)
                                    sp.volume = 1.0
                                    sp.prepareToPlay()
                                    let ok = sp.play()
                                    self.standaloneSpeechPlayer = sp
                                    self.onAudioDiagnostic?("standalone_voice_wav", "ok=\(ok) pk=\(String(format: "%.3f", pkSnapshot)) v=\(voiceLabel)")
                                    return
                                } catch {
                                    self.onAudioDiagnostic?("standalone_voice_err", error.localizedDescription)
                                }
                            }
                            self.onAudioDiagnostic?("standalone_voice_fallback", "pk=\(String(format: "%.4f", pkSnapshot)) v=\(voiceLabel)")
                            self.speakDirectFallback(text: phrase, urgent: true)
                        }
                    }
                    return
                }

                // Extract synchronously inside callback before Apple reuses buffer memory
                let extracted = Self.extractMonoFloatSamplesSynchronously(from: pcm)
                let chunkSR = max(8_000, Int(pcm.format.sampleRate.rounded()))
                self.speechQueue.async {
                    guard !didComplete, !extracted.samples.isEmpty else { return }
                    srcSampleRate = chunkSR
                    maxPeak = max(maxPeak, extracted.peak)
                    collectedSamples.append(contentsOf: extracted.samples)
                }
            }

            // Guard if write() never returns chunks within 1.5s
            self.speechQueue.asyncAfter(deadline: .now() + 1.5) { [weak self] in
                guard let self, !didComplete else { return }
                didComplete = true
                DispatchQueue.main.async {
                    guard !self.isRunning else { return }
                    self.onAudioDiagnostic?("standalone_voice_timeout", "v=\(voiceLabel)")
                    self.speakDirectFallback(text: phrase, urgent: true)
                }
            }
        }
    }

    func start() throws {
        if isRunning { return }
        standalonePlayer?.stop()
        standalonePlayer = nil
        standaloneSpeechPlayer?.stop()
        standaloneSpeechPlayer = nil

        try configureAudioSession()
        try buildAndStartGraph()
        isRunning = true

        let hwInFormat = audioEngine.inputNode.outputFormat(forBus: 0)
        let session = AVAudioSession.sharedInstance()
        let (_, voiceLabel) = selectBestSwedishVoice()
        let routeDetail = "\(currentAudioRouteDescription()) inSR=\(Int(hwInFormat.sampleRate)) outSR=\(Int(renderFormat.sampleRate)) mode=\(session.mode.rawValue) eng=\(audioEngine.isRunning) v=\(voiceLabel)"
        onAudioDiagnostic?("audio_route", routeDetail)
    }

    func stop() {
        preemptCloudAudioImmediately()
        speechQueue.sync {
            speechGeneration &+= 1
            lastUrgentSpeechTime = 0
        }
        bufferSynthesizer.stopSpeaking(at: .immediate)
        directSynthesizer.stopSpeaking(at: .immediate)

        if isRunning {
            tonePlayerNode.stop()
            speechPlayerNode.stop()
            cloudPlayerNode.stop()
            audioEngine.inputNode.removeTap(onBus: 0)
            audioEngine.stop()
            isRunning = false
        }
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }

    /// True while Gemini Live cloud voice audio is currently playing or draining (for echo tail protection).
    var isCloudAudioPlaying: Bool {
        cloudStateLock.lock()
        defer { cloudStateLock.unlock() }
        return CACurrentMediaTime() < cloudScheduledEndTime
    }

    /// Hard <1 ms preemption of Layer 1 (Gemini Live) cloud audio.
    /// Guarantees local Layer 2/3 stop & caution alerts ALWAYS silence Gemini instantly with zero resume.
    func preemptCloudAudioImmediately() {
        cloudStateLock.lock()
        cloudPreemptGeneration &+= 1
        cloudScheduledEndTime = 0
        if isRunning {
            cloudPlayerNode.stop()
            if audioEngine.isRunning {
                cloudPlayerNode.play()
            }
        }
        cloudStateLock.unlock()
    }

    /// Plays incoming 24 kHz signed 16-bit LE mono PCM from Gemini Live inside our hardware-AEC AVAudioEngine.
    func playCloudPcm24k(_ pcmData: Data) {
        guard isRunning, pcmData.count >= 2 else { return }

        cloudStateLock.lock()
        let gen = cloudPreemptGeneration
        cloudStateLock.unlock()

        if !audioEngine.isRunning {
            DispatchQueue.main.async { [weak self] in
                self?.recoverEngineIfNeeded(reason: "cloud_pcm_stopped")
            }
            return
        }

        let targetFmt = renderFormat
        guard let buffer = Self.convertInt16Pcm24kToRenderFormat(pcmData, targetFormat: targetFmt, gain: 1.15) else {
            return
        }
        let durationSec = Double(buffer.frameLength) / max(8_000.0, targetFmt.sampleRate)

        cloudStateLock.lock()
        defer { cloudStateLock.unlock() }
        guard gen == cloudPreemptGeneration, isRunning, audioEngine.isRunning else {
            return
        }
        let now = CACurrentMediaTime()
        cloudScheduledEndTime = max(now, cloudScheduledEndTime) + durationSec

        if !cloudPlayerNode.isPlaying {
            cloudPlayerNode.play()
        }
        cloudPlayerNode.scheduleBuffer(buffer, at: nil, options: [], completionHandler: nil)
    }

    /// Plays a clear ascending 2-tone chime through AVAudioEngine (always audible + AEC-cancelled).
    func playStartChime() {
        playToneSequence([(660, 0.12, 0.75), (0, 0.04, 0.0), (880, 0.16, 0.82)], label: "start_chime")
    }

    /// Plays an unmistakable sharp double-beep through AVAudioEngine for acute stop alerts.
    func playStopAlertTone() {
        preemptCloudAudioImmediately()
        playToneSequence([(1100, 0.10, 0.92), (0, 0.05, 0.0), (1100, 0.14, 0.95)], label: "stop_alert_tone")
    }

    /// Plays a short descending tone when stopping the session.
    func playShutdownChime() {
        preemptCloudAudioImmediately()
        playToneSequence([(660, 0.09, 0.65), (0, 0.03, 0.0), (440, 0.12, 0.65)], label: "shutdown_chime")
    }

    /// Instant local Swedish voice feedback (100% offline).
    /// Synchronously extracts & resamples PCM inside AVSpeechSynthesizer.write() so Apple's temporary buffer
    /// is never read after reuse, logs real peak loudness, and falls back cleanly if PCM is silent.
    func speakLocal(_ text: String, urgent: Bool, delaySeconds: TimeInterval = 0) {
        if urgent {
            preemptCloudAudioImmediately()
        }
        let execute: () -> Void = { [weak self] in
            guard let self else { return }

            var gen: UInt64 = 0
            var blockedByRecentUrgent = false
            self.speechQueue.sync {
                let now = CACurrentMediaTime()
                // Strict safety invariant: non-urgent speech may NEVER cut off a recent urgent "Stanna!" alert
                if !urgent && (now - self.lastUrgentSpeechTime) < 1.5 {
                    blockedByRecentUrgent = true
                    return
                }
                if urgent {
                    self.lastUrgentSpeechTime = now
                }
                self.speechGeneration &+= 1
                gen = self.speechGeneration
                if self.isRunning && (urgent || self.speechPlayerNode.isPlaying) {
                    self.speechPlayerNode.stop()
                    if self.audioEngine.isRunning {
                        self.speechPlayerNode.play()
                    }
                }
            }
            if blockedByRecentUrgent { return }

            if self.isRunning && !self.audioEngine.isRunning {
                self.recoverEngineIfNeeded(reason: "speakLocal_stopped")
            }

            if self.bufferSynthesizer.isSpeaking {
                self.bufferSynthesizer.stopSpeaking(at: .immediate)
                self.bufferSynthesizer = AVSpeechSynthesizer()
            }
            if self.directSynthesizer.isSpeaking {
                self.directSynthesizer.stopSpeaking(at: .immediate)
            }

            let (utterance, voiceLabel) = self.makeSwedishUtterance(text: text, urgent: urgent)
            self.onAudioDiagnostic?("speech_queued", "urg=\(urgent) eng=\(self.audioEngine.isRunning) v=\(voiceLabel) txt=\(text.prefix(24))")

            guard self.isRunning else {
                self.speakDirectFallback(text: text, urgent: urgent)
                return
            }

            let targetFmt = self.renderFormat
            let timeoutSec: TimeInterval = urgent ? 0.85 : 1.35

            // State protected by speechQueue
            var totalFramesScheduled: Int = 0
            var maxSrcPeak: Float = 0
            var maxOutPeak: Float = 0
            var didReportStart = false
            var didFallback = false

            self.speechQueue.asyncAfter(deadline: .now() + timeoutSec) { [weak self] in
                guard let self, self.speechGeneration == gen, totalFramesScheduled == 0, !didFallback else { return }
                didFallback = true
                self.onAudioDiagnostic?("speech_fallback_timeout", "v=\(voiceLabel) txt=\(text.prefix(24))")
                DispatchQueue.main.async {
                    self.speakDirectFallback(text: text, urgent: urgent)
                }
            }

            self.bufferSynthesizer.write(utterance) { [weak self] buffer in
                guard let self else { return }
                guard let pcm = buffer as? AVAudioPCMBuffer else { return }

                // CRITICAL: Read & resample samples SYNCHRONOUSLY right here inside the write() callback
                // BEFORE returning, because AVSpeechSynthesizer reuses/clears `buffer` immediately after return!
                if pcm.frameLength == 0 {
                    self.speechQueue.async {
                        guard self.speechGeneration == gen, self.isRunning, !didFallback else { return }
                        self.onAudioDiagnostic?(
                            "speech_pcm_done",
                            "fr=\(totalFramesScheduled) sPk=\(String(format: "%.3f", maxSrcPeak)) oPk=\(String(format: "%.3f", maxOutPeak)) eng=\(self.audioEngine.isRunning) pl=\(self.speechPlayerNode.isPlaying)"
                        )
                        if totalFramesScheduled == 0 || maxSrcPeak < 0.002 {
                            didFallback = true
                            self.onAudioDiagnostic?("speech_pcm_silent", "sPk=\(String(format: "%.4f", maxSrcPeak)) v=\(voiceLabel)")
                            DispatchQueue.main.async {
                                self.speakDirectFallback(text: text, urgent: urgent)
                            }
                        }
                    }
                    return
                }

                let resampled = Self.convertSynchronouslyToRenderFormat(pcm, targetFormat: targetFmt, gain: 1.65)
                let srcSR = Int(pcm.format.sampleRate.rounded())

                self.speechQueue.async {
                    guard self.speechGeneration == gen, self.isRunning, !didFallback else { return }
                    guard let resampled else { return }

                    totalFramesScheduled += Int(resampled.buffer.frameLength)
                    maxSrcPeak = max(maxSrcPeak, resampled.srcPeak)
                    maxOutPeak = max(maxOutPeak, resampled.outPeak)

                    if !didReportStart {
                        didReportStart = true
                        self.onAudioDiagnostic?(
                            "speech_pcm_started",
                            "sr=\(srcSR) fmt=\(resampled.fmtTag) sPk=\(String(format: "%.3f", resampled.srcPeak)) oPk=\(String(format: "%.3f", resampled.outPeak)) eng=\(self.audioEngine.isRunning)"
                        )
                    }

                    guard resampled.buffer.format == self.renderFormat else { return }
                    if !self.audioEngine.isRunning {
                        try? self.audioEngine.start()
                    }
                    if !self.speechPlayerNode.isPlaying {
                        self.speechPlayerNode.play()
                    }
                    self.speechPlayerNode.scheduleBuffer(resampled.buffer, at: nil, options: [], completionHandler: nil)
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
            audioEngine.attach(cloudPlayerNode)
            areNodesAttached = true
        } else {
            tonePlayerNode.stop()
            speechPlayerNode.stop()
            cloudPlayerNode.stop()
            audioEngine.disconnectNodeOutput(tonePlayerNode)
            audioEngine.disconnectNodeOutput(speechPlayerNode)
            audioEngine.disconnectNodeOutput(cloudPlayerNode)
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
        audioEngine.connect(cloudPlayerNode, to: audioEngine.mainMixerNode, format: renderFormat)
        audioEngine.connect(audioEngine.mainMixerNode, to: outputNode, format: nil)
        audioEngine.mainMixerNode.outputVolume = 1.0
        tonePlayerNode.volume = 1.0
        speechPlayerNode.volume = 1.0
        cloudPlayerNode.volume = 1.0

        micResampleAccum.removeAll(keepingCapacity: true)
        micResamplePhase = 0

        inputNode.removeTap(onBus: 0)
        inputNode.installTap(onBus: 0, bufferSize: 1024, format: nil) { [weak self] buffer, _ in
            guard let self else { return }
            let frameCount = Int(buffer.frameLength)
            guard frameCount > 0 else { return }

            let srcSR = max(8_000.0, buffer.format.sampleRate)
            let step = srcSR / 16_000.0
            var rms: Float = 0

            if let floatData = buffer.floatChannelData?[0] {
                var sumSq: Float = 0
                for i in 0..<frameCount {
                    let s = floatData[i]
                    sumSq += s * s
                }
                rms = sqrt(sumSq / Float(frameCount))

                if self.onMicPcm16kChunk != nil {
                    var pos = self.micResamplePhase
                    let maxIdx = frameCount - 1
                    while pos < Double(frameCount) {
                        let idx0 = min(maxIdx, Int(pos))
                        let idx1 = min(maxIdx, idx0 + 1)
                        let frac = Float(pos - Double(idx0))
                        let interp = floatData[idx0] + (floatData[idx1] - floatData[idx0]) * frac
                        let clamped = max(-0.98, min(0.98, interp))
                        self.micResampleAccum.append(Int16(clamped * 32767.0))
                        pos += step
                    }
                    self.micResamplePhase = pos - Double(frameCount)
                }
            } else if let int16Data = buffer.int16ChannelData?[0] {
                var sumSq: Float = 0
                for i in 0..<frameCount {
                    let s = Float(int16Data[i]) / 32768.0
                    sumSq += s * s
                }
                rms = sqrt(sumSq / Float(frameCount))

                if self.onMicPcm16kChunk != nil {
                    var pos = self.micResamplePhase
                    let maxIdx = frameCount - 1
                    while pos < Double(frameCount) {
                        let idx0 = min(maxIdx, Int(pos))
                        self.micResampleAccum.append(int16Data[idx0])
                        pos += step
                    }
                    self.micResamplePhase = pos - Double(frameCount)
                }
            }

            self.onMicLevel?(rms)

            // Emit ~100 ms chunks (1,600 samples = 3,200 bytes) of 16 kHz Int16 LE mono PCM
            if let chunkHandler = self.onMicPcm16kChunk, self.micResampleAccum.count >= 1600 {
                let emitSamples = Array(self.micResampleAccum.prefix(1600))
                self.micResampleAccum.removeFirst(1600)
                let pcmData = emitSamples.withUnsafeBytes { Data($0) }
                chunkHandler(pcmData, rms)
            }
        }

        audioEngine.prepare()
        try audioEngine.start()
        tonePlayerNode.play()
        speechPlayerNode.play()
        cloudPlayerNode.play()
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
            } else {
                if !tonePlayerNode.isPlaying { tonePlayerNode.play() }
                if !speechPlayerNode.isPlaying { speechPlayerNode.play() }
                if !cloudPlayerNode.isPlaying { cloudPlayerNode.play() }
            }
            onAudioDiagnostic?("audio_recovered", "reason=\(reason) eng=\(audioEngine.isRunning)")
        } catch {
            onAudioDiagnostic?("audio_recover_err", "\(reason): \(error.localizedDescription)")
        }
    }

    /// Selects a guaranteed local Swedish voice (prefers bundled compact/default sv-SE such as Alva).
    private func selectBestSwedishVoice() -> (voice: AVSpeechSynthesisVoice?, label: String) {
        let allSv = AVSpeechSynthesisVoice.speechVoices().filter {
            $0.language.lowercased().hasPrefix("sv")
        }
        let chosen =
            allSv.first(where: { $0.language.lowercased() == "sv-se" && $0.quality == .default })
            ?? allSv.first(where: { $0.language.lowercased() == "sv-se" })
            ?? allSv.first
            ?? AVSpeechSynthesisVoice(language: "sv-SE")

        if let chosen {
            return (chosen, "\(chosen.name)(q\(chosen.quality.rawValue),n\(allSv.count))")
        }
        return (nil, "nil(n\(allSv.count))")
    }

    private func makeSwedishUtterance(text: String, urgent: Bool) -> (AVSpeechUtterance, String) {
        let utterance = AVSpeechUtterance(string: text)
        let (voice, label) = selectBestSwedishVoice()
        utterance.voice = voice
        utterance.rate = urgent ? 0.54 : 0.49
        utterance.pitchMultiplier = urgent ? 1.04 : 1.0
        utterance.volume = 1.0
        utterance.prefersAssistiveTechnologySettings = false
        return (utterance, label)
    }

    private func speakDirectFallback(text: String, urgent: Bool) {
        let (utterance, _) = makeSwedishUtterance(text: text, urgent: urgent)
        directDidStartCurrent = false
        if directSynthesizer.isSpeaking {
            directSynthesizer.stopSpeaking(at: .immediate)
        }
        directSynthesizer.speak(utterance)

        // Last-resort VoiceOver safety announcement ONLY if directSynthesizer also fails to start within 0.6s
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.6) { [weak self] in
            guard let self, !self.directDidStartCurrent, UIAccessibility.isVoiceOverRunning else { return }
            self.onAudioDiagnostic?("speech_vo_fallback", String(text.prefix(24)))
            let attr = NSAttributedString(
                string: text,
                attributes: [.accessibilitySpeechQueueAnnouncement: false]
            )
            UIAccessibility.post(notification: .announcement, argument: attr)
        }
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

    // MARK: - Synchronous PCM Extraction & Resampling (Zero Buffer-Reuse Races)

    private struct ExtractedMonoSamples {
        let samples: [Float]
        let peak: Float
        let fmtTag: String
    }

    private static func extractMonoFloatSamplesSynchronously(from source: AVAudioPCMBuffer) -> ExtractedMonoSamples {
        let frameCount = Int(source.frameLength)
        guard frameCount > 0 else {
            return ExtractedMonoSamples(samples: [], peak: 0, fmtTag: "empty")
        }
        let stride = source.format.isInterleaved ? max(1, Int(source.format.channelCount)) : 1
        var samples = [Float](repeating: 0, count: frameCount)
        var peak: Float = 0

        if let fData = source.floatChannelData?[0] {
            for i in 0..<frameCount {
                let v = fData[i * stride]
                samples[i] = v
                let a = abs(v)
                if a > peak { peak = a }
            }
            return ExtractedMonoSamples(samples: samples, peak: peak, fmtTag: "f32")
        }

        if let i16Data = source.int16ChannelData?[0] {
            for i in 0..<frameCount {
                let v = Float(i16Data[i * stride]) / 32768.0
                samples[i] = v
                let a = abs(v)
                if a > peak { peak = a }
            }
            return ExtractedMonoSamples(samples: samples, peak: peak, fmtTag: "i16")
        }

        if let i32Data = source.int32ChannelData?[0] {
            for i in 0..<frameCount {
                let v = Float(i32Data[i * stride]) / 2147483648.0
                samples[i] = v
                let a = abs(v)
                if a > peak { peak = a }
            }
            return ExtractedMonoSamples(samples: samples, peak: peak, fmtTag: "i32")
        }

        // Exotic format (e.g. Float16): synchronous AVAudioConverter fallback inside callback
        if let floatFmt = AVAudioFormat(standardFormatWithSampleRate: source.format.sampleRate, channels: 1),
           let converter = AVAudioConverter(from: source.format, to: floatFmt),
           let converted = AVAudioPCMBuffer(pcmFormat: floatFmt, frameCapacity: source.frameLength + 32) {
            var provided = false
            var convErr: NSError?
            let status = converter.convert(to: converted, error: &convErr) { _, outStatus in
                if provided {
                    outStatus.pointee = .endOfStream
                    return nil
                }
                provided = true
                outStatus.pointee = .haveData
                return source
            }
            if status != .error, let fData = converted.floatChannelData?[0] {
                let n = Int(converted.frameLength)
                var convSamples = [Float](repeating: 0, count: n)
                for i in 0..<n {
                    let v = fData[i]
                    convSamples[i] = v
                    let a = abs(v)
                    if a > peak { peak = a }
                }
                return ExtractedMonoSamples(samples: convSamples, peak: peak, fmtTag: "conv")
            }
        }

        return ExtractedMonoSamples(samples: [], peak: 0, fmtTag: "unk\(source.format.commonFormat.rawValue)")
    }

    private struct ResampledBufferResult {
        let buffer: AVAudioPCMBuffer
        let srcPeak: Float
        let outPeak: Float
        let fmtTag: String
    }

    private static func convertSynchronouslyToRenderFormat(
        _ source: AVAudioPCMBuffer,
        targetFormat: AVAudioFormat,
        gain: Float
    ) -> ResampledBufferResult? {
        let extracted = extractMonoFloatSamplesSynchronously(from: source)
        let inCount = extracted.samples.count
        guard inCount > 0 else { return nil }

        let srcSR = max(8_000.0, source.format.sampleRate)
        let dstSR = max(8_000.0, targetFormat.sampleRate)
        let ratio = dstSR / srcSR
        let outCount = max(1, Int((Double(inCount) * ratio).rounded()))

        guard let outBuf = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: AVAudioFrameCount(outCount)),
              let dst = outBuf.floatChannelData?[0]
        else { return nil }

        outBuf.frameLength = AVAudioFrameCount(outCount)
        let src = extracted.samples
        var outPeak: Float = 0

        if abs(dstSR - srcSR) < 1.0 {
            let n = min(inCount, outCount)
            for i in 0..<n {
                let v = max(-0.95, min(0.95, src[i] * gain))
                dst[i] = v
                let a = abs(v)
                if a > outPeak { outPeak = a }
            }
        } else {
            let step = srcSR / dstSR
            let maxIdx = inCount - 1
            for i in 0..<outCount {
                let pos = Double(i) * step
                let idx0 = min(maxIdx, Int(pos))
                let idx1 = min(maxIdx, idx0 + 1)
                let frac = Float(pos - Double(idx0))
                let interp = src[idx0] + (src[idx1] - src[idx0]) * frac
                let v = max(-0.95, min(0.95, interp * gain))
                dst[i] = v
                let a = abs(v)
                if a > outPeak { outPeak = a }
            }
        }

        return ResampledBufferResult(
            buffer: outBuf,
            srcPeak: extracted.peak,
            outPeak: outPeak,
            fmtTag: extracted.fmtTag
        )
    }

    /// Converts incoming 24 kHz signed 16-bit LE mono PCM from Gemini Live directly into an AVAudioPCMBuffer
    /// matching our active AVAudioEngine renderFormat (typically 48 kHz mono Float32).
    private static func convertInt16Pcm24kToRenderFormat(
        _ pcmData: Data,
        targetFormat: AVAudioFormat,
        gain: Float
    ) -> AVAudioPCMBuffer? {
        let inCount = pcmData.count / 2
        guard inCount > 0 else { return nil }

        let srcSR: Double = 24_000.0
        let dstSR = max(8_000.0, targetFormat.sampleRate)
        let outCount = max(1, Int((Double(inCount) * (dstSR / srcSR)).rounded()))

        guard let outBuf = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: AVAudioFrameCount(outCount)),
              let dst = outBuf.floatChannelData?[0]
        else { return nil }

        outBuf.frameLength = AVAudioFrameCount(outCount)

        pcmData.withUnsafeBytes { rawBuf in
            guard rawBuf.count >= inCount * 2 else { return }
            let step = srcSR / dstSR
            let maxIdx = inCount - 1
            for i in 0..<outCount {
                let pos = Double(i) * step
                let idx0 = min(maxIdx, Int(pos))
                let idx1 = min(maxIdx, idx0 + 1)
                let frac = Float(pos - Double(idx0))

                let lo0 = rawBuf[idx0 * 2]
                let hi0 = rawBuf[idx0 * 2 + 1]
                let s0 = Float(Int16(bitPattern: UInt16(lo0) | (UInt16(hi0) << 8))) / 32768.0

                let lo1 = rawBuf[idx1 * 2]
                let hi1 = rawBuf[idx1 * 2 + 1]
                let s1 = Float(Int16(bitPattern: UInt16(lo1) | (UInt16(hi1) << 8))) / 32768.0

                let interp = s0 + (s1 - s0) * frac
                dst[i] = max(-0.95, min(0.95, interp * gain))
            }
        }

        return outBuf
    }

    /// Converts incoming 24 kHz signed 16-bit LE mono PCM from Gemini Live directly into an AVAudioPCMBuffer
    /// matching our active AVAudioEngine renderFormat (typically 48 kHz mono Float32).
    private static func convertInt16Pcm24kToRenderFormat(
        _ pcmData: Data,
        targetFormat: AVAudioFormat,
        gain: Float
    ) -> AVAudioPCMBuffer? {
        let inCount = pcmData.count / 2
        guard inCount > 0 else { return nil }

        let srcSR: Double = 24_000.0
        let dstSR = max(8_000.0, targetFormat.sampleRate)
        let outCount = max(1, Int((Double(inCount) * (dstSR / srcSR)).rounded()))

        guard let outBuf = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: AVAudioFrameCount(outCount)),
              let dst = outBuf.floatChannelData?[0]
        else { return nil }

        outBuf.frameLength = AVAudioFrameCount(outCount)

        pcmData.withUnsafeBytes { rawBuf in
            guard rawBuf.count >= inCount * 2 else { return }
            let step = srcSR / dstSR
            let maxIdx = inCount - 1
            for i in 0..<outCount {
                let pos = Double(i) * step
                let idx0 = min(maxIdx, Int(pos))
                let idx1 = min(maxIdx, idx0 + 1)
                let frac = Float(pos - Double(idx0))

                let lo0 = rawBuf[idx0 * 2]
                let hi0 = rawBuf[idx0 * 2 + 1]
                let s0 = Float(Int16(bitPattern: UInt16(lo0) | (UInt16(hi0) << 8))) / 32768.0

                let lo1 = rawBuf[idx1 * 2]
                let hi1 = rawBuf[idx1 * 2 + 1]
                let s1 = Float(Int16(bitPattern: UInt16(lo1) | (UInt16(hi1) << 8))) / 32768.0

                let interp = s0 + (s1 - s0) * frac
                dst[i] = max(-0.95, min(0.95, interp * gain))
            }
        }

        return outBuf
    }

    /// Generates an uncompressed 16-bit mono PCM WAV in memory from sine tone segments.
    private static func makeToneWavData(segments: [(freqHz: Double, durationSec: Double, gain: Float)], sampleRate: Int) -> Data? {
        var samples: [Float] = []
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
                samples.append(val)
            }
        }
        return makePcmWavData(samples: samples, sampleRate: sampleRate, gain: 1.0)
    }

    /// Wraps mono Float32 samples into an uncompressed 16-bit PCM WAV Data for AVAudioPlayer.
    private static func makePcmWavData(samples: [Float], sampleRate: Int, gain: Float) -> Data? {
        guard !samples.isEmpty else { return nil }
        var intSamples = [Int16](repeating: 0, count: samples.count)
        for i in 0..<samples.count {
            let clamped = max(-0.98, min(0.98, samples[i] * gain))
            intSamples[i] = Int16(clamped * 32767.0)
        }

        let dataSize = UInt32(intSamples.count * 2)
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
        intSamples.withUnsafeBytes { rawBuf in
            data.append(contentsOf: rawBuf)
        }
        return data
    }

    // MARK: - AVSpeechSynthesizerDelegate (fallback path)

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didStart utterance: AVSpeechUtterance) {
        directDidStartCurrent = true
        onAudioDiagnostic?("speech_direct_started", String(utterance.speechString.prefix(36)))
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        onAudioDiagnostic?("speech_direct_finished", String(utterance.speechString.prefix(36)))
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        onAudioDiagnostic?("speech_direct_cancelled", String(utterance.speechString.prefix(36)))
    }
}
