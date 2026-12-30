import AVFoundation
import Foundation
import QuartzCore
import UIKit

/// Lock-protected circular Float32 PCM ring buffer for crash-proof, gapless, <1 ms-preemptible
/// Layer 1 (Gemini Live) audio playback inside AVAudioEngine via AVAudioSourceNode.
/// Never calls AVAudioPlayerNode.stop()/play()/scheduleBuffer(), completely eliminating iOS AVAudioEngine
/// graph/disconnected-node NSExceptions and IO-thread deadlocks!
private final class CloudPcmRingBuffer {
    private let lock = NSLock()
    private var storage: [Float]
    private let capacity: Int
    private var readIdx = 0
    private var writeIdx = 0
    private var count = 0
    private var lastNonEmptyAt: Double = 0

    init(capacitySamples: Int = 48_000 * 16) {
        self.capacity = max(48_000, capacitySamples)
        self.storage = [Float](repeating: 0, count: self.capacity)
    }

    func isPlayingOrDraining(tailSec: Double) -> Bool {
        lock.lock()
        let active = count > 0 || (lastNonEmptyAt > 0 && (CACurrentMediaTime() - lastNonEmptyAt) < tailSec)
        lock.unlock()
        return active
    }

    /// Exact seconds elapsed since the last PCM sample was pulled by CoreAudio (0.0 while ring buffer still has samples).
    func secondsSinceLastSampleRead(now: Double = CACurrentMediaTime()) -> Double {
        lock.lock()
        let elapsed = count > 0 ? 0.0 : (lastNonEmptyAt > 0 ? max(0.0, now - lastNonEmptyAt) : 999.0)
        lock.unlock()
        return elapsed
    }

    /// Hard <0.01 ms silence clear — safe to call from ANY thread (YOLO, main, WebSocket, or audio).
    func clear() {
        lock.lock()
        readIdx = 0
        writeIdx = 0
        count = 0
        lastNonEmptyAt = 0
        lock.unlock()
    }

    /// Resamples incoming 24 kHz signed 16-bit LE mono PCM directly into the ring buffer at `targetSampleRate`.
    func enqueueInt16Pcm24k(_ pcmData: Data, targetSampleRate: Double, gain: Float) {
        let inCount = pcmData.count / 2
        guard inCount > 0 else { return }

        let srcSR: Double = 24_000.0
        let dstSR = max(8_000.0, targetSampleRate)
        let outCount = max(1, Int((Double(inCount) * (dstSR / srcSR)).rounded()))
        let step = srcSR / dstSR
        let maxIdx = inCount - 1

        var temp = [Float](repeating: 0, count: outCount)
        pcmData.withUnsafeBytes { rawBuf in
            guard rawBuf.count >= inCount * 2 else { return }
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
                temp[i] = max(-0.95, min(0.95, interp * gain))
            }
        }

        lock.lock()
        // If incoming audio exceeds free space, drop oldest unread audio rather than blocking or growing RAM
        let freeSpace = capacity - count
        if outCount > freeSpace {
            let toDrop = min(count, outCount - freeSpace)
            readIdx = (readIdx + toDrop) % capacity
            count -= toDrop
        }
        let toWrite = min(outCount, capacity)
        for i in 0..<toWrite {
            storage[writeIdx] = temp[i]
            writeIdx += 1
            if writeIdx == capacity { writeIdx = 0 }
        }
        count += toWrite
        lastNonEmptyAt = CACurrentMediaTime()
        lock.unlock()
    }

    /// Real-time audio render pull (called by AVAudioSourceNode on CoreAudio render thread).
    /// Uses tryLock() so it NEVER blocks the real-time audio render thread!
    func pull(into dst: UnsafeMutablePointer<Float>, frameCount: Int) {
        guard lock.try() else {
            for i in 0..<frameCount { dst[i] = 0 }
            return
        }
        let avail = min(frameCount, count)
        for i in 0..<avail {
            dst[i] = storage[readIdx]
            readIdx += 1
            if readIdx == capacity { readIdx = 0 }
        }
        if avail < frameCount {
            for i in avail..<frameCount { dst[i] = 0 }
        }
        count -= avail
        if avail > 0 {
            lastNonEmptyAt = CACurrentMediaTime()
        }
        lock.unlock()
    }
}

/// Native iOS full-duplex audio engine using Apple's hardware VoiceProcessingIO (AEC) on BOTH input and output nodes,
/// AVAudioSession .videoChat mode, crash-proof AVAudioSourceNode + ring buffer for Gemini Live 24 kHz voice,
/// serialized engineQueue for all AVAudioEngine graph mutations, off-IO-thread 16 kHz mic streaming,
/// and reliable local Swedish speech with automatic fallback.
final class DuplexAudioEngine: NSObject, AVSpeechSynthesizerDelegate {
    private let audioEngine = AVAudioEngine()
    private let tonePlayerNode = AVAudioPlayerNode()
    private let speechPlayerNode = AVAudioPlayerNode()
    private var cloudSourceNode: AVAudioSourceNode?
    private let cloudRingBuffer = CloudPcmRingBuffer()
    private var standalonePlayer: AVAudioPlayer?
    private var standaloneSpeechPlayer: AVAudioPlayer?

    /// Synthesizer used to render Swedish speech into PCM buffers played directly inside AVAudioEngine (AEC-aware).
    private var bufferSynthesizer = AVSpeechSynthesizer()
    /// Silent background prewarm synthesizer so iOS maps Alva's Swedish voice tables into RAM before the first real alert.
    private var prewarmSynthesizer: AVSpeechSynthesizer?
    private var didPrewarmSwedishVoice = false
    /// Fallback synthesizer sharing our active loudspeaker AVAudioSession (ignores hardware silent switch).
    private let directSynthesizer = AVSpeechSynthesizer()

    /// Single serial queue owning ALL AVAudioEngine graph mutations & AVAudioPlayerNode start/stop/schedule calls.
    private let engineQueue = DispatchQueue(label: "se.ledsagare.audio.engine", qos: .userInteractive)
    /// Dedicated background queue for 16 kHz microphone chunk delivery (keeps CoreAudio IO tap lock-free!).
    private let micEmitQueue = DispatchQueue(label: "se.ledsagare.audio.mic", qos: .userInitiated)
    private let speechQueue = DispatchQueue(label: "se.ledsagare.audio.speech", qos: .userInitiated)
    private let stateLock = NSLock()

    private let stopHaptic = UIImpactFeedbackGenerator(style: .heavy)
    private let startHaptic = UINotificationFeedbackGenerator()
    private let cautionHaptic = UINotificationFeedbackGenerator()
    private let applePayMediumHaptic = UIImpactFeedbackGenerator(style: .medium)
    private let applePayRigidHaptic = UIImpactFeedbackGenerator(style: .rigid)
    private let softLookupHaptic = UIImpactFeedbackGenerator(style: .soft)

    private var renderFormat = AVAudioFormat(standardFormatWithSampleRate: 48_000, channels: 1)!
    private var isRunning = false
    private var isGraphConnected = false
    private var areNodesAttached = false
    private var observersInstalled = false
    private var speechGeneration: UInt64 = 0
    private var cloudPreemptGeneration: UInt64 = 0
    private var lastUrgentSpeechTime: Double = 0
    private var localAudioPlayingUntil: Double = 0
    private var directDidStartCurrent = false
    private var _voiceProcessingEnabled = false
    private var _isExternalAudioRoute = false
    var voiceProcessingEnabled: Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        return _voiceProcessingEnabled
    }

    /// True when audio is routed to Bluetooth smart glasses, AirPods, bone-conduction, or wired headphones
    /// (zero phone-speaker-to-mic echo -> enables instant zero-barrier Full-Duplex conversation).
    var isExternalHeadsetOrGlassesRoute: Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        return _isExternalAudioRoute
    }

    // 16 kHz Int16 mono mic streaming resampler state (owned exclusively by micEmitQueue!)
    private var micResampleAccum: [Int16] = []
    private var micResamplePhase: Double = 0

    var onMicLevel: ((Float) -> Void)?
    /// Emits ~100 ms chunks of 16 kHz signed 16-bit LE mono PCM + chunk RMS on `micEmitQueue` (NEVER on IO thread!).
    var onMicPcm16kChunk: ((Data, Float) -> Void)?
    var onAudioDiagnostic: ((String, String) -> Void)?

    override init() {
        super.init()
        directSynthesizer.delegate = self
        directSynthesizer.usesApplicationAudioSession = true
        stopHaptic.prepare()
        startHaptic.prepare()
        cautionHaptic.prepare()
        applePayMediumHaptic.prepare()
        applePayRigidHaptic.prepare()
        softLookupHaptic.prepare()
        installObserversIfNeeded()
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) { [weak self] in
            self?.prewarmLocalSwedishVoiceIfNeeded()
        }
    }

    /// Silently synthesizes a 1-letter buffer off-speaker once per app launch so the very first real "Stanna!" renders in <25 ms without cold-start fallback.
    private func prewarmLocalSwedishVoiceIfNeeded() {
        guard !didPrewarmSwedishVoice else { return }
        didPrewarmSwedishVoice = true
        let warmSynth = AVSpeechSynthesizer()
        self.prewarmSynthesizer = warmSynth
        let utt = AVSpeechUtterance(string: "a")
        utt.voice = selectBestSwedishVoice().voice
        utt.volume = 0.0
        utt.rate = 0.54
        utt.prefersAssistiveTechnologySettings = false
        warmSynth.write(utt) { [weak self] buf in
            if let pcm = buf as? AVAudioPCMBuffer, pcm.frameLength == 0 {
                DispatchQueue.main.async {
                    self?.prewarmSynthesizer = nil
                }
            }
        }
    }

    /// Explicitly wakes AVAudioSession + AVAudioEngine when returning from iOS screen lock or interruption.
    func ensureRunning(reason: String = "foreground_wake") {
        engineQueue.async { [weak self] in
            guard let self else { return }
            self.stateLock.lock()
            let running = self.isRunning
            let connected = self.isGraphConnected
            self.stateLock.unlock()
            guard running else { return }
            if !self.audioEngine.isRunning || !connected {
                self.recoverEngineLocked(reason: reason)
            }
        }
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

    var currentOutputVolume: Float {
        AVAudioSession.sharedInstance().outputVolume
    }

    /// Exact seconds elapsed since the last Gemini Live PCM sample played out of the audio render node (0.0 while playing).
    var secondsSinceCloudPlaybackDrained: Double {
        cloudRingBuffer.secondsSinceLastSampleRead()
    }

    /// True while Gemini Live cloud voice audio is currently playing or bridging brief inter-sentence pauses on the loudspeaker.
    /// Holds 1.50s at >=70% loudspeaker volume (1.15s below) so multi-sentence AI answers never drop `cloudPlaying` mid-reply, and 0.12s on headsets.
    var isCloudAudioPlaying: Bool {
        if isExternalHeadsetOrGlassesRoute {
            return cloudRingBuffer.isPlayingOrDraining(tailSec: 0.12)
        }
        let speakerTail = currentOutputVolume >= 0.70 ? 1.50 : 1.15
        return cloudRingBuffer.isPlayingOrDraining(tailSec: speakerTail)
    }

    /// True while a local chime, stop alert tone, or local Swedish speech is playing (plus short echo tail).
    var isLocalAudioPlaying: Bool {
        stateLock.lock()
        let active = CACurrentMediaTime() < localAudioPlayingUntil
        stateLock.unlock()
        return active
    }

    /// Hard <0.01 ms preemption of Layer 1 (Gemini Live) cloud audio.
    /// Completely lock-safe and crash-proof from ANY thread because it only resets the ring buffer indices!
    func preemptCloudAudioImmediately() {
        stateLock.lock()
        cloudPreemptGeneration &+= 1
        stateLock.unlock()
        cloudRingBuffer.clear()
    }

    /// Enqueues incoming 24 kHz signed 16-bit LE mono PCM from Gemini Live into our hardware-AEC AVAudioSourceNode ring buffer.
    /// Zero AVAudioPlayerNode calls -> zero disconnected-node or engine-stopped NSExceptions!
    func playCloudPcm24k(_ pcmData: Data) {
        guard pcmData.count >= 2 else { return }

        stateLock.lock()
        let running = isRunning
        let gen = cloudPreemptGeneration
        let targetSR = renderFormat.sampleRate
        stateLock.unlock()
        guard running else { return }

        // Ensure engine is alive if iOS previously paused it during a route/config transition
        if !audioEngine.isRunning {
            engineQueue.async { [weak self] in
                self?.recoverEngineLocked(reason: "cloud_pcm_stopped")
            }
        }

        // Re-check preemption generation before writing into ring buffer
        stateLock.lock()
        let stillValid = isRunning && gen == cloudPreemptGeneration
        stateLock.unlock()
        guard stillValid else { return }

        cloudRingBuffer.enqueueInt16Pcm24k(pcmData, targetSampleRate: targetSR, gain: 1.15)
    }

    /// Independent diagnostic chime + Swedish phrase using plain AVAudioPlayer (.playback).
    func playStandaloneSpeakerTest() {
        stateLock.lock()
        let running = isRunning
        stateLock.unlock()
        guard !running else {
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
            guard let self else { return }
            self.stateLock.lock()
            let stillStopped = !self.isRunning
            self.stateLock.unlock()
            guard stillStopped else { return }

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

                let extracted = Self.extractMonoFloatSamplesSynchronously(from: pcm)
                let chunkSR = max(8_000, Int(pcm.format.sampleRate.rounded()))
                self.speechQueue.async {
                    guard !didComplete, !extracted.samples.isEmpty else { return }
                    srcSampleRate = chunkSR
                    maxPeak = max(maxPeak, extracted.peak)
                    collectedSamples.append(contentsOf: extracted.samples)
                }
            }

            self.speechQueue.asyncAfter(deadline: .now() + 1.5) { [weak self] in
                guard let self, !didComplete else { return }
                didComplete = true
                DispatchQueue.main.async {
                    self.onAudioDiagnostic?("standalone_voice_timeout", "v=\(voiceLabel)")
                    self.speakDirectFallback(text: phrase, urgent: true)
                }
            }
        }
    }

    func start() throws {
        var startError: Error?
        engineQueue.sync {
            stateLock.lock()
            let alreadyRunning = isRunning
            stateLock.unlock()
            if alreadyRunning { return }
            standalonePlayer?.stop()
            standalonePlayer = nil
            standaloneSpeechPlayer?.stop()
            standaloneSpeechPlayer = nil
            cloudRingBuffer.clear()

            micEmitQueue.sync {
                micResampleAccum.removeAll(keepingCapacity: true)
                micResamplePhase = 0
            }

            do {
                try configureAudioSession()
                try buildAndStartGraphLocked()
                stateLock.lock()
                isRunning = true
                localAudioPlayingUntil = CACurrentMediaTime() + 1.2
                stateLock.unlock()

                let hwInFormat = audioEngine.inputNode.outputFormat(forBus: 0)
                let session = AVAudioSession.sharedInstance()
                let (_, voiceLabel) = selectBestSwedishVoice()
                let engineActive = isGraphConnected || audioEngine.isRunning
                let routeDetail = "\(currentAudioRouteDescription()) inSR=\(Int(hwInFormat.sampleRate)) outSR=\(Int(renderFormat.sampleRate)) mode=\(session.mode.rawValue) eng=\(engineActive) v=\(voiceLabel)"
                onAudioDiagnostic?("audio_route", routeDetail)
            } catch {
                startError = error
            }
        }
        if let startError {
            throw startError
        }
    }

    func stop() {
        preemptCloudAudioImmediately()
        speechQueue.sync {
            speechGeneration &+= 1
            lastUrgentSpeechTime = 0
        }
        DispatchQueue.main.async { [weak self] in
            self?.bufferSynthesizer.stopSpeaking(at: .immediate)
            self?.directSynthesizer.stopSpeaking(at: .immediate)
        }

        engineQueue.sync {
            stateLock.lock()
            let wasRunning = isRunning
            isRunning = false
            isGraphConnected = false
            localAudioPlayingUntil = 0
            stateLock.unlock()

            if wasRunning {
                tonePlayerNode.stop()
                speechPlayerNode.stop()
                audioEngine.inputNode.removeTap(onBus: 0)
                audioEngine.stop()
            }
            try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        }
    }

    /// Maps Swedish direction label ("till vänster", "framför", "till höger") to stereo pan [-0.82 ... +0.82].
    static func panForDirectionSv(_ directionSv: String?) -> Float {
        guard let dir = directionSv else { return 0.0 }
        if dir.contains("vänster") { return -0.82 }
        if dir.contains("höger") { return 0.82 }
        return 0.0
    }

    /// Plays a warm, muffled, resonant Apple Pay-inspired low two-note acoustic fifth (D4 -> A4) through AVAudioEngine (AEC-cancelled).
    func playStartChime() {
        markLocalAudioWindow(seconds: 0.62)
        playWarmAcousticSequence(
            [(freqHz: 293.66, durationSec: 0.115, gain: 0.68), (freqHz: 440.00, durationSec: 0.235, gain: 0.74)],
            label: "apple_pay_start"
        )
    }

    /// Plays a subtle 36 ms muffled wooden confirmation tap when Ellen performs a GPS/weather/news/detail lookup.
    func playLookupTick() {
        markLocalAudioWindow(seconds: 0.14)
        DispatchQueue.main.async { [weak self] in
            self?.softLookupHaptic.impactOccurred(intensity: 0.45)
        }
        playWarmAcousticSequence(
            [(freqHz: 220.0, durationSec: 0.038, gain: 0.26)],
            label: "lookup_tick"
        )
    }

    /// Plays an unmistakable sharp directional double-beep through AVAudioEngine for acute stop alerts.
    func playStopAlertTone(pan: Float = 0.0) {
        preemptCloudAudioImmediately()
        markLocalAudioWindow(seconds: 1.2)
        playToneSequence([(1100, 0.10, 0.92), (0, 0.05, 0.0), (1100, 0.14, 0.95)], label: "stop_alert_tone", pan: pan)
    }

    /// Plays a subtle 55 ms directional stereo ping right before a caution announcement (left / center / right).
    func playCautionPing(pan: Float = 0.0) {
        markLocalAudioWindow(seconds: 0.18)
        playToneSequence([(587.33, 0.055, 0.48)], label: "caution_ping", pan: pan)
    }

    /// Plays a crisp ascending double-pip confirming that voice dictation is actively listening in normal speaking volume.
    func playDictationReadyPip() {
        preemptCloudAudioImmediately()
        markLocalAudioWindow(seconds: 0.24)
        playToneSequence([(740, 0.05, 0.58), (0, 0.025, 0.0), (988, 0.07, 0.65)], label: "dictation_pip", pan: 0.0)
    }

    /// Plays a gentle, non-intrusive 3D stereo acoustic homing pulse ("Ljudfyr") guiding hand or body toward a requested object or open doorway.
    /// Does NOT preempt speech; shifts stereo pan [-0.92...+0.92] and harmonic pitch [440...920 Hz] smoothly with centering and proximity.
    func playFinderBeaconPing(pan: Float, centeredness: Float, proximity: Float) {
        let c = max(0.0, min(1.0, centeredness))
        let p = max(0.0, min(1.0, proximity))
        if !isExternalHeadsetOrGlassesRoute {
            markLocalAudioWindow(seconds: 0.07)
        }
        let freq = 440.0 + 340.0 * Double(c) + 140.0 * Double(p)
        let amp: Float = 0.20 + 0.16 * c
        let clampedPan = max(-0.92, min(0.92, pan))
        playToneSequence([(freq, 0.038, amp)], label: "finder_ping", pan: clampedPan)
    }

    /// Plays a warm ascending stereo confirmation chord when the user reaches or locks onto the requested object.
    func playFinderLockedChime(pan: Float = 0.0) {
        markLocalAudioWindow(seconds: 0.35)
        let clampedPan = max(-0.92, min(0.92, pan))
        playToneSequence([(659.25, 0.07, 0.55), (0, 0.025, 0.0), (987.77, 0.11, 0.62)], label: "finder_locked", pan: clampedPan)
    }

    /// Plays a warm, muffled descending two-note acoustic fifth (A4 -> D4) when stopping the session.
    func playShutdownChime() {
        preemptCloudAudioImmediately()
        markLocalAudioWindow(seconds: 0.52)
        DispatchQueue.main.async { [weak self] in
            self?.softLookupHaptic.impactOccurred(intensity: 0.65)
        }
        playWarmAcousticSequence(
            [(freqHz: 440.00, durationSec: 0.105, gain: 0.60), (freqHz: 293.66, durationSec: 0.215, gain: 0.64)],
            label: "apple_pay_shutdown"
        )
    }

    /// Instant local Swedish voice feedback (100% offline) with directional stereo panning.
    /// Synchronously extracts & resamples PCM inside AVSpeechSynthesizer.write(), schedules strictly on `engineQueue`,
    /// tracks `localAudioPlayingUntil` so our own voice NEVER leaks into Gemini Live mic input, and falls back cleanly.
    func speakLocal(_ text: String, urgent: Bool, delaySeconds: TimeInterval = 0, pan: Float = 0.0) {
        if urgent {
            preemptCloudAudioImmediately()
        }
        let clampedPan = max(-0.85, min(0.85, pan))
        let estimatedDuration = max(1.1, min(4.5, Double(text.count) * 0.075 + 0.65))
        markLocalAudioWindow(seconds: estimatedDuration)

        let execute: () -> Void = { [weak self] in
            guard let self else { return }

            var gen: UInt64 = 0
            var blockedByRecentUrgent = false
            self.speechQueue.sync {
                let now = CACurrentMediaTime()
                if !urgent && (now - self.lastUrgentSpeechTime) < 1.5 {
                    blockedByRecentUrgent = true
                    return
                }
                if urgent {
                    self.lastUrgentSpeechTime = now
                }
                self.speechGeneration &+= 1
                gen = self.speechGeneration
            }
            if blockedByRecentUrgent { return }

            self.engineQueue.async { [weak self] in
                guard let self else { return }
                self.stateLock.lock()
                let running = self.isRunning
                let connected = self.isGraphConnected
                self.stateLock.unlock()
                guard running else { return }
                if !self.audioEngine.isRunning || !connected {
                    self.recoverEngineLocked(reason: "speakLocal_stopped")
                }
                self.stateLock.lock()
                let graphReady = self.isGraphConnected
                self.stateLock.unlock()
                if graphReady && self.audioEngine.isRunning {
                    self.speechPlayerNode.pan = clampedPan
                    if urgent || self.speechPlayerNode.isPlaying {
                        self.speechPlayerNode.stop()
                        self.speechPlayerNode.play()
                    }
                }
            }

            if self.bufferSynthesizer.isSpeaking {
                self.bufferSynthesizer.stopSpeaking(at: .immediate)
                self.bufferSynthesizer = AVSpeechSynthesizer()
            }
            if self.directSynthesizer.isSpeaking {
                self.directSynthesizer.stopSpeaking(at: .immediate)
            }

            let (utterance, voiceLabel) = self.makeSwedishUtterance(text: text, urgent: urgent)
            self.stateLock.lock()
            let runningNow = self.isRunning
            let targetFmt = self.renderFormat
            self.stateLock.unlock()

            self.onAudioDiagnostic?("speech_queued", "urg=\(urgent) eng=\(self.audioEngine.isRunning) v=\(voiceLabel) txt=\(text.prefix(24))")

            guard runningNow else {
                self.speakDirectFallback(text: text, urgent: urgent)
                return
            }

            // Tight 300 ms urgent fallback so an acute stop phrase NEVER waits 850 ms if write() hesitates or engine is suspended by screen lock!
            let timeoutSec: TimeInterval = urgent ? 0.30 : 0.60
            var totalFramesScheduled: Int = 0
            var actualEngineFramesPlayed: Int = 0
            var maxSrcPeak: Float = 0
            var maxOutPeak: Float = 0
            var didReportStart = false
            var didFallback = false

            self.speechQueue.asyncAfter(deadline: .now() + timeoutSec) { [weak self] in
                guard let self, self.speechGeneration == gen, actualEngineFramesPlayed == 0, !didFallback else { return }
                didFallback = true
                self.onAudioDiagnostic?("speech_fallback_timeout", "v=\(voiceLabel) txt=\(text.prefix(24))")
                DispatchQueue.main.async {
                    self.speakDirectFallback(text: text, urgent: urgent)
                }
            }

            self.bufferSynthesizer.write(utterance) { [weak self] buffer in
                guard let self, let pcm = buffer as? AVAudioPCMBuffer else { return }

                if pcm.frameLength == 0 {
                    self.speechQueue.async {
                        guard self.speechGeneration == gen, !didFallback else { return }
                        self.onAudioDiagnostic?(
                            "speech_pcm_done",
                            "fr=\(totalFramesScheduled) played=\(actualEngineFramesPlayed) sPk=\(String(format: "%.3f", maxSrcPeak)) oPk=\(String(format: "%.3f", maxOutPeak)) eng=\(self.audioEngine.isRunning)"
                        )
                        if totalFramesScheduled == 0 || actualEngineFramesPlayed == 0 || maxSrcPeak < 0.002 {
                            didFallback = true
                            self.onAudioDiagnostic?("speech_pcm_silent", "sPk=\(String(format: "%.4f", maxSrcPeak)) played=\(actualEngineFramesPlayed) v=\(voiceLabel)")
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
                    guard self.speechGeneration == gen, !didFallback, let resampled else { return }

                    totalFramesScheduled += Int(resampled.buffer.frameLength)
                    maxSrcPeak = max(maxSrcPeak, resampled.srcPeak)
                    maxOutPeak = max(maxOutPeak, resampled.outPeak)
                    let chunkSec = Double(resampled.buffer.frameLength) / max(8_000.0, targetFmt.sampleRate)
                    self.markLocalAudioWindow(seconds: chunkSec + 0.55)

                    if !didReportStart {
                        didReportStart = true
                        self.onAudioDiagnostic?(
                            "speech_pcm_started",
                            "sr=\(srcSR) fmt=\(resampled.fmtTag) sPk=\(String(format: "%.3f", resampled.srcPeak)) oPk=\(String(format: "%.3f", resampled.outPeak)) eng=\(self.audioEngine.isRunning)"
                        )
                    }

                    // All AVAudioPlayerNode scheduling serialized safely on engineQueue!
                    self.engineQueue.async { [weak self] in
                        guard let self else { return }
                        self.stateLock.lock()
                        let ok = self.isRunning && self.isGraphConnected && resampled.buffer.format == self.renderFormat
                        self.stateLock.unlock()
                        if !self.audioEngine.isRunning {
                            self.recoverEngineLocked(reason: "speech_chunk_stopped")
                        }
                        self.stateLock.lock()
                        let canSchedule = (ok || self.isGraphConnected) && self.isRunning && resampled.buffer.format == self.renderFormat
                        self.stateLock.unlock()
                        guard canSchedule, self.audioEngine.isRunning else { return }
                        self.speechPlayerNode.pan = clampedPan
                        if !self.speechPlayerNode.isPlaying {
                            self.speechPlayerNode.play()
                        }
                        self.speechPlayerNode.scheduleBuffer(resampled.buffer, at: nil, options: [], completionHandler: nil)
                        let framesNow = Int(resampled.buffer.frameLength)
                        self.speechQueue.async {
                            actualEngineFramesPlayed += framesNow
                        }
                    }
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
            self.applePayMediumHaptic.prepare()
            self.applePayRigidHaptic.prepare()
            self.applePayMediumHaptic.impactOccurred(intensity: 0.78)
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.11) {
                self.applePayRigidHaptic.impactOccurred(intensity: 0.95)
            }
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

    /// Distinct rapid 3-pulse heavy tactile alarm for stair/drop-off stops so the hand immediately feels a level-change hazard.
    func triggerStairsStopHaptic() {
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.stopHaptic.prepare()
            self.cautionHaptic.prepare()
            self.cautionHaptic.notificationOccurred(.error)
            self.stopHaptic.impactOccurred(intensity: 1.0)
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.11) {
                self.stopHaptic.impactOccurred(intensity: 1.0)
            }
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.22) {
                self.stopHaptic.impactOccurred(intensity: 1.0)
            }
        }
    }

    func triggerCautionHaptic() {
        DispatchQueue.main.async { [weak self] in
            self?.cautionHaptic.notificationOccurred(.warning)
        }
    }

    func triggerBookmarkHaptic() {
        DispatchQueue.main.async { [weak self] in
            self?.startHaptic.notificationOccurred(.success)
        }
    }

    // MARK: - Private Graph & Session Management (ALL Called on `engineQueue`)

    private func markLocalAudioWindow(seconds: Double) {
        let end = CACurrentMediaTime() + seconds
        stateLock.lock()
        if end > localAudioPlayingUntil {
            localAudioPlayingUntil = end
        }
        stateLock.unlock()
    }

    private func configureAudioSession() throws {
        let session = AVAudioSession.sharedInstance()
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
        refreshExternalRouteFlag(session: session)
    }

    private func refreshExternalRouteFlag(session: AVAudioSession = .sharedInstance()) {
        let external = session.currentRoute.outputs.contains { out in
            switch out.portType {
            case .bluetoothHFP, .bluetoothA2DP, .bluetoothLE, .headphones, .usbAudio, .airPlay:
                return true
            default:
                return false
            }
        }
        stateLock.lock()
        _isExternalAudioRoute = external
        stateLock.unlock()
    }

    private func buildAndStartGraphLocked() throws {
        stateLock.lock()
        isGraphConnected = false
        stateLock.unlock()

        let inputNode = audioEngine.inputNode
        let outputNode = audioEngine.outputNode

        if audioEngine.isRunning {
            audioEngine.stop()
        }

        if !areNodesAttached {
            audioEngine.attach(tonePlayerNode)
            audioEngine.attach(speechPlayerNode)
            areNodesAttached = true
        } else {
            tonePlayerNode.stop()
            speechPlayerNode.stop()
            audioEngine.disconnectNodeOutput(tonePlayerNode)
            audioEngine.disconnectNodeOutput(speechPlayerNode)
            if let oldCloudNode = cloudSourceNode {
                audioEngine.disconnectNodeOutput(oldCloudNode)
                audioEngine.detach(oldCloudNode)
                cloudSourceNode = nil
            }
        }

        do {
            try inputNode.setVoiceProcessingEnabled(true)
            try outputNode.setVoiceProcessingEnabled(true)
            stateLock.lock()
            _voiceProcessingEnabled = true
            stateLock.unlock()
            if #available(iOS 17.0, *) {
                let ducking = AVAudioVoiceProcessingOtherAudioDuckingConfiguration(
                    enableAdvancedDucking: true,
                    duckingLevel: .min
                )
                inputNode.voiceProcessingOtherAudioDuckingConfiguration = ducking
            }
        } catch {
            stateLock.lock()
            _voiceProcessingEnabled = false
            stateLock.unlock()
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

        stateLock.lock()
        renderFormat = fmt
        stateLock.unlock()

        // Create crash-proof pull-based AVAudioSourceNode for Gemini Live 24 kHz voice playback
        let ring = self.cloudRingBuffer
        let sourceNode = AVAudioSourceNode(format: fmt) { _, _, frameCount, audioBufferList -> OSStatus in
            let abl = UnsafeMutableAudioBufferListPointer(audioBufferList)
            let n = Int(frameCount)
            for buf in abl {
                if let ptr = buf.mData?.assumingMemoryBound(to: Float.self) {
                    ring.pull(into: ptr, frameCount: n)
                }
            }
            return noErr
        }
        audioEngine.attach(sourceNode)
        cloudSourceNode = sourceNode

        audioEngine.connect(tonePlayerNode, to: audioEngine.mainMixerNode, format: fmt)
        audioEngine.connect(speechPlayerNode, to: audioEngine.mainMixerNode, format: fmt)
        audioEngine.connect(sourceNode, to: audioEngine.mainMixerNode, format: fmt)
        audioEngine.connect(audioEngine.mainMixerNode, to: outputNode, format: nil)
        audioEngine.mainMixerNode.outputVolume = 1.0
        tonePlayerNode.volume = 1.0
        speechPlayerNode.volume = 1.0

        inputNode.removeTap(onBus: 0)
        inputNode.installTap(onBus: 0, bufferSize: 1024, format: nil) { [weak self] buffer, _ in
            guard let self else { return }
            let frameCount = Int(buffer.frameLength)
            guard frameCount > 0 else { return }

            // Copy mono Float32 samples quickly on IO thread, then do ALL resampling + callbacks on micEmitQueue!
            // NEVER touch AVAudioEngine or WebSocket from inside CoreAudio's IO tap thread!
            var mono = [Float](repeating: 0, count: frameCount)
            var sumSq: Float = 0
            if let floatData = buffer.floatChannelData?[0] {
                for i in 0..<frameCount {
                    let s = floatData[i]
                    mono[i] = s
                    sumSq += s * s
                }
            } else if let int16Data = buffer.int16ChannelData?[0] {
                for i in 0..<frameCount {
                    let s = Float(int16Data[i]) / 32768.0
                    mono[i] = s
                    sumSq += s * s
                }
            } else {
                return
            }

            let rms = sqrt(sumSq / Float(frameCount))
            let srcSR = max(8_000.0, buffer.format.sampleRate)

            self.micEmitQueue.async { [weak self] in
                guard let self else { return }
                self.onMicLevel?(rms)
                guard let chunkHandler = self.onMicPcm16kChunk else { return }

                let step = srcSR / 16_000.0
                var pos = self.micResamplePhase
                let maxIdx = frameCount - 1
                while pos < Double(frameCount) {
                    let idx0 = min(maxIdx, Int(pos))
                    let idx1 = min(maxIdx, idx0 + 1)
                    let frac = Float(pos - Double(idx0))
                    let interp = mono[idx0] + (mono[idx1] - mono[idx0]) * frac
                    let clamped = max(-0.98, min(0.98, interp))
                    self.micResampleAccum.append(Int16(clamped * 32767.0))
                    pos += step
                }
                self.micResamplePhase = pos - Double(frameCount)

                // Emit ~100 ms chunks (1,600 samples = 3,200 bytes) of 16 kHz Int16 LE mono PCM
                while self.micResampleAccum.count >= 1600 {
                    let emitSamples = Array(self.micResampleAccum.prefix(1600))
                    self.micResampleAccum.removeFirst(1600)
                    let pcmData = emitSamples.withUnsafeBytes { Data($0) }
                    chunkHandler(pcmData, rms)
                }
            }
        }

        audioEngine.prepare()
        try audioEngine.start()
        tonePlayerNode.play()
        speechPlayerNode.play()

        stateLock.lock()
        isGraphConnected = audioEngine.isRunning
        stateLock.unlock()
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
        stateLock.lock()
        let running = isRunning
        stateLock.unlock()
        onAudioDiagnostic?("audio_cfg_change", "running=\(running) eng=\(audioEngine.isRunning)")
        guard running else { return }
        engineQueue.async { [weak self] in
            self?.recoverEngineLocked(reason: "cfg_change")
        }
    }

    @objc private func handleAudioInterruption(_ notification: Notification) {
        let typeRaw = notification.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt ?? 99
        onAudioDiagnostic?("audio_interruption", "type=\(typeRaw) eng=\(audioEngine.isRunning)")
        if typeRaw == AVAudioSession.InterruptionType.ended.rawValue {
            engineQueue.async { [weak self] in
                self?.recoverEngineLocked(reason: "interruption_ended")
            }
        }
    }

    @objc private func handleRouteChange(_ notification: Notification) {
        refreshExternalRouteFlag()
        let reasonRaw = notification.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt ?? 99
        onAudioDiagnostic?("audio_route_change", "reason=\(reasonRaw) ext=\(isExternalHeadsetOrGlassesRoute) \(currentAudioRouteDescription())")
    }

    private func recoverEngineLocked(reason: String) {
        stateLock.lock()
        let running = isRunning
        stateLock.unlock()
        guard running else { return }
        do {
            try configureAudioSession()
            stateLock.lock()
            let graphOk = isGraphConnected
            stateLock.unlock()
            if !audioEngine.isRunning || !graphOk {
                try buildAndStartGraphLocked()
            } else {
                if !tonePlayerNode.isPlaying { tonePlayerNode.play() }
                if !speechPlayerNode.isPlaying { speechPlayerNode.play() }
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
        try? AVAudioSession.sharedInstance().setActive(true, options: [])
        let (utterance, _) = makeSwedishUtterance(text: text, urgent: urgent)
        directDidStartCurrent = false
        if directSynthesizer.isSpeaking {
            directSynthesizer.stopSpeaking(at: .immediate)
        }
        directSynthesizer.speak(utterance)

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

    private func playToneSequence(
        _ segments: [(freqHz: Double, durationSec: Double, gain: Float)],
        label: String,
        pan: Float = 0.0
    ) {
        let clampedPan = max(-0.85, min(0.85, pan))
        engineQueue.async { [weak self] in
            guard let self else { return }
            self.stateLock.lock()
            let running = self.isRunning
            let connected = self.isGraphConnected
            let fmt = self.renderFormat
            self.stateLock.unlock()
            guard running else { return }

            if !self.audioEngine.isRunning || !connected {
                self.recoverEngineLocked(reason: "tone_stopped")
            }
            self.stateLock.lock()
            let graphReady = self.isGraphConnected
            self.stateLock.unlock()
            guard graphReady, self.audioEngine.isRunning else { return }

            let sampleRate = fmt.sampleRate
            let totalFrames = segments.reduce(0) { $0 + Int(sampleRate * $1.durationSec) }
            guard totalFrames > 0,
                  let buffer = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(totalFrames)),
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

            self.tonePlayerNode.pan = clampedPan
            if !self.tonePlayerNode.isPlaying {
                self.tonePlayerNode.play()
            }
            self.tonePlayerNode.scheduleBuffer(buffer, at: nil, options: [], completionHandler: nil)
            self.onAudioDiagnostic?("tone_played", "\(label) pan=\(String(format: "%.2f", clampedPan)) sr=\(Int(sampleRate)) eng=\(self.audioEngine.isRunning)")
        }
    }

    /// Synthesizes a warm, muffled ("dov"), Apple Pay-style wooden/glass mallet sequence with sub-octave body and exponential acoustic decay.
    private func playWarmAcousticSequence(
        _ notes: [(freqHz: Double, durationSec: Double, gain: Float)],
        label: String
    ) {
        engineQueue.async { [weak self] in
            guard let self else { return }
            self.stateLock.lock()
            let running = self.isRunning
            let connected = self.isGraphConnected
            let fmt = self.renderFormat
            self.stateLock.unlock()
            guard running else { return }

            if !self.audioEngine.isRunning || !connected {
                self.recoverEngineLocked(reason: "warm_tone_stopped")
            }
            self.stateLock.lock()
            let graphReady = self.isGraphConnected
            self.stateLock.unlock()
            guard graphReady, self.audioEngine.isRunning else { return }

            let sampleRate = fmt.sampleRate
            let totalFrames = notes.reduce(0) { $0 + Int(sampleRate * $1.durationSec) }
            guard totalFrames > 0,
                  let buffer = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(totalFrames)),
                  let channel = buffer.floatChannelData?[0]
            else { return }

            buffer.frameLength = AVAudioFrameCount(totalFrames)
            var offset = 0
            for note in notes {
                let count = Int(sampleRate * note.durationSec)
                let attackFrames = max(1, min(Int(sampleRate * 0.008), count / 3))
                let releaseFrames = max(1, min(Int(sampleRate * 0.014), count / 3))
                let decayRate = note.durationSec <= 0.06 ? 52.0 : 10.5
                for i in 0..<count {
                    let t = Double(i) / sampleRate
                    var attackEnv = 1.0
                    if i < attackFrames {
                        let p = Double(i) / Double(attackFrames)
                        attackEnv = 0.5 * (1.0 - cos(Double.pi * p))
                    }
                    var tailEnv = 1.0
                    if i > count - releaseFrames {
                        tailEnv = Double(count - i) / Double(releaseFrames)
                    }
                    let bodyDecay = exp(-t * decayRate)
                    let overtoneDecay = exp(-t * (decayRate * 2.4))
                    let w = 2.0 * Double.pi * note.freqHz * t
                    // Warm muffled mallet blend: fundamental + soft sub-octave body + fast-decaying 2nd harmonic (no harsh upper buzz)
                    let wave = 0.74 * sin(w) + 0.20 * sin(0.5 * w) + 0.08 * sin(2.0 * w) * overtoneDecay
                    let sample = Float(wave * attackEnv * bodyDecay * tailEnv) * note.gain
                    channel[offset + i] = max(-0.92, min(0.92, sample))
                }
                offset += count
            }

            self.tonePlayerNode.pan = 0.0
            if !self.tonePlayerNode.isPlaying {
                self.tonePlayerNode.play()
            }
            self.tonePlayerNode.scheduleBuffer(buffer, at: nil, options: [], completionHandler: nil)
            self.onAudioDiagnostic?("tone_played", "\(label) sr=\(Int(sampleRate))")
        }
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
