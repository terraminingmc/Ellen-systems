import AVFoundation
import Combine
import Foundation
import QuartzCore
import UIKit

/// Lock-protected cross-layer coordination state shared between audio tap, YOLO queue, WebSocket queue, and main actor.
/// Keeping this outside `@MainActor` guarantees zero actor-isolation compiler errors in Xcode 16+.
private final class CrossLayerSyncState {
    private let lock = NSLock()

    private var isSessionRunning = false
    private var localAlertLockUntil: Double = 0
    private var lastCloudAudioTime: Double = 0
    private var lastCloudPromptSentAt: Double = 0
    private var lastWalkAheadPromptAt: Double = 0
    private var lastStopEventAt: Double = 0
    private var stopAfterPromptGeneration: UInt64 = 0
    private var didSendStartupNarration = false
    private var latestLiveJpeg: Data?
    private var latestObstacles: [YoloObstacle] = []
    private var cloudTurnTranscript = ""

    // Microphone VAD gate state
    private var micGateOpen = false
    private var micLastVoiceAt: Double = 0
    private var micBargeInStreak = 0

    func resetForSessionStart() {
        lock.lock()
        isSessionRunning = true
        localAlertLockUntil = 0
        lastCloudAudioTime = 0
        lastCloudPromptSentAt = 0
        lastWalkAheadPromptAt = 0
        lastStopEventAt = 0
        stopAfterPromptGeneration &+= 1
        didSendStartupNarration = false
        latestLiveJpeg = nil
        latestObstacles = []
        cloudTurnTranscript = ""
        micGateOpen = false
        micLastVoiceAt = 0
        micBargeInStreak = 0
        lock.unlock()
    }

    func markSessionStopped() {
        lock.lock()
        isSessionRunning = false
        stopAfterPromptGeneration &+= 1
        micGateOpen = false
        micBargeInStreak = 0
        lock.unlock()
    }

    func markLocalPreempt(lockSeconds: Double, now: Double = CACurrentMediaTime()) {
        lock.lock()
        localAlertLockUntil = max(localAlertLockUntil, now + lockSeconds)
        lastStopEventAt = now
        stopAfterPromptGeneration &+= 1
        cloudTurnTranscript = ""
        micGateOpen = false
        micBargeInStreak = 0
        lock.unlock()
    }

    func currentStopGeneration() -> UInt64 {
        lock.lock()
        defer { lock.unlock() }
        return stopAfterPromptGeneration
    }

    func storeLiveJpeg(_ data: Data) -> Bool {
        lock.lock()
        latestLiveJpeg = data
        let running = isSessionRunning
        lock.unlock()
        return running
    }

    func storeObstacles(_ obstacles: [YoloObstacle]) {
        lock.lock()
        latestObstacles = obstacles
        lock.unlock()
    }

    func takeStartupNarrationSlot() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard isSessionRunning, !didSendStartupNarration else { return false }
        didSendStartupNarration = true
        return true
    }

    func acceptIncomingCloudAudio(now: Double = CACurrentMediaTime()) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard isSessionRunning, now >= localAlertLockUntil else { return false }
        lastCloudAudioTime = now
        return true
    }

    func appendCloudTranscript(_ fragment: String) -> String {
        lock.lock()
        defer { lock.unlock() }
        cloudTurnTranscript += fragment
        return cloudTurnTranscript.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    func flushCloudTranscript() -> String {
        lock.lock()
        defer { lock.unlock() }
        let result = cloudTurnTranscript.trimmingCharacters(in: .whitespacesAndNewlines)
        cloudTurnTranscript = ""
        return result
    }

    func clearCloudTranscript() {
        lock.lock()
        cloudTurnTranscript = ""
        lock.unlock()
    }

    enum MicGateAction {
        case ignore
        case sendAudio
        case bargeInAndSendAudio
        case sendStreamEnd
    }

    func evaluateMicChunk(rms: Float, cloudPlaying: Bool, liveReady: Bool, now: Double = CACurrentMediaTime()) -> MicGateAction {
        lock.lock()
        defer { lock.unlock() }

        let localLocked = now < localAlertLockUntil
        let inCloudEchoTail = !cloudPlaying && lastCloudAudioTime > 0 && (now - lastCloudAudioTime) < 0.55

        if !isSessionRunning || localLocked || !liveReady {
            let wasOpen = micGateOpen
            micGateOpen = false
            micBargeInStreak = 0
            return wasOpen ? .sendStreamEnd : .ignore
        }

        if cloudPlaying {
            // Hardware VoiceProcessingIO cancels loudspeaker echo; require clear speech (>= 0.045 RMS for 200 ms) to barge in.
            if rms >= 0.045 {
                micBargeInStreak += 1
                if micBargeInStreak >= 2 {
                    micGateOpen = true
                    micLastVoiceAt = now
                    micBargeInStreak = 0
                    return .bargeInAndSendAudio
                }
            } else {
                micBargeInStreak = 0
            }
            return .ignore
        }

        micBargeInStreak = 0

        if inCloudEchoTail && !micGateOpen {
            return .ignore
        }

        if rms >= 0.015 {
            micGateOpen = true
            micLastVoiceAt = now
            return .sendAudio
        }

        if micGateOpen {
            if (now - micLastVoiceAt) <= 0.90 {
                return .sendAudio
            } else {
                micGateOpen = false
                return .sendStreamEnd
            }
        }

        return .ignore
    }

    struct PromptSnapshot {
        let localLocked: Bool
        let sinceStop: Double
        let sinceCloudAudio: Double
        let sinceLastPrompt: Double
        let sinceWalkAhead: Double
        let stopGen: UInt64
        let jpeg: Data?
        let obstacles: [YoloObstacle]
    }

    func snapshotForPrompt(now: Double = CACurrentMediaTime()) -> PromptSnapshot {
        lock.lock()
        defer { lock.unlock() }
        return PromptSnapshot(
            localLocked: now < localAlertLockUntil,
            sinceStop: lastStopEventAt > 0 ? (now - lastStopEventAt) : 99.0,
            sinceCloudAudio: lastCloudAudioTime > 0 ? (now - lastCloudAudioTime) : 99.0,
            sinceLastPrompt: lastCloudPromptSentAt > 0 ? (now - lastCloudPromptSentAt) : 99.0,
            sinceWalkAhead: lastWalkAheadPromptAt > 0 ? (now - lastWalkAheadPromptAt) : 99.0,
            stopGen: stopAfterPromptGeneration,
            jpeg: latestLiveJpeg,
            obstacles: latestObstacles
        )
    }

    func markPromptSent(isWalkAhead: Bool = false, clearLocalLock: Bool = false, now: Double = CACurrentMediaTime()) {
        lock.lock()
        if clearLocalLock {
            localAlertLockUntil = 0
        }
        lastCloudPromptSentAt = now
        if isWalkAhead {
            lastWalkAheadPromptAt = now
        }
        lock.unlock()
    }
}

@MainActor
final class GuideCoordinator: ObservableObject {
    let stateMachine = GuideStateMachine()

    @Published private(set) var metricsCopiedRecently = false

    private let audioEngine = DuplexAudioEngine()
    private let cameraSession = CameraSensorSession()
    private let yoloDetector = YoloCoreMLDetector()
    private let controlLayer = ObstacleControlLayer()
    private let liveClient = GeminiLiveClient()
    private let shared = CrossLayerSyncState()
    private let metrics = MetricsRecorder()
    private let uploader = TelemetryUploader()

    private var lockTimer: Timer?
    private var metricsTimer: Timer?
    private var uploadTimer: Timer?
    private var narrationTimer: Timer?
    private var stateCancellable: AnyCancellable?
    private var lastMicUiUpdate: Date = .distantPast
    private var lastMotionUiUpdate: Date = .distantPast
    private var lastYoloUiUpdate: Date = .distantPast
    private var latestMicRms: Float = 0
    private var latestPitchDeg: Double = 0
    private var lastHandledTurnResetCount: Int = 0

    init() {
        stateCancellable = stateMachine.objectWillChange.sink { [weak self] _ in
            self?.objectWillChange.send()
        }

        stateMachine.hasLiDAR = CameraSensorSession.deviceSupportsLiDAR()
        stateMachine.thermalLabelSv = MetricsRecorder.thermalLabelSv(ProcessInfo.processInfo.thermalState)

        configureAudioCallbacks()
        configureLiveCallbacks()
        configureVisionAndControlCallbacks()

        // Preload CoreML YOLO11s-384 + DepthAnythingV2 in background so starting a walk is instant
        yoloDetector.loadModelAsync { [weak self] result in
            DispatchQueue.main.async {
                guard let self else { return }
                switch result {
                case .success(let stats):
                    self.stateMachine.yoloModelName = stats.modelName
                case .failure(let error):
                    self.stateMachine.yoloModelName = "Saknas (\(error.localizedDescription.prefix(24)))"
                }
            }
        }
    }

    var isActive: Bool {
        stateMachine.state != .idle
    }

    func toggleSession() {
        if isActive {
            stopSession()
        } else {
            startSession()
        }
    }

    /// Manual VoiceOver button: immediately asks Layer 1 (Gemini Live) to describe the current view.
    func describeNow() {
        guard isActive else { return }
        let now = CACurrentMediaTime()
        let snap = shared.snapshotForPrompt(now: now)

        // Strict safety invariant: never override an active local acuteStop/caution
        if snap.localLocked { return }

        guard liveClient.isLiveReady else {
            audioEngine.speakLocal("Molnbeskrivningen återansluter. Lokal hindervarning är aktiv.", urgent: false)
            return
        }

        audioEngine.preemptCloudAudioImmediately()
        if let freshJpeg = snap.jpeg {
            liveClient.sendVideoFrame(freshJpeg, force: true)
        }
        let motion = controlLayer.currentMotionEstimate()
        let syncCtx = controlLayer.buildSyncContext(obstacles: snap.obstacles, now: now)
        shared.markPromptSent(now: now)
        liveClient.sendTurnPrompt(
            type: "describe_now",
            pitchDeg: motion.pitchDeg,
            speedMps: motion.walkingSpeedMps,
            motionState: motion.state.rawValue,
            syncContext: syncCtx
        )
        metrics.recordEvent("live_describe_now", detail: "manual_button")
    }

    func startSession() {
        guard stateMachine.transition(to: .loading, message: "Begär tillstånd och startar kamera, YOLO, djup och Gemini Live...") else {
            return
        }

        metrics.beginSession(hasLiDAR: stateMachine.hasLiDAR)
        stateMachine.hasMetricsData = true
        stateMachine.cloudSyncStatus = "Startar..."
        stateMachine.cloudLiveStatus = "Ansluter..."
        stateMachine.lastCloudTranscript = ""
        controlLayer.reset()
        yoloDetector.resetTracking()
        lastHandledTurnResetCount = 0
        shared.resetForSessionStart()

        Task {
            let camOk = await requestCameraPermission()
            guard camOk else {
                abortStart(reason: "camera_denied", message: "Kameratillstånd saknas. Aktivera kamera i Inställningar.", speak: "Kameratillstånd saknas.")
                return
            }

            let micOk = await requestMicrophonePermission()
            guard micOk else {
                abortStart(reason: "mic_denied", message: "Mikrofontillstånd saknas. Aktivera mikrofon i Inställningar.", speak: "Mikrofontillstånd saknas.")
                return
            }

            // Ensure CoreML YOLO11s-384 + DepthAnythingV2 models are loaded and warmed up
            let yoloStats: YoloPerformanceStats? = await withCheckedContinuation { continuation in
                yoloDetector.loadModelAsync { result in
                    switch result {
                    case .success(let stats):
                        continuation.resume(returning: stats)
                    case .failure:
                        continuation.resume(returning: nil)
                    }
                }
            }
            if let yoloStats {
                stateMachine.yoloModelName = yoloStats.modelName
                metrics.updateYoloStats(yoloStats, topObstacle: "Fritt", depthSummary: controlLayer.latestDepthSummary())
            }

            do {
                try audioEngine.start()
                stateMachine.voiceProcessingActive = audioEngine.voiceProcessingEnabled
                let route = audioEngine.currentAudioRouteDescription()
                stateMachine.audioRouteLabel = route
                metrics.setAudioRoute(route)
                metrics.recordEvent("audio_started", detail: "voiceProc=\(audioEngine.voiceProcessingEnabled) route=\(route)")
            } catch {
                abortStart(reason: "audio_error", message: "Kunde inte starta ljudmotorn: \(error.localizedDescription)", speak: nil)
                return
            }

            cameraSession.liveStreamingEnabled = true
            cameraSession.start { [weak self] result in
                DispatchQueue.main.async {
                    guard let self else { return }
                    switch result {
                    case .success:
                        self.controlLayer.reset()
                        self.lastHandledTurnResetCount = 0
                        UIApplication.shared.isIdleTimerDisabled = true
                        self.startLockTimer()
                        self.startMetricsTimer()
                        self.startUploadTimer()
                        self.startNarrationTimer()
                        self.metrics.recordEvent("camera_started", detail: "preset=640x480_4x3_30fps yolo=\(self.stateMachine.yoloModelName)")
                        self.stateMachine.transition(
                            to: .listening,
                            message: "Aktiv. Lokal hindervarning och Gemini Live är igång."
                        )
                        self.audioEngine.triggerStartHaptic()
                        self.audioEngine.playStartChime()
                        let startVoice = yoloStats != nil
                            ? "Ledsagare aktiv."
                            : "Ledsagare aktiv. Varning: YOLO-modellen saknas."
                        DispatchQueue.main.asyncAfter(deadline: .now() + 0.45) { [weak self] in
                            guard let self, self.stateMachine.state == .listening else { return }
                            self.audioEngine.speakLocal(startVoice, urgent: false)
                        }

                        // Connect Layer 1 (Gemini Live) asynchronously — NEVER blocks local Layer 2/3!
                        self.liveClient.connect(sessionId: self.metrics.sessionId)

                        DispatchQueue.main.asyncAfter(deadline: .now() + 3.0) { [weak self] in
                            guard let self, self.isActive else { return }
                            self.flushTelemetry(eventTag: "ios_start", includeSnapshot: true)
                        }
                    case .failure(let error):
                        self.cameraSession.liveStreamingEnabled = false
                        self.audioEngine.stop()
                        self.abortStart(reason: "camera_error", message: "Kunde inte starta kameran: \(error.localizedDescription)", speak: nil)
                    }
                }
            }
        }
    }

    func stopSession() {
        shared.markSessionStopped()

        lockTimer?.invalidate()
        lockTimer = nil
        metricsTimer?.invalidate()
        metricsTimer = nil
        uploadTimer?.invalidate()
        uploadTimer = nil
        narrationTimer?.invalidate()
        narrationTimer = nil

        liveClient.disconnect()
        cameraSession.liveStreamingEnabled = false
        audioEngine.preemptCloudAudioImmediately()
        audioEngine.playShutdownChime()
        cameraSession.stop()
        yoloDetector.resetTracking()
        controlLayer.reset()
        lastHandledTurnResetCount = 0

        DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) { [weak self] in
            guard let self, !self.isActive else { return }
            self.audioEngine.stop()
        }

        metrics.endSession(reason: "user_stop")
        flushTelemetry(eventTag: "ios_session_end", includeSnapshot: false)

        UIApplication.shared.isIdleTimerDisabled = false
        stateMachine.cameraFps = 0
        stateMachine.worstFrameMs = 0
        stateMachine.yoloFps = 0
        stateMachine.yoloInferMs = 0
        stateMachine.topObstacleLabel = "Fritt"
        stateMachine.walkingSpeedMps = 0
        stateMachine.stepCount = 0
        stateMachine.micLevelRms = 0
        stateMachine.motionActive = false
        stateMachine.cloudLiveStatus = "Avstängd"
        stateMachine.transition(to: .idle, message: "Avstängd. Loggen är skickad automatiskt.")
    }

    /// Manual local safety preemption test (<10 ms cloud preemption + alert tone + Taptic Engine kick).
    func testAcuteStop() {
        guard isActive else { return }
        let t0 = CACurrentMediaTime()
        shared.markLocalPreempt(lockSeconds: 2.5, now: t0)
        audioEngine.preemptCloudAudioImmediately()
        liveClient.sendLocalPreempt()
        if stateMachine.transition(to: .acuteStop, message: "Stanna! (Lokal testvarning)", lockSeconds: 2.5) {
            audioEngine.triggerStopHaptic()
            audioEngine.playStopAlertTone()
            audioEngine.speakLocal("Stanna!", urgent: true)
            let preemptMs = (CACurrentMediaTime() - t0) * 1000.0
            metrics.recordStopTest(preemptMs: preemptMs)
            flushTelemetry(includeSnapshot: true)
        }
    }

    /// Standalone speaker diagnostic test without camera or VoiceProcessingIO.
    func testStandaloneSpeaker() {
        if !isActive && metrics.buildSummary() == nil {
            metrics.beginSession(hasLiDAR: stateMachine.hasLiDAR)
            stateMachine.hasMetricsData = true
        }
        audioEngine.triggerStartHaptic()
        audioEngine.playStandaloneSpeakerTest()
        DispatchQueue.main.asyncAfter(deadline: .now() + 2.4) { [weak self] in
            self?.flushTelemetry(includeSnapshot: false)
        }
    }

    func copyMetricsToClipboard() {
        let report = metrics.buildClipboardReport()
        UIPasteboard.general.string = report
        metricsCopiedRecently = true
        UIAccessibility.post(notification: .announcement, argument: "Metrics kopierad till urklipp.")
        if isActive {
            audioEngine.speakLocal("Metrics kopierad.", urgent: false)
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + 3.0) { [weak self] in
            self?.metricsCopiedRecently = false
        }
    }

    // MARK: - Private Wiring

    private func configureAudioCallbacks() {
        let shared = self.shared
        let audio = self.audioEngine
        let live = self.liveClient

        audioEngine.onMicLevel = { [weak self] rms in
            DispatchQueue.main.async {
                guard let self else { return }
                self.latestMicRms = rms
                let now = Date()
                guard now.timeIntervalSince(self.lastMicUiUpdate) >= 0.25 else { return }
                self.lastMicUiUpdate = now
                self.stateMachine.micLevelRms = rms
            }
        }

        // Smart VAD + echo-tail gate for 16 kHz Int16 mono microphone streaming to Layer 1 (Gemini Live)
        audioEngine.onMicPcm16kChunk = { pcm16k, rms in
            let action = shared.evaluateMicChunk(
                rms: rms,
                cloudPlaying: audio.isCloudAudioPlaying,
                liveReady: live.isLiveReady
            )
            switch action {
            case .ignore:
                break
            case .sendAudio:
                live.sendAudioPcm16k(pcm16k)
            case .bargeInAndSendAudio:
                audio.preemptCloudAudioImmediately()
                live.sendAudioPcm16k(pcm16k)
            case .sendStreamEnd:
                live.sendAudioStreamEnd()
            }
        }

        audioEngine.onAudioDiagnostic = { [weak self] eventType, detail in
            DispatchQueue.main.async {
                guard let self else { return }
                self.metrics.recordEvent(eventType, detail: detail)
                if eventType == "audio_route" {
                    self.metrics.setAudioRoute(detail)
                    self.stateMachine.audioRouteLabel = detail
                }
            }
        }
    }

    private func configureLiveCallbacks() {
        let shared = self.shared
        let audio = self.audioEngine
        let live = self.liveClient

        liveClient.onStatusChange = { [weak self] status in
            DispatchQueue.main.async {
                self?.stateMachine.cloudLiveStatus = status
            }
        }

        liveClient.onDiagnostic = { [weak self] eventType, detail in
            DispatchQueue.main.async {
                self?.metrics.recordEvent(eventType, detail: detail)
            }
        }

        liveClient.onReady = { [weak self] isReconnect in
            guard !isReconnect, shared.takeStartupNarrationSlot() else { return }
            // Let the local "Ledsagare aktiv." greeting finish, then give an opening room description!
            DispatchQueue.main.asyncAfter(deadline: .now() + 2.0) { [weak self] in
                guard let self, self.isActive else { return }
                let now = CACurrentMediaTime()
                let snap = self.shared.snapshotForPrompt(now: now)
                guard !snap.localLocked else { return }
                if let jpeg = snap.jpeg {
                    self.liveClient.sendVideoFrame(jpeg, force: true)
                }
                let motion = self.controlLayer.currentMotionEstimate()
                let syncCtx = self.controlLayer.buildSyncContext(obstacles: snap.obstacles, now: now)
                self.shared.markPromptSent(now: now)
                self.liveClient.sendTurnPrompt(
                    type: "start",
                    pitchDeg: motion.pitchDeg,
                    speedMps: motion.walkingSpeedMps,
                    motionState: motion.state.rawValue,
                    syncContext: syncCtx
                )
            }
        }

        // Incoming 24 kHz Gemini Live PCM -> hardware-AEC AVAudioEngine (strictly gated by local alert lock!)
        liveClient.onAudioPcm24k = { [weak self] pcm24k in
            guard shared.acceptIncomingCloudAudio() else { return }
            audio.playCloudPcm24k(pcm24k)
            DispatchQueue.main.async {
                guard let self, self.isActive, !self.stateMachine.isLocalWarningLocked else { return }
                if self.stateMachine.state == .listening {
                    self.stateMachine.transition(to: .describing, message: "Gemini Live beskriver omgivningen...")
                }
            }
        }

        liveClient.onOutputTranscript = { [weak self] fragment in
            let current = shared.appendCloudTranscript(fragment)
            guard !current.isEmpty else { return }
            DispatchQueue.main.async {
                self?.stateMachine.lastCloudTranscript = String(current.suffix(180))
            }
        }

        liveClient.onInputTranscript = { [weak self] text in
            let cleaned = text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !cleaned.isEmpty else { return }
            DispatchQueue.main.async {
                self?.metrics.recordEvent("live_user_said", detail: String(cleaned.prefix(90)))
            }
        }

        liveClient.onTurnComplete = { [weak self] in
            let finishedText = shared.flushCloudTranscript()
            DispatchQueue.main.async {
                guard let self else { return }
                if !finishedText.isEmpty {
                    self.metrics.recordEvent("live_said", detail: String(finishedText.prefix(120)))
                    self.stateMachine.lastCloudTranscript = String(finishedText.prefix(180))
                }
                if self.stateMachine.state == .describing {
                    self.stateMachine.transition(to: .listening, message: "Aktiv. Lokal hindervarning och Gemini Live är igång.")
                }
            }
        }

        liveClient.onInterrupted = { [weak self] in
            shared.clearCloudTranscript()
            audio.preemptCloudAudioImmediately()
            DispatchQueue.main.async {
                guard let self else { return }
                if self.stateMachine.state == .describing {
                    self.stateMachine.transition(to: .listening, message: "Aktiv. Lokal hindervarning och Gemini Live är igång.")
                }
            }
        }

        liveClient.onStairsDownAlert = { _ in
            audio.triggerCautionHaptic()
        }

        liveClient.onToolCall = { [weak self] callId, name in
            if name == "end_navigation_session" {
                live.sendToolResponse(id: callId, name: name, response: ["result": "Session avslutad"])
                DispatchQueue.main.async {
                    if let self, self.isActive {
                        self.stopSession()
                    }
                }
            }
        }
    }

    private func configureVisionAndControlCallbacks() {
        let shared = self.shared
        let audio = self.audioEngine
        let live = self.liveClient
        let control = self.controlLayer
        let yolo = self.yoloDetector

        yoloDetector.onDiagnostic = { [weak self] eventType, detail in
            DispatchQueue.main.async {
                self?.metrics.recordEvent(eventType, detail: detail)
            }
        }

        cameraSession.onFpsUpdate = { [weak self] fps, worstMs in
            DispatchQueue.main.async {
                guard let self else { return }
                self.stateMachine.cameraFps = fps
                self.stateMachine.worstFrameMs = worstMs
                self.stateMachine.thermalLabelSv = MetricsRecorder.thermalLabelSv(ProcessInfo.processInfo.thermalState)
            }
        }

        // Background 1.5 Hz JPEG stream -> Layer 1 (Gemini Live)
        cameraSession.onLiveJpegFrame = { jpegData in
            if shared.storeLiveJpeg(jpegData) {
                live.sendVideoFrame(jpegData)
            }
        }

        // Layer 3: 50 Hz CoreMotion step detection + gyro/compass heading + 90°/180° turn reset
        cameraSession.onMotionReading = { [weak self] reading in
            let estimate = control.ingestMotion(reading)
            DispatchQueue.main.async {
                guard let self else { return }
                self.latestPitchDeg = estimate.pitchDeg
                self.metrics.updateMotion(estimate)
                if estimate.turnResetCount > self.lastHandledTurnResetCount {
                    self.lastHandledTurnResetCount = estimate.turnResetCount
                    self.yoloDetector.clearTracksOnTurn()
                    let dirWord = estimate.lastCompletedTurnDeg >= 0 ? "vänster" : "höger"
                    self.metrics.recordEvent(
                        "turn_completed",
                        detail: String(format: "%.0f° (%@)", abs(estimate.lastCompletedTurnDeg), dirWord)
                    )
                    self.scheduleTurnViewPrompt()
                }
                let now = Date()
                guard now.timeIntervalSince(self.lastMotionUiUpdate) >= 0.25 else { return }
                self.lastMotionUiUpdate = now
                self.stateMachine.motionActive = true
                self.stateMachine.pitchDegrees = estimate.pitchDeg
                self.stateMachine.walkingSpeedMps = estimate.walkingSpeedMps
                self.stateMachine.stepCount = estimate.totalSteps
            }
        }

        // Layer 2: Non-queuing camera frame -> CoreML YOLO11s-384 (ANE) + async DepthAnythingV2 (GPU)
        cameraSession.onFrame = { pixelBuffer, timestamp in
            yolo.processFrame(pixelBuffer, timestamp: timestamp)
        }

        // Layer 2 -> Layer 3 decision -> Layer 3 priority-enforced local preemption + voice/haptic
        yoloDetector.onDetections = { [weak self] obstacles, visualMetrics, depthMetrics, stats in
            let tDecisionStart = CACurrentMediaTime()
            shared.storeObstacles(obstacles)

            let decision = control.evaluate(
                obstacles: obstacles,
                visualMetrics: visualMetrics,
                depthMetrics: depthMetrics,
                now: tDecisionStart
            )
            let depthSummary = control.latestDepthSummary()

            let topSummary: String
            if let label = decision.obstacleLabelSv, let dist = decision.distanceM {
                let dir = decision.directionSv ?? "framför"
                topSummary = String(format: "%@ %@ %.1fm", label, dir, dist)
            } else {
                topSummary = "Fritt"
            }

            if decision.shouldSpeakNow, let msg = decision.spokenMessage {
                let currentWalkSpeed = control.currentMotionEstimate().walkingSpeedMps
                if decision.level == .acuteStop {
                    // HARD PREEMPTION IN <1 MS BEFORE HOPPING TO MAIN THREAD!
                    shared.markLocalPreempt(lockSeconds: 2.4, now: tDecisionStart)
                    audio.preemptCloudAudioImmediately()
                    live.sendLocalPreempt()
                    let preemptMs = (CACurrentMediaTime() - tDecisionStart) * 1000.0

                    DispatchQueue.main.async {
                        guard let self, self.isActive else { return }
                        self.stateMachine.transition(to: .acuteStop, message: msg, lockSeconds: 2.2)
                        self.audioEngine.triggerStopHaptic()
                        self.audioEngine.playStopAlertTone()
                        self.audioEngine.speakLocal(msg, urgent: true)

                        let tag = decision.sourceTag ?? "?"
                        let labelSv = decision.obstacleLabelSv ?? "Hinder"
                        let dirSv = decision.directionSv ?? "framför"
                        let distM = decision.distanceM ?? 1.0
                        let detail = String(
                            format: "%@:%@ d=%.1fm ttc=%.1fs v=%.2f conf=%.2f pre=%.2fms",
                            tag,
                            labelSv,
                            distM,
                            decision.timeToCollisionSec ?? 0,
                            currentWalkSpeed,
                            decision.confidence ?? 0,
                            preemptMs
                        )
                        self.metrics.updateYoloStats(stats, topObstacle: topSummary, depthSummary: depthSummary)
                        self.metrics.recordAutoAlert(level: .acuteStop, detail: detail, preemptMs: preemptMs)
                        self.flushTelemetry(eventTag: "ios_stop", eventDetail: detail, includeSnapshot: true)

                        // Follow up calmly with Gemini Live after 1.9s so it names the exact object Lars stopped for!
                        self.scheduleYoloAfterStopPrompt(labelSv: labelSv, directionSv: dirSv, approxMeters: distM)
                    }
                } else if decision.level == .caution {
                    shared.markLocalPreempt(lockSeconds: 1.6, now: tDecisionStart)
                    audio.preemptCloudAudioImmediately()
                    live.sendLocalPreempt()

                    DispatchQueue.main.async {
                        guard let self, self.isActive else { return }
                        if self.stateMachine.transition(to: .caution, message: msg, lockSeconds: 1.5) {
                            self.audioEngine.triggerCautionHaptic()
                            self.audioEngine.speakLocal(msg, urgent: false)
                            let tag = decision.sourceTag ?? "?"
                            let detail = String(
                                format: "%@:%@ %@ d=%.1fm ttc=%.1fs v=%.2f conf=%.2f",
                                tag,
                                decision.obstacleLabelSv ?? "Hinder",
                                decision.directionSv ?? "framför",
                                decision.distanceM ?? 0,
                                decision.timeToCollisionSec ?? 0,
                                currentWalkSpeed,
                                decision.confidence ?? 0
                            )
                            self.metrics.updateYoloStats(stats, topObstacle: topSummary, depthSummary: depthSummary)
                            self.metrics.recordAutoAlert(level: .caution, detail: detail)
                            self.flushTelemetry(eventTag: "ios_caution", eventDetail: detail, includeSnapshot: true)
                        }
                    }
                }
            } else if decision.shouldWarnFingerOnLens {
                DispatchQueue.main.async {
                    guard let self,
                          self.isActive,
                          !self.stateMachine.isLocalWarningLocked,
                          !self.audioEngine.isCloudAudioPlaying else { return }
                    self.audioEngine.speakLocal("Ett finger skymmer nederkanten av kameran.", urgent: false)
                    self.metrics.recordEvent("finger_on_lens", detail: "bottom_edge_occluded")
                }
            }

            DispatchQueue.main.async {
                guard let self else { return }
                self.metrics.updateYoloStats(stats, topObstacle: topSummary, depthSummary: depthSummary)
                let now = Date()
                guard now.timeIntervalSince(self.lastYoloUiUpdate) >= 0.35 else { return }
                self.lastYoloUiUpdate = now
                self.stateMachine.yoloModelName = stats.modelName
                self.stateMachine.yoloFps = stats.yoloFps
                self.stateMachine.yoloInferMs = stats.avgInferenceMs
                self.stateMachine.topObstacleLabel = topSummary
            }
        }
    }

    private func scheduleTurnViewPrompt() {
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.65) { [weak self] in
            guard let self, self.isActive, self.liveClient.isLiveReady else { return }
            let now = CACurrentMediaTime()
            let snap = self.shared.snapshotForPrompt(now: now)
            guard !snap.localLocked,
                  snap.sinceLastPrompt >= 2.2,
                  !self.audioEngine.isCloudAudioPlaying else { return }

            if let jpeg = snap.jpeg {
                self.liveClient.sendVideoFrame(jpeg, force: true)
            }
            let motion = self.controlLayer.currentMotionEstimate()
            let syncCtx = self.controlLayer.buildSyncContext(obstacles: snap.obstacles, now: now)
            self.shared.markPromptSent(now: now)
            self.liveClient.sendTurnPrompt(
                type: "turn_view",
                pitchDeg: motion.pitchDeg,
                speedMps: motion.walkingSpeedMps,
                motionState: motion.state.rawValue,
                syncContext: syncCtx
            )
        }
    }

    private func scheduleYoloAfterStopPrompt(labelSv: String, directionSv: String, approxMeters: Double) {
        let gen = shared.currentStopGeneration()
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.9) { [weak self] in
            guard let self, self.isActive, self.liveClient.isLiveReady else { return }
            let now = CACurrentMediaTime()
            let snap = self.shared.snapshotForPrompt(now: now)
            guard snap.stopGen == gen else { return }

            if let jpeg = snap.jpeg {
                self.liveClient.sendVideoFrame(jpeg, force: true)
            }
            let dirEn = directionSv == "till vänster" ? "left" : (directionSv == "till höger" ? "right" : "center")
            let motion = self.controlLayer.currentMotionEstimate()
            let syncCtx = self.controlLayer.buildSyncContext(obstacles: snap.obstacles, now: now)
            self.shared.markPromptSent(clearLocalLock: true, now: now)
            self.liveClient.sendTurnPrompt(
                type: "yolo_after_stop",
                pitchDeg: motion.pitchDeg,
                speedMps: motion.walkingSpeedMps,
                motionState: motion.state.rawValue,
                syncContext: syncCtx,
                extra: [
                    "labelSv": labelSv,
                    "direction": dirEn,
                    "approxMeters": approxMeters
                ]
            )
        }
    }

    private func startNarrationTimer() {
        narrationTimer?.invalidate()
        narrationTimer = Timer.scheduledTimer(withTimeInterval: 2.0, repeats: true) { [weak self] _ in
            Task { @MainActor in
                self?.maybeSendWalkAheadPrompt()
            }
        }
    }

    private func maybeSendWalkAheadPrompt() {
        guard isActive, liveClient.isLiveReady, !audioEngine.isCloudAudioPlaying else { return }
        let motion = controlLayer.currentMotionEstimate()
        guard motion.state == .walking, motion.walkingSpeedMps >= 0.35, motion.isCameraAimedForward else { return }

        let now = CACurrentMediaTime()
        let snap = shared.snapshotForPrompt(now: now)

        guard !snap.localLocked,
              snap.sinceStop >= 4.0,
              snap.sinceCloudAudio >= 4.5,
              snap.sinceLastPrompt >= 6.0,
              snap.sinceWalkAhead >= 7.5 else { return }

        if let jpeg = snap.jpeg {
            liveClient.sendVideoFrame(jpeg, force: true)
        }
        let syncCtx = controlLayer.buildSyncContext(obstacles: snap.obstacles, now: now)
        shared.markPromptSent(isWalkAhead: true, now: now)
        liveClient.sendTurnPrompt(
            type: "walk_ahead",
            pitchDeg: motion.pitchDeg,
            speedMps: motion.walkingSpeedMps,
            motionState: motion.state.rawValue,
            syncContext: syncCtx,
            extra: ["interrupt": false]
        )
    }

    private func abortStart(reason: String, message: String, speak: String?) {
        shared.markSessionStopped()
        metrics.recordEvent("start_aborted", detail: reason)
        metrics.endSession(reason: reason)
        flushTelemetry(includeSnapshot: false)
        stateMachine.cloudLiveStatus = "Ej ansluten"
        stateMachine.transition(to: .idle, message: message)
        if let speak {
            audioEngine.speakLocal(speak, urgent: true)
        }
    }

    private func flushTelemetry(
        eventTag: String = "ios_sync",
        eventDetail: String = "",
        includeSnapshot: Bool
    ) {
        guard let summary = metrics.buildSummary() else { return }

        if includeSnapshot && isActive {
            cameraSession.requestDebugSnapshot { [weak self] jpegData in
                DispatchQueue.main.async {
                    guard let self else { return }
                    self.uploader.upload(
                        summary: summary,
                        eventTag: eventTag,
                        eventDetail: eventDetail,
                        snapshotJpeg: jpegData
                    ) { [weak self] status in
                        DispatchQueue.main.async {
                            self?.stateMachine.cloudSyncStatus = status
                        }
                    }
                }
            }
        } else {
            uploader.upload(
                summary: summary,
                eventTag: eventTag,
                eventDetail: eventDetail,
                snapshotJpeg: nil
            ) { [weak self] status in
                DispatchQueue.main.async {
                    self?.stateMachine.cloudSyncStatus = status
                }
            }
        }
    }

    private func startLockTimer() {
        lockTimer?.invalidate()
        lockTimer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self] _ in
            Task { @MainActor in
                self?.stateMachine.releaseWarningLockIfExpired()
            }
        }
    }

    private func startMetricsTimer() {
        metricsTimer?.invalidate()
        metricsTimer = Timer.scheduledTimer(withTimeInterval: 1.0, repeats: true) { [weak self] _ in
            Task { @MainActor in
                guard let self else { return }
                self.stateMachine.thermalLabelSv = MetricsRecorder.thermalLabelSv(ProcessInfo.processInfo.thermalState)
                self.metrics.recordSample(
                    fps: self.stateMachine.cameraFps,
                    worstFrameMs: self.stateMachine.worstFrameMs,
                    micRms: self.latestMicRms,
                    voiceProc: self.stateMachine.voiceProcessingActive,
                    pitchDeg: self.latestPitchDeg,
                    state: self.stateMachine.state
                )
            }
        }
    }

    private func startUploadTimer() {
        uploadTimer?.invalidate()
        // Stream full photo + raw top-5 YOLO + 3D depth heartbeat every 15s during the walk
        uploadTimer = Timer.scheduledTimer(withTimeInterval: 15.0, repeats: true) { [weak self] _ in
            Task { @MainActor in
                guard let self, self.isActive else { return }
                self.flushTelemetry(eventTag: "ios_heartbeat", includeSnapshot: true)
            }
        }
    }

    private func requestCameraPermission() async -> Bool {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            return true
        case .notDetermined:
            return await AVCaptureDevice.requestAccess(for: .video)
        default:
            return false
        }
    }

    private func requestMicrophonePermission() async -> Bool {
        switch AVAudioSession.sharedInstance().recordPermission {
        case .granted:
            return true
        case .undetermined:
            return await withCheckedContinuation { continuation in
                AVAudioSession.sharedInstance().requestRecordPermission { granted in
                    continuation.resume(returning: granted)
                }
            }
        default:
            return false
        }
    }
}
