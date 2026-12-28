import AVFoundation
import Combine
import Foundation
import QuartzCore
import UIKit

@MainActor
final class GuideCoordinator: ObservableObject {
    let stateMachine = GuideStateMachine()

    @Published private(set) var metricsCopiedRecently = false

    private let audioEngine = DuplexAudioEngine()
    private let cameraSession = CameraSensorSession()
    private let yoloDetector = YoloCoreMLDetector()
    private let controlLayer = ObstacleControlLayer()
    private let metrics = MetricsRecorder()
    private let uploader = TelemetryUploader()

    private var lockTimer: Timer?
    private var metricsTimer: Timer?
    private var uploadTimer: Timer?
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

        // Layer 3: 50 Hz CoreMotion step detection + gyro/compass heading + 90°/180° turn reset
        cameraSession.onMotionReading = { [weak self] reading in
            guard let self else { return }
            let estimate = self.controlLayer.ingestMotion(reading)
            DispatchQueue.main.async {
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

        // Layer 2: Non-queuing camera frame -> CoreML YOLO11
        cameraSession.onFrame = { [weak self] pixelBuffer, timestamp in
            self?.yoloDetector.processFrame(pixelBuffer, timestamp: timestamp)
        }

        // Layer 2 -> Layer 3 decision -> Layer 3 priority-enforced local voice/haptic
        yoloDetector.onDetections = { [weak self] obstacles, visualMetrics, depthMetrics, stats in
            guard let self else { return }
            let tDecisionStart = CACurrentMediaTime()
            let decision = self.controlLayer.evaluate(
                obstacles: obstacles,
                visualMetrics: visualMetrics,
                depthMetrics: depthMetrics,
                now: tDecisionStart
            )
            let depthSummary = self.controlLayer.latestDepthSummary()

            let topSummary: String
            if let label = decision.obstacleLabelSv, let dist = decision.distanceM {
                let dir = decision.directionSv ?? "framför"
                topSummary = String(format: "%@ %@ %.1fm", label, dir, dist)
            } else {
                topSummary = "Fritt"
            }

            if decision.shouldSpeakNow, let msg = decision.spokenMessage {
                let currentWalkSpeed = self.controlLayer.currentMotionEstimate().walkingSpeedMps
                if decision.level == .acuteStop {
                    DispatchQueue.main.async {
                        guard self.isActive else { return }
                        self.stateMachine.transition(to: .acuteStop, message: msg, lockSeconds: 2.2)
                        self.audioEngine.triggerStopHaptic()
                        self.audioEngine.playStopAlertTone()
                        self.audioEngine.speakLocal(msg, urgent: true)
                        let preemptMs = (CACurrentMediaTime() - tDecisionStart) * 1000.0
                        let tag = decision.sourceTag ?? "?"
                        let detail = String(
                            format: "%@:%@ d=%.1fm ttc=%.1fs v=%.2f conf=%.2f pre=%.2fms",
                            tag,
                            decision.obstacleLabelSv ?? "Hinder",
                            decision.distanceM ?? 0,
                            decision.timeToCollisionSec ?? 0,
                            currentWalkSpeed,
                            decision.confidence ?? 0,
                            preemptMs
                        )
                        self.metrics.updateYoloStats(stats, topObstacle: topSummary, depthSummary: depthSummary)
                        self.metrics.recordAutoAlert(level: .acuteStop, detail: detail, preemptMs: preemptMs)
                        self.flushTelemetry(eventTag: "ios_stop", eventDetail: detail, includeSnapshot: true)
                    }
                } else if decision.level == .caution {
                    DispatchQueue.main.async {
                        guard self.isActive else { return }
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
            }

            DispatchQueue.main.async {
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

        // Preload CoreML YOLO11 model in background so starting a walk is instant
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

    func startSession() {
        guard stateMachine.transition(to: .loading, message: "Begär tillstånd och startar kamera, YOLO och sensorer...") else {
            return
        }

        metrics.beginSession(hasLiDAR: stateMachine.hasLiDAR)
        stateMachine.hasMetricsData = true
        stateMachine.cloudSyncStatus = "Startar..."
        controlLayer.reset()
        yoloDetector.resetTracking()
        lastHandledTurnResetCount = 0

        Task {
            let camOk = await requestCameraPermission()
            guard camOk else {
                metrics.recordEvent("permission_denied", detail: "camera")
                metrics.endSession(reason: "camera_denied")
                flushTelemetry(includeSnapshot: false)
                stateMachine.transition(to: .idle, message: "Kameratillstånd saknas. Aktivera kamera i Inställningar.")
                audioEngine.speakLocal("Kameratillstånd saknas.", urgent: true)
                return
            }

            let micOk = await requestMicrophonePermission()
            guard micOk else {
                metrics.recordEvent("permission_denied", detail: "microphone")
                metrics.endSession(reason: "mic_denied")
                flushTelemetry(includeSnapshot: false)
                stateMachine.transition(to: .idle, message: "Mikrofontillstånd saknas. Aktivera mikrofon i Inställningar.")
                audioEngine.speakLocal("Mikrofontillstånd saknas.", urgent: true)
                return
            }

            // Ensure CoreML YOLO11 model is loaded and warmed up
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
                metrics.recordEvent("audio_error", detail: error.localizedDescription)
                metrics.endSession(reason: "audio_error")
                flushTelemetry(includeSnapshot: false)
                stateMachine.transition(to: .idle, message: "Kunde inte starta ljudmotorn: \(error.localizedDescription)")
                return
            }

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
                        self.metrics.recordEvent("camera_started", detail: "preset=640x480_4x3_30fps yolo=\(self.stateMachine.yoloModelName)")
                        self.stateMachine.transition(
                            to: .listening,
                            message: "Aktiv. Lokal hinderdetektering och kontrolllager är igång."
                        )
                        self.audioEngine.triggerStartHaptic()
                        self.audioEngine.playStartChime()
                        let startVoice = yoloStats != nil
                            ? "Ledsagare aktiv. Lokal hindervarning redo."
                            : "Ledsagare aktiv. Varning: YOLO-modellen saknas."
                        DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self] in
                            guard let self, self.stateMachine.state == .listening else { return }
                            self.audioEngine.speakLocal(startVoice, urgent: false)
                        }

                        DispatchQueue.main.asyncAfter(deadline: .now() + 3.0) { [weak self] in
                            guard let self, self.isActive else { return }
                            self.flushTelemetry(eventTag: "ios_start", includeSnapshot: true)
                        }
                    case .failure(let error):
                        self.audioEngine.stop()
                        self.metrics.recordEvent("camera_error", detail: error.localizedDescription)
                        self.metrics.endSession(reason: "camera_error")
                        self.flushTelemetry(includeSnapshot: false)
                        self.stateMachine.transition(
                            to: .idle,
                            message: "Kunde inte starta kameran: \(error.localizedDescription)"
                        )
                    }
                }
            }
        }
    }

    func stopSession() {
        lockTimer?.invalidate()
        lockTimer = nil
        metricsTimer?.invalidate()
        metricsTimer = nil
        uploadTimer?.invalidate()
        uploadTimer = nil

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
        stateMachine.transition(to: .idle, message: "Avstängd. Loggen är skickad automatiskt.")
    }

    /// Manual local safety preemption test (<20 ms preemption + alert tone + Taptic Engine kick).
    func testAcuteStop() {
        guard isActive else { return }
        let t0 = CACurrentMediaTime()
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
