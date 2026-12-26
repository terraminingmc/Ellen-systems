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
    private let metrics = MetricsRecorder()
    private var lockTimer: Timer?
    private var metricsTimer: Timer?
    private var stateCancellable: AnyCancellable?
    private var lastMicUiUpdate: Date = .distantPast
    private var lastMotionUiUpdate: Date = .distantPast
    private var latestMicRms: Float = 0
    private var latestPitchDeg: Double = 0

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

        cameraSession.onFpsUpdate = { [weak self] fps, worstMs in
            DispatchQueue.main.async {
                guard let self else { return }
                self.stateMachine.cameraFps = fps
                self.stateMachine.worstFrameMs = worstMs
                self.stateMachine.thermalLabelSv = MetricsRecorder.thermalLabelSv(ProcessInfo.processInfo.thermalState)
            }
        }

        cameraSession.onMotionUpdate = { [weak self] pitchDeg in
            DispatchQueue.main.async {
                guard let self else { return }
                self.latestPitchDeg = pitchDeg
                let now = Date()
                guard now.timeIntervalSince(self.lastMotionUiUpdate) >= 0.25 else { return }
                self.lastMotionUiUpdate = now
                self.stateMachine.motionActive = true
                self.stateMachine.pitchDegrees = pitchDeg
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
        guard stateMachine.transition(to: .loading, message: "Begär tillstånd och startar hårdvara...") else {
            return
        }

        metrics.beginSession(hasLiDAR: stateMachine.hasLiDAR)
        stateMachine.hasMetricsData = true

        Task {
            let camOk = await requestCameraPermission()
            guard camOk else {
                metrics.recordEvent("permission_denied", detail: "camera")
                metrics.endSession(reason: "camera_denied")
                stateMachine.transition(to: .idle, message: "Kameratillstånd saknas. Aktivera kamera i Inställningar.")
                audioEngine.speakLocal("Kameratillstånd saknas.", urgent: true)
                return
            }

            let micOk = await requestMicrophonePermission()
            guard micOk else {
                metrics.recordEvent("permission_denied", detail: "microphone")
                metrics.endSession(reason: "mic_denied")
                stateMachine.transition(to: .idle, message: "Mikrofontillstånd saknas. Aktivera mikrofon i Inställningar.")
                audioEngine.speakLocal("Mikrofontillstånd saknas.", urgent: true)
                return
            }

            do {
                try audioEngine.start()
                stateMachine.voiceProcessingActive = audioEngine.voiceProcessingEnabled
                metrics.recordEvent("audio_started", detail: "voiceProc=\(audioEngine.voiceProcessingEnabled)")
            } catch {
                metrics.recordEvent("audio_error", detail: error.localizedDescription)
                metrics.endSession(reason: "audio_error")
                stateMachine.transition(to: .idle, message: "Kunde inte starta ljudmotorn: \(error.localizedDescription)")
                return
            }

            cameraSession.start { [weak self] result in
                DispatchQueue.main.async {
                    guard let self else { return }
                    switch result {
                    case .success:
                        UIApplication.shared.isIdleTimerDisabled = true
                        self.startLockTimer()
                        self.startMetricsTimer()
                        self.metrics.recordEvent("camera_started", detail: "preset=1280x720_30fps")
                        self.stateMachine.transition(
                            to: .listening,
                            message: "Aktiv. Kamera, sensorer och full-duplex ljud är igång."
                        )
                        self.audioEngine.speakLocal("Ledsagare aktiv. Hårdvara och ekosläckning redo.", urgent: false)
                    case .failure(let error):
                        self.audioEngine.stop()
                        self.metrics.recordEvent("camera_error", detail: error.localizedDescription)
                        self.metrics.endSession(reason: "camera_error")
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
        cameraSession.stop()
        audioEngine.stop()
        metrics.endSession(reason: "user_stop")
        UIApplication.shared.isIdleTimerDisabled = false
        stateMachine.cameraFps = 0
        stateMachine.worstFrameMs = 0
        stateMachine.micLevelRms = 0
        stateMachine.motionActive = false
        stateMachine.transition(to: .idle, message: "Avstängd. Tryck på Kopiera metrics eller Starta igen.")
    }

    /// Phase 1 safety test: verifies <20 ms local preemption + Taptic Engine stop kick + 2.5s lock.
    func testAcuteStop() {
        guard isActive else { return }
        let t0 = CACurrentMediaTime()
        if stateMachine.transition(to: .acuteStop, message: "Stanna! (Lokal testvarning)", lockSeconds: 2.5) {
            audioEngine.triggerStopHaptic()
            audioEngine.speakLocal("Stanna!", urgent: true)
            let preemptMs = (CACurrentMediaTime() - t0) * 1000.0
            metrics.recordStopTest(preemptMs: preemptMs)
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
