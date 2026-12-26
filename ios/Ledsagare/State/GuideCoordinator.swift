import AVFoundation
import Combine
import Foundation
import UIKit

@MainActor
final class GuideCoordinator: ObservableObject {
    let stateMachine = GuideStateMachine()

    private let audioEngine = DuplexAudioEngine()
    private let cameraSession = CameraSensorSession()
    private var lockTimer: Timer?
    private var stateCancellable: AnyCancellable?
    private var lastMicUiUpdate: Date = .distantPast
    private var lastMotionUiUpdate: Date = .distantPast

    init() {
        stateCancellable = stateMachine.objectWillChange.sink { [weak self] _ in
            self?.objectWillChange.send()
        }

        stateMachine.hasLiDAR = CameraSensorSession.deviceSupportsLiDAR()

        audioEngine.onMicLevel = { [weak self] rms in
            DispatchQueue.main.async {
                guard let self else { return }
                let now = Date()
                guard now.timeIntervalSince(self.lastMicUiUpdate) >= 0.25 else { return }
                self.lastMicUiUpdate = now
                self.stateMachine.micLevelRms = rms
            }
        }

        cameraSession.onFpsUpdate = { [weak self] fps in
            DispatchQueue.main.async {
                self?.stateMachine.cameraFps = fps
            }
        }

        cameraSession.onMotionUpdate = { [weak self] pitchDeg in
            DispatchQueue.main.async {
                guard let self else { return }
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

        Task {
            let camOk = await requestCameraPermission()
            guard camOk else {
                stateMachine.transition(to: .idle, message: "Kameratillstånd saknas. Aktivera kamera i Inställningar.")
                audioEngine.speakLocal("Kameratillstånd saknas.", urgent: true)
                return
            }

            let micOk = await requestMicrophonePermission()
            guard micOk else {
                stateMachine.transition(to: .idle, message: "Mikrofontillstånd saknas. Aktivera mikrofon i Inställningar.")
                audioEngine.speakLocal("Mikrofontillstånd saknas.", urgent: true)
                return
            }

            do {
                try audioEngine.start()
                stateMachine.voiceProcessingActive = audioEngine.voiceProcessingEnabled
            } catch {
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
                        self.stateMachine.transition(
                            to: .listening,
                            message: "Aktiv. Kamera, sensorer och full-duplex ljud är igång."
                        )
                        self.audioEngine.speakLocal("Ledsagare aktiv. Hårdvara och ekosläckning redo.", urgent: false)
                    case .failure(let error):
                        self.audioEngine.stop()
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
        cameraSession.stop()
        audioEngine.stop()
        UIApplication.shared.isIdleTimerDisabled = false
        stateMachine.cameraFps = 0
        stateMachine.micLevelRms = 0
        stateMachine.motionActive = false
        stateMachine.transition(to: .idle, message: "Avstängd. Tryck på Starta för att börja igen.")
    }

    /// Phase 1 safety test: verifies <20 ms local preemption + Taptic Engine stop kick + 2.5s lock.
    func testAcuteStop() {
        guard isActive else { return }
        if stateMachine.transition(to: .acuteStop, message: "Stanna! (Lokal testvarning)", lockSeconds: 2.5) {
            audioEngine.triggerStopHaptic()
            audioEngine.speakLocal("Stanna!", urgent: true)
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
