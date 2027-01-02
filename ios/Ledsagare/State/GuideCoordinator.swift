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
    private var sessionStartedAt: Double = 0
    private var localAlertLockUntil: Double = 0
    private var lastCloudAudioTime: Double = 0
    private var awaitingCloudReplyUntil: Double = 0
    private var lastCloudPromptSentAt: Double = 0
    private var lastWalkAheadPromptAt: Double = 0
    private var lastStopEventAt: Double = 0
    private var stopAfterPromptGeneration: UInt64 = 0
    private var didSendStartupNarration = false
    private var latestLiveJpeg: Data?
    private var latestObstacles: [YoloObstacle] = []
    private var cloudTurnTranscript = ""
    private var cloudTurnSpeakingActive = false
    private var lastCloudTurnEndedAt: Double = 0
    private var latestCameraFrameAt: Double = 0
    private var isUserStationary = true

    // Microphone Full-Duplex, 600ms Pre-Roll First-Syllable Buffer & Forced-Dictation VAD gate state (only called on micEmitQueue!)
    private var micGateOpen = false
    private var micLastVoiceAt: Double = 0
    private var lastUserVoiceEndedAt: Double = 0
    private var activeTurnIsUserReply = false
    private var lastUserQuestionAnsweredAt: Double = 0
    private var micBargeInStreak = 0
    private var micPostCloudOpenStreak = 0
    private var micAwaitingReplyStreak = 0
    private var micNormalOpenStreak = 0
    private var forcedDictationUntil: Double = 0
    private var forcedDictationHeardVoice = false
    private var micPreRollChunks: [Data] = []
    private var lastAutoVoiceSnapshotAt: Double = 0

    func resetForSessionStart(now: Double = CACurrentMediaTime()) {
        lock.lock()
        isSessionRunning = true
        sessionStartedAt = now
        localAlertLockUntil = 0
        lastCloudAudioTime = 0
        cloudTurnSpeakingActive = false
        lastCloudTurnEndedAt = 0
        awaitingCloudReplyUntil = 0
        // Seed prompt timestamps to `now` so walk_ahead NEVER fires prematurely during startup!
        lastCloudPromptSentAt = now
        lastWalkAheadPromptAt = now
        lastStopEventAt = 0
        stopAfterPromptGeneration &+= 1
        didSendStartupNarration = false
        latestLiveJpeg = nil
        latestObstacles = []
        cloudTurnTranscript = ""
        isUserStationary = true
        micGateOpen = false
        micLastVoiceAt = 0
        lastUserVoiceEndedAt = 0
        activeTurnIsUserReply = false
        lastUserQuestionAnsweredAt = 0
        micBargeInStreak = 0
        micPostCloudOpenStreak = 0
        micAwaitingReplyStreak = 0
        micNormalOpenStreak = 0
        forcedDictationUntil = 0
        forcedDictationHeardVoice = false
        micPreRollChunks.removeAll(keepingCapacity: true)
        lastAutoVoiceSnapshotAt = 0
        latestCameraFrameAt = now
        lock.unlock()
    }

    func markSessionStopped() {
        lock.lock()
        isSessionRunning = false
        cloudTurnSpeakingActive = false
        awaitingCloudReplyUntil = 0
        stopAfterPromptGeneration &+= 1
        isUserStationary = true
        micGateOpen = false
        lastUserVoiceEndedAt = 0
        activeTurnIsUserReply = false
        lastUserQuestionAnsweredAt = 0
        micBargeInStreak = 0
        micPostCloudOpenStreak = 0
        micAwaitingReplyStreak = 0
        micNormalOpenStreak = 0
        forcedDictationUntil = 0
        forcedDictationHeardVoice = false
        micPreRollChunks.removeAll(keepingCapacity: true)
        lock.unlock()
    }

    func setUserStationary(_ stationary: Bool) {
        lock.lock()
        isUserStationary = stationary
        lock.unlock()
    }

    private func isUserQuestionProtectedLocked(now: Double) -> Bool {
        micGateOpen ||
            now < forcedDictationUntil ||
            (micLastVoiceAt > 0 && (now - micLastVoiceAt) < 1.50) ||
            (lastUserVoiceEndedAt > 0 && (now - lastUserVoiceEndedAt) < 6.0) ||
            (lastUserQuestionAnsweredAt > 0 && (now - lastUserQuestionAnsweredAt) < 5.5)
    }

    func isUserActivelySpeakingQuestion(now: Double = CACurrentMediaTime()) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return isUserQuestionProtectedLocked(now: now)
    }

    func markLocalPreempt(lockSeconds: Double, now: Double = CACurrentMediaTime()) {
        lock.lock()
        localAlertLockUntil = max(localAlertLockUntil, now + lockSeconds)
        lastStopEventAt = now
        awaitingCloudReplyUntil = 0
        lastUserVoiceEndedAt = 0
        activeTurnIsUserReply = false
        lastUserQuestionAnsweredAt = 0
        cloudTurnSpeakingActive = false
        stopAfterPromptGeneration &+= 1
        cloudTurnTranscript = ""
        micGateOpen = false
        micBargeInStreak = 0
        micPostCloudOpenStreak = 0
        micAwaitingReplyStreak = 0
        micNormalOpenStreak = 0
        forcedDictationUntil = 0
        forcedDictationHeardVoice = false
        micPreRollChunks.removeAll(keepingCapacity: true)
        lock.unlock()
    }

    /// Opens an immediate, ultra-sensitive 7.5s dictation window so the user can ask a question in a calm normal voice without shouting.
    func activateForcedDictationWindow(durationSec: Double = 7.5, now: Double = CACurrentMediaTime()) {
        lock.lock()
        awaitingCloudReplyUntil = 0
        stopAfterPromptGeneration &+= 1
        lastCloudAudioTime = 0
        cloudTurnSpeakingActive = false
        cloudTurnTranscript = ""
        micBargeInStreak = 0
        micPostCloudOpenStreak = 0
        micAwaitingReplyStreak = 0
        micNormalOpenStreak = 0
        micGateOpen = false
        forcedDictationHeardVoice = false
        micPreRollChunks.removeAll(keepingCapacity: true)
        forcedDictationUntil = now + durationSec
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

    func markCameraFrameArrived(now: Double = CACurrentMediaTime()) {
        lock.lock()
        latestCameraFrameAt = now
        lock.unlock()
    }

    func secondsSinceLastCameraFrame(now: Double = CACurrentMediaTime()) -> Double {
        lock.lock()
        defer { lock.unlock() }
        guard latestCameraFrameAt > 0 else { return 0 }
        return max(0, now - latestCameraFrameAt)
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
        cloudTurnSpeakingActive = true
        awaitingCloudReplyUntil = 0
        lastUserVoiceEndedAt = 0
        return true
    }

    func appendCloudTranscript(_ fragment: String) -> String {
        lock.lock()
        defer { lock.unlock() }
        cloudTurnTranscript += fragment
        return cloudTurnTranscript.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    func flushCloudTranscript(now: Double = CACurrentMediaTime()) -> String {
        lock.lock()
        defer { lock.unlock() }
        awaitingCloudReplyUntil = 0
        lastUserVoiceEndedAt = 0
        if activeTurnIsUserReply {
            lastUserQuestionAnsweredAt = now
            activeTurnIsUserReply = false
        }
        cloudTurnSpeakingActive = false
        lastCloudTurnEndedAt = now
        let result = cloudTurnTranscript.trimmingCharacters(in: .whitespacesAndNewlines)
        cloudTurnTranscript = ""
        return result
    }

    func clearCloudTranscript(now: Double = CACurrentMediaTime()) {
        lock.lock()
        awaitingCloudReplyUntil = 0
        activeTurnIsUserReply = false
        cloudTurnSpeakingActive = false
        lastCloudTurnEndedAt = now
        cloudTurnTranscript = ""
        lock.unlock()
    }

    enum MicGateAction {
        case ignore
        case sendAudio([Data])
        case openAndSendAudio([Data], shouldCaptureHiRes: Bool)
        case bargeInAndSendAudio([Data], shouldCaptureHiRes: Bool)
        case sendStreamEnd
    }

    /// Keeps a rolling 600ms (6 x 100ms) onset audio ring buffer so soft opening words ("Vem...", "Vad...", "Hur...") are NEVER clipped!
    private func pushPreRollLocked(_ chunk: Data) {
        micPreRollChunks.append(chunk)
        if micPreRollChunks.count > 6 {
            micPreRollChunks.removeFirst(micPreRollChunks.count - 6)
        }
    }

    private func drainPreRollLocked() -> [Data] {
        let out = micPreRollChunks
        micPreRollChunks.removeAll(keepingCapacity: true)
        return out
    }

    private func drainPreRollPlusCurrentLocked(_ chunk: Data) -> [Data] {
        if micPreRollChunks.isEmpty {
            return [chunk]
        }
        var out = micPreRollChunks
        micPreRollChunks.removeAll(keepingCapacity: true)
        out.append(chunk)
        return out
    }

    func evaluateMicChunk(
        pcmChunk: Data,
        rms: Float,
        cloudPlaying: Bool,
        sinceCloudPlaybackDrained: Double,
        speakerVolume: Float,
        localPlaying: Bool,
        liveReady: Bool,
        externalHeadsetOrGlasses: Bool,
        voiceProcActive: Bool,
        now: Double = CACurrentMediaTime()
    ) -> MicGateAction {
        lock.lock()
        defer { lock.unlock() }

        let inForcedDictation = now < forcedDictationUntil
        let inStartupQuiet = !inForcedDictation && sessionStartedAt > 0 && (now - sessionStartedAt) < 1.1
        let localLocked = now < localAlertLockUntil

        // NEVER leak start chime, local Swedish alerts, or dictation earcon into Gemini Live!
        if !isSessionRunning || inStartupQuiet || localLocked || localPlaying || !liveReady {
            let wasOpen = micGateOpen
            micGateOpen = false
            micBargeInStreak = 0
            micPostCloudOpenStreak = 0
            micAwaitingReplyStreak = 0
            micNormalOpenStreak = 0
            micPreRollChunks.removeAll(keepingCapacity: true)
            if wasOpen {
                lastUserVoiceEndedAt = now
                activeTurnIsUserReply = true
                return .sendStreamEnd
            }
            return .ignore
        }

        // Priority A: Explicit Tap-to-Dictate window ("Fråga med rösten") — zero barge-in barrier, whisper-sensitive!
        if inForcedDictation {
            micNormalOpenStreak = 0
            if !micGateOpen {
                micGateOpen = true
                stopAfterPromptGeneration &+= 1
                awaitingCloudReplyUntil = 0
                micLastVoiceAt = now
            }
            if rms >= 0.011 {
                forcedDictationHeardVoice = true
                activeTurnIsUserReply = true
                stopAfterPromptGeneration &+= 1
                awaitingCloudReplyUntil = 0
                micLastVoiceAt = now
            }
            if forcedDictationHeardVoice && (now - micLastVoiceAt) >= 0.48 {
                micGateOpen = false
                forcedDictationUntil = 0
                forcedDictationHeardVoice = false
                lastUserVoiceEndedAt = now
                activeTurnIsUserReply = true
                micPreRollChunks.removeAll(keepingCapacity: true)
                return .sendStreamEnd
            }
            return .sendAudio([pcmChunk])
        }

        let isHighSpeakerVol = speakerVolume >= 0.82
        let isMidSpeakerVol = speakerVolume >= 0.60 && speakerVolume < 0.82

        // Priority B: True Full-Duplex Barge-In while Gemini Live is actively playing OR mid-turn between sentences on loudspeaker:
        // On external headset/smart glasses: effortless low threshold (0.024).
        // On built-in iPhone loudspeaker: hold lock across inter-sentence streaming gaps during long AI answers
        // and require 0.175-0.240 RMS across 5 chunks so Ellen's own loudspeaker voice NEVER barges in on itself!
        let cloudGapHoldSec: Double = isHighSpeakerVol ? 2.65 : (isMidSpeakerVol ? 2.35 : 2.15)
        let cloudTurnStillActive = cloudTurnSpeakingActive && lastCloudAudioTime > 0 && (now - lastCloudAudioTime) < cloudGapHoldSec
        let effectiveCloudPlaying = cloudPlaying || (!externalHeadsetOrGlasses && cloudTurnStillActive)
        if effectiveCloudPlaying {
            micPostCloudOpenStreak = 0
            micAwaitingReplyStreak = 0
            micNormalOpenStreak = 0
            let bargeThreshold: Float = externalHeadsetOrGlasses
                ? 0.024
                : (isHighSpeakerVol ? 0.240 : (isMidSpeakerVol ? 0.195 : 0.175))
            let requiredChunks: Int = externalHeadsetOrGlasses ? 2 : 5
            if rms >= bargeThreshold {
                micBargeInStreak += 1
                pushPreRollLocked(pcmChunk)
                if micBargeInStreak >= requiredChunks {
                    micGateOpen = true
                    activeTurnIsUserReply = true
                    micLastVoiceAt = now
                    micBargeInStreak = 0
                    cloudTurnSpeakingActive = false
                    awaitingCloudReplyUntil = 0
                    stopAfterPromptGeneration &+= 1
                    let burst = drainPreRollLocked()
                    let shouldSnap = (now - lastAutoVoiceSnapshotAt) >= 0.85
                    if shouldSnap { lastAutoVoiceSnapshotAt = now }
                    return .bargeInAndSendAudio(burst, shouldCaptureHiRes: shouldSnap)
                }
            } else {
                micBargeInStreak = 0
                micPreRollChunks.removeAll(keepingCapacity: true)
            }
            return .ignore
        }

        micBargeInStreak = 0

        // Priority C: Post-playback room-reverb & AEC decay shield:
        // - High volume (82-100%): full 2.75s concrete-basement reverb guard (0.102 RMS, 3 chunks, 1.10s pre-roll purge).
        // - Medium-high volume (60-81%, e.g. 70%): blocks early 0.75s speaker tail (0.085 RMS, 3 chunks), then softens to 0.064 RMS (2 chunks) up to 1.65s while preserving full 0.6s pre-roll!
        // - Normal/low volume (<60%): blocks early 0.60s tail (0.075 RMS, 3 chunks), then softens to 0.062 RMS (2 chunks) up to 1.45s.
        let postDrainGuardSec: Double = externalHeadsetOrGlasses
            ? 0.0
            : (isHighSpeakerVol ? 2.75 : (isMidSpeakerVol ? (voiceProcActive ? 1.65 : 1.95) : (voiceProcActive ? 1.45 : 1.80)))
        let sinceTurnEnd = lastCloudTurnEndedAt > 0 ? (now - lastCloudTurnEndedAt) : 99.0
        let postTurnHoldSec: Double = isHighSpeakerVol ? 2.30 : (isMidSpeakerVol ? 1.45 : 1.30)
        let inPostSpeakerReverbWindow = postDrainGuardSec > 0 && (sinceCloudPlaybackDrained < postDrainGuardSec || sinceTurnEnd < postTurnHoldSec)
        if inPostSpeakerReverbWindow && !micGateOpen {
            micAwaitingReplyStreak = 0
            micNormalOpenStreak = 0
            let preRollSilenceSec: Double = isHighSpeakerVol ? 1.10 : (isMidSpeakerVol ? 0.75 : 0.60)
            let inEarlyReverbTail = sinceCloudPlaybackDrained < preRollSilenceSec
            let elevatedThreshold: Float = isHighSpeakerVol
                ? 0.102
                : (isMidSpeakerVol ? (inEarlyReverbTail ? 0.085 : 0.064) : (inEarlyReverbTail ? 0.075 : 0.062))
            let requiredPostChunks: Int = (isHighSpeakerVol || inEarlyReverbTail) ? 3 : 2
            if rms >= elevatedThreshold {
                micPostCloudOpenStreak += 1
                pushPreRollLocked(pcmChunk)
                if micPostCloudOpenStreak >= requiredPostChunks {
                    micPostCloudOpenStreak = 0
                    awaitingCloudReplyUntil = 0
                    stopAfterPromptGeneration &+= 1
                    micGateOpen = true
                    activeTurnIsUserReply = true
                    micLastVoiceAt = now
                    let chunks = drainPreRollLocked()
                    let shouldSnap = (now - lastAutoVoiceSnapshotAt) >= 0.85
                    if shouldSnap { lastAutoVoiceSnapshotAt = now }
                    return .openAndSendAudio(chunks, shouldCaptureHiRes: shouldSnap)
                }
            } else {
                micPostCloudOpenStreak = 0
                if inEarlyReverbTail {
                    micPreRollChunks.removeAll(keepingCapacity: true)
                } else {
                    // Preserve soft opening consonants ("Vem är...", "Vad...", "Hur...", "Jag...") in our 0.6s pre-roll!
                    pushPreRollLocked(pcmChunk)
                }
            }
            return .ignore
        }
        micPostCloudOpenStreak = 0

        // Priority D: Outgoing-prompt outdoor footstep / wind shield — preserves 0.6s pre-roll so first syllable is never lost!
        if !micGateOpen && now < awaitingCloudReplyUntil {
            micNormalOpenStreak = 0
            let awaitingVoiceThreshold: Float = externalHeadsetOrGlasses ? 0.026 : 0.066
            if rms >= awaitingVoiceThreshold {
                micAwaitingReplyStreak += 1
                pushPreRollLocked(pcmChunk)
                if micAwaitingReplyStreak >= 2 {
                    micAwaitingReplyStreak = 0
                    awaitingCloudReplyUntil = 0
                    stopAfterPromptGeneration &+= 1
                    micGateOpen = true
                    activeTurnIsUserReply = true
                    micLastVoiceAt = now
                    let chunks = drainPreRollLocked()
                    let shouldSnap = (now - lastAutoVoiceSnapshotAt) >= 0.85
                    if shouldSnap { lastAutoVoiceSnapshotAt = now }
                    return .openAndSendAudio(chunks, shouldCaptureHiRes: shouldSnap)
                }
            } else {
                micAwaitingReplyStreak = 0
                pushPreRollLocked(pcmChunk)
            }
            return .ignore
        }
        micAwaitingReplyStreak = 0

        // Normal conversational voice threshold:
        // - External headset/smart glasses: instant 1-chunk open at 0.014 RMS.
        // - Built-in loudspeaker: 2-chunk (200 ms) sustained onset (0.024-0.028, +0.003 walking)
        //   with chunk 1 pushed into `micPreRollChunks` so 100% of the first syllable is preserved while rejecting single-chunk room-echo/thuds!
        if externalHeadsetOrGlasses {
            if rms >= 0.014 {
                let openingNow = !micGateOpen
                micGateOpen = true
                activeTurnIsUserReply = true
                micNormalOpenStreak = 0
                micLastVoiceAt = now
                if openingNow {
                    awaitingCloudReplyUntil = 0
                    stopAfterPromptGeneration &+= 1
                    let chunks = drainPreRollPlusCurrentLocked(pcmChunk)
                    let shouldSnap = (now - lastAutoVoiceSnapshotAt) >= 0.85
                    if shouldSnap { lastAutoVoiceSnapshotAt = now }
                    return .openAndSendAudio(chunks, shouldCaptureHiRes: shouldSnap)
                }
                return .sendAudio([pcmChunk])
            }
        } else {
            let baseOpen: Float = isHighSpeakerVol ? 0.028 : (isMidSpeakerVol ? 0.026 : 0.024)
            let openThreshold: Float = isUserStationary ? baseOpen : (baseOpen + 0.003)
            if micGateOpen {
                if rms >= max(0.017, openThreshold - 0.006) {
                    micLastVoiceAt = now
                    return .sendAudio([pcmChunk])
                }
            } else if rms >= openThreshold {
                micNormalOpenStreak += 1
                pushPreRollLocked(pcmChunk)
                if micNormalOpenStreak >= 2 {
                    micNormalOpenStreak = 0
                    awaitingCloudReplyUntil = 0
                    stopAfterPromptGeneration &+= 1
                    micGateOpen = true
                    activeTurnIsUserReply = true
                    micLastVoiceAt = now
                    let chunks = drainPreRollLocked()
                    let shouldSnap = (now - lastAutoVoiceSnapshotAt) >= 0.85
                    if shouldSnap { lastAutoVoiceSnapshotAt = now }
                    return .openAndSendAudio(chunks, shouldCaptureHiRes: shouldSnap)
                }
                return .ignore
            } else {
                micNormalOpenStreak = 0
            }
        }

        if micGateOpen {
            // Hold mic gate open across natural 0.35-0.45s Swedish breathing pauses so multi-clause questions are NEVER chopped in two!
            if (now - micLastVoiceAt) <= 0.50 {
                return .sendAudio([pcmChunk])
            } else {
                micGateOpen = false
                micNormalOpenStreak = 0
                lastUserVoiceEndedAt = now
                activeTurnIsUserReply = true
                micPreRollChunks.removeAll(keepingCapacity: true)
                return .sendStreamEnd
            }
        }

        // Keep rolling 600ms silent/onset pre-roll so soft Swedish opening words ("Vem...", "Vad...", "Hur...", "Vilket...") are never clipped!
        pushPreRollLocked(pcmChunk)
        return .ignore
    }

    struct PromptSnapshot {
        let sessionAgeSec: Double
        let localLocked: Bool
        let awaitingReply: Bool
        let userQuestionActive: Bool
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
            sessionAgeSec: sessionStartedAt > 0 ? (now - sessionStartedAt) : 0,
            localLocked: now < localAlertLockUntil,
            awaitingReply: now < awaitingCloudReplyUntil,
            userQuestionActive: isUserQuestionProtectedLocked(now: now),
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
        activeTurnIsUserReply = false
        lastCloudPromptSentAt = now
        awaitingCloudReplyUntil = now + 5.5
        if isWalkAhead {
            lastWalkAheadPromptAt = now
        }
        lock.unlock()
    }

    func releaseLocalLockAfterHandover() {
        lock.lock()
        localAlertLockUntil = 0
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
    private let locationProvider = LocationContextProvider()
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
    private var lastHandledAimExploreCount: Int = 0
    private var isCameraPausedBySystem = false
    private var lastCameraPauseWarnedAt: Double = 0
    private var lastAutoCameraHealAt: Double = 0
    private var sessionGeneration: UInt64 = 0
    private var pendingGoAwayRotation = false
    private var manualTorchOverride: Bool? = nil
    private var autoTorchActive = false
    private var torchAutoOffWorkItem: DispatchWorkItem?
    private var hwDarkSecondsStreak: Int = 0
    private var hwBrightSecondsStreak: Int = 0
    private var lastProactiveRotateAt: Double = 0
    private var announcedLowBattery10 = false
    private var announcedLowBattery5 = false
    private var activeFinderLabelSv: String? = nil
    private var finderExpiresAt: Double = 0
    private var lastFinderPingAt: Double = 0
    private var lastFinderHapticAt: Double = 0
    private var finderReachedStreak: Int = 0
    private var lastLoggedGpsSummary: String = ""
    private var uiPocketLocked = false
    private var diagnosticsSheetVisible = false
    private var foregroundObserver: NSObjectProtocol?
    private var willEnterForegroundObserver: NSObjectProtocol?

    init() {
        UIDevice.current.isBatteryMonitoringEnabled = true
        stateCancellable = stateMachine.objectWillChange.sink { [weak self] _ in
            self?.objectWillChange.send()
        }

        stateMachine.hasLiDAR = CameraSensorSession.deviceSupportsLiDAR()
        stateMachine.thermalLabelSv = MetricsRecorder.thermalLabelSv(ProcessInfo.processInfo.thermalState)

        configureAudioCallbacks()
        configureLiveCallbacks()
        configureVisionAndControlCallbacks()
        willEnterForegroundObserver = NotificationCenter.default.addObserver(
            forName: UIApplication.willEnterForegroundNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor in
                guard let self, self.isActive else { return }
                UIApplication.shared.isIdleTimerDisabled = true
                self.audioEngine.ensureRunning(reason: "will_enter_foreground")
                self.cameraSession.resumeIfNeeded()
            }
        }
        foregroundObserver = NotificationCenter.default.addObserver(
            forName: UIApplication.didBecomeActiveNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor in
                guard let self, self.isActive else { return }
                UIApplication.shared.isIdleTimerDisabled = true
                self.audioEngine.ensureRunning(reason: "did_become_active")
                if self.isCameraPausedBySystem {
                    self.cameraSession.forceResumeCapture()
                } else {
                    self.cameraSession.resumeIfNeeded()
                }
            }
        }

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

    func setUiPocketLocked(_ locked: Bool) {
        uiPocketLocked = locked
    }

    func setDiagnosticsVisible(_ visible: Bool) {
        diagnosticsSheetVisible = visible
    }

    private var shouldSuppressCosmeticUiUpdates: Bool {
        uiPocketLocked && !diagnosticsSheetVisible
    }

    func toggleSession() {
        if isActive {
            stopSession()
        } else {
            startSession()
        }
    }

    /// Manual VoiceOver action: captures a sharp 960px frame (zero ANE stall when online; offline OCR fallback if disconnected) and asks Gemini Live to describe.
    func describeNow() {
        guard isActive else { return }
        let now = CACurrentMediaTime()
        let snap = shared.snapshotForPrompt(now: now)

        if snap.localLocked { return }

        guard liveClient.isLiveReady else {
            cameraSession.captureSnapshot(maxDim: 1024.0, quality: 0.72, runLocalVision: true) { [weak self] _, vision in
                DispatchQueue.main.async {
                    guard let self, self.isActive else { return }
                    if let txt = vision?.recognizedText, !txt.isEmpty {
                        self.audioEngine.speakLocal("Offline. Text framför dig: \(txt)", urgent: false)
                    } else if let bc = vision?.barcodeSummary, !bc.isEmpty {
                        self.audioEngine.speakLocal("Offline. \(bc)", urgent: false)
                    } else {
                        self.audioEngine.speakLocal("Molnbeskrivningen återansluter. Lokal hindervarning är aktiv.", urgent: false)
                    }
                }
            }
            return
        }

        audioEngine.preemptCloudAudioImmediately()
        liveClient.sendLocalPreempt()
        cameraSession.captureSnapshot(maxDim: 960.0, quality: 0.70, runLocalVision: false) { [weak self] hiJpeg, _ in
            DispatchQueue.main.async {
                guard let self, self.isActive, self.liveClient.isLiveReady else { return }
                let sendTime = CACurrentMediaTime()
                let freshSnap = self.shared.snapshotForPrompt(now: sendTime)
                guard !freshSnap.localLocked else { return }
                if let jpeg = hiJpeg ?? freshSnap.jpeg {
                    self.liveClient.sendVideoFrame(jpeg, force: true)
                }
                let motion = self.controlLayer.currentMotionEstimate()
                let syncCtx = self.controlLayer.buildSyncContext(obstacles: freshSnap.obstacles, now: sendTime)
                self.shared.markPromptSent(now: sendTime)
                self.liveClient.sendTurnPrompt(
                    type: "describe_now",
                    pitchDeg: motion.pitchDeg,
                    rollDeg: motion.rollDeg,
                    headingDeg: motion.headingDeg,
                    speedMps: motion.walkingSpeedMps,
                    motionState: motion.state.rawValue,
                    syncContext: syncCtx
                )
                self.metrics.recordEvent("live_describe_now", detail: "hi_res_960")
            }
        }
    }

    /// Dedicated VoiceOver "Fråga med rösten" Tap-to-Dictate action:
    /// Immediately silences any active cloud narration, plays a crisp listening pip, and opens a 7.5s whisper-sensitive
    /// microphone window while syncing live 3D orientation + a sharp 896px camera frame (0% ANE stall!).
    func startVoiceDictation() {
        guard isActive else { return }
        let now = CACurrentMediaTime()
        let snap = shared.snapshotForPrompt(now: now)
        if snap.localLocked { return }

        guard liveClient.isLiveReady else {
            audioEngine.speakLocal("Molnrösten återansluter. Prova Läs text för lokal läsning offline.", urgent: false)
            return
        }

        audioEngine.preemptCloudAudioImmediately()
        liveClient.sendLocalPreempt()
        shared.activateForcedDictationWindow(durationSec: 7.5, now: now)
        audioEngine.triggerStartHaptic()
        audioEngine.playDictationReadyPip()
        stateMachine.transition(to: .listening, message: "Lyssnar på din fråga — tala i vanlig samtalston...")
        let motion = controlLayer.currentMotionEstimate()
        liveClient.sendMotionContext(
            pitchDeg: motion.pitchDeg,
            rollDeg: motion.rollDeg,
            headingDeg: motion.headingDeg,
            speedMps: motion.walkingSpeedMps,
            motionState: motion.state.rawValue
        )
        cameraSession.captureSnapshot(maxDim: 896.0, quality: 0.68, runLocalVision: false) { [weak self] hiJpeg, _ in
            guard let self, let hiJpeg else { return }
            self.liveClient.sendVideoFrame(hiJpeg, force: true)
        }
        metrics.recordEvent("dictation_started", detail: "tap_to_dictate")
    }

    /// Dedicated on-demand "Läs text" action: captures a sharp 1024px frame and runs 100% offline Apple Vision Swedish/English OCR + barcode scan.
    func readTextAndDetailsNow() {
        guard isActive else { return }
        let now = CACurrentMediaTime()
        let snap = shared.snapshotForPrompt(now: now)
        if snap.localLocked { return }

        audioEngine.preemptCloudAudioImmediately()
        if liveClient.isLiveReady {
            liveClient.sendLocalPreempt()
        }
        audioEngine.triggerStartHaptic()

        cameraSession.captureSnapshot(maxDim: 1024.0, quality: 0.72, runLocalVision: true) { [weak self] hiJpeg, vision in
            DispatchQueue.main.async {
                guard let self, self.isActive else { return }
                let sendTime = CACurrentMediaTime()
                let freshSnap = self.shared.snapshotForPrompt(now: sendTime)
                guard !freshSnap.localLocked else { return }

                let ocrText = vision?.recognizedText ?? ""
                let barcodeText = vision?.barcodeSummary ?? ""

                if !self.liveClient.isLiveReady {
                    if !ocrText.isEmpty && !barcodeText.isEmpty {
                        self.audioEngine.speakLocal("\(ocrText). \(barcodeText)", urgent: false)
                    } else if !ocrText.isEmpty {
                        self.audioEngine.speakLocal(ocrText, urgent: false)
                    } else if !barcodeText.isEmpty {
                        self.audioEngine.speakLocal(barcodeText, urgent: false)
                    } else {
                        self.audioEngine.speakLocal("Ingen tydlig text syns i kameran.", urgent: false)
                    }
                    self.metrics.recordEvent("local_ocr_offline", detail: "chars=\(ocrText.count) bc=\(barcodeText.count)")
                    return
                }

                if let jpeg = hiJpeg ?? freshSnap.jpeg {
                    self.liveClient.sendVideoFrame(jpeg, force: true)
                }
                let motion = self.controlLayer.currentMotionEstimate()
                let syncCtx = self.controlLayer.buildSyncContext(obstacles: freshSnap.obstacles, now: sendTime)
                var extra: [String: Any] = [:]
                if !ocrText.isEmpty {
                    extra["localOcrText"] = ocrText
                }
                if !barcodeText.isEmpty {
                    extra["barcodeSummary"] = barcodeText
                }
                self.liveClient.sendVisionContext(
                    localOcrText: ocrText,
                    barcodeSummary: barcodeText
                )
                self.shared.markPromptSent(now: sendTime)
                self.liveClient.sendTurnPrompt(
                    type: "read_text",
                    pitchDeg: motion.pitchDeg,
                    rollDeg: motion.rollDeg,
                    headingDeg: motion.headingDeg,
                    speedMps: motion.walkingSpeedMps,
                    motionState: motion.state.rawValue,
                    syncContext: syncCtx,
                    extra: extra
                )
                self.metrics.recordEvent("live_read_text", detail: "ocrChars=\(ocrText.count) bc=\(barcodeText.count)")
            }
        }
    }

    func startSession() {
        guard stateMachine.transition(to: .loading, message: "Begär tillstånd och startar kamera, YOLO, djup och Gemini Live...") else {
            return
        }

        sessionGeneration &+= 1
        let gen = sessionGeneration

        metrics.beginSession(hasLiDAR: stateMachine.hasLiDAR)
        stateMachine.hasMetricsData = true
        stateMachine.cloudSyncStatus = "Startar..."
        stateMachine.cloudLiveStatus = "Ansluter..."
        stateMachine.lastCloudTranscript = ""
        controlLayer.reset()
        yoloDetector.resetTracking()
        yoloDetector.setFinderTarget(nil)
        yoloDetector.setUserMoving(false)
        lastHandledTurnResetCount = 0
        lastHandledAimExploreCount = 0
        isCameraPausedBySystem = false
        lastCameraPauseWarnedAt = 0
        lastAutoCameraHealAt = 0
        pendingGoAwayRotation = false
        torchAutoOffWorkItem?.cancel()
        torchAutoOffWorkItem = nil
        manualTorchOverride = nil
        autoTorchActive = false
        hwDarkSecondsStreak = 0
        hwBrightSecondsStreak = 0
        UIDevice.current.isBatteryMonitoringEnabled = true
        lastProactiveRotateAt = 0
        announcedLowBattery10 = false
        announcedLowBattery5 = false
        activeFinderLabelSv = nil
        finderExpiresAt = 0
        lastFinderPingAt = 0
        finderReachedStreak = 0
        shared.resetForSessionStart()

        Task { @MainActor in
            let camOk = await requestCameraPermission()
            guard self.sessionGeneration == gen, self.isActive else { return }
            guard camOk else {
                abortStart(reason: "camera_denied", message: "Kameratillstånd saknas. Aktivera kamera i Inställningar.", speak: "Kameratillstånd saknas.")
                return
            }

            let micOk = await requestMicrophonePermission()
            guard self.sessionGeneration == gen, self.isActive else { return }
            guard micOk else {
                abortStart(reason: "mic_denied", message: "Mikrofontillstånd saknas. Aktivera mikrofon i Inställningar.", speak: "Mikrofontillstånd saknas.")
                return
            }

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
            guard self.sessionGeneration == gen, self.isActive else { return }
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
                    guard let self, self.sessionGeneration == gen, self.isActive else { return }
                    switch result {
                    case .success:
                        self.controlLayer.reset()
                        self.lastHandledTurnResetCount = 0
                        self.lastHandledAimExploreCount = 0
                        self.shared.resetForSessionStart()
                        UIApplication.shared.isIdleTimerDisabled = true
                        self.startLockTimer()
                        self.startMetricsTimer()
                        self.startUploadTimer()
                        self.startNarrationTimer()
                        self.metrics.recordEvent("camera_started", detail: "preset=960x720_4x3_30fps yolo=\(self.stateMachine.yoloModelName)")
                        self.stateMachine.transition(
                            to: .listening,
                            message: "Aktiv. Lokal hindervarning och Ellen är igång."
                        )
                        self.audioEngine.triggerStartHaptic()
                        self.audioEngine.playStartChime()
                        if yoloStats == nil {
                            DispatchQueue.main.asyncAfter(deadline: .now() + 0.45) { [weak self] in
                                guard let self, self.sessionGeneration == gen, self.stateMachine.state == .listening else { return }
                                self.audioEngine.speakLocal("Varning: lokal säkerhetsmodell saknas.", urgent: false)
                            }
                        }

                        // Connect Layer 1 (Ellen Live) + passive GPS context asynchronously — NEVER blocks local Layer 2/3!
                        self.liveClient.connect(sessionId: self.metrics.sessionId)
                        self.locationProvider.start()

                        DispatchQueue.main.asyncAfter(deadline: .now() + 3.0) { [weak self] in
                            guard let self, self.sessionGeneration == gen, self.isActive else { return }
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
        sessionGeneration &+= 1
        let stopGen = sessionGeneration
        shared.markSessionStopped()
        isCameraPausedBySystem = false
        uiPocketLocked = false
        pendingGoAwayRotation = false
        hwDarkSecondsStreak = 0
        hwBrightSecondsStreak = 0

        lockTimer?.invalidate()
        lockTimer = nil
        metricsTimer?.invalidate()
        metricsTimer = nil
        uploadTimer?.invalidate()
        uploadTimer = nil
        narrationTimer?.invalidate()
        narrationTimer = nil
        torchAutoOffWorkItem?.cancel()
        torchAutoOffWorkItem = nil

        locationProvider.stop()
        liveClient.disconnect()
        cameraSession.liveStreamingEnabled = false
        audioEngine.preemptCloudAudioImmediately()
        audioEngine.playShutdownChime()
        cameraSession.stop()
        yoloDetector.setFinderTarget(nil)
        yoloDetector.setUserMoving(false)
        yoloDetector.resetTracking()
        controlLayer.reset()
        lastHandledTurnResetCount = 0
        lastHandledAimExploreCount = 0
        activeFinderLabelSv = nil
        finderExpiresAt = 0
        finderReachedStreak = 0

        DispatchQueue.main.asyncAfter(deadline: .now() + 1.50) { [weak self] in
            guard let self, self.sessionGeneration == stopGen, !self.isActive else { return }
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

    /// Manual local safety preemption test (<1 ms ring-buffer cloud preemption + alert tone + Taptic Engine kick).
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
                guard !self.shouldSuppressCosmeticUiUpdates else { return }
                let now = Date()
                guard now.timeIntervalSince(self.lastMicUiUpdate) >= 0.25 else { return }
                self.lastMicUiUpdate = now
                self.stateMachine.micLevelRms = rms
            }
        }

        let cam = self.cameraSession
        let control = self.controlLayer

        let pushFreshVoiceFrameAndOrientation: () -> Void = {
            let mot = control.currentMotionEstimate()
            live.sendMotionContext(
                pitchDeg: mot.pitchDeg,
                rollDeg: mot.rollDeg,
                headingDeg: mot.headingDeg,
                speedMps: mot.walkingSpeedMps,
                motionState: mot.state.rawValue
            )
            // Capture ONE fast, crisp 768px JPEG with runLocalVision=false so voice answers begin faster & YOLO11s retains 100% Neural Engine priority!
            cam.captureSnapshot(maxDim: 768.0, quality: 0.64, runLocalVision: false) { hiJpeg, _ in
                if let hiJpeg {
                    live.sendVideoFrame(hiJpeg, force: true)
                }
            }
        }

        // Delivered on `micEmitQueue` (NEVER on CoreAudio IO thread!)
        audioEngine.onMicPcm16kChunk = { pcm16k, rms in
            let action = shared.evaluateMicChunk(
                pcmChunk: pcm16k,
                rms: rms,
                cloudPlaying: audio.isCloudAudioPlaying,
                sinceCloudPlaybackDrained: audio.secondsSinceCloudPlaybackDrained,
                speakerVolume: audio.currentOutputVolume,
                localPlaying: audio.isLocalAudioPlaying,
                liveReady: live.isLiveReady,
                externalHeadsetOrGlasses: audio.isExternalHeadsetOrGlassesRoute,
                voiceProcActive: audio.voiceProcessingEnabled
            )
            switch action {
            case .ignore:
                break
            case .sendAudio(let chunks):
                for ch in chunks {
                    live.sendAudioPcm16k(ch)
                }
            case .openAndSendAudio(let chunks, let shouldCaptureHiRes):
                for ch in chunks {
                    live.sendAudioPcm16k(ch)
                }
                if shouldCaptureHiRes {
                    pushFreshVoiceFrameAndOrientation()
                }
            case .bargeInAndSendAudio(let chunks, let shouldCaptureHiRes):
                audio.preemptCloudAudioImmediately()
                live.sendLocalPreempt()
                for ch in chunks {
                    live.sendAudioPcm16k(ch)
                }
                if shouldCaptureHiRes {
                    pushFreshVoiceFrameAndOrientation()
                }
            case .sendStreamEnd:
                let mot = control.currentMotionEstimate()
                live.sendMotionContext(
                    pitchDeg: mot.pitchDeg,
                    rollDeg: mot.rollDeg,
                    headingDeg: mot.headingDeg,
                    speedMps: mot.walkingSpeedMps,
                    motionState: mot.state.rawValue
                )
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
        let control = self.controlLayer

        locationProvider.onAuthorizationStatus = { [weak self] status in
            live.sendLocationStatus(status)
            DispatchQueue.main.async {
                self?.metrics.recordEvent("gps_auth", detail: status)
            }
        }

        locationProvider.onLocationSnapshot = { [weak self] snapshot in
            live.sendLocationContext(snapshot)
            DispatchQueue.main.async {
                guard let self else { return }
                let addrParts = [snapshot.street, snapshot.houseNumber, snapshot.city].compactMap { $0 }
                let summary = addrParts.isEmpty
                    ? String(format: "fix_acc=%.0fm", snapshot.accuracyMeters)
                    : "\(addrParts.joined(separator: " ")) (±\(Int(snapshot.accuracyMeters.rounded()))m)"
                if summary != self.lastLoggedGpsSummary {
                    self.lastLoggedGpsSummary = summary
                    self.metrics.recordEvent("gps_fix", detail: String(summary.prefix(80)))
                }
            }
        }

        liveClient.onRequestLocationRefresh = { [weak self] in
            self?.locationProvider.requestImmediateFix()
        }

        // Strict on-demand 1024px Apple Vision fine-print OCR + barcode + small-object detail scan ONLY when Ellen invokes `get_local_detail_reading`!
        liveClient.onRequestLocalDetail = { [weak self] in
            guard let self else { return }
            self.cameraSession.captureSnapshot(maxDim: 1024.0, quality: 0.74, runLocalVision: true) { hiJpeg, vision in
                if let hiJpeg {
                    live.sendVideoFrame(hiJpeg, force: true)
                }
                live.sendVisionContext(
                    localOcrText: vision?.recognizedText,
                    barcodeSummary: vision?.barcodeSummary
                )
            }
        }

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
            if isReconnect {
                // Immediately push latest JPEG so reconnected Gemini Live session has current visual context!
                let snap = shared.snapshotForPrompt()
                if let jpeg = snap.jpeg {
                    live.sendVideoFrame(jpeg, force: true)
                }
                return
            }
            guard shared.takeStartupNarrationSlot() else { return }
            // Wait 1.15s so the warm Apple Pay start chime settles cleanly, then Ellen's voice directly describes what is ahead!
            DispatchQueue.main.asyncAfter(deadline: .now() + 1.15) { [weak self] in
                guard let self, self.isActive, self.liveClient.isLiveReady else { return }
                let now = CACurrentMediaTime()
                let snap = self.shared.snapshotForPrompt(now: now)
                guard !snap.localLocked, !snap.awaitingReply, !self.audioEngine.isCloudAudioPlaying else { return }
                self.cameraSession.captureSnapshot(maxDim: 768.0, quality: 0.66, runLocalVision: false) { [weak self] hiJpeg, _ in
                    DispatchQueue.main.async {
                        guard let self, self.isActive, self.liveClient.isLiveReady else { return }
                        let sendNow = CACurrentMediaTime()
                        let freshSnap = self.shared.snapshotForPrompt(now: sendNow)
                        guard !freshSnap.localLocked, !freshSnap.awaitingReply, !self.audioEngine.isCloudAudioPlaying else { return }
                        if let jpeg = hiJpeg ?? freshSnap.jpeg {
                            self.liveClient.sendVideoFrame(jpeg, force: true)
                        }
                        let motion = self.controlLayer.currentMotionEstimate()
                        let syncCtx = self.controlLayer.buildSyncContext(obstacles: freshSnap.obstacles, now: sendNow)
                        self.shared.markPromptSent(now: sendNow)
                        self.liveClient.sendTurnPrompt(
                            type: "start",
                            pitchDeg: motion.pitchDeg,
                            rollDeg: motion.rollDeg,
                            headingDeg: motion.headingDeg,
                            speedMps: motion.walkingSpeedMps,
                            motionState: motion.state.rawValue,
                            syncContext: syncCtx
                        )
                    }
                }
            }
        }

        // Incoming 24 kHz Gemini Live PCM -> crash-proof AVAudioSourceNode ring buffer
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
                if self.pendingGoAwayRotation && self.isActive {
                    self.pendingGoAwayRotation = false
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.35) { [weak self] in
                        guard let self, self.isActive else { return }
                        self.liveClient.rotateSessionCleanly()
                    }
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

        liveClient.onStairsDownAlert = { [weak self] _ in
            control.noteCloudDownwardStairHint()
            DispatchQueue.main.async {
                guard let self, self.isActive else { return }
                let now = CACurrentMediaTime()
                let snap = self.shared.snapshotForPrompt(now: now)
                let motion = self.controlLayer.currentMotionEstimate()
                // Safety net: if user is actively walking toward downward stairs and local Layer 3 has not just stopped them,
                // immediately escalate to a local acute stop rather than waiting for casual cloud narration to finish!
                if motion.state == .walking &&
                    motion.walkingSpeedMps >= 0.22 &&
                    !self.stateMachine.isLocalWarningLocked &&
                    snap.sinceStop >= 5.5
                {
                    let msg = "Stanna!"
                    self.shared.markLocalPreempt(lockSeconds: 1.35, now: now)
                    self.audioEngine.preemptCloudAudioImmediately()
                    self.liveClient.sendLocalPreempt()
                    self.stateMachine.transition(to: .acuteStop, message: msg, lockSeconds: 1.25)
                    self.audioEngine.triggerStairsStopHaptic()
                    self.audioEngine.playStopAlertTone(pan: 0)
                    self.audioEngine.speakLocal(msg, urgent: true, pan: 0)
                    let detail = String(format: "cloud_stair_hint:Trappa nedåt spoken=\"Stanna!\" v=%.2f", motion.walkingSpeedMps)
                    self.metrics.recordAutoAlert(level: .acuteStop, detail: detail, preemptMs: 0.1)
                    self.flushTelemetry(eventTag: "ios_stop", eventDetail: detail, includeSnapshot: true)
                    self.scheduleYoloAfterStopPrompt(labelSv: "Trappa nedåt", directionSv: "rakt fram", approxMeters: 1.2, isShortStop: true)
                } else {
                    self.audioEngine.triggerStairsStopHaptic()
                }
            }
        }

        liveClient.onBookmarkCaptured = { [weak self] note in
            audio.triggerBookmarkHaptic()
            DispatchQueue.main.async {
                self?.metrics.recordEvent("bookmark_ok", detail: String(note.prefix(64)))
            }
        }

        liveClient.onGoAway = { [weak self] in
            DispatchQueue.main.async {
                guard let self, self.isActive else { return }
                if !self.audioEngine.isCloudAudioPlaying {
                    self.pendingGoAwayRotation = false
                    self.liveClient.rotateSessionCleanly()
                } else {
                    self.pendingGoAwayRotation = true
                }
            }
        }

        liveClient.onToolLookupAck = { [weak self] _ in
            DispatchQueue.main.async {
                guard let self, self.isActive, !self.stateMachine.isLocalWarningLocked else { return }
                self.audioEngine.playLookupTick()
            }
        }

        liveClient.onToolCall = { [weak self] callId, name, args in
            if name == "end_navigation_session" {
                live.sendToolResponse(id: callId, name: name, response: ["result": "Session avslutad"])
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.95) { [weak self] in
                    if let self, self.isActive {
                        self.stopSession()
                    }
                }
            } else if name == "set_flashlight" {
                let wantOn = (args["enabled"] as? Bool) ?? true
                let rawDuration: Double? = {
                    if let n = args["duration_seconds"] as? NSNumber {
                        return n.doubleValue
                    }
                    if let d = args["duration_seconds"] as? Double {
                        return d
                    }
                    if let i = args["duration_seconds"] as? Int {
                        return Double(i)
                    }
                    if let s = args["duration_seconds"] as? String,
                       let d = Double(s.trimmingCharacters(in: .whitespacesAndNewlines))
                    {
                        return d
                    }
                    return nil
                }()
                let clampedDurationSec: Double? = {
                    guard wantOn, let d = rawDuration, d.isFinite, d >= 1.0 else { return nil }
                    return min(600.0, d)
                }()
                DispatchQueue.main.async { [weak self] in
                    guard let self, self.isActive else { return }
                    self.torchAutoOffWorkItem?.cancel()
                    self.torchAutoOffWorkItem = nil
                    self.manualTorchOverride = wantOn
                    self.autoTorchActive = wantOn
                    self.cameraSession.setTorch(enabled: wantOn, level: 0.45) { [weak self] actual in
                        DispatchQueue.main.async {
                            if actual, let self, self.isActive, let dur = clampedDurationSec {
                                let secsInt = Int(dur.rounded())
                                let work = DispatchWorkItem { [weak self] in
                                    guard let self else { return }
                                    self.torchAutoOffWorkItem = nil
                                    guard self.isActive else { return }
                                    self.manualTorchOverride = false
                                    self.autoTorchActive = false
                                    self.cameraSession.setTorch(enabled: false, level: 0.45)
                                    self.metrics.recordEvent("voice_torch", detail: "auto_off_\(secsInt)s")
                                }
                                self.torchAutoOffWorkItem = work
                                DispatchQueue.main.asyncAfter(deadline: .now() + dur, execute: work)
                                live.sendToolResponse(
                                    id: callId,
                                    name: name,
                                    response: ["result": "Lampan är tänd i \(secsInt) sekunder och släcks automatiskt"]
                                )
                            } else {
                                live.sendToolResponse(
                                    id: callId,
                                    name: name,
                                    response: ["result": actual ? "Lampan är tänd" : "Lampan är släckt"]
                                )
                            }
                        }
                    }
                    if let dur = clampedDurationSec {
                        self.metrics.recordEvent("voice_torch", detail: "on_\(Int(dur.rounded()))s")
                    } else {
                        self.metrics.recordEvent("voice_torch", detail: wantOn ? "on" : "off")
                    }
                }
            } else if name == "set_object_finder" {
                let rawTarget = (args["target"] as? String) ?? "off"
                DispatchQueue.main.async { [weak self] in
                    guard let self, self.isActive else { return }
                    if let labelSv = self.yoloDetector.setFinderTarget(rawTarget) {
                        self.activeFinderLabelSv = labelSv
                        self.finderExpiresAt = CACurrentMediaTime() + 30.0
                        self.lastFinderPingAt = 0
                        self.finderReachedStreak = 0
                        self.metrics.recordEvent("object_finder_on", detail: "\(rawTarget)->\(labelSv)")
                        live.sendToolResponse(
                            id: callId,
                            name: name,
                            response: ["result": "Ljudfyr aktiv i 30 sekunder mot \(labelSv)"]
                        )
                    } else {
                        self.yoloDetector.setFinderTarget(nil)
                        self.activeFinderLabelSv = nil
                        self.finderExpiresAt = 0
                        self.finderReachedStreak = 0
                        self.metrics.recordEvent("object_finder_off", detail: rawTarget)
                        live.sendToolResponse(
                            id: callId,
                            name: name,
                            response: ["result": "Ljudfyr avstängd"]
                        )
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

        // Priority 4 (strictly below Stop, Caution, and Speech): 30 FPS 3D Stereo Acoustic Object/Opening Homing Beacon ("Ljudfyr")
        yoloDetector.onFinderMatch = { [weak self] match in
            DispatchQueue.main.async {
                guard let self, self.isActive, let activeLabel = self.activeFinderLabelSv else { return }
                let now = CACurrentMediaTime()
                if now >= self.finderExpiresAt {
                    self.yoloDetector.setFinderTarget(nil)
                    self.activeFinderLabelSv = nil
                    self.finderExpiresAt = 0
                    self.finderReachedStreak = 0
                    return
                }
                // Never interfere with acute stop, caution, local speech, or cloud speech!
                guard !self.stateMachine.isLocalWarningLocked,
                      !self.audioEngine.isLocalAudioPlaying,
                      !self.audioEngine.isCloudAudioPlaying else { return }

                guard let m = match else {
                    self.finderReachedStreak = 0
                    return
                }

                let reachThresholdM: Double = ["cup", "bottle", "bowl", "remote", "cell phone", "book", "door handle"].contains(m.targetKey) ? 0.52 : 0.85
                if m.targetKey != "open_path" && m.centeredness >= 0.72 && m.distanceM <= reachThresholdM {
                    self.finderReachedStreak += 1
                    if self.finderReachedStreak >= 3 {
                        self.yoloDetector.setFinderTarget(nil)
                        self.activeFinderLabelSv = nil
                        self.finderExpiresAt = 0
                        self.finderReachedStreak = 0
                        self.audioEngine.triggerBookmarkHaptic()
                        self.audioEngine.playFinderLockedChime(pan: m.pan)
                        self.audioEngine.speakLocal("Framme vid \(activeLabel).", urgent: false, delaySeconds: 0.14, pan: m.pan)
                        self.metrics.recordEvent("object_finder_reached", detail: "\(m.targetKey) d=\(String(format: "%.2f", m.distanceM))m")
                        return
                    }
                } else {
                    self.finderReachedStreak = 0
                }

                let proximity = Float(max(0.0, min(1.0, 1.0 - (m.distanceM - 0.35) / 2.8)))
                let interval = 0.78 - 0.34 * Double(m.centeredness) - 0.16 * Double(proximity)
                if (now - self.lastFinderPingAt) >= max(0.26, interval) {
                    self.lastFinderPingAt = now
                    self.audioEngine.playFinderBeaconPing(
                        pan: m.pan,
                        centeredness: m.centeredness,
                        proximity: proximity
                    )
                    if m.centeredness >= 0.82 && (now - self.lastFinderHapticAt) >= 0.85 {
                        self.lastFinderHapticAt = now
                        self.audioEngine.triggerBookmarkHaptic()
                    }
                }
            }
        }

        cameraSession.onFpsUpdate = { [weak self] fps, worstMs in
            DispatchQueue.main.async {
                guard let self else { return }
                self.stateMachine.cameraFps = fps
                self.stateMachine.worstFrameMs = worstMs
                if !self.shouldSuppressCosmeticUiUpdates {
                    self.stateMachine.thermalLabelSv = MetricsRecorder.thermalLabelSv(ProcessInfo.processInfo.thermalState)
                }
            }
        }

        // Background ~1.0–2.0s JPEG stream -> Layer 1 (Gemini Live)
        cameraSession.onLiveJpegFrame = { jpegData in
            if shared.storeLiveJpeg(jpegData) {
                live.sendVideoFrame(jpegData)
            }
        }

        // Layer 3: 50 Hz CoreMotion step detection + gyro/compass heading + 90°/180° turn reset + 28°+ aim-pan detection
        cameraSession.onMotionReading = { [weak self] reading in
            let estimate = control.ingestMotion(reading)
            let activelyWalking = (estimate.state == .walking && estimate.walkingSpeedMps >= 0.20)
            // Wake 3D-Depth GPU immediately (<33 ms) at earliest movement/turn onset (>= 0.08 m/s or non-stationary)
            // so a fresh depth map is ready BEFORE walking speed reaches 0.22 m/s, while sleeping at 0 Hz when genuinely still!
            let depthMotionAwake = (estimate.state != .stationary || estimate.walkingSpeedMps >= 0.08)
            yolo.setUserMoving(depthMotionAwake)
            shared.setUserStationary(!activelyWalking)
            DispatchQueue.main.async {
                guard let self else { return }
                self.latestPitchDeg = estimate.pitchDeg
                self.metrics.updateMotion(estimate)
                if estimate.turnResetCount > self.lastHandledTurnResetCount {
                    self.lastHandledTurnResetCount = estimate.turnResetCount
                    self.lastHandledAimExploreCount = estimate.aimExploreCount
                    self.yoloDetector.clearTracksOnTurn()
                    let dirWord = estimate.lastCompletedTurnDeg >= 0 ? "vänster" : "höger"
                    self.metrics.recordEvent(
                        "turn_completed",
                        detail: String(format: "%.0f° (%@)", abs(estimate.lastCompletedTurnDeg), dirWord)
                    )
                    if !self.shared.isUserActivelySpeakingQuestion() {
                        self.scheduleTurnViewPrompt()
                    }
                } else if estimate.aimExploreCount > self.lastHandledAimExploreCount {
                    self.lastHandledAimExploreCount = estimate.aimExploreCount
                    self.metrics.recordEvent(
                        "aim_explore",
                        detail: String(format: "pitch=%.0f° v=%.2f", estimate.pitchDeg, estimate.walkingSpeedMps)
                    )
                    if !self.shared.isUserActivelySpeakingQuestion() {
                        self.scheduleAimExplorePrompt()
                    }
                }
                guard !self.shouldSuppressCosmeticUiUpdates else { return }
                let now = Date()
                guard now.timeIntervalSince(self.lastMotionUiUpdate) >= 0.25 else { return }
                self.lastMotionUiUpdate = now
                self.stateMachine.motionActive = true
                self.stateMachine.pitchDegrees = estimate.pitchDeg
                self.stateMachine.walkingSpeedMps = estimate.walkingSpeedMps
                self.stateMachine.stepCount = estimate.totalSteps
            }
        }

        cameraSession.onCameraInterruption = { [weak self] isInterrupted, reason in
            DispatchQueue.main.async {
                guard let self, self.isActive else { return }
                let now = CACurrentMediaTime()
                if isInterrupted {
                    let becamePaused = !self.isCameraPausedBySystem
                    self.isCameraPausedBySystem = true
                    self.metrics.recordEvent("camera_paused", detail: reason)
                    self.stateMachine.cameraFps = 0
                    if becamePaused {
                        self.liveClient.sendCameraState(paused: true, reason: reason)
                    }
                    if (now - self.lastCameraPauseWarnedAt) >= 12.0 {
                        self.lastCameraPauseWarnedAt = now
                        self.audioEngine.preemptCloudAudioImmediately()
                        self.audioEngine.triggerCautionHaptic()
                        self.audioEngine.speakLocal("Varning! Kameran pausades. Lås upp skärmen.", urgent: true)
                    }
                } else {
                    let wasPaused = self.isCameraPausedBySystem
                    self.isCameraPausedBySystem = false
                    self.shared.markCameraFrameArrived(now: now)
                    self.audioEngine.ensureRunning(reason: "camera_interruption_ended")
                    self.metrics.recordEvent("camera_resumed", detail: reason)
                    if wasPaused {
                        self.liveClient.sendCameraState(paused: false, reason: reason)
                        self.audioEngine.speakLocal("Kameran är aktiv igen.", urgent: false)
                    }
                }
            }
        }

        // Layer 2: Non-queuing camera frame -> CoreML YOLO11s-384 (ANE) + async DepthAnythingV2 (GPU)
        cameraSession.onFrame = { [weak self] pixelBuffer, timestamp in
            shared.markCameraFrameArrived(now: timestamp)
            if let self, self.isCameraPausedBySystem {
                DispatchQueue.main.async {
                    guard self.isActive, self.isCameraPausedBySystem else { return }
                    self.isCameraPausedBySystem = false
                    self.audioEngine.ensureRunning(reason: "camera_frames_resumed")
                    self.liveClient.sendCameraState(paused: false, reason: "frames_flowing")
                    self.metrics.recordEvent("camera_resumed", detail: "frames_flowing")
                    self.audioEngine.speakLocal("Kameran är aktiv igen.", urgent: false)
                }
            }
            yolo.processFrame(pixelBuffer, timestamp: timestamp)
        }

        // Layer 2 -> Layer 3 decision -> Layer 3 priority-enforced local preemption + voice/haptic
        yoloDetector.onDetections = { [weak self] obstacles, visualMetrics, depthMetrics, stats in
            let tDecisionStart = CACurrentMediaTime()
            shared.storeObstacles(obstacles)

            let cloudLiveReady = live.isLiveReady
            let decision = control.evaluate(
                obstacles: obstacles,
                visualMetrics: visualMetrics,
                depthMetrics: depthMetrics,
                isCloudLiveReady: cloudLiveReady,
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
                let motionNow = control.currentMotionEstimate()
                let currentWalkSpeed = motionNow.walkingSpeedMps
                let isStationaryNow = (motionNow.state != .walking || currentWalkSpeed < 0.22)
                let isVehicleHazard = ["Bil", "Buss", "Lastbil", "Motorcykel", "Cykel", "Tåg"].contains(decision.obstacleLabelSv ?? "")
                // Double safety belt: never let a non-vehicle stop interrupt the user's voice question while standing still!
                if isStationaryNow && !isVehicleHazard && shared.isUserActivelySpeakingQuestion(now: tDecisionStart) {
                    return
                }
                let stereoPan = DuplexAudioEngine.panForDirectionSv(decision.directionSv)
                if decision.level == .acuteStop {
                    let isShortStop = (msg == "Stanna!")
                    let preemptLockSec: Double = isShortStop ? 1.35 : 2.35
                    let uiLockSec: Double = isShortStop ? 1.25 : 2.15
                    // HARD <0.01 MS PREEMPTION VIA RING BUFFER BEFORE HOPPING TO MAIN THREAD!
                    shared.markLocalPreempt(lockSeconds: preemptLockSec, now: tDecisionStart)
                    audio.preemptCloudAudioImmediately()
                    live.sendLocalPreempt()
                    let preemptMs = (CACurrentMediaTime() - tDecisionStart) * 1000.0

                    DispatchQueue.main.async {
                        guard let self, self.isActive else { return }
                        self.stateMachine.transition(to: .acuteStop, message: msg, lockSeconds: uiLockSec)
                        let isStairHazard = decision.obstacleLabelSv?.contains("Trappa") == true
                        if isStairHazard {
                            self.audioEngine.triggerStairsStopHaptic()
                        } else {
                            self.audioEngine.triggerStopHaptic()
                        }
                        self.audioEngine.playStopAlertTone(pan: stereoPan)
                        self.audioEngine.speakLocal(msg, urgent: true, pan: stereoPan)

                        let tag = decision.sourceTag ?? "?"
                        let labelSv = decision.obstacleLabelSv ?? "Hinder"
                        let dirSv = decision.directionSv ?? "framför"
                        let distM = decision.distanceM ?? 1.0
                        let detail = String(
                            format: "%@:%@ spoken=\"%@\" d=%.1fm ttc=%.1fs v=%.2f conf=%.2f pre=%.2fms",
                            tag,
                            labelSv,
                            msg,
                            distM,
                            decision.timeToCollisionSec ?? 0,
                            currentWalkSpeed,
                            decision.confidence ?? 0,
                            preemptMs
                        )
                        self.metrics.updateYoloStats(stats, topObstacle: topSummary, depthSummary: depthSummary)
                        self.metrics.recordAutoAlert(level: .acuteStop, detail: detail, preemptMs: preemptMs)
                        self.flushTelemetry(eventTag: "ios_stop", eventDetail: detail, includeSnapshot: true)

                        self.scheduleYoloAfterStopPrompt(
                            labelSv: labelSv,
                            directionSv: dirSv,
                            approxMeters: distM,
                            isShortStop: isShortStop
                        )
                    }
                } else if decision.level == .caution {
                    shared.markLocalPreempt(lockSeconds: 1.6, now: tDecisionStart)
                    audio.preemptCloudAudioImmediately()
                    live.sendLocalPreempt()

                    DispatchQueue.main.async {
                        guard let self, self.isActive else { return }
                        if self.stateMachine.transition(to: .caution, message: msg, lockSeconds: 1.5) {
                            self.audioEngine.triggerCautionHaptic()
                            self.audioEngine.playCautionPing(pan: stereoPan)
                            self.audioEngine.speakLocal(msg, urgent: false, delaySeconds: 0.07, pan: stereoPan)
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
            } else if let safetyNotice = decision.safetyNoticeMessage {
                DispatchQueue.main.async {
                    guard let self,
                          self.isActive,
                          !self.stateMachine.isLocalWarningLocked,
                          !self.audioEngine.isCloudAudioPlaying else { return }
                    self.audioEngine.triggerCautionHaptic()
                    self.audioEngine.speakLocal(safetyNotice, urgent: false)
                    self.metrics.recordEvent("safety_notice", detail: safetyNotice)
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

            // v0.6.5: Automatic flashlight disabled — rear torch ONLY turns on when the user explicitly requests it by voice ("Tänd lampan").

            if decision.didPassDoorway && !decision.shouldSpeakNow {
                DispatchQueue.main.async {
                    self?.scheduleNewRoomPrompt()
                }
            }

            DispatchQueue.main.async {
                guard let self else { return }
                self.metrics.updateYoloStats(stats, topObstacle: topSummary, depthSummary: depthSummary)
                guard !self.shouldSuppressCosmeticUiUpdates else { return }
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

    private func scheduleNewRoomPrompt() {
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.42) { [weak self] in
            guard let self, self.isActive, !self.isCameraPausedBySystem, self.liveClient.isLiveReady else { return }
            let now = CACurrentMediaTime()
            let snap = self.shared.snapshotForPrompt(now: now)
            guard snap.sessionAgeSec >= 5.0,
                  !snap.localLocked,
                  !snap.awaitingReply,
                  !snap.userQuestionActive,
                  snap.sinceLastPrompt >= 3.8,
                  !self.audioEngine.isCloudAudioPlaying else { return }

            // Capture a fresh post-doorway 768px JPEG (runLocalVision=false so Neural Engine stays 100% dedicated to YOLO11s!)
            self.cameraSession.captureSnapshot(maxDim: 768.0, quality: 0.66, runLocalVision: false) { [weak self] hiJpeg, _ in
                DispatchQueue.main.async {
                    guard let self, self.isActive, !self.isCameraPausedBySystem, self.liveClient.isLiveReady else { return }
                    let sendTime = CACurrentMediaTime()
                    let freshSnap = self.shared.snapshotForPrompt(now: sendTime)
                    guard !freshSnap.localLocked,
                          !freshSnap.awaitingReply,
                          !freshSnap.userQuestionActive,
                          freshSnap.sinceLastPrompt >= 3.5,
                          !self.audioEngine.isCloudAudioPlaying else { return }

                    if let jpeg = hiJpeg ?? freshSnap.jpeg {
                        self.liveClient.sendVideoFrame(jpeg, force: true)
                    }
                    let motion = self.controlLayer.currentMotionEstimate()
                    let syncCtx = self.controlLayer.buildSyncContext(obstacles: freshSnap.obstacles, now: sendTime)
                    self.shared.markPromptSent(now: sendTime)
                    self.liveClient.sendTurnPrompt(
                        type: "new_room",
                        pitchDeg: motion.pitchDeg,
                        rollDeg: motion.rollDeg,
                        headingDeg: motion.headingDeg,
                        speedMps: motion.walkingSpeedMps,
                        motionState: motion.state.rawValue,
                        syncContext: syncCtx
                    )
                    self.metrics.recordEvent("doorway_new_room", detail: "auto_room_overview_fresh768")
                }
            }
        }
    }

    private func scheduleTurnViewPrompt() {
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.50) { [weak self] in
            guard let self, self.isActive, !self.isCameraPausedBySystem, self.liveClient.isLiveReady else { return }
            let now = CACurrentMediaTime()
            let snap = self.shared.snapshotForPrompt(now: now)
            guard snap.sessionAgeSec >= 4.5,
                  !snap.localLocked,
                  !snap.awaitingReply,
                  !snap.userQuestionActive,
                  snap.sinceLastPrompt >= 2.6,
                  !self.audioEngine.isCloudAudioPlaying else { return }

            self.cameraSession.captureSnapshot(maxDim: 768.0, quality: 0.66, runLocalVision: false) { [weak self] hiJpeg, _ in
                DispatchQueue.main.async {
                    guard let self, self.isActive, !self.isCameraPausedBySystem, self.liveClient.isLiveReady else { return }
                    let sendTime = CACurrentMediaTime()
                    let freshSnap = self.shared.snapshotForPrompt(now: sendTime)
                    guard !freshSnap.localLocked,
                          !freshSnap.awaitingReply,
                          !freshSnap.userQuestionActive,
                          freshSnap.sinceLastPrompt >= 2.4,
                          !self.audioEngine.isCloudAudioPlaying else { return }

                    if let jpeg = hiJpeg ?? freshSnap.jpeg {
                        self.liveClient.sendVideoFrame(jpeg, force: true)
                    }
                    let motion = self.controlLayer.currentMotionEstimate()
                    let syncCtx = self.controlLayer.buildSyncContext(obstacles: freshSnap.obstacles, now: sendTime)
                    self.shared.markPromptSent(now: sendTime)
                    self.liveClient.sendTurnPrompt(
                        type: "turn_view",
                        pitchDeg: motion.pitchDeg,
                        rollDeg: motion.rollDeg,
                        headingDeg: motion.headingDeg,
                        speedMps: motion.walkingSpeedMps,
                        motionState: motion.state.rawValue,
                        syncContext: syncCtx
                    )
                }
            }
        }
    }

    private func scheduleAimExplorePrompt() {
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.22) { [weak self] in
            guard let self, self.isActive, !self.isCameraPausedBySystem, self.liveClient.isLiveReady else { return }
            let now = CACurrentMediaTime()
            let snap = self.shared.snapshotForPrompt(now: now)
            guard snap.sessionAgeSec >= 4.5,
                  !snap.localLocked,
                  !snap.awaitingReply,
                  !snap.userQuestionActive,
                  snap.sinceLastPrompt >= 2.5,
                  !self.audioEngine.isCloudAudioPlaying,
                  !self.audioEngine.isLocalAudioPlaying,
                  self.audioEngine.secondsSinceCloudPlaybackDrained >= 1.3 else { return }

            self.cameraSession.captureSnapshot(maxDim: 768.0, quality: 0.66, runLocalVision: false) { [weak self] hiJpeg, _ in
                DispatchQueue.main.async {
                    guard let self, self.isActive, self.liveClient.isLiveReady else { return }
                    let sendTime = CACurrentMediaTime()
                    let freshSnap = self.shared.snapshotForPrompt(now: sendTime)
                    guard !freshSnap.localLocked,
                          !freshSnap.awaitingReply,
                          !freshSnap.userQuestionActive,
                          freshSnap.sinceLastPrompt >= 2.3,
                          !self.audioEngine.isCloudAudioPlaying,
                          !self.audioEngine.isLocalAudioPlaying else { return }

                    if let jpeg = hiJpeg ?? freshSnap.jpeg {
                        self.liveClient.sendVideoFrame(jpeg, force: true)
                    }
                    let motion = self.controlLayer.currentMotionEstimate()
                    let syncCtx = self.controlLayer.buildSyncContext(obstacles: freshSnap.obstacles, now: sendTime)
                    self.shared.markPromptSent(now: sendTime)
                    self.liveClient.sendTurnPrompt(
                        type: "turn_view",
                        pitchDeg: motion.pitchDeg,
                        rollDeg: motion.rollDeg,
                        headingDeg: motion.headingDeg,
                        speedMps: motion.walkingSpeedMps,
                        motionState: motion.state.rawValue,
                        syncContext: syncCtx
                    )
                }
            }
        }
    }

    private func scheduleYoloAfterStopPrompt(
        labelSv: String,
        directionSv: String,
        approxMeters: Double,
        isShortStop: Bool = false
    ) {
        let gen = shared.currentStopGeneration()
        let handoverDelaySec: Double = isShortStop ? 0.90 : 1.75
        DispatchQueue.main.asyncAfter(deadline: .now() + handoverDelaySec) { [weak self] in
            guard let self, self.isActive, self.liveClient.isLiveReady else { return }
            let now = CACurrentMediaTime()
            let snap = self.shared.snapshotForPrompt(now: now)
            guard snap.stopGen == gen else { return }
            // Never collide with user speech if the user is already speaking or asking a question!
            if snap.userQuestionActive {
                if !self.audioEngine.isLocalAudioPlaying {
                    self.shared.releaseLocalLockAfterHandover()
                }
                return
            }

            self.cameraSession.captureSnapshot(maxDim: 768.0, quality: 0.66, runLocalVision: false) { [weak self] hiJpeg, _ in
                DispatchQueue.main.async {
                    guard let self, self.isActive, self.liveClient.isLiveReady else { return }
                    let sendNow = CACurrentMediaTime()
                    let freshSnap = self.shared.snapshotForPrompt(now: sendNow)
                    guard freshSnap.stopGen == gen else { return }
                    if freshSnap.userQuestionActive {
                        if !self.audioEngine.isLocalAudioPlaying {
                            self.shared.releaseLocalLockAfterHandover()
                        }
                        return
                    }

                    if let jpeg = hiJpeg ?? freshSnap.jpeg {
                        self.liveClient.sendVideoFrame(jpeg, force: true)
                    }
                    let dirEn = directionSv == "till vänster" ? "left" : (directionSv == "till höger" ? "right" : "center")
                    let motion = self.controlLayer.currentMotionEstimate()
                    let syncCtx = self.controlLayer.buildSyncContext(obstacles: freshSnap.obstacles, now: sendNow)
                    self.shared.markPromptSent(clearLocalLock: true, now: sendNow)
                    self.liveClient.sendTurnPrompt(
                        type: "yolo_after_stop",
                        pitchDeg: motion.pitchDeg,
                        rollDeg: motion.rollDeg,
                        headingDeg: motion.headingDeg,
                        speedMps: motion.walkingSpeedMps,
                        motionState: motion.state.rawValue,
                        syncContext: syncCtx,
                        extra: [
                            "labelSv": labelSv,
                            "direction": dirEn,
                            "approxMeters": approxMeters,
                            "shortStop": isShortStop
                        ]
                    )
                }
            }
        }
    }

    private func startNarrationTimer() {
        narrationTimer?.invalidate()
        narrationTimer = Timer.scheduledTimer(withTimeInterval: 0.75, repeats: true) { [weak self] _ in
            Task { @MainActor in
                self?.maybeSendWalkAheadPrompt()
            }
        }
    }

    private func maybeSendWalkAheadPrompt() {
        guard isActive, !isCameraPausedBySystem, liveClient.isLiveReady, !audioEngine.isCloudAudioPlaying, !audioEngine.isLocalAudioPlaying else { return }
        let motion = controlLayer.currentMotionEstimate()
        guard motion.state == .walking, motion.walkingSpeedMps >= 0.24, motion.isCameraAimedForward else { return }

        let now = CACurrentMediaTime()
        let snap = shared.snapshotForPrompt(now: now)

        // Responsive ~4.8s outdoor/indoor walking cadence — strictly blocked during & for 6.0s after any user voice question!
        guard snap.sessionAgeSec >= 6.5,
              !snap.localLocked,
              !snap.awaitingReply,
              !snap.userQuestionActive,
              snap.sinceStop >= 3.6,
              snap.sinceCloudAudio >= 2.6,
              audioEngine.secondsSinceCloudPlaybackDrained >= 2.0,
              snap.sinceLastPrompt >= 4.2,
              snap.sinceWalkAhead >= 4.8 else { return }

        cameraSession.captureSnapshot(maxDim: 640.0, quality: 0.62, runLocalVision: false) { [weak self] freshJpeg, _ in
            DispatchQueue.main.async {
                guard let self,
                      self.isActive,
                      self.liveClient.isLiveReady,
                      !self.audioEngine.isCloudAudioPlaying,
                      !self.audioEngine.isLocalAudioPlaying else { return }
                let sendTime = CACurrentMediaTime()
                let freshSnap = self.shared.snapshotForPrompt(now: sendTime)
                guard !freshSnap.localLocked,
                      !freshSnap.awaitingReply,
                      !freshSnap.userQuestionActive,
                      freshSnap.sinceLastPrompt >= 4.0,
                      freshSnap.sinceWalkAhead >= 4.6 else { return }

                if let jpeg = freshJpeg ?? freshSnap.jpeg {
                    self.liveClient.sendVideoFrame(jpeg, force: true)
                }
                let latestMotion = self.controlLayer.currentMotionEstimate()
                let syncCtx = self.controlLayer.buildSyncContext(obstacles: freshSnap.obstacles, now: sendTime)
                self.shared.markPromptSent(isWalkAhead: true, now: sendTime)
                self.liveClient.sendTurnPrompt(
                    type: "walk_ahead",
                    pitchDeg: latestMotion.pitchDeg,
                    rollDeg: latestMotion.rollDeg,
                    headingDeg: latestMotion.headingDeg,
                    speedMps: latestMotion.walkingSpeedMps,
                    motionState: latestMotion.state.rawValue,
                    syncContext: syncCtx,
                    extra: ["interrupt": false]
                )
            }
        }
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

                if self.isActive && self.stateMachine.state != .loading {
                    let now = CACurrentMediaTime()
                    let frameStaleSec = self.shared.secondsSinceLastCameraFrame(now: now)
                    // 0. Silent foreground self-heal at 1.6s before ever raising a camera alarm!
                    if frameStaleSec >= 1.6 &&
                        UIApplication.shared.applicationState == .active &&
                        (now - self.lastAutoCameraHealAt) >= 3.0
                    {
                        self.lastAutoCameraHealAt = now
                        self.metrics.recordEvent("camera_auto_heal", detail: String(format: "stale=%.1fs", frameStaleSec))
                        self.cameraSession.forceResumeCapture()
                    }
                    if frameStaleSec >= 4.2 {
                        let becamePaused = !self.isCameraPausedBySystem
                        self.isCameraPausedBySystem = true
                        self.stateMachine.cameraFps = 0
                        if becamePaused {
                            self.liveClient.sendCameraState(paused: true, reason: "watchdog_stale")
                        }
                        if (now - self.lastCameraPauseWarnedAt) >= 18.0 {
                            self.lastCameraPauseWarnedAt = now
                            self.metrics.recordEvent("camera_watchdog", detail: String(format: "stale=%.1fs", frameStaleSec))
                            self.audioEngine.preemptCloudAudioImmediately()
                            self.audioEngine.triggerCautionHaptic()
                            self.audioEngine.speakLocal("Varning! Kameran pausades. Lås upp skärmen.", urgent: true)
                        }
                    }

                    let motion = self.controlLayer.currentMotionEstimate()
                    let questionOrSpeechActive = self.shared.isUserActivelySpeakingQuestion(now: now) ||
                        self.audioEngine.isCloudAudioPlaying ||
                        self.audioEngine.secondsSinceCloudPlaybackDrained < 10.0
                    let isStationary = (motion.state != .walking || motion.walkingSpeedMps < 0.20)

                    // 1. Cool-Idle adaptive Live JPEG cadence (never starves Ellen: always keeps <= 2.0s fresh live sight even at rest!)
                    self.cameraSession.highDetailLiveStream = questionOrSpeechActive
                    self.cameraSession.liveStreamIntervalSec = (isStationary && !questionOrSpeechActive) ? 2.00 : 1.05

                    // 1b. Rest GNSS satellite tracking indoors/stationary once street address is resolved; wake immediately on walking!
                    self.locationProvider.updateWalkingState(!isStationary)

                    // 2. Keep live 3D gyro/compass orientation fresh (<1s old) in `/live` bridge for `get_phone_orientation`
                    if self.liveClient.isLiveReady {
                        self.liveClient.sendMotionContext(
                            pitchDeg: motion.pitchDeg,
                            rollDeg: motion.rollDeg,
                            headingDeg: motion.headingDeg,
                            speedMps: motion.walkingSpeedMps,
                            motionState: motion.state.rawValue
                        )
                    }

                    // 3. v0.6.5: Automatic hardware-ISO flashlight intentionally disabled so the rear LED never turns on uninvited in living rooms or restaurants (and keeps iPhone 13 mini cool!).

                    // 3b. Low-battery GPU-depth power saver + calm spoken 10% / 5% battery warnings
                    let batLevel = UIDevice.current.batteryLevel
                    let batState = UIDevice.current.batteryState
                    let isUnplugged = (batState != .charging && batState != .full)
                    let lowBatSaver = (isUnplugged && batLevel > 0 && batLevel <= 0.12) || ProcessInfo.processInfo.isLowPowerModeEnabled
                    self.yoloDetector.setLowBatteryPowerSaver(lowBatSaver)
                    if isUnplugged &&
                        batLevel > 0 &&
                        !self.stateMachine.isLocalWarningLocked &&
                        !self.audioEngine.isLocalAudioPlaying &&
                        !self.audioEngine.isCloudAudioPlaying &&
                        !self.shared.isUserActivelySpeakingQuestion(now: now)
                    {
                        if batLevel <= 0.05 && !self.announcedLowBattery5 {
                            self.announcedLowBattery5 = true
                            self.announcedLowBattery10 = true
                            self.metrics.recordEvent("low_battery_notice", detail: String(format: "5pct(%.0f%%)", batLevel * 100))
                            self.audioEngine.speakLocal("Varning, telefonens batteri är nere på fem procent.", urgent: false)
                        } else if batLevel > 0.05 && batLevel <= 0.10 && !self.announcedLowBattery10 {
                            self.announcedLowBattery10 = true
                            self.metrics.recordEvent("low_battery_notice", detail: String(format: "10pct(%.0f%%)", batLevel * 100))
                            self.audioEngine.speakLocal("Batteriet är nere på tio procent.", urgent: false)
                        }
                    }

                    // 4. Calm-only proactive WebSocket rotation before Cloud Run's 300s hard timeout!
                    // Never rotates while an in-flight prompt (`yolo_after_stop`, `turn_view`, `walk_ahead`) is awaiting first audio
                    // or right after a local stop, eliminating mid-sentence clipped words on session resume.
                    let wsAge = self.liveClient.connectionAgeSec
                    let sincePrompt = self.liveClient.secondsSinceLastPromptSent
                    let snapNow = self.shared.snapshotForPrompt(now: now)
                    let calmStationaryWindow = wsAge >= 245.0 &&
                        isStationary &&
                        motion.state != .turning &&
                        self.stateMachine.state == .listening &&
                        !self.stateMachine.isLocalWarningLocked &&
                        sincePrompt >= 4.5 &&
                        snapNow.sinceStop >= 4.5 &&
                        self.audioEngine.secondsSinceCloudPlaybackDrained >= 2.2
                    let lateSafetyWindow = wsAge >= 280.0 &&
                        !self.stateMachine.isLocalWarningLocked &&
                        sincePrompt >= 3.2 &&
                        snapNow.sinceStop >= 3.0 &&
                        (self.audioEngine.secondsSinceCloudPlaybackDrained >= 1.8 || wsAge >= 290.0)
                    if self.liveClient.isLiveReady &&
                        (now - self.lastProactiveRotateAt) >= 30.0 &&
                        !self.audioEngine.isCloudAudioPlaying &&
                        !self.audioEngine.isLocalAudioPlaying &&
                        !self.shared.isUserActivelySpeakingQuestion(now: now) &&
                        (calmStationaryWindow || lateSafetyWindow)
                    {
                        self.lastProactiveRotateAt = now
                        self.pendingGoAwayRotation = false
                        self.metrics.recordEvent("live_proactive_rotate", detail: String(format: "age=%.0fs", wsAge))
                        self.liveClient.rotateSessionCleanly()
                    }
                }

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
        // Coalesce routine developer telemetry heartbeats to 45s (3x fewer cellular radio wakeups & debug JPEG encodes),
        // while `ios_start`, `ios_stop`, `ios_caution`, and `ios_session_end` continue uploading immediately!
        uploadTimer = Timer.scheduledTimer(withTimeInterval: 45.0, repeats: true) { [weak self] _ in
            Task { @MainActor in
                guard let self, self.isActive else { return }
                let motion = self.controlLayer.currentMotionEstimate()
                let includeSnap = (motion.state == .walking && motion.walkingSpeedMps >= 0.20)
                self.flushTelemetry(eventTag: "ios_heartbeat", includeSnapshot: includeSnap)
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
