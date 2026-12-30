import Foundation

/// Layer 3 core state machine.
/// Enforces strict priority order: acuteStop > caution > describing > listening > idle.
/// No two speech layers can hold ownership at the same time.
enum GuideState: String, Equatable {
    case idle
    case loading
    case listening
    case describing
    case caution
    case acuteStop

    var priority: Int {
        switch self {
        case .idle: return 0
        case .loading: return 1
        case .listening: return 2
        case .describing: return 3
        case .caution: return 4
        case .acuteStop: return 5
        }
    }

    var labelSv: String {
        switch self {
        case .idle: return "Avstängd"
        case .loading: return "Startar hårdvara"
        case .listening: return "Aktiv och redo"
        case .describing: return "Beskriver omgivningen"
        case .caution: return "Försiktighet"
        case .acuteStop: return "AKUT STOPP"
        }
    }
}

@MainActor
final class GuideStateMachine: ObservableObject {
    @Published private(set) var state: GuideState = .idle
    @Published private(set) var statusMessage: String = "Tryck på Starta för att testa kamera, sensorer och ljud."
    @Published var cameraFps: Double = 0
    @Published var worstFrameMs: Double = 0
    @Published var micLevelRms: Float = 0
    @Published var voiceProcessingActive: Bool = false
    @Published var motionActive: Bool = false
    @Published var pitchDegrees: Double = 0
    @Published var thermalLabelSv: String = "Normal"
    @Published var audioRouteLabel: String = "Väntar"
    @Published var cloudSyncStatus: String = "Väntar"
    @Published var hasLiDAR: Bool = false
    @Published var hasMetricsData: Bool = false
    @Published var yoloModelName: String = "Laddar..."
    @Published var yoloFps: Double = 0
    @Published var yoloInferMs: Double = 0
    @Published var topObstacleLabel: String = "Fritt"
    @Published var walkingSpeedMps: Double = 0
    @Published var stepCount: Int = 0
    @Published var cloudLiveStatus: String = "Ej ansluten"
    @Published var lastCloudTranscript: String = ""
    @Published var realtimeWatchLabelSv: String = ""

    private var lockUntil: Date = .distantPast

    var isLocalWarningLocked: Bool {
        (state == .acuteStop || state == .caution) && Date() < lockUntil
    }

    /// Deterministic priority-enforced state transition.
    /// Returns true if the transition was accepted.
    @discardableResult
    func transition(to next: GuideState, message: String? = nil, lockSeconds: TimeInterval = 0) -> Bool {
        let now = Date()

        // Stopping always resets immediately
        if next == .idle {
            lockUntil = .distantPast
            state = .idle
            if let message { statusMessage = message }
            return true
        }

        // Loading is only allowed from idle
        if next == .loading && state != .idle {
            return false
        }

        // While locked by a higher-priority warning, block lower-priority transitions
        if now < lockUntil && next.priority < state.priority {
            return false
        }

        state = next
        if lockSeconds > 0 {
            lockUntil = now.addingTimeInterval(lockSeconds)
        } else if next == .listening {
            lockUntil = .distantPast
        }

        if let message {
            statusMessage = message
        }
        return true
    }

    func releaseWarningLockIfExpired() {
        let now = Date()
        if (state == .acuteStop || state == .caution) && now >= lockUntil {
            state = .listening
            lockUntil = .distantPast
            statusMessage = "Aktiv och redo"
        }
    }
}
