import Foundation
import UIKit

/// Offline-first metrics & telemetry recorder for Ledsagare Native v0.5.7.
/// Captures 1 Hz hardware/thermal/FPS samples, YOLO top-5 raw detections, 3D depth metrics,
/// gait speed, and discrete safety events without ever depending on network connectivity.
@MainActor
final class MetricsRecorder {
    struct Sample: Codable {
        let tSec: Double
        let fps: Double
        let worstFrameMs: Double
        let micRms: Double
        let voiceProc: Bool
        let pitchDeg: Double
        let thermal: String
        let batteryPct: Int
        let state: String
    }

    struct Event: Codable {
        let tSec: Double
        let type: String
        let detail: String
    }

    struct Summary: Codable {
        let sessionId: String
        let buildVersion: String
        let deviceModel: String
        let iosVersion: String
        let hasLiDAR: Bool
        let startedAtIso: String
        let durationSec: Double
        let sampleCount: Int
        let fpsMin: Double
        let fpsAvg: Double
        let fpsMax: Double
        let worstFrameMsPeak: Double
        let voiceProcessingActive: Bool
        let audioRoute: String
        let thermalPeak: String
        let batteryStartPct: Int
        let batteryEndPct: Int
        let stopTestCount: Int
        let maxStopPreemptMs: Double
        let yoloModelName: String
        let yoloLoadMs: Int
        let yoloWarmupMs: Int
        let yoloFps: Double
        let yoloAvgInferMs: Double
        let yoloWorstInferMs: Double
        let depthAvgInferMs: Double
        let yoloDroppedFrames: Int
        let topObstacleSummary: String
        let rawTopDetectionsSummary: String
        let depthSummary: String
        let walkingSpeedMps: Double
        let totalSteps: Int
        let autoStopCount: Int
        let autoCautionCount: Int
        let recentSamples: [Sample]
        let recentEvents: [Event]
    }

    private static let maxSamples = 3600
    private static let maxEvents = 500

    private(set) var hasData = false
    private(set) var sessionId = ""
    private var startedAt = Date()
    private var startedAtIso = ""
    private var isRecording = false

    private var samples: [Sample] = []
    private var events: [Event] = []
    private var lastThermalRaw = ""
    private var thermalPeakRank = 0
    private var batteryStartPct = -1
    private var batteryEndPct = -1
    private var stopTestCount = 0
    private var maxStopPreemptMs: Double = 0
    private var hasLiDAR = false
    private var voiceProcessingSeen = false
    private var latestAudioRoute = "Okänd"
    private var yoloModelName = "ej laddad"
    private var yoloLoadMs = 0
    private var yoloWarmupMs = 0
    private var yoloFps: Double = 0
    private var yoloAvgInferMs: Double = 0
    private var yoloWorstInferMs: Double = 0
    private var depthAvgInferMs: Double = 0
    private var yoloDroppedFrames = 0
    private var topObstacleSummary = "Fritt"
    private var rawTopDetectionsSummary = "inga"
    private var depthSummary = "ej-djup"
    private var walkingSpeedMps: Double = 0
    private var totalSteps = 0
    private var autoStopCount = 0
    private var autoCautionCount = 0

    init() {
        UIDevice.current.isBatteryMonitoringEnabled = true
    }

    func setAudioRoute(_ route: String) {
        latestAudioRoute = route
    }

    func beginSession(hasLiDAR: Bool) {
        let now = Date()
        startedAt = now
        startedAtIso = Self.isoFormatter.string(from: now)
        sessionId = "ios-\(Self.idFormatter.string(from: now))"
        isRecording = true
        hasData = true

        samples.removeAll(keepingCapacity: true)
        events.removeAll(keepingCapacity: true)
        self.hasLiDAR = hasLiDAR
        voiceProcessingSeen = false
        stopTestCount = 0
        maxStopPreemptMs = 0
        latestAudioRoute = "Startar"
        yoloFps = 0
        yoloAvgInferMs = 0
        yoloWorstInferMs = 0
        depthAvgInferMs = 0
        yoloDroppedFrames = 0
        topObstacleSummary = "Fritt"
        rawTopDetectionsSummary = "inga"
        depthSummary = "ej-djup"
        walkingSpeedMps = 0
        totalSteps = 0
        autoStopCount = 0
        autoCautionCount = 0

        let thermal = Self.thermalCode(ProcessInfo.processInfo.thermalState)
        lastThermalRaw = thermal
        thermalPeakRank = Self.thermalRank(ProcessInfo.processInfo.thermalState)

        let bat = currentBatteryPct()
        batteryStartPct = bat
        batteryEndPct = bat

        recordEvent("session_start", detail: "device=\(Self.deviceIdentifier()) ios=\(UIDevice.current.systemVersion) lidar=\(hasLiDAR) thermal=\(thermal) bat=\(bat)%")
    }

    func endSession(reason: String = "user_stop") {
        guard isRecording else { return }
        batteryEndPct = currentBatteryPct()
        recordEvent("session_stop", detail: reason)
        isRecording = false
        persistLatestReportToDisk()
    }

    func recordEvent(_ type: String, detail: String) {
        guard hasData else { return }
        let tSec = (Date().timeIntervalSince(startedAt) * 10).rounded() / 10
        events.append(Event(tSec: tSec, type: type, detail: detail))
        if events.count > Self.maxEvents {
            events.removeFirst(events.count - Self.maxEvents)
        }
    }

    func recordStopTest(preemptMs: Double) {
        stopTestCount += 1
        if preemptMs > maxStopPreemptMs {
            maxStopPreemptMs = preemptMs
        }
        recordEvent("acute_stop_test", detail: String(format: "preemptMs=%.2f", preemptMs))
    }

    func updateYoloStats(_ stats: YoloPerformanceStats, topObstacle: String, depthSummary: String) {
        yoloModelName = stats.modelName
        yoloLoadMs = stats.loadMs
        yoloWarmupMs = stats.warmupMs
        yoloFps = stats.yoloFps
        yoloAvgInferMs = stats.avgInferenceMs
        if stats.worstInferenceMs > yoloWorstInferMs {
            yoloWorstInferMs = stats.worstInferenceMs
        }
        depthAvgInferMs = stats.depthAvgInferMs
        yoloDroppedFrames = stats.droppedFrames
        topObstacleSummary = topObstacle
        rawTopDetectionsSummary = stats.rawTopDetectionsSummary
        self.depthSummary = depthSummary
    }

    func updateMotion(_ estimate: MotionEstimate) {
        walkingSpeedMps = estimate.walkingSpeedMps
        totalSteps = estimate.totalSteps
    }

    func recordAutoAlert(level: ControlDecision.Level, detail: String, preemptMs: Double? = nil) {
        switch level {
        case .acuteStop:
            autoStopCount += 1
            if let preemptMs, preemptMs > maxStopPreemptMs {
                maxStopPreemptMs = preemptMs
            }
            recordEvent("yolo_stop", detail: detail)
        case .caution:
            autoCautionCount += 1
            recordEvent("yolo_caution", detail: detail)
        default:
            break
        }
    }

    func recordSample(
        fps: Double,
        worstFrameMs: Double,
        micRms: Float,
        voiceProc: Bool,
        pitchDeg: Double,
        state: GuideState
    ) {
        guard isRecording else { return }

        let thermalState = ProcessInfo.processInfo.thermalState
        let thermalCode = Self.thermalCode(thermalState)
        let rank = Self.thermalRank(thermalState)
        if rank > thermalPeakRank {
            thermalPeakRank = rank
        }
        if thermalCode != lastThermalRaw {
            recordEvent("thermal_change", detail: "\(lastThermalRaw)->\(thermalCode)")
            lastThermalRaw = thermalCode
        }

        if voiceProc {
            voiceProcessingSeen = true
        }

        let bat = currentBatteryPct()
        batteryEndPct = bat

        let tSec = (Date().timeIntervalSince(startedAt) * 10).rounded() / 10
        let sample = Sample(
            tSec: tSec,
            fps: (fps * 10).rounded() / 10,
            worstFrameMs: (worstFrameMs * 10).rounded() / 10,
            micRms: (Double(micRms) * 1000).rounded() / 1000,
            voiceProc: voiceProc,
            pitchDeg: pitchDeg.rounded(),
            thermal: thermalCode,
            batteryPct: bat,
            state: state.rawValue
        )
        samples.append(sample)
        if samples.count > Self.maxSamples {
            samples.removeFirst(samples.count - Self.maxSamples)
        }
    }

    func buildSummary() -> Summary? {
        guard hasData else { return nil }

        let validFps = samples.map(\.fps).filter { $0 > 0 }
        let fpsMin = validFps.min() ?? 0
        let fpsMax = validFps.max() ?? 0
        let fpsAvg = validFps.isEmpty ? 0 : validFps.reduce(0, +) / Double(validFps.count)
        let worstPeak = samples.map(\.worstFrameMs).max() ?? 0
        let durationSec = max(
            samples.last?.tSec ?? 0,
            events.last?.tSec ?? 0
        )

        return Summary(
            sessionId: sessionId,
            buildVersion: Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "0.5.7",
            deviceModel: Self.deviceIdentifier(),
            iosVersion: UIDevice.current.systemVersion,
            hasLiDAR: hasLiDAR,
            startedAtIso: startedAtIso,
            durationSec: (durationSec * 10).rounded() / 10,
            sampleCount: samples.count,
            fpsMin: (fpsMin * 10).rounded() / 10,
            fpsAvg: (fpsAvg * 10).rounded() / 10,
            fpsMax: (fpsMax * 10).rounded() / 10,
            worstFrameMsPeak: (worstPeak * 10).rounded() / 10,
            voiceProcessingActive: voiceProcessingSeen,
            audioRoute: latestAudioRoute,
            thermalPeak: Self.thermalNameForRank(thermalPeakRank),
            batteryStartPct: batteryStartPct,
            batteryEndPct: batteryEndPct,
            stopTestCount: stopTestCount,
            maxStopPreemptMs: (maxStopPreemptMs * 100).rounded() / 100,
            yoloModelName: yoloModelName,
            yoloLoadMs: yoloLoadMs,
            yoloWarmupMs: yoloWarmupMs,
            yoloFps: (yoloFps * 10).rounded() / 10,
            yoloAvgInferMs: (yoloAvgInferMs * 10).rounded() / 10,
            yoloWorstInferMs: (yoloWorstInferMs * 10).rounded() / 10,
            depthAvgInferMs: (depthAvgInferMs * 10).rounded() / 10,
            yoloDroppedFrames: yoloDroppedFrames,
            topObstacleSummary: topObstacleSummary,
            rawTopDetectionsSummary: rawTopDetectionsSummary,
            depthSummary: depthSummary,
            walkingSpeedMps: (walkingSpeedMps * 100).rounded() / 100,
            totalSteps: totalSteps,
            autoStopCount: autoStopCount,
            autoCautionCount: autoCautionCount,
            recentSamples: Array(samples.suffix(20)),
            recentEvents: Array(events.suffix(40))
        )
    }

    func buildClipboardReport() -> String {
        guard let summary = buildSummary() else {
            return "Ledsagare Metrics: ingen inspelad session ännu."
        }

        persistLatestReportToDisk(summary: summary)

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        if let data = try? encoder.encode(summary), let json = String(data: data, encoding: .utf8) {
            return "LEDSAGARE_IOS_METRICS_V1\n\(json)"
        }
        return "Ledsagare Metrics (\(sessionId)): kunde inte serialisera rapport."
    }

    private func persistLatestReportToDisk(summary: Summary? = nil) {
        guard let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else {
            return
        }
        let target = docs.appendingPathComponent("ledsagare-last-metrics.json")
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let summary, let data = try? encoder.encode(summary) {
            try? data.write(to: target, options: .atomic)
        } else if let data = try? encoder.encode(samples) {
            try? data.write(to: target, options: .atomic)
        }
    }

    private func currentBatteryPct() -> Int {
        let level = UIDevice.current.batteryLevel
        return level < 0 ? -1 : Int((level * 100).rounded())
    }

    static func thermalLabelSv(_ state: ProcessInfo.ThermalState) -> String {
        switch state {
        case .nominal: return "Normal"
        case .fair: return "Ljummen"
        case .serious: return "Varm (strypning möjlig)"
        case .critical: return "Kritisk värme"
        @unknown default: return "Okänd"
        }
    }

    static func thermalCode(_ state: ProcessInfo.ThermalState) -> String {
        switch state {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }

    private static func thermalRank(_ state: ProcessInfo.ThermalState) -> Int {
        switch state {
        case .nominal: return 0
        case .fair: return 1
        case .serious: return 2
        case .critical: return 3
        @unknown default: return 0
        }
    }

    private static func thermalNameForRank(_ rank: Int) -> String {
        switch rank {
        case 0: return "nominal"
        case 1: return "fair"
        case 2: return "serious"
        case 3: return "critical"
        default: return "nominal"
        }
    }

    private static func deviceIdentifier() -> String {
        var sysinfo = utsname()
        uname(&sysinfo)
        return withUnsafePointer(to: &sysinfo.machine) {
            $0.withMemoryRebound(to: CChar.self, capacity: 1) {
                String(cString: $0)
            }
        }
    }

    private static let isoFormatter: ISO8601DateFormatter = {
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withInternetDateTime]
        return f
    }()

    private static let idFormatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "yyyyMMdd-HHmmss"
        f.locale = Locale(identifier: "en_US_POSIX")
        return f
    }()
}
