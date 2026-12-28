import Foundation

/// Background fire-and-forget telemetry uploader for Ledsagare Native.
/// Streams live metrics to the published Ledsagare Cloud Run backend without
/// ever blocking camera, sensors, audio, or offline safety alerts.
final class TelemetryUploader {
    static let baseUrl = "https://remix-ledsagare-1-1-2361.ai.studio"

    private let session: URLSession
    private let telemetryEndpoint: URL?
    private let walkEventEndpoint: URL?

    init() {
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 6.0
        config.timeoutIntervalForResource = 10.0
        config.waitsForConnectivity = false
        self.session = URLSession(configuration: config)

        let savedBase = UserDefaults.standard.string(forKey: "ledsagare_server_base")?.trimmingCharacters(in: .whitespacesAndNewlines)
        let base = (savedBase?.isEmpty == false ? savedBase! : Self.baseUrl)
        self.telemetryEndpoint = URL(string: "\(base)/api/telemetry/yolo")
        self.walkEventEndpoint = URL(string: "\(base)/api/walk-log/event")
    }

    private struct TelemetryPost: Encodable {
        let sessionId: String
        let event: String
        let phase: String
        let stageText: String
        let backend: String
        let loadMs: Int
        let warmupMs: Int
        let fps: Double
        let avgTotalMs: Int
        let avgPreprocessMs: Int
        let avgInferenceMs: Int
        let avgPostprocessMs: Int
        let worstTotalMs: Int
        let detectionsCount: Int
        let topObjectText: String
        let motionText: String
        let errorText: String
    }

    private struct WalkEventPost: Encodable {
        let sessionId: String
        let event: String
        let data: [String: String]
        let snapshotJpegBase64: String?
    }

    func upload(
        summary: MetricsRecorder.Summary,
        snapshotJpeg: Data? = nil,
        completion: @escaping (String) -> Void
    ) {
        guard let url = telemetryEndpoint else {
            completion("Ingen serveradress")
            return
        }

        let lastSample = summary.recentSamples.last
        let recentEventTrail = summary.recentEvents
            .suffix(6)
            .map { "\($0.type)(\($0.detail.prefix(48)))" }
            .joined(separator: "; ")

        let stageText = "v\(summary.buildVersion) \(summary.yoloModelName) th=\(summary.thermalPeak) bat=\(summary.batteryEndPct)% dur=\(Int(summary.durationSec))s"
        let topObjectText = "yFps=\(summary.yoloFps) inf=\(summary.yoloAvgInferMs)/\(summary.yoloWorstInferMs)ms drop=\(summary.yoloDroppedFrames) obj=\(summary.topObstacleSummary)"
        let motionText = "v=\(summary.walkingSpeedMps)m/s st=\(summary.totalSteps) stop=\(summary.autoStopCount)+\(summary.stopTestCount) caut=\(summary.autoCautionCount) aec=\(summary.voiceProcessingActive ? 1 : 0) mic=\(lastSample?.micRms ?? 0)"

        let payload = TelemetryPost(
            sessionId: summary.sessionId,
            event: "ios_sync",
            phase: lastSample?.state ?? "idle",
            stageText: String(stageText.prefix(80)),
            backend: "ios_coreml_ane",
            loadMs: summary.yoloLoadMs,
            warmupMs: summary.yoloWarmupMs,
            fps: summary.yoloFps > 0 ? summary.yoloFps : summary.fpsAvg,
            avgTotalMs: summary.fpsAvg > 0 ? Int((1000.0 / summary.fpsAvg).rounded()) : 0,
            avgPreprocessMs: 0,
            avgInferenceMs: Int(summary.yoloAvgInferMs.rounded()),
            avgPostprocessMs: 0,
            worstTotalMs: Int(max(summary.worstFrameMsPeak, summary.yoloWorstInferMs).rounded()),
            detectionsCount: summary.autoStopCount + summary.autoCautionCount + summary.stopTestCount,
            topObjectText: String(topObjectText.prefix(110)),
            motionText: String(motionText.prefix(110)),
            errorText: String(recentEventTrail.prefix(380))
        )

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        guard let body = try? JSONEncoder().encode(payload) else {
            completion("Kodningsfel")
            return
        }
        request.httpBody = body

        session.dataTask(with: request) { _, response, error in
            if let error {
                completion("Offline (\(error.localizedDescription.prefix(24)))")
                return
            }
            guard let http = response as? HTTPURLResponse else {
                completion("Inget svar")
                return
            }
            if (200...299).contains(http.statusCode) {
                let df = DateFormatter()
                df.dateFormat = "HH:mm:ss"
                completion("Synkad \(df.string(from: Date()))")
            } else {
                completion("HTTP \(http.statusCode)")
            }
        }.resume()

        // Also send full walk-log event + optional low-res debug snapshot
        if let eventUrl = walkEventEndpoint {
            let walkPayload = WalkEventPost(
                sessionId: summary.sessionId,
                event: snapshotJpeg != nil ? "ios_snapshot" : "ios_summary",
                data: [
                    "build": summary.buildVersion,
                    "device": summary.deviceModel,
                    "fpsAvg": String(summary.fpsAvg),
                    "worstMs": String(summary.worstFrameMsPeak),
                    "audioRoute": summary.audioRoute,
                    "thermal": summary.thermalPeak,
                    "stopTests": String(summary.stopTestCount),
                    "events": String(recentEventTrail.prefix(260))
                ],
                snapshotJpegBase64: snapshotJpeg?.base64EncodedString()
            )
            if let walkBody = try? JSONEncoder().encode(walkPayload) {
                var walkReq = URLRequest(url: eventUrl)
                walkReq.httpMethod = "POST"
                walkReq.setValue("application/json", forHTTPHeaderField: "Content-Type")
                walkReq.httpBody = walkBody
                session.dataTask(with: walkReq).resume()
            }
        }
    }
}
