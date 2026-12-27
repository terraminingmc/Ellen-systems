import Foundation

/// Background fire-and-forget telemetry uploader for Ledsagare Native.
/// Never blocks camera, sensors, audio, or offline safety alerts.
final class TelemetryUploader {
    static let defaultEndpoint = "https://ais-pre-2apnffzzdicvrkwr4xefxv-1045723129229.europe-west2.run.app/api/ios/telemetry"

    private let session: URLSession
    private var endpointUrl: URL?

    init() {
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 6.0
        config.timeoutIntervalForResource = 10.0
        config.waitsForConnectivity = false
        self.session = URLSession(configuration: config)

        let saved = UserDefaults.standard.string(forKey: "ledsagare_telemetry_url")?.trimmingCharacters(in: .whitespacesAndNewlines)
        let urlString = (saved?.isEmpty == false ? saved! : Self.defaultEndpoint)
        self.endpointUrl = URL(string: urlString)
    }

    struct UploadPayload: Encodable {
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
        let recentSamples: [MetricsRecorder.Sample]
        let recentEvents: [MetricsRecorder.Event]
        let snapshotJpegBase64: String?
    }

    func upload(
        summary: MetricsRecorder.Summary,
        snapshotJpeg: Data? = nil,
        completion: @escaping (String) -> Void
    ) {
        guard let url = endpointUrl else {
            completion("Ingen serveradress")
            return
        }

        let payload = UploadPayload(
            sessionId: summary.sessionId,
            buildVersion: summary.buildVersion,
            deviceModel: summary.deviceModel,
            iosVersion: summary.iosVersion,
            hasLiDAR: summary.hasLiDAR,
            startedAtIso: summary.startedAtIso,
            durationSec: summary.durationSec,
            sampleCount: summary.sampleCount,
            fpsMin: summary.fpsMin,
            fpsAvg: summary.fpsAvg,
            fpsMax: summary.fpsMax,
            worstFrameMsPeak: summary.worstFrameMsPeak,
            voiceProcessingActive: summary.voiceProcessingActive,
            audioRoute: summary.audioRoute,
            thermalPeak: summary.thermalPeak,
            batteryStartPct: summary.batteryStartPct,
            batteryEndPct: summary.batteryEndPct,
            stopTestCount: summary.stopTestCount,
            maxStopPreemptMs: summary.maxStopPreemptMs,
            recentSamples: summary.recentSamples,
            recentEvents: summary.recentEvents,
            snapshotJpegBase64: snapshotJpeg?.base64EncodedString()
        )

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        if let token = UserDefaults.standard.string(forKey: "ledsagare_telemetry_token"), !token.isEmpty {
            request.setValue(token, forHTTPHeaderField: "X-Ledsagare-Token")
        }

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
    }
}
