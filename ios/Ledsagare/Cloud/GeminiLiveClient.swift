import Foundation
import QuartzCore

/// Layer 1 ("Molnlagret"): Native iOS WebSocket client speaking the exact binary + JSON protocol
/// of Ledsagare's `/live` Gemini Live bridge (`wss://remix-ledsagare-1-1-2361.ai.studio/live`).
///
/// Protocol:
/// - Client -> Server binary:
///   - `0x01` + JPEG bytes (`image/jpeg`)
///   - `0x02` + 16 kHz signed 16-bit LE mono PCM (`audio/pcm;rate=16000`)
/// - Client -> Server JSON:
///   - `start`, `walk_ahead`, `turn_view`, `describe_now`, `yolo_after_stop`,
///     `local_preempt`, `audio_stream_end`, `tool_response`
/// - Server -> Client binary:
///   - `0x03` + 24 kHz signed 16-bit LE mono PCM (Gemini Live voice)
/// - Server -> Client JSON:
///   - `ready`, `interrupted`, `turn_complete`, `output_transcript`, `input_transcript`,
///     `stairs_down_alert`, `tool_call`, `session_closed`, `error`
///
/// Safety invariant: 100% non-blocking and optional. If offline or reconnecting, Layer 2 (YOLO + Depth)
/// and Layer 3 (Control Layer) continue running undisturbed at full speed.
final class GeminiLiveClient: NSObject, URLSessionWebSocketDelegate {
    private let baseWsUrl: String
    private let queue = DispatchQueue(label: "se.ledsagare.live.ws", qos: .userInitiated)
    private var urlSession: URLSession?
    private var webSocketTask: URLSessionWebSocketTask?
    private var pingTimer: DispatchSourceTimer?
    private var reconnectWorkItem: DispatchWorkItem?

    private let stateLock = NSLock()
    private var _isReady = false
    private var _socketReadyAt: Double = 0
    private var _lastPromptSentAt: Double = 0

    private var desiredConnected = false
    private var activeSessionId = ""
    private var isReady: Bool {
        get {
            stateLock.lock()
            defer { stateLock.unlock() }
            return _isReady
        }
        set {
            stateLock.lock()
            _isReady = newValue
            if !newValue {
                _socketReadyAt = 0
                _lastPromptSentAt = 0
            }
            stateLock.unlock()
        }
    }
    private var isReconnectAttempt = false
    private var reconnectBackoffStep = 0
    private var audioStreamOpen = false
    private var lastVideoSentAt: Double = 0
    private var turnsCompletedCount = 0
    private var latestLocationPayload: [String: Any]?
    private var latestLocationStatusPayload: [String: Any]?
    private var latestMotionPayload: [String: Any]?
    private var latestCameraStatePayload: [String: Any]?

    // Callbacks (dispatched on background `queue` unless noted; callers hop to main/audio queue as needed)
    var onStatusChange: ((String) -> Void)?
    var onReady: ((Bool) -> Void)?
    var onAudioPcm24k: ((Data) -> Void)?
    var onOutputTranscript: ((String) -> Void)?
    var onInputTranscript: ((String) -> Void)?
    var onTurnComplete: (() -> Void)?
    var onInterrupted: (() -> Void)?
    var onStairsDownAlert: ((String) -> Void)?
    var onBookmarkCaptured: ((String) -> Void)?
    var onGoAway: (() -> Void)?
    var onToolCall: ((String, String, [String: Any]) -> Void)?
    var onRequestLocationRefresh: (() -> Void)?
    var onRequestLocalDetail: (() -> Void)?
    var onToolLookupAck: ((String) -> Void)?
    var onDiagnostic: ((String, String) -> Void)?

    init(baseWsUrl: String = "wss://remix-ledsagare-1-1-2361.ai.studio/live") {
        self.baseWsUrl = baseWsUrl
        super.init()
    }

    /// Lock-protected non-blocking read (<0.001 ms) — never blocks MainActor or micEmitQueue on `queue.sync`!
    var isLiveReady: Bool {
        isReady
    }

    /// Seconds elapsed since current `/live` WebSocket became ready (used for proactive quiet ~245s rotation before Cloud Run's 300s timeout).
    var connectionAgeSec: Double {
        stateLock.lock()
        defer { stateLock.unlock() }
        guard _isReady, _socketReadyAt > 0 else { return 0 }
        return max(0, CACurrentMediaTime() - _socketReadyAt)
    }

    /// Seconds elapsed since the last structured turn prompt (`start`, `walk_ahead`, `turn_view`, `yolo_after_stop`, etc.) was sent.
    var secondsSinceLastPromptSent: Double {
        stateLock.lock()
        defer { stateLock.unlock() }
        guard _lastPromptSentAt > 0 else { return 999.0 }
        return max(0, CACurrentMediaTime() - _lastPromptSentAt)
    }

    func connect(sessionId: String) {
        queue.async { [weak self] in
            guard let self else { return }
            self.desiredConnected = true
            self.activeSessionId = sessionId
            self.isReconnectAttempt = false
            self.reconnectBackoffStep = 0
            self.turnsCompletedCount = 0
            self.latestCameraStatePayload = nil
            self.openSocketLocked(isReconnect: false)
        }
    }

    /// Proactively rotates the WebSocket session before Gemini Live's 10-minute goAway deadline expires.
    func rotateSessionCleanly() {
        queue.async { [weak self] in
            guard let self, self.desiredConnected else { return }
            self.reconnectBackoffStep = 0
            self.openSocketLocked(isReconnect: true)
        }
    }

    func disconnect() {
        queue.async { [weak self] in
            guard let self else { return }
            self.desiredConnected = false
            self.isReady = false
            self.audioStreamOpen = false
            self.reconnectWorkItem?.cancel()
            self.reconnectWorkItem = nil
            self.stopPingTimerLocked()
            self.webSocketTask?.cancel(with: .normalClosure, reason: nil)
            self.webSocketTask = nil
            self.urlSession?.invalidateAndCancel()
            self.urlSession = nil
            self.onStatusChange?("Avstängd")
        }
    }

    /// Streams a compressed JPEG camera frame (`0x01` + bytes) to Gemini Live.
    func sendVideoFrame(_ jpegData: Data, force: Bool = false) {
        guard !jpegData.isEmpty, jpegData.count <= 360_000 else { return }
        queue.async { [weak self] in
            guard let self, self.isReady, let task = self.webSocketTask else { return }
            let now = CACurrentMediaTime()
            if !force && (now - self.lastVideoSentAt) < 0.50 {
                return
            }
            self.lastVideoSentAt = now
            var payload = Data(capacity: jpegData.count + 1)
            payload.append(0x01)
            payload.append(jpegData)
            task.send(.data(payload)) { [weak self] err in
                if let err {
                    self?.handleSocketFailure(reason: "send_video: \(err.localizedDescription)")
                }
            }
        }
    }

    /// Streams 16 kHz Int16 LE mono microphone PCM (`0x02` + bytes) when the user is speaking.
    func sendAudioPcm16k(_ pcmData: Data) {
        guard !pcmData.isEmpty else { return }
        queue.async { [weak self] in
            guard let self, self.isReady, let task = self.webSocketTask else { return }
            self.audioStreamOpen = true
            var payload = Data(capacity: pcmData.count + 1)
            payload.append(0x02)
            payload.append(pcmData)
            task.send(.data(payload)) { [weak self] err in
                if let err {
                    self?.handleSocketFailure(reason: "send_audio: \(err.localizedDescription)")
                }
            }
        }
    }

    /// Signals end of user speech so Gemini Live responds immediately without waiting for silence timeout.
    func sendAudioStreamEnd() {
        queue.async { [weak self] in
            guard let self, self.isReady, self.audioStreamOpen else { return }
            self.audioStreamOpen = false
            self.sendJsonLocked(["type": "audio_stream_end"])
        }
    }

    /// Immediately instructs the bridge to drop the active Gemini Live turn after a local Layer 2/3 alert.
    func sendLocalPreempt() {
        queue.async { [weak self] in
            guard let self, self.isReady else { return }
            self.audioStreamOpen = false
            self.sendJsonLocked(["type": "local_preempt"])
        }
    }

    /// Sends a structured turn prompt (`start`, `walk_ahead`, `turn_view`, `describe_now`, `yolo_after_stop`).
    func sendTurnPrompt(
        type: String,
        pitchDeg: Double,
        rollDeg: Double = 0,
        headingDeg: Double = 0,
        speedMps: Double,
        motionState: String,
        syncContext: [String: Any],
        extra: [String: Any] = [:]
    ) {
        queue.async { [weak self] in
            guard let self, self.isReady else { return }
            var payload: [String: Any] = [
                "type": type,
                "pitchDeg": pitchDeg.rounded(),
                "rollDeg": rollDeg.rounded(),
                "headingDeg": headingDeg.rounded(),
                "speedMps": (speedMps * 100).rounded() / 100,
                "motionState": motionState,
                "syncContext": syncContext
            ]
            for (k, v) in extra {
                payload[k] = v
            }
            self.stateLock.lock()
            self._lastPromptSentAt = CACurrentMediaTime()
            self.stateLock.unlock()
            self.sendJsonLocked(payload)
            self.onDiagnostic?("live_prompt", type)
        }
    }

    /// Streams live 3D phone orientation (`pitchDeg`, `rollDeg`, `headingDeg`, `speedMps`, `motionState`) to `/live`
    /// without interrupting an active voice stream so `get_phone_orientation` always reflects real-time gyro state.
    func sendMotionContext(
        pitchDeg: Double,
        rollDeg: Double,
        headingDeg: Double,
        speedMps: Double,
        motionState: String
    ) {
        queue.async { [weak self] in
            guard let self else { return }
            let payload: [String: Any] = [
                "type": "motion_context",
                "pitchDeg": pitchDeg.rounded(),
                "rollDeg": rollDeg.rounded(),
                "headingDeg": headingDeg.rounded(),
                "speedMps": (speedMps * 100).rounded() / 100,
                "motionState": motionState
            ]
            self.latestMotionPayload = payload
            if self.isReady {
                self.sendJsonLocked(payload)
            }
        }
    }

    /// Notifies Ellen's `/live` bridge immediately when iOS locks/pauses or unlocks/resumes the camera
    /// so Ellen acts as an honest pocket voice assistant while locked instead of pretending to see.
    func sendCameraState(paused: Bool, reason: String) {
        queue.async { [weak self] in
            guard let self else { return }
            let payload: [String: Any] = [
                "type": "camera_state",
                "paused": paused,
                "reason": String(reason.prefix(48))
            ]
            self.latestCameraStatePayload = payload
            if self.isReady {
                self.sendJsonLocked(payload)
            }
        }
    }

    /// Streams on-demand offline Apple Vision OCR & barcode context to the `/live` bridge cache
    /// WITHOUT closing or interrupting an active user voice stream (`0x02` audio VAD).
    func sendVisionContext(localOcrText: String?, barcodeSummary: String?) {
        let ocr = localOcrText?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let bc = barcodeSummary?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        var payload: [String: Any] = ["type": "vision_context"]
        if !ocr.isEmpty { payload["localOcrText"] = ocr }
        if !bc.isEmpty { payload["barcodeSummary"] = bc }
        queue.async { [weak self] in
            guard let self, self.isReady else { return }
            self.sendJsonLocked(payload)
        }
    }

    /// Streams CoreLocation authorization status (`authorized`, `denied`, `restricted`, `not_determined`) to `/live`.
    func sendLocationStatus(_ status: String) {
        queue.async { [weak self] in
            guard let self else { return }
            let payload: [String: Any] = [
                "type": "location_status",
                "status": status
            ]
            self.latestLocationStatusPayload = payload
            if self.isReady {
                self.sendJsonLocked(payload)
            }
        }
    }

    /// Streams high-accuracy CoreLocation GPS + native Swedish `CLGeocoder` street & house number to `/live`.
    func sendLocationContext(_ snapshot: LocationFixSnapshot) {
        guard snapshot.latitude.isFinite, snapshot.longitude.isFinite else { return }
        queue.async { [weak self] in
            guard let self else { return }
            var payload: [String: Any] = [
                "type": "location_context",
                "latitude": (snapshot.latitude * 1_000_000).rounded() / 1_000_000,
                "longitude": (snapshot.longitude * 1_000_000).rounded() / 1_000_000,
                "accuracyMeters": snapshot.accuracyMeters.rounded(),
                "authStatus": snapshot.authStatus
            ]
            if let h = snapshot.headingDeg, h.isFinite, h >= 0 {
                payload["headingDeg"] = h.rounded()
            }
            if let street = snapshot.street, !street.isEmpty {
                payload["street"] = street
            }
            if let houseNumber = snapshot.houseNumber, !houseNumber.isEmpty {
                payload["houseNumber"] = houseNumber
            }
            if let subLocality = snapshot.subLocality, !subLocality.isEmpty {
                payload["subLocality"] = subLocality
            }
            if let postalCode = snapshot.postalCode, !postalCode.isEmpty {
                payload["postalCode"] = postalCode
            }
            if let city = snapshot.city, !city.isEmpty {
                payload["city"] = city
            }
            if let landmarkName = snapshot.landmarkName, !landmarkName.isEmpty {
                payload["landmarkName"] = landmarkName
            }
            self.latestLocationPayload = payload
            if self.isReady {
                self.sendJsonLocked(payload)
            }
        }
    }

    func sendToolResponse(id: String, name: String, response: [String: Any] = ["result": "OK"]) {
        queue.async { [weak self] in
            guard let self, self.isReady else { return }
            self.sendJsonLocked([
                "type": "tool_response",
                "id": id,
                "name": name,
                "response": response
            ])
        }
    }

    // MARK: - Internal Connection & Receive Loop

    private func openSocketLocked(isReconnect: Bool) {
        reconnectWorkItem?.cancel()
        reconnectWorkItem = nil
        stopPingTimerLocked()
        webSocketTask?.cancel(with: .goingAway, reason: nil)
        webSocketTask = nil
        urlSession?.invalidateAndCancel()
        urlSession = nil
        isReady = false
        audioStreamOpen = false
        isReconnectAttempt = isReconnect

        var comps = URLComponents(string: baseWsUrl)
        var queryItems = [
            URLQueryItem(name: "sid", value: activeSessionId),
            URLQueryItem(name: "client", value: "ios"),
            URLQueryItem(name: "duplex", value: "1")
        ]
        if isReconnect {
            queryItems.append(URLQueryItem(name: "reconnect", value: "1"))
        }
        comps?.queryItems = queryItems

        guard let url = comps?.url else {
            onStatusChange?("Ogiltig serveradress")
            return
        }

        let config = URLSessionConfiguration.default
        config.waitsForConnectivity = false
        config.timeoutIntervalForRequest = 15
        config.timeoutIntervalForResource = 0
        let session = URLSession(configuration: config, delegate: self, delegateQueue: nil)
        urlSession = session

        var request = URLRequest(url: url)
        request.timeoutInterval = 15
        let task = session.webSocketTask(with: request)
        task.maximumMessageSize = 4 * 1024 * 1024
        webSocketTask = task

        onStatusChange?(isReconnect ? "Återansluter..." : "Ansluter...")
        onDiagnostic?("live_connect", isReconnect ? "reconnect" : "initial")
        task.resume()
        receiveNextMessageLocked(task: task)
        startPingTimerLocked(task: task)
    }

    private func receiveNextMessageLocked(task: URLSessionWebSocketTask) {
        task.receive { [weak self] result in
            guard let self else { return }
            self.queue.async {
                guard self.webSocketTask === task, self.desiredConnected else { return }
                switch result {
                case .success(let message):
                    switch message {
                    case .data(let data):
                        self.handleIncomingBinaryLocked(data)
                    case .string(let text):
                        self.handleIncomingTextLocked(text)
                    @unknown default:
                        break
                    }
                    self.receiveNextMessageLocked(task: task)
                case .failure(let err):
                    self.handleSocketFailureLocked(reason: err.localizedDescription)
                }
            }
        }
    }

    private func handleIncomingBinaryLocked(_ data: Data) {
        guard data.count > 1, data[data.startIndex] == 0x03 else { return }
        let pcm24k = Data(data.dropFirst())
        onAudioPcm24k?(pcm24k)
    }

    private func handleIncomingTextLocked(_ text: String) {
        guard let raw = text.data(using: .utf8),
              let json = (try? JSONSerialization.jsonObject(with: raw)) as? [String: Any],
              let type = json["type"] as? String
        else { return }

        switch type {
        case "ready":
            stateLock.lock()
            _isReady = true
            _socketReadyAt = CACurrentMediaTime()
            stateLock.unlock()
            reconnectBackoffStep = 0
            if let locStatus = latestLocationStatusPayload {
                sendJsonLocked(locStatus)
            }
            if let loc = latestLocationPayload {
                sendJsonLocked(loc)
            }
            if let mot = latestMotionPayload {
                sendJsonLocked(mot)
            }
            if let camState = latestCameraStatePayload {
                sendJsonLocked(camState)
            }
            onStatusChange?("Ansluten")
            onDiagnostic?("live_ready", isReconnectAttempt ? "reconnected" : "initial")
            onReady?(isReconnectAttempt)

        case "request_location_refresh":
            onRequestLocationRefresh?()

        case "request_local_detail":
            onRequestLocalDetail?()

        case "tool_lookup_ack":
            let toolName = (json["tool"] as? String) ?? "lookup"
            onToolLookupAck?(toolName)

        case "interrupted":
            onInterrupted?()

        case "turn_complete":
            turnsCompletedCount += 1
            onTurnComplete?()

        case "output_transcript":
            if let t = json["text"] as? String, !t.isEmpty {
                onOutputTranscript?(t)
            }

        case "input_transcript":
            if let t = json["text"] as? String, !t.isEmpty {
                onInputTranscript?(t)
            }

        case "stairs_down_alert":
            let excerpt = (json["excerpt"] as? String) ?? ""
            onDiagnostic?("live_stairs_alert", String(excerpt.prefix(48)))
            onStairsDownAlert?(excerpt)

        case "tool_call":
            if let callId = json["callId"] as? String, let name = json["name"] as? String {
                let args = (json["args"] as? [String: Any]) ?? [:]
                onDiagnostic?("live_tool_call", name)
                onToolCall?(callId, name, args)
            }

        case "bookmark_captured":
            let note = (json["note"] as? String) ?? "Markering"
            onDiagnostic?("live_bookmark", String(note.prefix(48)))
            onBookmarkCaptured?(note)

        case "session_go_away":
            onDiagnostic?("live_go_away", "proactive_rotate")
            onGoAway?()

        case "session_closed":
            let recoverable = (json["recoverable"] as? Bool) ?? true
            let msg = (json["message"] as? String) ?? "closed"
            onDiagnostic?("live_closed", "rec=\(recoverable) \(msg.prefix(40))")
            if recoverable {
                handleSocketFailureLocked(reason: "session_closed")
            } else {
                isReady = false
                onStatusChange?("Frånkopplad")
            }

        case "error":
            let msg = (json["message"] as? String) ?? "unknown"
            onDiagnostic?("live_error", String(msg.prefix(64)))

        default:
            break
        }
    }

    private func sendJsonLocked(_ dict: [String: Any]) {
        guard let task = webSocketTask,
              let data = try? JSONSerialization.data(withJSONObject: dict),
              let str = String(data: data, encoding: .utf8)
        else { return }
        task.send(.string(str)) { [weak self] err in
            if let err {
                self?.handleSocketFailure(reason: "send_json: \(err.localizedDescription)")
            }
        }
    }

    private func handleSocketFailure(reason: String) {
        queue.async { [weak self] in
            self?.handleSocketFailureLocked(reason: reason)
        }
    }

    private func handleSocketFailureLocked(reason: String) {
        guard desiredConnected else { return }
        isReady = false
        audioStreamOpen = false
        stopPingTimerLocked()
        webSocketTask?.cancel(with: .goingAway, reason: nil)
        webSocketTask = nil
        urlSession?.invalidateAndCancel()
        urlSession = nil

        onDiagnostic?("live_disconnect", String(reason.prefix(64)))
        onStatusChange?("Offline (återansluter...)")

        reconnectWorkItem?.cancel()
        let delays: [Double] = [0.25, 1.5, 3.0, 5.0, 10.0]
        let delay = delays[min(reconnectBackoffStep, delays.count - 1)]
        reconnectBackoffStep += 1

        let work = DispatchWorkItem { [weak self] in
            guard let self, self.desiredConnected else { return }
            self.openSocketLocked(isReconnect: true)
        }
        reconnectWorkItem = work
        queue.asyncAfter(deadline: .now() + delay, execute: work)
    }

    private func startPingTimerLocked(task: URLSessionWebSocketTask) {
        stopPingTimerLocked()
        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(deadline: .now() + 20.0, repeating: 20.0)
        timer.setEventHandler { [weak self, weak task] in
            guard let self, let task, self.webSocketTask === task, self.desiredConnected else { return }
            task.sendPing { [weak self] err in
                if let err {
                    self?.handleSocketFailure(reason: "ping: \(err.localizedDescription)")
                }
            }
        }
        timer.resume()
        pingTimer = timer
    }

    private func stopPingTimerLocked() {
        pingTimer?.cancel()
        pingTimer = nil
    }

    // MARK: - URLSessionWebSocketDelegate

    func urlSession(
        _ session: URLSession,
        webSocketTask: URLSessionWebSocketTask,
        didOpenWithProtocol proto: String?
    ) {
        queue.async { [weak self] in
            guard let self, self.webSocketTask === webSocketTask else { return }
            self.onDiagnostic?("live_ws_open", "ok")
        }
    }

    func urlSession(
        _ session: URLSession,
        webSocketTask: URLSessionWebSocketTask,
        didCloseWith closeCode: URLSessionWebSocketTask.CloseCode,
        reason: Data?
    ) {
        handleSocketFailure(reason: "ws_close_\(closeCode.rawValue)")
    }
}
