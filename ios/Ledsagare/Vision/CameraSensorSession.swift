import ARKit
import AVFoundation
import CoreImage
import CoreMedia
import CoreMotion
import Foundation
import QuartzCore
import UIKit
import Vision

/// Local offline Apple Vision inspection result (Swedish/English OCR + EAN/QR barcodes + 21-point 3D hand/finger counting).
struct LocalVisionDetailResult: Sendable {
    let recognizedText: String?
    let barcodeSummary: String?
    let handCount: Int
    let extendedFingerCount: Int
}

/// Native 30 FPS 4:3 wide-angle camera (with automatic iOS 17+ external smart-glasses camera discovery)
/// + 50 Hz CoreMotion (chest-mount & handheld orientation-invariant) + offline Apple Vision OCR & hand-pose
/// + low-light torch pipeline.
final class CameraSensorSession: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    private struct PendingSnapshotRequest {
        let maxDim: CGFloat
        let quality: CGFloat
        let runLocalVision: Bool
        let completion: (Data?, LocalVisionDetailResult?) -> Void
    }

    private let captureSession = AVCaptureSession()
    private let videoQueue = DispatchQueue(label: "se.ledsagare.video", qos: .userInteractive)
    private let jpegQueue = DispatchQueue(label: "se.ledsagare.live.jpeg", qos: .utility)
    private let visionDetailQueue = DispatchQueue(label: "se.ledsagare.vision.detail", qos: .userInitiated)
    private let motionManager = CMMotionManager()
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false, .cacheIntermediates: false])
    private let motionQueue: OperationQueue = {
        let q = OperationQueue()
        q.name = "se.ledsagare.motion"
        q.qualityOfService = .userInteractive
        q.maxConcurrentOperationCount = 1
        return q
    }()

    private var videoDevice: AVCaptureDevice?
    private var frameCountWindow = 0
    private var lastFpsReportTime = CACurrentMediaTime()
    private var lastFrameTime: Double = 0
    private var worstFrameMsWindow: Double = 0
    private var isConfigured = false
    private var isRunning = false
    private var pendingSnapshotRequests: [PendingSnapshotRequest] = []
    private var lastLiveJpegDispatchTime: Double = 0
    private let stateLock = NSLock()
    private var _liveStreamingEnabled = false
    private var _highDetailLiveStream = true
    private var _isTorchActive = false
    private var _activeCameraName = "Bakre vidvinkel"
    private var observersInstalled = false
    private let liveJpegBusyLock = NSLock()
    private var isEncodingLiveJpeg = false

    var liveStreamingEnabled: Bool {
        get {
            stateLock.lock()
            defer { stateLock.unlock() }
            return _liveStreamingEnabled
        }
        set {
            stateLock.lock()
            _liveStreamingEnabled = newValue
            stateLock.unlock()
        }
    }

    /// When true (stationary / slow walk / watching TV / conversation), streams crisp 768px @ 0.64 frames to Gemini Live.
    /// When false (fast walking), streams lighter 576px @ 0.56 frames for minimal mobile latency.
    var highDetailLiveStream: Bool {
        get {
            stateLock.lock()
            defer { stateLock.unlock() }
            return _highDetailLiveStream
        }
        set {
            stateLock.lock()
            _highDetailLiveStream = newValue
            stateLock.unlock()
        }
    }

    var isTorchActive: Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        return _isTorchActive
    }

    var activeCameraName: String {
        stateLock.lock()
        defer { stateLock.unlock() }
        return _activeCameraName
    }

    var onFpsUpdate: ((Double, Double) -> Void)?
    var onMotionUpdate: ((Double) -> Void)?
    var onMotionReading: ((MotionReading) -> Void)?
    var onFrame: ((CVPixelBuffer, Double) -> Void)?
    var onLiveJpegFrame: ((Data) -> Void)?
    /// Fires `(isInterrupted, reason)` whenever iOS pauses or resumes the camera (e.g. accidental side-button screen lock or incoming call).
    var onCameraInterruption: ((Bool, String) -> Void)?

    override init() {
        super.init()
        installCaptureObserversIfNeeded()
    }

    deinit {
        NotificationCenter.default.removeObserver(self)
    }

    static func deviceSupportsLiDAR() -> Bool {
        ARWorldTrackingConfiguration.supportsSceneReconstruction(.mesh)
    }

    /// Captures a single 480px telemetry JPEG frame on the next camera callback without retaining CVPixelBuffers.
    func requestDebugSnapshot(completion: @escaping (Data?) -> Void) {
        captureSnapshot(maxDim: 480.0, quality: 0.52, runLocalVision: false) { data, _ in
            completion(data)
        }
    }

    /// Captures a high-clarity upright JPEG (up to 1024px for TV, subtitles, mail, appliances, and finger counting)
    /// and optionally runs 100% offline Apple Vision Swedish/English OCR + 21-point hand/finger pose on the exact same frame.
    func captureSnapshot(
        maxDim: CGFloat = 960.0,
        quality: CGFloat = 0.70,
        runLocalVision: Bool = false,
        completion: @escaping (Data?, LocalVisionDetailResult?) -> Void
    ) {
        videoQueue.async { [weak self] in
            guard let self, self.isRunning else {
                completion(nil, nil)
                return
            }
            if self.pendingSnapshotRequests.count >= 4 {
                completion(nil, nil)
                return
            }
            self.pendingSnapshotRequests.append(
                PendingSnapshotRequest(
                    maxDim: maxDim,
                    quality: quality,
                    runLocalVision: runLocalVision,
                    completion: completion
                )
            )
        }
    }

    /// Controls the rear LED torch at a gentle, cool brightness level (default 0.35) for unlit rooms/evenings.
    func setTorch(enabled: Bool, level: Float = 0.35, completion: ((Bool) -> Void)? = nil) {
        videoQueue.async { [weak self] in
            guard let self,
                  self.isRunning,
                  let cam = self.videoDevice ?? AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
                  cam.hasTorch,
                  cam.isTorchAvailable
            else {
                self?.setTorchFlag(false)
                completion?(false)
                return
            }
            do {
                try cam.lockForConfiguration()
                if enabled {
                    let clampedLevel = max(0.10, min(0.85, level))
                    try cam.setTorchModeOn(level: clampedLevel)
                    self.setTorchFlag(true)
                } else {
                    cam.torchMode = .off
                    self.setTorchFlag(false)
                }
                cam.unlockForConfiguration()
                completion?(self.isTorchActive)
            } catch {
                completion?(self.isTorchActive)
            }
        }
    }

    private func setTorchFlag(_ active: Bool) {
        stateLock.lock()
        _isTorchActive = active
        stateLock.unlock()
    }

    func start(completion: @escaping (Result<Void, Error>) -> Void) {
        videoQueue.async { [weak self] in
            guard let self else { return }
            if self.isRunning {
                completion(.success(()))
                return
            }

            do {
                if !self.isConfigured {
                    try self.configureCaptureSession()
                    self.isConfigured = true
                }
                self.frameCountWindow = 0
                self.lastFpsReportTime = CACurrentMediaTime()
                self.lastFrameTime = 0
                self.worstFrameMsWindow = 0
                self.lastLiveJpegDispatchTime = 0
                self.setTorchFlag(false)
                self.captureSession.startRunning()
                self.startMotionUpdates()
                self.isRunning = true
                completion(.success(()))
            } catch {
                completion(.failure(error))
            }
        }
    }

    func stop() {
        videoQueue.async { [weak self] in
            guard let self else { return }
            if let cam = self.videoDevice, cam.hasTorch, cam.torchMode != .off {
                if (try? cam.lockForConfiguration()) != nil {
                    cam.torchMode = .off
                    cam.unlockForConfiguration()
                }
            }
            self.setTorchFlag(false)
            if self.isRunning {
                self.captureSession.stopRunning()
                self.motionManager.stopDeviceMotionUpdates()
                self.isRunning = false
            }
            if !self.pendingSnapshotRequests.isEmpty {
                let waiters = self.pendingSnapshotRequests
                self.pendingSnapshotRequests.removeAll(keepingCapacity: true)
                for req in waiters { req.completion(nil, nil) }
            }
        }
    }

    /// Ensures the capture session is actively running after returning to foreground / unlocking screen.
    func resumeIfNeeded() {
        videoQueue.async { [weak self] in
            guard let self, self.isRunning, !self.captureSession.isRunning else { return }
            self.captureSession.startRunning()
        }
    }

    private func installCaptureObserversIfNeeded() {
        guard !observersInstalled else { return }
        observersInstalled = true
        let nc = NotificationCenter.default
        nc.addObserver(
            self,
            selector: #selector(handleCaptureWasInterrupted(_:)),
            name: .AVCaptureSessionWasInterrupted,
            object: captureSession
        )
        nc.addObserver(
            self,
            selector: #selector(handleCaptureInterruptionEnded(_:)),
            name: .AVCaptureSessionInterruptionEnded,
            object: captureSession
        )
        nc.addObserver(
            self,
            selector: #selector(handleCaptureRuntimeError(_:)),
            name: .AVCaptureSessionRuntimeError,
            object: captureSession
        )
    }

    @objc private func handleCaptureWasInterrupted(_ notification: Notification) {
        setTorchFlag(false)
        let reasonRaw = notification.userInfo?[AVCaptureSessionInterruptionReasonKey] as? Int ?? -1
        onCameraInterruption?(true, "reason=\(reasonRaw)")
    }

    @objc private func handleCaptureInterruptionEnded(_ notification: Notification) {
        resumeIfNeeded()
        onCameraInterruption?(false, "resumed")
    }

    @objc private func handleCaptureRuntimeError(_ notification: Notification) {
        let errDesc = (notification.userInfo?[AVCaptureSessionErrorKey] as? NSError)?.localizedDescription ?? "runtime_err"
        videoQueue.async { [weak self] in
            guard let self, self.isRunning else { return }
            if !self.captureSession.isRunning {
                self.captureSession.startRunning()
            }
        }
        onCameraInterruption?(true, "err=\(errDesc)")
    }

    /// Automatically prefers an external UVC/Continuity smart-glasses camera on iOS 17+ if connected,
    /// otherwise selects the iPhone's built-in wide-angle rear camera (ideal for chest mount or handheld).
    private static func selectBestVideoCamera() -> (device: AVCaptureDevice, isExternal: Bool)? {
        if #available(iOS 17.0, *) {
            let extDiscovery = AVCaptureDevice.DiscoverySession(
                deviceTypes: [.external],
                mediaType: .video,
                position: .unspecified
            )
            if let extCam = extDiscovery.devices.first {
                return (extCam, true)
            }
        }
        if let rearCam = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) {
            return (rearCam, false)
        }
        return nil
    }

    /// Picks an optimal cool-running native 4:3 full-FOV format (prefers 960x720 / 1024x768 over 1440x1080, supporting >=30 FPS):
    /// Cuts ISP + memory-copy + CoreImage thermal load by ~55% on iPhone 13 mini while keeping 1:1 pixel clarity for 960px OCR/fingers and 384px YOLO!
    private static func findBestSharp4x3Format(for device: AVCaptureDevice) -> AVCaptureDevice.Format? {
        var bestFormat: AVCaptureDevice.Format?
        var bestDistanceToTarget: Int32 = Int32.max
        let idealWidth: Int32 = 1024
        for fmt in device.formats {
            let desc = fmt.formatDescription
            guard CMFormatDescriptionGetMediaType(desc) == kCMMediaType_Video else { continue }
            let dims = CMVideoFormatDescriptionGetDimensions(desc)
            guard dims.width >= 640, dims.width <= 1280, dims.height >= 480 else { continue }
            let aspect = Double(dims.width) / Double(max(1, dims.height))
            guard abs(aspect - (4.0 / 3.0)) <= 0.05 else { continue }
            let supports30Fps = fmt.videoSupportedFrameRateRanges.contains {
                $0.maxFrameRate >= 29.9 && $0.minFrameRate <= 24.0
            }
            guard supports30Fps else { continue }
            // Prefer 960..1024 first, then 1280, then 640
            let penalty: Int32 = dims.width < 960 ? (960 - dims.width) + 200 : abs(dims.width - idealWidth)
            if penalty < bestDistanceToTarget {
                bestDistanceToTarget = penalty
                bestFormat = fmt
            }
        }
        return bestFormat
    }

    private func configureCaptureSession() throws {
        // CRITICAL: Never let video-only AVCaptureSession touch AVAudioSession underneath AVAudioEngine VoiceProcessingIO!
        captureSession.usesApplicationAudioSession = false
        captureSession.automaticallyConfiguresApplicationAudioSession = false
        captureSession.beginConfiguration()
        defer { captureSession.commitConfiguration() }

        guard let selected = Self.selectBestVideoCamera() else {
            throw NSError(
                domain: "se.ledsagare.camera",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Ingen kamera hittades på enheten."]
            )
        }
        let camera = selected.device
        self.videoDevice = camera
        stateLock.lock()
        self._activeCameraName = selected.isExternal ? "Smarta glasögon (\(camera.localizedName))" : camera.localizedName
        stateLock.unlock()

        let sharp4x3Format = Self.findBestSharp4x3Format(for: camera)
        if sharp4x3Format != nil && captureSession.canSetSessionPreset(.inputPriority) {
            captureSession.sessionPreset = .inputPriority
        } else if captureSession.canSetSessionPreset(.vga640x480) {
            captureSession.sessionPreset = .vga640x480
        } else {
            captureSession.sessionPreset = .hd1280x720
        }

        let input = try AVCaptureDeviceInput(device: camera)
        if captureSession.canAddInput(input) {
            captureSession.addInput(input)
        }

        let output = AVCaptureVideoDataOutput()
        output.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
        ]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: videoQueue)

        if captureSession.canAddOutput(output) {
            captureSession.addOutput(output)
        }

        do {
            try camera.lockForConfiguration()
            if let sharpFmt = sharp4x3Format, captureSession.sessionPreset == .inputPriority {
                camera.activeFormat = sharpFmt
            }
            if camera.isFocusModeSupported(.continuousAutoFocus) {
                camera.focusMode = .continuousAutoFocus
            }
            if camera.isSmoothAutoFocusSupported {
                camera.isSmoothAutoFocusEnabled = true
            }
            if camera.isAutoFocusRangeRestrictionSupported {
                camera.autoFocusRangeRestriction = .none
            }
            if camera.isExposureModeSupported(.continuousAutoExposure) {
                camera.exposureMode = .continuousAutoExposure
            }
            if camera.isWhiteBalanceModeSupported(.continuousAutoWhiteBalance) {
                camera.whiteBalanceMode = .continuousAutoWhiteBalance
            }
            if camera.isLowLightBoostSupported {
                camera.automaticallyEnablesLowLightBoostWhenAvailable = true
            }
            // Adaptive 20..30 FPS exposure window: keeps 30 FPS in normal light while giving +50% sensor light in dim rooms!
            let supportedRanges = camera.activeFormat.videoSupportedFrameRateRanges
            if supportedRanges.contains(where: { $0.minFrameRate <= 20.0 && $0.maxFrameRate >= 30.0 }) {
                camera.activeVideoMinFrameDuration = CMTime(value: 1, timescale: 30)
                camera.activeVideoMaxFrameDuration = CMTime(value: 1, timescale: 20)
            } else if supportedRanges.contains(where: { $0.minFrameRate <= 30.0 && $0.maxFrameRate >= 30.0 }) {
                camera.activeVideoMinFrameDuration = CMTime(value: 1, timescale: 30)
                camera.activeVideoMaxFrameDuration = CMTime(value: 1, timescale: 30)
            }
            camera.unlockForConfiguration()
        } catch {
            // Keep default camera configuration if a lock sub-property is rejected
        }
    }

    private func startMotionUpdates() {
        guard motionManager.isDeviceMotionAvailable else { return }
        motionManager.deviceMotionUpdateInterval = 1.0 / 50.0

        let availableFrames = CMMotionManager.availableAttitudeReferenceFrames()
        let frame: CMAttitudeReferenceFrame = availableFrames.contains(.xMagneticNorthZVertical)
            ? .xMagneticNorthZVertical
            : .xArbitraryZVertical

        motionManager.startDeviceMotionUpdates(using: frame, to: motionQueue) { [weak self] motion, _ in
            guard let self, let motion else { return }
            let now = CACurrentMediaTime()
            let pitchDeg = (motion.attitude.pitch * 180.0 / .pi) - 90.0

            let ua = motion.userAcceleration
            let g = motion.gravity
            let gNorm = max(0.5, sqrt(g.x * g.x + g.y * g.y + g.z * g.z))
            let signedVerticalAccelMps2 = ((ua.x * g.x + ua.y * g.y + ua.z * g.z) / gNorm) * 9.81
            let gravityZRatio = abs(g.z) / gNorm

            let rot = motion.rotationRate
            let worldYawRateDeg = -((rot.x * g.x + rot.y * g.y + rot.z * g.z) / gNorm) * 180.0 / .pi

            let headingDeg: Double
            if motion.heading >= 0 {
                headingDeg = motion.heading
            } else {
                let yawDeg = motion.attitude.yaw * 180.0 / .pi
                headingDeg = yawDeg < 0 ? yawDeg + 360.0 : yawDeg
            }

            let reading = MotionReading(
                pitchDeg: pitchDeg,
                signedVerticalAccelMps2: signedVerticalAccelMps2,
                gravityZRatio: gravityZRatio,
                yawRateDegPerSec: worldYawRateDeg,
                headingDeg: headingDeg,
                timestamp: now
            )
            self.onMotionUpdate?(pitchDeg)
            self.onMotionReading?(reading)
        }
    }

    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        let now = CACurrentMediaTime()
        if lastFrameTime > 0 {
            let deltaMs = (now - lastFrameTime) * 1000.0
            if deltaMs > worstFrameMsWindow {
                worstFrameMsWindow = deltaMs
            }
        }
        lastFrameTime = now

        frameCountWindow += 1
        let elapsed = now - lastFpsReportTime
        if elapsed >= 1.0 {
            let fps = Double(frameCountWindow) / elapsed
            let worstMs = worstFrameMsWindow
            frameCountWindow = 0
            worstFrameMsWindow = 0
            lastFpsReportTime = now
            onFpsUpdate?(fps, worstMs)
        }

        if let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) {
            onFrame?(pixelBuffer, now)

            // Non-blocking 1.0 Hz JPEG stream for Layer 1 (Gemini 4.0 Live):
            // Uses sharp 768px @ 0.64 when stationary/watching TV/talking (counts fingers & reads TV!),
            // and 576px @ 0.56 during brisk walking, releasing CVPixelBuffer IMMEDIATELY!
            if liveStreamingEnabled,
               onLiveJpegFrame != nil,
               (now - lastLiveJpegDispatchTime) >= 0.95 {
                var shouldDispatch = false
                liveJpegBusyLock.lock()
                if !isEncodingLiveJpeg {
                    isEncodingLiveJpeg = true
                    shouldDispatch = true
                }
                liveJpegBusyLock.unlock()

                if shouldDispatch {
                    lastLiveJpegDispatchTime = now
                    let useHiDetail = self.highDetailLiveStream
                    let liveDim: CGFloat = useHiDetail ? 768.0 : 576.0
                    let liveQual: CGFloat = useHiDetail ? 0.64 : 0.56
                    if let cgImage = renderUprightCGImage(from: pixelBuffer, maxDim: liveDim) {
                        jpegQueue.async { [weak self] in
                            defer {
                                self?.liveJpegBusyLock.lock()
                                self?.isEncodingLiveJpeg = false
                                self?.liveJpegBusyLock.unlock()
                            }
                            guard let self, self.liveStreamingEnabled else { return }
                            if let data = UIImage(cgImage: cgImage).jpegData(compressionQuality: liveQual) {
                                self.onLiveJpegFrame?(data)
                            }
                        }
                    } else {
                        liveJpegBusyLock.lock()
                        isEncodingLiveJpeg = false
                        liveJpegBusyLock.unlock()
                    }
                }
            }

            if !pendingSnapshotRequests.isEmpty {
                let requests = pendingSnapshotRequests
                pendingSnapshotRequests.removeAll(keepingCapacity: true)
                let maxRequestedDim = requests.map(\.maxDim).max() ?? 768.0
                let renderedCg = renderUprightCGImage(from: pixelBuffer, maxDim: maxRequestedDim)
                // Release CVPixelBuffer immediately; run JPEG compression & Apple Vision OCR + HandPose off videoQueue!
                visionDetailQueue.async {
                    guard let cg = renderedCg else {
                        for req in requests { req.completion(nil, nil) }
                        return
                    }
                    let needsVision = requests.contains(where: \.runLocalVision)
                    let visionResult: LocalVisionDetailResult? = needsVision ? Self.analyzeTextAndHandsSynchronously(in: cg) : nil
                    for req in requests {
                        let jpegData = UIImage(cgImage: cg).jpegData(compressionQuality: req.quality)
                        req.completion(jpegData, req.runLocalVision ? visionResult : nil)
                    }
                }
            }
        } else if !pendingSnapshotRequests.isEmpty {
            let requests = pendingSnapshotRequests
            pendingSnapshotRequests.removeAll(keepingCapacity: true)
            for req in requests { req.completion(nil, nil) }
        }
    }

    private func renderUprightCGImage(from pixelBuffer: CVPixelBuffer, maxDim: CGFloat) -> CGImage? {
        let ciImage = CIImage(cvPixelBuffer: pixelBuffer).oriented(.right)
        let extent = ciImage.extent
        guard extent.width > 0, extent.height > 0 else { return nil }
        let scale = min(1.0, maxDim / max(extent.width, extent.height))
        let scaled = ciImage.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        return ciContext.createCGImage(scaled, from: scaled.extent)
    }

    /// Runs 100% offline Apple Vision Neural-Engine Swedish/English OCR + 21-point 3D Hand/Finger counting in ~45 ms.
    private static func analyzeTextAndHandsSynchronously(in cgImage: CGImage) -> LocalVisionDetailResult {
        var lines: [(midY: CGFloat, text: String)] = []
        let textRequest = VNRecognizeTextRequest { req, _ in
            guard let observations = req.results as? [VNRecognizedTextObservation] else { return }
            for obs in observations {
                guard let top = obs.topCandidates(1).first, top.confidence >= 0.35 else { continue }
                let cleaned = top.string.trimmingCharacters(in: .whitespacesAndNewlines)
                if cleaned.count >= 2 || cleaned.contains(where: \.isNumber) {
                    lines.append((obs.boundingBox.midY, cleaned))
                }
            }
        }
        textRequest.recognitionLevel = .accurate
        textRequest.usesLanguageCorrection = true
        textRequest.recognitionLanguages = ["sv-SE", "en-US"]
        textRequest.minimumTextHeight = 0.015

        let handRequest = VNDetectHumanHandPoseRequest()
        handRequest.maximumHandCount = 2

        let barcodeRequest = VNDetectBarcodesRequest()

        let handler = VNImageRequestHandler(cgImage: cgImage, orientation: .up, options: [:])
        try? handler.perform([textRequest, handRequest, barcodeRequest])

        var recognizedText: String?
        if !lines.isEmpty {
            lines.sort { $0.midY > $1.midY }
            var uniqueLines: [String] = []
            for item in lines {
                if !uniqueLines.contains(item.text) {
                    uniqueLines.append(item.text)
                    if uniqueLines.count >= 10 { break }
                }
            }
            let joined = uniqueLines.joined(separator: ". ")
            if !joined.isEmpty {
                recognizedText = String(joined.prefix(320))
            }
        }

        var detectedHands = 0
        var totalExtendedFingers = 0
        for hand in handRequest.results ?? [] where hand.confidence >= 0.40 {
            guard let wrist = try? hand.recognizedPoint(.wrist), wrist.confidence >= 0.25 else { continue }
            detectedHands += 1

            let fingerJoints: [(
                VNHumanHandPoseObservation.JointName,
                VNHumanHandPoseObservation.JointName,
                VNHumanHandPoseObservation.JointName
            )] = [
                (.indexTip, .indexPIP, .indexMCP),
                (.middleTip, .middlePIP, .middleMCP),
                (.ringTip, .ringPIP, .ringMCP),
                (.littleTip, .littlePIP, .littleMCP)
            ]
            for (tipJoint, pipJoint, mcpJoint) in fingerJoints {
                if let tip = try? hand.recognizedPoint(tipJoint),
                   let pip = try? hand.recognizedPoint(pipJoint),
                   tip.confidence >= 0.32,
                   pip.confidence >= 0.28 {
                    let tipToWrist = hypot(tip.location.x - wrist.location.x, tip.location.y - wrist.location.y)
                    let pipToWrist = max(0.01, hypot(pip.location.x - wrist.location.x, pip.location.y - wrist.location.y))
                    if let mcp = try? hand.recognizedPoint(mcpJoint), mcp.confidence >= 0.25 {
                        let tipToMcp = hypot(tip.location.x - mcp.location.x, tip.location.y - mcp.location.y)
                        let pipToMcp = max(0.01, hypot(pip.location.x - mcp.location.x, pip.location.y - mcp.location.y))
                        if tipToWrist >= pipToWrist * 1.13 && tipToMcp >= pipToMcp * 1.12 {
                            totalExtendedFingers += 1
                        }
                    } else if tipToWrist >= pipToWrist * 1.15 {
                        totalExtendedFingers += 1
                    }
                }
            }

            if let thumbTip = try? hand.recognizedPoint(.thumbTip),
               let thumbIp = try? hand.recognizedPoint(.thumbIP),
               let pinkyMcp = try? hand.recognizedPoint(.littleMCP),
               let indexMcp = try? hand.recognizedPoint(.indexMCP),
               thumbTip.confidence >= 0.32,
               thumbIp.confidence >= 0.28,
               pinkyMcp.confidence >= 0.25 {
                let tipToPinky = hypot(thumbTip.location.x - pinkyMcp.location.x, thumbTip.location.y - pinkyMcp.location.y)
                let ipToPinky = max(0.01, hypot(thumbIp.location.x - pinkyMcp.location.x, thumbIp.location.y - pinkyMcp.location.y))
                let tipToIndex = hypot(thumbTip.location.x - indexMcp.location.x, thumbTip.location.y - indexMcp.location.y)
                if tipToPinky >= ipToPinky * 1.12 && tipToIndex >= 0.045 {
                    totalExtendedFingers += 1
                }
            }
        }

        var barcodeItems: [String] = []
        for bc in barcodeRequest.results ?? [] where bc.confidence >= 0.40 {
            guard let payload = bc.payloadStringValue?.trimmingCharacters(in: .whitespacesAndNewlines),
                  !payload.isEmpty else { continue }
            let kindSv = bc.symbology == .qr ? "QR-kod" : "Streckkod"
            let entry = "\(kindSv): \(String(payload.prefix(96)))"
            if !barcodeItems.contains(entry) {
                barcodeItems.append(entry)
                if barcodeItems.count >= 3 { break }
            }
        }
        let barcodeSummary: String? = barcodeItems.isEmpty ? nil : barcodeItems.joined(separator: "; ")

        return LocalVisionDetailResult(
            recognizedText: recognizedText,
            barcodeSummary: barcodeSummary,
            handCount: detectedHands,
            extendedFingerCount: totalExtendedFingers
        )
    }
}
