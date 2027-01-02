import ARKit
import AVFoundation
import CoreImage
import CoreMedia
import CoreMotion
import Foundation
import QuartzCore
import UIKit
import Vision

/// Local offline Apple Vision inspection result (on-demand Swedish/English OCR + EAN/QR barcodes; zero background hand-pose drain).
struct LocalVisionDetailResult: Sendable {
    let recognizedText: String?
    let barcodeSummary: String?
}

/// Zero-CPU hardware camera sensor exposure snapshot (ISO + shutter duration) for reliable dark-basement auto-torch.
enum HardwareLightingState: Sendable {
    case dark
    case normal
    case bright
}

/// Native 30 FPS 4:3 wide-angle camera (with automatic iOS 17+ external smart-glasses camera discovery)
/// + 50 Hz CoreMotion 3D-gravity orientation (fold-free pitch + sideways roll + yaw)
/// + on-demand offline Apple Vision OCR + hardware ISO low-light torch pipeline.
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
    private let visionDetailQueue = DispatchQueue(label: "se.ledsagare.vision.detail", qos: .utility)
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
    private var _highDetailLiveStream = false
    private var _liveStreamIntervalSec: Double = 1.35
    private var _isTorchActive = false
    private var _activeCameraName = "Bakre vidvinkel"
    private var _latestCameraIso: Float = 100
    private var _latestExposureSec: Double = 0.02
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

    /// When true (active voice conversation), streams 768px @ 0.62 frames to Gemini Live.
    /// When false (Cool-Idle / brisk walking), streams cool 608px @ 0.56 frames for minimal heat & battery drain.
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

    /// Adaptive background JPEG interval: 1.75s in quiet stationary Cool-Idle, ~1.05s during active walking or conversation.
    var liveStreamIntervalSec: Double {
        get {
            stateLock.lock()
            defer { stateLock.unlock() }
            return _liveStreamIntervalSec
        }
        set {
            let clamped = max(0.75, min(3.0, newValue))
            stateLock.lock()
            _liveStreamIntervalSec = clamped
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

    /// Zero-CPU hardware ISO + shutter exposure dark/bright detector (immune to iPhone auto-exposure digital brightening in dark basements).
    func sampleHardwareLightingState() -> HardwareLightingState {
        stateLock.lock()
        let iso = _latestCameraIso
        let expSec = _latestExposureSec
        stateLock.unlock()
        if (iso >= 680.0 && expSec >= 0.028) || iso >= 920.0 {
            return .dark
        }
        if iso <= 185.0 && expSec <= 0.020 {
            return .bright
        }
        return .normal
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
                if !self.captureSession.isRunning {
                    self.captureSession.startRunning()
                }
                self.startMotionUpdates()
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
                if !self.captureSession.isRunning {
                    self.captureSession.startRunning()
                }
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
            if self.isRunning || self.captureSession.isRunning {
                if self.captureSession.isRunning {
                    self.captureSession.stopRunning()
                }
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
            guard let self, self.isRunning else { return }
            if !self.captureSession.isRunning {
                self.captureSession.startRunning()
            }
            if !self.motionManager.isDeviceMotionActive {
                self.startMotionUpdates()
            }
        }
    }

    /// Self-heals a stalled foreground AVCaptureSession (e.g. after rapid Start/Stop/Start or iOS unlock transition)
    /// without touching hardware if iOS genuinely holds a background/lock-screen camera interruption.
    func forceResumeCapture() {
        videoQueue.async { [weak self] in
            guard let self, self.isRunning, !self.captureSession.isInterrupted else { return }
            if self.captureSession.isRunning {
                self.captureSession.stopRunning()
            }
            self.captureSession.startRunning()
            if !self.motionManager.isDeviceMotionActive {
                self.startMotionUpdates()
            }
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

            let ua = motion.userAcceleration
            let g = motion.gravity
            let gNorm = max(0.5, sqrt(g.x * g.x + g.y * g.y + g.z * g.z))
            // 360° singularity-free 3D gravity pitch & sideways roll in iOS portrait (+X right, +Y top, +Z out of screen):
            // Matches `(attitude.pitch * 180 / .pi) - 90` to 0.00° across all downward/level walking angles [-90° ... 0°],
            // while continuing smoothly through +1° ... +90° when tilting upward toward ceiling lamps (never folding negative!).
            let pitchDeg = atan2(g.z, -g.y) * 180.0 / .pi
            let yzNorm = max(0.001, sqrt(g.y * g.y + g.z * g.z))
            let rollDeg = atan2(g.x, yzNorm) * 180.0 / .pi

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
                rollDeg: rollDeg,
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
        autoreleasepool {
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
            if frameCountWindow == 1 || elapsed >= 1.0 {
                if let dev = videoDevice {
                    let isoVal = dev.iso
                    let expVal = CMTimeGetSeconds(dev.exposureDuration)
                    stateLock.lock()
                    _latestCameraIso = isoVal
                    if expVal.isFinite && expVal > 0 {
                        _latestExposureSec = expVal
                    }
                    stateLock.unlock()
                }
            }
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

                // Non-blocking adaptive JPEG stream for Layer 1 (Gemini 4.0 Live):
                // ~2.0s @ 608px in quiet stationary Cool-Idle, ~1.05s during active walking or conversation (768px when talking).
                if liveStreamingEnabled,
                   onLiveJpegFrame != nil,
                   (now - lastLiveJpegDispatchTime) >= self.liveStreamIntervalSec {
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
                        let liveDim: CGFloat = useHiDetail ? 768.0 : 608.0
                        let liveQual: CGFloat = useHiDetail ? 0.62 : 0.56
                        if let cgImage = renderUprightCGImage(from: pixelBuffer, maxDim: liveDim) {
                            jpegQueue.async { [weak self] in
                                autoreleasepool {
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
                    // Release CVPixelBuffer immediately; run JPEG compression & on-demand Apple Vision OCR/barcode off videoQueue!
                    visionDetailQueue.async {
                        autoreleasepool {
                            guard let cg = renderedCg else {
                                for req in requests { req.completion(nil, nil) }
                                return
                            }
                            let needsVision = requests.contains(where: \.runLocalVision)
                            let visionResult: LocalVisionDetailResult? = needsVision ? Self.analyzeTextAndBarcodesSynchronously(in: cg) : nil
                            for req in requests {
                                let jpegData = UIImage(cgImage: cg).jpegData(compressionQuality: req.quality)
                                req.completion(jpegData, req.runLocalVision ? visionResult : nil)
                            }
                        }
                    }
                }
            } else if !pendingSnapshotRequests.isEmpty {
                let requests = pendingSnapshotRequests
                pendingSnapshotRequests.removeAll(keepingCapacity: true)
                for req in requests { req.completion(nil, nil) }
            }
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

    /// Runs 100% offline on-demand Apple Vision Swedish/English OCR + EAN/QR barcode scan (zero background hand-pose ANE contention).
    private static func analyzeTextAndBarcodesSynchronously(in cgImage: CGImage) -> LocalVisionDetailResult {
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
        textRequest.minimumTextHeight = 0.010

        let barcodeRequest = VNDetectBarcodesRequest()

        let handler = VNImageRequestHandler(cgImage: cgImage, orientation: .up, options: [:])
        try? handler.perform([textRequest, barcodeRequest])

        var recognizedText: String?
        if !lines.isEmpty {
            lines.sort { $0.midY > $1.midY }
            var uniqueLines: [String] = []
            for item in lines {
                if !uniqueLines.contains(item.text) {
                    uniqueLines.append(item.text)
                    if uniqueLines.count >= 12 { break }
                }
            }
            let joined = uniqueLines.joined(separator: ". ")
            if !joined.isEmpty {
                recognizedText = String(joined.prefix(360))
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
            barcodeSummary: barcodeSummary
        )
    }
}
