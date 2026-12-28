import ARKit
import AVFoundation
import CoreImage
import CoreMotion
import Foundation
import QuartzCore
import UIKit

/// Native 30 FPS 4:3 wide-angle camera + 50 Hz CoreMotion sensor pipeline.
/// Uses native 4:3 sensor preset (.vga640x480) for maximum vertical FOV (floor to ceiling)
/// and drops late video frames immediately instead of building a queue.
final class CameraSensorSession: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    private let captureSession = AVCaptureSession()
    private let videoQueue = DispatchQueue(label: "se.ledsagare.video", qos: .userInteractive)
    private let jpegQueue = DispatchQueue(label: "se.ledsagare.live.jpeg", qos: .utility)
    private let motionManager = CMMotionManager()
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])
    private let jpegCiContext = CIContext(options: [.useSoftwareRenderer: false])
    private let motionQueue: OperationQueue = {
        let q = OperationQueue()
        q.name = "se.ledsagare.motion"
        q.qualityOfService = .userInteractive
        q.maxConcurrentOperationCount = 1
        return q
    }()

    private var frameCountWindow = 0
    private var lastFpsReportTime = CACurrentMediaTime()
    private var lastFrameTime: Double = 0
    private var worstFrameMsWindow: Double = 0
    private var isConfigured = false
    private var isRunning = false
    private var pendingSnapshotCallbacks: [(Data?) -> Void] = []
    private var lastLiveJpegDispatchTime: Double = 0
    private let liveJpegBusyLock = NSLock()
    private var isEncodingLiveJpeg = false

    var liveStreamingEnabled = false
    var onFpsUpdate: ((Double, Double) -> Void)?
    var onMotionUpdate: ((Double) -> Void)?
    var onMotionReading: ((MotionReading) -> Void)?
    var onFrame: ((CVPixelBuffer, Double) -> Void)?
    var onLiveJpegFrame: ((Data) -> Void)?

    static func deviceSupportsLiDAR() -> Bool {
        ARWorldTrackingConfiguration.supportsSceneReconstruction(.mesh)
    }

    /// Captures a single low-res JPEG frame on the next camera callback without retaining CVPixelBuffers.
    func requestDebugSnapshot(completion: @escaping (Data?) -> Void) {
        videoQueue.async { [weak self] in
            guard let self, self.isRunning else {
                completion(nil)
                return
            }
            if self.pendingSnapshotCallbacks.count >= 4 {
                completion(nil)
                return
            }
            self.pendingSnapshotCallbacks.append(completion)
        }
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
            if self.isRunning {
                self.captureSession.stopRunning()
                self.motionManager.stopDeviceMotionUpdates()
                self.isRunning = false
            }
            if !self.pendingSnapshotCallbacks.isEmpty {
                let waiters = self.pendingSnapshotCallbacks
                self.pendingSnapshotCallbacks.removeAll(keepingCapacity: true)
                for cb in waiters { cb(nil) }
            }
        }
    }

    private func configureCaptureSession() throws {
        // CRITICAL: Never let AVCaptureSession hijack AVAudioSession underneath AVAudioEngine VoiceProcessingIO!
        captureSession.automaticallyConfiguresApplicationAudioSession = false
        captureSession.beginConfiguration()
        defer { captureSession.commitConfiguration() }

        // Native 4:3 preset uses the FULL vertical sensor FOV (floor to ceiling, +25% wider than 16:9 crop),
        // gives 33% more useful pixels inside 384x384 letterbox (288x384 vs 216x384), and cuts thermal load.
        if captureSession.canSetSessionPreset(.vga640x480) {
            captureSession.sessionPreset = .vga640x480
        } else {
            captureSession.sessionPreset = .hd1280x720
        }

        guard let camera = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) else {
            throw NSError(
                domain: "se.ledsagare.camera",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Ingen bakre kamera hittades på enheten."]
            )
        }

        do {
            try camera.lockForConfiguration()
            camera.activeVideoMinFrameDuration = CMTime(value: 1, timescale: 30)
            camera.activeVideoMaxFrameDuration = CMTime(value: 1, timescale: 30)
            camera.unlockForConfiguration()
        } catch {
            // Keep default camera frame duration if locked configuration is rejected
        }

        let input = try AVCaptureDeviceInput(device: camera)
        if captureSession.canAddInput(input) {
            captureSession.addInput(input)
        }

        let output = AVCaptureVideoDataOutput()
        output.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
        ]
        // Crucial real-time rule: always drop stale frames instead of queueing
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: videoQueue)

        if captureSession.canAddOutput(output) {
            captureSession.addOutput(output)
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
            // Pitch in degrees relative to vertical chest-held orientation (0 = horizon, negative = tilted down)
            let pitchDeg = (motion.attitude.pitch * 180.0 / .pi) - 90.0

            // Signed gravity-projected vertical linear acceleration in m/s² (exact physics from Safari WalkingGaitDetector).
            // Produces a clean positive/negative sinusoidal wave for EVERY footstep regardless of phone tilt.
            let ua = motion.userAcceleration
            let g = motion.gravity
            let gNorm = max(0.5, sqrt(g.x * g.x + g.y * g.y + g.z * g.z))
            let signedVerticalAccelMps2 = ((ua.x * g.x + ua.y * g.y + ua.z * g.z) / gNorm) * 9.81
            let gravityZRatio = abs(g.z) / gNorm

            // World-vertical yaw rotation rate in deg/s (positive = turning left, negative = turning right).
            // Gravity points down (-Y when portrait upright), so -(rot · g) gives true left/right turn rate at any tilt.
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

            // Non-blocking ~1.5 Hz background JPEG stream for Layer 1 (Gemini Live)
            if liveStreamingEnabled,
               onLiveJpegFrame != nil,
               (now - lastLiveJpegDispatchTime) >= 0.65 {
                var shouldDispatch = false
                liveJpegBusyLock.lock()
                if !isEncodingLiveJpeg {
                    isEncodingLiveJpeg = true
                    shouldDispatch = true
                }
                liveJpegBusyLock.unlock()

                if shouldDispatch {
                    lastLiveJpegDispatchTime = now
                    // Render CGImage via CIImage on background utility queue using retained pixelBuffer
                    let pb = pixelBuffer
                    jpegQueue.async { [weak self] in
                        defer {
                            self?.liveJpegBusyLock.lock()
                            self?.isEncodingLiveJpeg = false
                            self?.liveJpegBusyLock.unlock()
                        }
                        guard let self, self.liveStreamingEnabled else { return }
                        if let data = self.encodeJpeg(from: pb, context: self.jpegCiContext, maxDim: 480.0, quality: 0.55) {
                            self.onLiveJpegFrame?(data)
                        }
                    }
                }
            }
        }

        if !pendingSnapshotCallbacks.isEmpty {
            let callbacks = pendingSnapshotCallbacks
            pendingSnapshotCallbacks.removeAll(keepingCapacity: true)
            let jpegData = encodeDebugJpeg(from: sampleBuffer)
            for cb in callbacks {
                cb(jpegData)
            }
        }
    }

    private func encodeDebugJpeg(from sampleBuffer: CMSampleBuffer) -> Data? {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return nil }
        return encodeJpeg(from: pixelBuffer, context: ciContext, maxDim: 480.0, quality: 0.55)
    }

    private func encodeJpeg(
        from pixelBuffer: CVPixelBuffer,
        context: CIContext,
        maxDim: CGFloat,
        quality: CGFloat
    ) -> Data? {
        let ciImage = CIImage(cvPixelBuffer: pixelBuffer).oriented(.right)
        let extent = ciImage.extent
        guard extent.width > 0, extent.height > 0 else { return nil }
        let scale = min(1.0, maxDim / max(extent.width, extent.height))
        let scaled = ciImage.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        guard let cgImage = context.createCGImage(scaled, from: scaled.extent) else { return nil }
        return UIImage(cgImage: cgImage).jpegData(compressionQuality: quality)
    }
}
