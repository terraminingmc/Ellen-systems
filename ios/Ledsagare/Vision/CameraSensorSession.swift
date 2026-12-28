import ARKit
import AVFoundation
import CoreImage
import CoreMotion
import Foundation
import QuartzCore
import UIKit

/// Native 30-60 FPS camera + CoreMotion sensor pipeline.
/// Drops late video frames immediately instead of building a queue (safety-critical low latency).
final class CameraSensorSession: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    private let captureSession = AVCaptureSession()
    private let videoQueue = DispatchQueue(label: "se.ledsagare.video", qos: .userInteractive)
    private let motionManager = CMMotionManager()
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])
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
    private var pendingSnapshotCallback: ((Data?) -> Void)?

    var onFpsUpdate: ((Double, Double) -> Void)?
    var onMotionUpdate: ((Double) -> Void)?
    var onMotionReading: ((MotionReading) -> Void)?
    var onFrame: ((CVPixelBuffer, Double) -> Void)?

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
            self.pendingSnapshotCallback = completion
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
        }
    }

    private func configureCaptureSession() throws {
        // CRITICAL: Never let AVCaptureSession hijack AVAudioSession underneath AVAudioEngine VoiceProcessingIO!
        captureSession.automaticallyConfiguresApplicationAudioSession = false
        captureSession.beginConfiguration()
        defer { captureSession.commitConfiguration() }

        captureSession.sessionPreset = .hd1280x720

        guard let camera = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) else {
            throw NSError(
                domain: "se.ledsagare.camera",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Ingen bakre kamera hittades på enheten."]
            )
        }

        // Request smooth 30 FPS (upgradable to 60 FPS once CoreML thermal headroom is benchmarked)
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
            // Pitch in degrees relative to vertical chest-held orientation
            let pitchDeg = (motion.attitude.pitch * 180.0 / .pi) - 90.0

            // Project userAcceleration along gravity vector to isolate vertical footstep impact (in g)
            let ua = motion.userAcceleration
            let g = motion.gravity
            let verticalAccelG = abs(ua.x * g.x + ua.y * g.y + ua.z * g.z)

            // Yaw rate in deg/s around vertical world axis (approximation using device rotationRate.y in portrait)
            let yawRateDeg = motion.rotationRate.y * 180.0 / .pi

            let headingDeg: Double
            if motion.heading >= 0 {
                headingDeg = motion.heading
            } else {
                let yawDeg = motion.attitude.yaw * 180.0 / .pi
                headingDeg = yawDeg < 0 ? yawDeg + 360.0 : yawDeg
            }

            let reading = MotionReading(
                pitchDeg: pitchDeg,
                verticalAccelG: verticalAccelG,
                yawRateDegPerSec: yawRateDeg,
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
        }

        if let callback = pendingSnapshotCallback {
            pendingSnapshotCallback = nil
            let jpegData = encodeDebugJpeg(from: sampleBuffer)
            callback(jpegData)
        }
    }

    private func encodeDebugJpeg(from sampleBuffer: CMSampleBuffer) -> Data? {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return nil }
        let ciImage = CIImage(cvPixelBuffer: pixelBuffer).oriented(.right)
        let extent = ciImage.extent
        guard extent.width > 0, extent.height > 0 else { return nil }
        let maxDim: CGFloat = 480.0
        let scale = min(1.0, maxDim / max(extent.width, extent.height))
        let scaled = ciImage.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        guard let cgImage = ciContext.createCGImage(scaled, from: scaled.extent) else { return nil }
        return UIImage(cgImage: cgImage).jpegData(compressionQuality: 0.55)
    }
}
