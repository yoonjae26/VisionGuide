import ARKit
import CoreImage
import UIKit

/// ARKit (camera + LiDAR + pose) → VisionGuide server → Korean speech.
/// One frame in flight, ≤ maxFPS; the server additionally drops stale frames.
final class ARStreamer: NSObject, ObservableObject, ARSessionDelegate {
    let session = ARSession()
    @Published var running = false
    @Published var connected = false
    @Published var status = "시작 버튼을 누르세요"
    @Published var guidance = ""
    @Published var guidanceCritical = false
    @Published var muted = false { didSet { speaker.muted = muted; if muted { speaker.stop() } } }
    /// minimal = only what the user must act on · normal = + side obstacles, reassurance · detailed
    @Published var verbosity = "minimal" { didSet { verbosityValue = verbosity } }
    /// "Parking sensor": vibration that gets faster as the obstacle ahead gets closer (no speech needed).
    @Published var hapticsOn = true
    private var verbosityValue = "minimal"

    let hasLiDAR = ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth)
    var maxFPS: Double = 8
    private let sendLong: CGFloat = 640

    private let client = ServerClient()
    private let speaker = Speaker()
    private let ci = CIContext(options: [.cacheIntermediates: false])
    private let encodeQueue = DispatchQueue(label: "vg.encode", qos: .userInitiated)
    private var inFlight = false
    private var inFlightSince: CFTimeInterval = 0
    private var lastSend: TimeInterval = 0
    private var frameId = 0
    private var rtts: [Double] = []
    private let impactHeavy = UIImpactFeedbackGenerator(style: .heavy)
    private let impactLight = UIImpactFeedbackGenerator(style: .light)
    private var lastPulse: CFTimeInterval = 0

    var hasKoreanVoice: Bool { speaker.hasKoreanVoice }

    // MARK: control
    func start(url: String) {
        let cfg = ARWorldTrackingConfiguration()
        cfg.worldAlignment = .gravity
        if ARWorldTrackingConfiguration.supportsFrameSemantics(.smoothedSceneDepth) {
            cfg.frameSemantics.insert(.smoothedSceneDepth)
        } else if hasLiDAR {
            cfg.frameSemantics.insert(.sceneDepth)
        }
        session.delegate = self
        session.delegateQueue = DispatchQueue(label: "vg.ar")
        session.run(cfg, options: [.resetTracking, .removeExistingAnchors])

        client.onState = { [weak self] ok, text in
            DispatchQueue.main.async {
                guard let self else { return }
                if self.connected && !ok && self.running { self.speaker.say("서버 연결이 끊겼습니다", critical: true) }
                self.connected = ok
                self.status = text
                self.inFlight = false
            }
        }
        client.onResult = { [weak self] r in self?.handle(r) }
        client.connect(url)
        UIApplication.shared.isIdleTimerDisabled = true
        running = true
        speaker.say(hasLiDAR ? "안내를 시작합니다" : "안내를 시작합니다. 라이다를 사용할 수 없습니다", critical: true)
    }

    func stop() {
        running = false
        client.disconnect()
        session.pause()
        speaker.stop()
        UIApplication.shared.isIdleTimerDisabled = false
        status = "정지됨"
    }

    /// User asks "what is around me?" (double tap / magic tap / button). The next frame is described.
    func describe() {
        guard running else { return }
        impactLight.impactOccurred()
        client.sendControl(["type": "describe"])
    }

    func testVoice() {
        speaker.say("음성 안내 테스트입니다. 앞에 장애물이 있습니다.", critical: true)
    }

    // MARK: ARSessionDelegate
    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        guard running, client.isOpen else { return }
        let nowMono = CACurrentMediaTime()
        if inFlight && nowMono - inFlightSince < 3 { return }
        if frame.timestamp - lastSend < 1.0 / maxFPS { return }
        lastSend = frame.timestamp
        inFlight = true
        inFlightSince = nowMono
        frameId += 1

        // Copy everything we need now; do not hold on to the ARFrame.
        let fid = frameId
        let verbosity = verbosityValue
        let pixel = frame.capturedImage
        let res = frame.camera.imageResolution            // sensor (landscape) resolution, e.g. 1920×1440
        let Kf = frame.camera.intrinsics
        let T = frame.camera.transform
        let tracking = Self.trackingString(frame.camera.trackingState)
        let depthMap = (frame.smoothedSceneDepth ?? frame.sceneDepth)?.depthMap
        let confMap = (frame.smoothedSceneDepth ?? frame.sceneDepth)?.confidenceMap

        encodeQueue.async { [weak self] in
            guard let self else { return }
            let s = self.sendLong / max(res.width, res.height)
            let w = Int((res.width * s).rounded()), h = Int((res.height * s).rounded())
            let img = CIImage(cvPixelBuffer: pixel).transformed(by: CGAffineTransform(scaleX: s, y: s))
            guard let jpeg = self.ci.jpegRepresentation(
                of: img, colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!,
                options: [kCGImageDestinationLossyCompressionQuality as CIImageRepresentationOption: 0.7])
            else { self.inFlight = false; return }

            // ARKit camera axes (sensor/landscape image): x right, y up, z towards the viewer.
            // Server convention (image axes): x right, y down, z forward → (x, -y, -z).
            // World gravity (0,-1,0) in camera axes = Rᵀ·g = (-c0.y, -c1.y, -c2.y).
            let c0 = T.columns.0, c1 = T.columns.1, c2 = T.columns.2
            let grav: [Float] = [-c0.y, c1.y, c2.y]
            let fx = Double(Kf.columns.0.x) * Double(s), fy = Double(Kf.columns.1.y) * Double(s)
            let cx = Double(Kf.columns.2.x) * Double(s), cy = Double(Kf.columns.2.y) * Double(s)
            var pose: [Float] = []
            for c in [T.columns.0, T.columns.1, T.columns.2, T.columns.3] { pose += [c.x, c.y, c.z, c.w] }

            var header: [String: Any] = [
                "type": "frame", "frame_id": fid, "timestamp_ms": Int(Date().timeIntervalSince1970 * 1000),
                "width": w, "height": h, "intrinsics": [fx, fy, cx, cy], "gravity": grav,
                "camera_pose": pose, "tracking_state": tracking,
                "capabilities": ["ios_app": true, "sceneDepth": depthMap != nil, "verbosity": verbosity],
            ]
            var blobs: [Data] = [jpeg]
            if let depthMap, let enc = Self.depthFloat16(depthMap) {
                header["depth_shape"] = [enc.1, enc.2]   // [h, w]
                blobs.append(enc.0)
                if let confMap, let c = Self.bytes(confMap) {
                    header["depth_conf"] = true
                    blobs.append(c)
                }
            }
            self.client.send(header: header, blobs: blobs) { ok in
                if !ok { self.inFlight = false }
            }
        }
    }

    // MARK: results
    private func handle(_ r: [String: Any]) {
        if (r["type"] as? String) == "pong" { return }
        inFlight = false
        if let ts = r["client_timestamp_ms"] as? Double {
            rtts.append(Date().timeIntervalSince1970 * 1000 - ts)
            if rtts.count > 20 { rtts.removeFirst() }
        }
        let path = (r["path"] as? [String: Any])?["status"] as? String ?? "-"
        let stairs = r["stairs"] as? [String: Any]
        let depthSrc = (r["depth"] as? [String: Any])?["source"] as? String ?? "-"
        var line = "왕복 \(Int(rtts.sorted()[safe: rtts.count / 2] ?? 0))ms · 길 \(path) · 깊이 \(depthSrc == "device_lidar" ? "LiDAR" : depthSrc)"
        if let st = stairs, (st["detected"] as? Bool) == true {
            let dir = st["direction"] as? String ?? "?"
            let dist = (st["distance_m"] as? Double).map { String(format: " %.1fm", $0) } ?? ""
            line += " · 계단 \(dir)\(dist)"
        }
        if let m = (r["cue"] as? [String: Any])?["moving"] as? Bool { line += m ? " · 걷는 중" : " · 정지" }
        var spoken: (String, Bool)?
        if let g = r["guidance"] as? [String: Any], let text = g["text"] as? String {
            let crit = (g["urgency"] as? String) == "CRITICAL" || (g["requires_stop"] as? Bool) == true
            let asked = (g["on_request"] as? Bool) == true
            spoken = (text, crit)
            speaker.say(text, critical: crit, interrupt: asked)
        }
        let cue = r["cue"] as? [String: Any]
        DispatchQueue.main.async {
            self.status = line
            if let sp = spoken { self.guidance = sp.0; self.guidanceCritical = sp.1 }
            if let cue { self.proximityHaptic(cue) }
        }
    }

    /// Pulse interval 0.15 s (≤0.4 m) … 0.9 s (≥1.9 m); nothing beyond 2 m or while standing still.
    private func proximityHaptic(_ cue: [String: Any]) {
        guard hapticsOn, running, let d = cue["hazard_m"] as? Double, d < 2.0,
              (cue["moving"] as? Bool) != false else { return }
        let interval = min(0.9, max(0.15, 0.15 + (d - 0.4) * 0.5))
        let now = CACurrentMediaTime()
        guard now - lastPulse >= interval else { return }
        lastPulse = now
        (d < 1.0 ? impactHeavy : impactLight).impactOccurred()
    }

    // MARK: helpers
    private static func trackingString(_ s: ARCamera.TrackingState) -> String {
        switch s {
        case .normal: return "normal"
        case .limited: return "limited"
        case .notAvailable: return "notAvailable"
        }
    }

    /// DepthFloat32 CVPixelBuffer → (little-endian float16 bytes row-major, height, width).
    private static func depthFloat16(_ pb: CVPixelBuffer) -> (Data, Int, Int)? {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return nil }
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb)
        let stride = CVPixelBufferGetBytesPerRow(pb)
        var out = [Float16](repeating: 0, count: w * h)
        for y in 0..<h {
            let row = (base + y * stride).assumingMemoryBound(to: Float32.self)
            for x in 0..<w { out[y * w + x] = Float16(row[x]) }
        }
        return (out.withUnsafeBufferPointer { Data(buffer: $0) }, h, w)
    }

    /// OneComponent8 CVPixelBuffer (ARKit confidence 0/1/2) → packed bytes.
    private static func bytes(_ pb: CVPixelBuffer) -> Data? {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return nil }
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb)
        let stride = CVPixelBufferGetBytesPerRow(pb)
        var d = Data(capacity: w * h)
        for y in 0..<h { d.append((base + y * stride).assumingMemoryBound(to: UInt8.self), count: w) }
        return d
    }
}

extension Array {
    subscript(safe i: Int) -> Element? { indices.contains(i) ? self[i] : nil }
}
