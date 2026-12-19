import Foundation

/// WebSocket client for the VisionGuide server (`/ws`, protocol in server/schemas.py).
/// Message order per frame: header JSON text → JPEG binary → [depth f16 binary → [confidence u8 binary]].
/// The demo server uses a self-signed certificate; it is trusted ONLY for the host typed in the app.
final class ServerClient: NSObject, URLSessionWebSocketDelegate {
    var onResult: (([String: Any]) -> Void)?
    var onState: ((Bool, String) -> Void)?

    private var session: URLSession?
    private var task: URLSessionWebSocketTask?
    private var url: URL?
    private var wantOpen = false
    private(set) var isOpen = false

    func connect(_ urlString: String) {
        guard let u = URL(string: urlString.trimmingCharacters(in: .whitespaces)) else {
            onState?(false, "주소 오류")
            return
        }
        url = u
        wantOpen = true
        open()
    }

    func disconnect() {
        wantOpen = false
        task?.cancel(with: .normalClosure, reason: nil)
        isOpen = false
    }

    private func open() {
        guard let url else { return }
        session?.invalidateAndCancel()
        let s = URLSession(configuration: .default, delegate: self, delegateQueue: OperationQueue())
        let t = s.webSocketTask(with: url)
        t.maximumMessageSize = 8 << 20
        session = s
        task = t
        t.resume()
        receive()
    }

    private func scheduleReconnect() {
        isOpen = false
        onState?(false, "연결 끊김 — 재연결 중")
        guard wantOpen else { return }
        DispatchQueue.global().asyncAfter(deadline: .now() + 1.5) { [weak self] in
            guard let self, self.wantOpen, !self.isOpen else { return }
            self.open()
        }
    }

    private func receive() {
        task?.receive { [weak self] result in
            guard let self else { return }
            switch result {
            case .success(let msg):
                if case .string(let s) = msg, let d = s.data(using: .utf8),
                   let obj = try? JSONSerialization.jsonObject(with: d) as? [String: Any] {
                    self.onResult?(obj)
                }
                self.receive()
            case .failure:
                self.scheduleReconnect()
            }
        }
    }

    /// Sends header + binary blobs strictly in order. `done(false)` if anything failed.
    func send(header: [String: Any], blobs: [Data], done: @escaping (Bool) -> Void) {
        guard isOpen, let task,
              let hdr = try? JSONSerialization.data(withJSONObject: header),
              let hs = String(data: hdr, encoding: .utf8) else { done(false); return }
        var queue: [URLSessionWebSocketTask.Message] = [.string(hs)] + blobs.map { .data($0) }
        func next() {
            if queue.isEmpty { done(true); return }
            let m = queue.removeFirst()
            task.send(m) { err in err == nil ? next() : done(false) }
        }
        next()
    }

    /// Control message, e.g. ["type": "describe"] or ["type": "reset"].
    func sendControl(_ msg: [String: Any]) {
        guard isOpen, let task,
              let d = try? JSONSerialization.data(withJSONObject: msg),
              let s = String(data: d, encoding: .utf8) else { return }
        task.send(.string(s)) { _ in }
    }

    // MARK: URLSessionWebSocketDelegate
    func urlSession(_ session: URLSession, webSocketTask: URLSessionWebSocketTask,
                    didOpenWithProtocol protocol: String?) {
        isOpen = true
        onState?(true, "연결됨")
    }

    func urlSession(_ session: URLSession, webSocketTask: URLSessionWebSocketTask,
                    didCloseWith closeCode: URLSessionWebSocketTask.CloseCode, reason: Data?) {
        scheduleReconnect()
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        if let error { onState?(false, "오류: \(error.localizedDescription)") }
    }

    // Self-signed demo certificate: accept it only for the host the user entered.
    func urlSession(_ session: URLSession, didReceive challenge: URLAuthenticationChallenge,
                    completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void) {
        trust(challenge, completionHandler)
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didReceive challenge: URLAuthenticationChallenge,
                    completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void) {
        trust(challenge, completionHandler)
    }

    private func trust(_ challenge: URLAuthenticationChallenge,
                       _ completion: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void) {
        if challenge.protectionSpace.authenticationMethod == NSURLAuthenticationMethodServerTrust,
           challenge.protectionSpace.host == url?.host,
           let st = challenge.protectionSpace.serverTrust {
            completion(.useCredential, URLCredential(trust: st))
        } else {
            completion(.performDefaultHandling, nil)
        }
    }
}
