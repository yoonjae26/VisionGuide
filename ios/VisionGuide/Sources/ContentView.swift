import ARKit
import SceneKit
import SwiftUI

struct ContentView: View {
    @StateObject private var streamer = ARStreamer()
    // Address of your VisionGuide server, e.g. wss://192.168.0.10:8765/ws (see docs/RUNNING.md)
    @AppStorage("serverURL") private var serverURL = ""
    @AppStorage("verbosity") private var verbosity = "minimal"
    @AppStorage("hapticsOn") private var hapticsOn = true

    var body: some View {
        ZStack {
            CameraPreview(session: streamer.session).ignoresSafeArea()
                .onTapGesture(count: 2) { streamer.describe() }   // "what is around me?"

            VStack(spacing: 10) {
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Circle().fill(streamer.connected ? .green : .red).frame(width: 10, height: 10)
                        Text(streamer.status).font(.footnote).lineLimit(2)
                    }
                    Text(streamer.hasLiDAR ? "LiDAR 사용 가능" : "LiDAR 없음 (거리 안내 불가)")
                        .font(.caption2).foregroundStyle(streamer.hasLiDAR ? .green : .orange)
                    if !streamer.running {
                        TextField("wss://서버주소:포트/ws", text: $serverURL)
                            .textInputAutocapitalization(.never).autocorrectionDisabled()
                            .keyboardType(.URL).font(.footnote)
                            .padding(8).background(.black.opacity(0.5)).clipShape(RoundedRectangle(cornerRadius: 8))
                        Picker("안내 빈도", selection: $verbosity) {
                            Text("최소").tag("minimal")
                            Text("보통").tag("normal")
                            Text("상세").tag("detailed")
                        }
                        .pickerStyle(.segmented)
                        Toggle("거리 진동 (가까울수록 빠르게)", isOn: $hapticsOn).font(.footnote)
                    }
                }
                .padding(12)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(.black.opacity(0.55))

                Spacer()

                Text(streamer.guidance)
                    .font(.system(size: 26, weight: .bold))
                    .foregroundStyle(streamer.guidanceCritical ? .red : .white)
                    .multilineTextAlignment(.center)
                    .shadow(radius: 4)
                    .padding(.horizontal, 16)
                    .accessibilityAddTraits(.updatesFrequently)

                if streamer.running {
                    Button("👂 주변 설명") { streamer.describe() }
                        .buttonStyle(Big(color: .indigo))
                        .accessibilityHint("지금 앞에 무엇이 있는지 알려 줍니다. 화면을 두 번 탭해도 됩니다.")
                        .padding(.horizontal, 12)
                }

                HStack(spacing: 10) {
                    Button(streamer.running ? "정지" : "시작") {
                        streamer.running ? streamer.stop() : streamer.start(url: serverURL)
                    }
                    .buttonStyle(Big(color: streamer.running ? .red : .blue))

                    Button("🔈 테스트") { streamer.testVoice() }
                        .buttonStyle(Big(color: .gray, small: true))

                    Button(streamer.muted ? "🔇 OFF" : "🔊 ON") { streamer.muted.toggle() }
                        .buttonStyle(Big(color: streamer.muted ? .red : .gray, small: true))
                }
                .padding(.horizontal, 12)
                .padding(.bottom, 8)
            }
        }
        .accessibilityAction(.magicTap) { streamer.describe() }   // VoiceOver: two-finger double tap
        .onAppear { streamer.verbosity = verbosity; streamer.hapticsOn = hapticsOn }
        .onChange(of: verbosity) { _, v in streamer.verbosity = v }
        .onChange(of: hapticsOn) { _, v in streamer.hapticsOn = v }
    }
}

private struct Big: ButtonStyle {
    var color: Color
    var small = false
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(small ? .body : .title2.bold())
            .frame(maxWidth: small ? 110 : .infinity, minHeight: 60)
            .background(color.opacity(configuration.isPressed ? 0.6 : 0.9))
            .foregroundStyle(.white)
            .clipShape(RoundedRectangle(cornerRadius: 14))
    }
}

/// Live camera preview driven by the same ARSession that feeds the server.
struct CameraPreview: UIViewRepresentable {
    let session: ARSession
    func makeUIView(context: Context) -> ARSCNView {
        let v = ARSCNView()
        v.session = session
        v.automaticallyUpdatesLighting = false
        v.rendersCameraGrain = false
        return v
    }
    func updateUIView(_ uiView: ARSCNView, context: Context) {}
}
