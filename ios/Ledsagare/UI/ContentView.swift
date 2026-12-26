import SwiftUI

struct ContentView: View {
    @StateObject private var coordinator = GuideCoordinator()

    var body: some View {
        NavigationView {
            VStack(spacing: 20) {
                VStack(alignment: .leading, spacing: 8) {
                    Text("Ledsagare Native — Fas 1")
                        .font(.title2.bold())
                        .foregroundColor(.white)

                    Text("Läge: \(coordinator.stateMachine.state.labelSv)")
                        .font(.headline)
                        .foregroundColor(stateColor)

                    Text(coordinator.stateMachine.statusMessage)
                        .font(.body)
                        .foregroundColor(.white.opacity(0.9))
                        .fixedSize(horizontal: false, vertical: true)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(18)
                .background(Color.white.opacity(0.08))
                .cornerRadius(16)
                .accessibilityElement(children: .combine)

                // Hardware verification summary for Phase 1 benchmark on iPhone 13 mini
                VStack(alignment: .leading, spacing: 6) {
                    Text("Hårdvarukontroll")
                        .font(.subheadline.bold())
                        .foregroundColor(.yellow)

                    Text(String(format: "Kamera: %.1f bilder/sekund", coordinator.stateMachine.cameraFps))
                    Text("Ekosläckning (VoiceProcessingIO): \(coordinator.stateMachine.voiceProcessingActive ? "Aktiv" : "Ej aktiv")")
                    Text(String(format: "Mikrofonnivå (RMS): %.3f", coordinator.stateMachine.micLevelRms))
                    Text(String(format: "Rörelsesensor: %@ (lutning %.0f°)", coordinator.stateMachine.motionActive ? "Aktiv" : "Väntar", coordinator.stateMachine.pitchDegrees))
                    Text("3D-sensor: \(coordinator.stateMachine.hasLiDAR ? "LiDAR aktivt" : "Ingen LiDAR (CoreML + ARKit i Fas 2)")")
                }
                .font(.footnote.monospaced())
                .foregroundColor(.white.opacity(0.92))
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(16)
                .background(Color.white.opacity(0.06))
                .cornerRadius(14)
                .accessibilityElement(children: .combine)

                Spacer()

                // Primary giant accessible Start / Stop button
                Button(action: {
                    coordinator.toggleSession()
                }) {
                    Text(coordinator.isActive ? "Stoppa Ledsagare" : "Starta Ledsagare")
                        .font(.title.bold())
                        .foregroundColor(.black)
                        .frame(maxWidth: .infinity, minHeight: 110)
                        .background(coordinator.isActive ? Color.orange : Color.green)
                        .cornerRadius(22)
                }
                .accessibilityLabel(coordinator.isActive ? "Stoppa Ledsagare" : "Starta Ledsagare")
                .accessibilityHint(coordinator.isActive ? "Stänger av kamera, mikrofon och sensorer" : "Startar kamera, ekosläckning och rörelsesensorer")

                // Phase 1 local safety & haptic test button
                Button(action: {
                    coordinator.testAcuteStop()
                }) {
                    Text("Testa lokalt stopp och vibration")
                        .font(.headline.bold())
                        .foregroundColor(.white)
                        .frame(maxWidth: .infinity, minHeight: 64)
                        .background(coordinator.isActive ? Color.red : Color.gray.opacity(0.4))
                        .cornerRadius(16)
                }
                .disabled(!coordinator.isActive)
                .accessibilityLabel("Testa lokalt stopp och vibration")
                .accessibilityHint("Spelar upp Stanna lokalt med dubbel vibration")
            }
            .padding(20)
            .background(Color.black.ignoresSafeArea())
            .navigationBarHidden(true)
        }
        .preferredColorScheme(.dark)
    }

    private var stateColor: Color {
        switch coordinator.stateMachine.state {
        case .idle: return .gray
        case .loading: return .yellow
        case .listening: return .green
        case .describing: return .cyan
        case .caution: return .orange
        case .acuteStop: return .red
        }
    }
}
