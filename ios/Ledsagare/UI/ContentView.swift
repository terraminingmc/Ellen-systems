import SwiftUI

struct ContentView: View {
    @StateObject private var coordinator = GuideCoordinator()

    var body: some View {
        NavigationView {
            VStack(spacing: 18) {
                VStack(alignment: .leading, spacing: 8) {
                    Text("Ledsagare Native — Fas 2B")
                        .font(.title2.bold())
                        .foregroundColor(.white)

                    Text("Läge: \(coordinator.stateMachine.state.labelSv)")
                        .font(.headline)
                        .foregroundColor(stateColor)

                    Text(coordinator.stateMachine.statusMessage)
                        .font(.body)
                        .foregroundColor(.white.opacity(0.92))
                        .fixedSize(horizontal: false, vertical: true)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(16)
                .background(Color.white.opacity(0.08))
                .cornerRadius(16)
                .accessibilityElement(children: .combine)

                // Phase 2B live benchmark & obstacle readout (VoiceOver-combined)
                VStack(alignment: .leading, spacing: 5) {
                    Text("Hårdvarukontroll (v0.4.0)")
                        .font(.subheadline.bold())
                        .foregroundColor(.yellow)

                    Text(String(format: "Kamera: %.1f bilder/s · YOLO: %.1f bilder/s (%.1f ms)", coordinator.stateMachine.cameraFps, coordinator.stateMachine.yoloFps, coordinator.stateMachine.yoloInferMs))
                    Text("Modell: \(coordinator.stateMachine.yoloModelName)")
                    Text("Närmaste hinder: \(coordinator.stateMachine.topObstacleLabel)")
                    Text(String(format: "Gång: %.2f m/s (%d steg) · Värme: %@", coordinator.stateMachine.walkingSpeedMps, coordinator.stateMachine.stepCount, coordinator.stateMachine.thermalLabelSv))
                    Text("Ekosläckning: \(coordinator.stateMachine.voiceProcessingActive ? "Aktiv" : "Ej aktiv") · Molnlogg: \(coordinator.stateMachine.cloudSyncStatus)")
                }
                .font(.footnote.monospaced())
                .foregroundColor(.white.opacity(0.92))
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(14)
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
                        .frame(maxWidth: .infinity, minHeight: 112)
                        .background(coordinator.isActive ? Color.orange : Color.green)
                        .cornerRadius(24)
                }
                .accessibilityLabel(coordinator.isActive ? "Stoppa Ledsagare" : "Starta Ledsagare")
                .accessibilityHint(coordinator.isActive ? "Stänger av kamera, YOLO och sensorer" : "Startar kamera, lokal YOLO-hinderdetektering och kontrolllager")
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
