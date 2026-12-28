import SwiftUI

struct ContentView: View {
    @StateObject private var coordinator = GuideCoordinator()

    var body: some View {
        NavigationView {
            VStack(spacing: 16) {
                VStack(alignment: .leading, spacing: 8) {
                    Text("Ledsagare Native — v0.5.0")
                        .font(.title2.bold())
                        .foregroundColor(.white)

                    Text("Läge: \(coordinator.stateMachine.state.labelSv)")
                        .font(.headline)
                        .foregroundColor(stateColor)

                    Text(coordinator.stateMachine.statusMessage)
                        .font(.body)
                        .foregroundColor(.white.opacity(0.92))
                        .fixedSize(horizontal: false, vertical: true)

                    if !coordinator.stateMachine.lastCloudTranscript.isEmpty {
                        Text("Senaste beskrivning: \(coordinator.stateMachine.lastCloudTranscript)")
                            .font(.subheadline)
                            .foregroundColor(.cyan)
                            .lineLimit(3)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(16)
                .background(Color.white.opacity(0.08))
                .cornerRadius(16)
                .accessibilityElement(children: .combine)

                // Live 3-layer benchmark & obstacle readout (VoiceOver-combined)
                VStack(alignment: .leading, spacing: 5) {
                    Text("Hårdvarukontroll (v0.5.0)")
                        .font(.subheadline.bold())
                        .foregroundColor(.yellow)

                    Text(String(format: "Kamera: %.1f bilder/s · YOLO: %.1f bilder/s (%.1f ms)", coordinator.stateMachine.cameraFps, coordinator.stateMachine.yoloFps, coordinator.stateMachine.yoloInferMs))
                    Text("Modell: \(coordinator.stateMachine.yoloModelName)")
                    Text("Närmaste hinder: \(coordinator.stateMachine.topObstacleLabel)")
                    Text("Gemini Live: \(coordinator.stateMachine.cloudLiveStatus)")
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

                if coordinator.isActive {
                    Button(action: {
                        coordinator.describeNow()
                    }) {
                        Text("Beskriv nu")
                            .font(.title2.bold())
                            .foregroundColor(.black)
                            .frame(maxWidth: .infinity, minHeight: 74)
                            .background(Color.cyan)
                            .cornerRadius(20)
                    }
                    .accessibilityLabel("Beskriv nu")
                    .accessibilityHint("Ber Gemini Live att genast beskriva vad som finns framför dig")
                }

                // Primary giant accessible Start / Stop button
                Button(action: {
                    coordinator.toggleSession()
                }) {
                    Text(coordinator.isActive ? "Stoppa Ledsagare" : "Starta Ledsagare")
                        .font(.title.bold())
                        .foregroundColor(.black)
                        .frame(maxWidth: .infinity, minHeight: 108)
                        .background(coordinator.isActive ? Color.orange : Color.green)
                        .cornerRadius(24)
                }
                .accessibilityLabel(coordinator.isActive ? "Stoppa Ledsagare" : "Starta Ledsagare")
                .accessibilityHint(coordinator.isActive ? "Stänger av kamera, lokal varning och Gemini Live" : "Startar kamera, lokal hinderdetektering och Gemini Live")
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
