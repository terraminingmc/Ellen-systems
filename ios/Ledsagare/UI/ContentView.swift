import SwiftUI

struct ContentView: View {
    @StateObject private var coordinator = GuideCoordinator()

    var body: some View {
        NavigationView {
            VStack(spacing: 14) {
                VStack(alignment: .leading, spacing: 8) {
                    Text("Ledsagare Native — v0.5.6")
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

                // Live 3-layer benchmark & obstacle readout (hidden from VoiceOver while actively walking so swipe only hits primary controls)
                VStack(alignment: .leading, spacing: 5) {
                    Text("Hårdvarukontroll (v0.5.6)")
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
                .accessibilityHidden(coordinator.isActive)

                Spacer()

                if coordinator.isActive {
                    HStack(spacing: 12) {
                        Button(action: {
                            coordinator.startVoiceDictation()
                        }) {
                            Text("Fråga med rösten")
                                .font(.headline.bold())
                                .multilineTextAlignment(.center)
                                .foregroundColor(.black)
                                .frame(maxWidth: .infinity, minHeight: 70)
                                .padding(.horizontal, 8)
                                .background(Color.yellow)
                                .cornerRadius(18)
                        }
                        .accessibilityLabel("Fråga med rösten")
                        .accessibilityHint("Tystar pågående tal och lyssnar direkt på din fråga i vanlig samtalston")

                        Button(action: {
                            coordinator.readTextAndDetailsNow()
                        }) {
                            Text("Läs text")
                                .font(.headline.bold())
                                .multilineTextAlignment(.center)
                                .foregroundColor(.black)
                                .frame(maxWidth: .infinity, minHeight: 70)
                                .padding(.horizontal, 8)
                                .background(Color.white)
                                .cornerRadius(18)
                        }
                        .accessibilityLabel("Läs skylt och text")
                        .accessibilityHint("Läser skyltar, tv-text, husnummer och förpackningar i hög skärpa, även offline")
                    }

                    Button(action: {
                        coordinator.describeNow()
                    }) {
                        Text("Beskriv nu")
                            .font(.title2.bold())
                            .foregroundColor(.black)
                            .frame(maxWidth: .infinity, minHeight: 70)
                            .background(Color.cyan)
                            .cornerRadius(20)
                    }
                    .accessibilityLabel("Beskriv nu")
                    .accessibilityHint("Ber Gemini Live att genast beskriva omgivningen, tv-skärmen eller det du pekar på")
                }

                // Primary giant accessible Start / Stop button
                Button(action: {
                    coordinator.toggleSession()
                }) {
                    Text(coordinator.isActive ? "Stoppa Ledsagare" : "Starta Ledsagare")
                        .font(.title.bold())
                        .foregroundColor(.black)
                        .frame(maxWidth: .infinity, minHeight: 102)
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
        .accessibilityAction(.magicTap) {
            if coordinator.isActive {
                if coordinator.stateMachine.state == .describing {
                    coordinator.startVoiceDictation()
                } else {
                    coordinator.describeNow()
                }
            } else {
                coordinator.toggleSession()
            }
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
