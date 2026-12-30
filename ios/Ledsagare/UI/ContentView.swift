import SwiftUI

struct ContentView: View {
    @StateObject private var coordinator = GuideCoordinator()
    @State private var showingDiagnostics = false

    private static let spotifyEmerald = Color(red: 0.118, green: 0.843, blue: 0.376)
    private static let obsidianTop = Color(red: 0.035, green: 0.043, blue: 0.059)
    private static let obsidianBottom = Color(red: 0.055, green: 0.075, blue: 0.098)
    private static let surfaceElevated = Color(red: 0.098, green: 0.118, blue: 0.149)

    var body: some View {
        ZStack {
            // Deep commercial dark canvas with subtle state-reactive ambient radial glow
            LinearGradient(
                colors: [Self.obsidianTop, Self.obsidianBottom],
                startPoint: .topLeading,
                endPoint: .bottomTrailing
            )
            .ignoresSafeArea()

            RadialGradient(
                colors: [ambientGlowColor.opacity(coordinator.isActive ? 0.24 : 0.10), Color.clear],
                center: .center,
                startRadius: 24,
                endRadius: 340
            )
            .ignoresSafeArea()
            .animation(.easeInOut(duration: 0.45), value: coordinator.stateMachine.state)

            VStack(spacing: 0) {
                // Minimalist top bar
                HStack(alignment: .center) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Ledsagare")
                            .font(.system(size: 24, weight: .bold, design: .rounded))
                            .foregroundColor(.white)
                        Text("Version 0.6.2")
                            .font(.system(size: 12, weight: .medium))
                            .foregroundColor(.white.opacity(0.46))
                    }
                    .accessibilityElement(children: .combine)

                    Spacer()

                    Button(action: {
                        showingDiagnostics = true
                    }) {
                        Image(systemName: "waveform")
                            .font(.system(size: 15, weight: .semibold))
                            .foregroundColor(.white.opacity(0.72))
                            .frame(width: 40, height: 40)
                            .background(Color.white.opacity(0.07))
                            .clipShape(Circle())
                    }
                    .accessibilityLabel("Teknisk status")
                    .accessibilityHint("Visar bildfrekvens, modellstatus och kopiering av logg")
                    .accessibilityHidden(coordinator.isActive)
                }
                .padding(.horizontal, 24)
                .padding(.top, 14)

                Spacer()

                // Centerpiece: Organic audio/presence aura + clean live caption
                VStack(spacing: 28) {
                    ZStack {
                        Circle()
                            .stroke(ambientGlowColor.opacity(coordinator.isActive ? 0.20 : 0.08), lineWidth: 1.5)
                            .frame(width: outerRingSize, height: outerRingSize)

                        Circle()
                            .fill(ambientGlowColor.opacity(coordinator.isActive ? 0.14 : 0.05))
                            .frame(width: middleRingSize, height: middleRingSize)

                        Circle()
                            .fill(
                                LinearGradient(
                                    colors: [
                                        coordinator.isActive ? ambientGlowColor : Self.surfaceElevated,
                                        coordinator.isActive ? ambientGlowColor.opacity(0.72) : Self.obsidianBottom
                                    ],
                                    startPoint: .topLeading,
                                    endPoint: .bottomTrailing
                                )
                            )
                            .frame(width: 112, height: 112)
                            .shadow(color: ambientGlowColor.opacity(coordinator.isActive ? 0.38 : 0.0), radius: 24, x: 0, y: 8)

                        Image(systemName: centerSymbolName)
                            .font(.system(size: 38, weight: .semibold))
                            .foregroundColor(coordinator.isActive ? .black : .white.opacity(0.85))
                    }
                    .animation(.easeOut(duration: 0.22), value: coordinator.stateMachine.micLevelRms)
                    .accessibilityHidden(true)

                    VStack(spacing: 10) {
                        Text(headlineStateText)
                            .font(.system(size: 22, weight: .bold, design: .rounded))
                            .foregroundColor(.white)
                            .multilineTextAlignment(.center)

                        if !coordinator.stateMachine.realtimeWatchLabelSv.isEmpty {
                            Text(coordinator.stateMachine.realtimeWatchLabelSv)
                                .font(.system(size: 13, weight: .semibold))
                                .foregroundColor(Self.spotifyEmerald)
                        }

                        Text(liveSubtitleText)
                            .font(.system(size: 16, weight: .regular))
                            .foregroundColor(.white.opacity(0.74))
                            .multilineTextAlignment(.center)
                            .lineLimit(4)
                            .frame(maxWidth: 320)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    .padding(.horizontal, 24)
                    .accessibilityElement(children: .combine)
                }

                Spacer()

                // ONE single sleek elongated primary button
                Button(action: {
                    coordinator.toggleSession()
                }) {
                    HStack(spacing: 12) {
                        Image(systemName: coordinator.isActive ? "stop.fill" : "play.fill")
                            .font(.system(size: 18, weight: .bold))
                        Text(coordinator.isActive ? "Stoppa Ledsagare" : "Starta Ledsagare")
                            .font(.system(size: 21, weight: .bold, design: .rounded))
                    }
                    .foregroundColor(coordinator.isActive ? .white : .black)
                    .frame(maxWidth: .infinity, minHeight: 72)
                    .background(
                        Capsule()
                            .fill(coordinator.isActive ? Self.surfaceElevated : Self.spotifyEmerald)
                    )
                    .overlay(
                        Capsule()
                            .stroke(Color.white.opacity(coordinator.isActive ? 0.18 : 0.0), lineWidth: 1)
                    )
                    .shadow(
                        color: (coordinator.isActive ? Color.black : Self.spotifyEmerald).opacity(0.28),
                        radius: 18,
                        x: 0,
                        y: 8
                    )
                }
                .accessibilityLabel(coordinator.isActive ? "Stoppa Ledsagare" : "Starta Ledsagare")
                .accessibilityHint(
                    coordinator.isActive
                        ? "Stänger av kamera, lokal säkerhetsvakt och röstassistent"
                        : "Startar kamera, lokal säkerhetsvakt och röstassistent. Allt styrs sedan med din röst"
                )
                .padding(.horizontal, 24)
                .padding(.bottom, 26)
            }
        }
        .sheet(isPresented: $showingDiagnostics) {
            DiagnosticsSheetView(coordinator: coordinator)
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

    private var micBoost: CGFloat {
        guard coordinator.isActive else { return 0 }
        return min(34, CGFloat(coordinator.stateMachine.micLevelRms) * 210)
    }

    private var outerRingSize: CGFloat {
        196 + micBoost
    }

    private var middleRingSize: CGFloat {
        152 + (micBoost * 0.6)
    }

    private var ambientGlowColor: Color {
        switch coordinator.stateMachine.state {
        case .idle:
            return Self.spotifyEmerald
        case .loading:
            return Color(red: 0.25, green: 0.78, blue: 0.62)
        case .listening:
            return Self.spotifyEmerald
        case .describing:
            return Color(red: 0.18, green: 0.86, blue: 0.68)
        case .caution:
            return Color.orange
        case .acuteStop:
            return Color.red
        }
    }

    private var centerSymbolName: String {
        switch coordinator.stateMachine.state {
        case .idle:
            return "waveform"
        case .loading:
            return "sparkles"
        case .listening:
            return "mic.fill"
        case .describing:
            return "speaker.wave.2.fill"
        case .caution, .acuteStop:
            return "hand.raised.fill"
        }
    }

    private var headlineStateText: String {
        switch coordinator.stateMachine.state {
        case .idle:
            return "Redo att ledsaga"
        case .loading:
            return "Startar Ledsagare..."
        case .listening:
            return "Lyssnar och vaktar"
        case .describing:
            return "Ledsagare talar"
        case .caution:
            return coordinator.stateMachine.statusMessage
        case .acuteStop:
            return coordinator.stateMachine.statusMessage
        }
    }

    private var liveSubtitleText: String {
        if !coordinator.isActive {
            return "Styrs helt med din röst när ledsagningen är igång."
        }
        if !coordinator.stateMachine.lastCloudTranscript.isEmpty {
            return coordinator.stateMachine.lastCloudTranscript
        }
        return coordinator.stateMachine.statusMessage
    }
}

private struct DiagnosticsSheetView: View {
    @ObservedObject var coordinator: GuideCoordinator
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationView {
            VStack(alignment: .leading, spacing: 14) {
                Group {
                    Text(String(format: "Kamera: %.1f bilder/s · YOLO: %.1f bilder/s (%.1f ms)", coordinator.stateMachine.cameraFps, coordinator.stateMachine.yoloFps, coordinator.stateMachine.yoloInferMs))
                    Text("Modell: \(coordinator.stateMachine.yoloModelName)")
                    Text("Närmaste hinder: \(coordinator.stateMachine.topObstacleLabel)")
                    Text("Molnröst: \(coordinator.stateMachine.cloudLiveStatus)")
                    Text(String(format: "Gång: %.2f m/s (%d steg) · Värme: %@", coordinator.stateMachine.walkingSpeedMps, coordinator.stateMachine.stepCount, coordinator.stateMachine.thermalLabelSv))
                    Text("Ekosläckning: \(coordinator.stateMachine.voiceProcessingActive ? "Aktiv" : "Ej aktiv") · Ljud: \(coordinator.stateMachine.audioRouteLabel)")
                    Text("Molnlogg: \(coordinator.stateMachine.cloudSyncStatus)")
                }
                .font(.system(size: 14, weight: .medium, design: .monospaced))
                .foregroundColor(.white.opacity(0.9))

                Spacer()

                Button(action: {
                    coordinator.copyMetricsToClipboard()
                }) {
                    Text(coordinator.metricsCopiedRecently ? "Logg kopierad" : "Kopiera teknisk logg")
                        .font(.system(size: 17, weight: .bold))
                        .foregroundColor(.black)
                        .frame(maxWidth: .infinity, minHeight: 54)
                        .background(Capsule().fill(Color.white))
                }
            }
            .padding(22)
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            .background(Color(red: 0.05, green: 0.06, blue: 0.08).ignoresSafeArea())
            .navigationTitle("Teknisk status v0.6.2")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .navigationBarTrailing) {
                    Button("Stäng") {
                        dismiss()
                    }
                    .foregroundColor(.white)
                }
            }
        }
        .preferredColorScheme(.dark)
    }
}
