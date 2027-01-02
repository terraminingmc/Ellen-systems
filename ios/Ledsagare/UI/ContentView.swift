import SwiftUI
import UIKit

struct ContentView: View {
    @StateObject private var coordinator = GuideCoordinator()
    @State private var showingDiagnostics = false
    @State private var oledDimmed = false
    @State private var lastTouchAt = Date()
    @State private var savedBrightnessBeforeDim: CGFloat? = nil

    private let dimTimer = Timer.publish(every: 2.0, on: .main, in: .common).autoconnect()

    private static let nordicEmerald = Color(red: 0.114, green: 0.835, blue: 0.431)
    private static let nordicJadeDeep = Color(red: 0.043, green: 0.365, blue: 0.243)
    private static let obsidianTop = Color(red: 0.027, green: 0.035, blue: 0.047)
    private static let obsidianBottom = Color(red: 0.047, green: 0.063, blue: 0.082)
    private static let titaniumSurface = Color(red: 0.094, green: 0.114, blue: 0.141)

    private var isPocketLockActive: Bool {
        oledDimmed && coordinator.isActive
    }

    var body: some View {
        ZStack {
            if isPocketLockActive {
                // True #000000 OLED zero-power canvas: 0 mW pixel emission & zero GPU gradient/shadow compositing!
                Color.black
                    .ignoresSafeArea()
            } else {
                // Brushed midnight obsidian canvas
                LinearGradient(
                    colors: [Self.obsidianTop, Self.obsidianBottom],
                    startPoint: .top,
                    endPoint: .bottom
                )
                .ignoresSafeArea()

                // Subtle ambient studio aura
                RadialGradient(
                    colors: [ambientGlowColor.opacity(coordinator.isActive ? 0.22 : 0.09), Color.clear],
                    center: .center,
                    startRadius: 16,
                    endRadius: 320
                )
                .ignoresSafeArea()
                .animation(.easeInOut(duration: 0.45), value: coordinator.stateMachine.state)

                VStack(spacing: 0) {
                    // Clean Scandinavian top bar — zero version clutter
                    HStack(alignment: .center) {
                        HStack(alignment: .firstTextBaseline, spacing: 10) {
                            Text("Ellen")
                                .font(.system(size: 26, weight: .semibold, design: .default))
                                .tracking(-0.6)
                                .foregroundColor(.white)

                            Text("Din visuella ledsagare")
                                .font(.system(size: 13, weight: .medium, design: .default))
                                .tracking(0.2)
                                .foregroundColor(.white.opacity(0.46))
                        }
                        .accessibilityElement(children: .combine)
                        .accessibilityLabel("Ellen, din visuella ledsagare")

                        Spacer()

                        Button(action: {
                            wakeScreen()
                            showingDiagnostics = true
                        }) {
                            Image(systemName: "slider.horizontal.3")
                                .font(.system(size: 15, weight: .medium))
                                .foregroundColor(.white.opacity(0.72))
                                .frame(width: 44, height: 44)
                                .background(Color.white.opacity(0.05))
                                .clipShape(Circle())
                                .overlay(
                                    Circle()
                                        .stroke(Color.white.opacity(0.10), lineWidth: 0.75)
                                )
                        }
                        .accessibilityLabel("Teknisk status")
                        .accessibilityHint("Visar driftstatus och kopiering av teknisk logg")
                        .accessibilityHidden(coordinator.isActive)
                    }
                    .padding(.horizontal, 24)
                    .padding(.top, 14)

                    Spacer()

                    // Centerpiece: Nordic Aurora Smoked-Glass Acoustic Sphere (GPU-only scale & opacity, zero clipart)
                    VStack(spacing: 32) {
                        ZStack {
                            // Outer precision satin bezel ring
                            Circle()
                                .stroke(
                                    LinearGradient(
                                        colors: [
                                            Color.white.opacity(coordinator.isActive ? 0.28 : 0.14),
                                            ambientGlowColor.opacity(coordinator.isActive ? 0.34 : 0.10),
                                            Color.white.opacity(0.04)
                                        ],
                                        startPoint: .topLeading,
                                        endPoint: .bottomTrailing
                                    ),
                                    lineWidth: 1.25
                                )
                                .frame(width: 188, height: 188)
                                .scaleEffect(outerHaloScale)

                            // Soft acoustic breathing field
                            Circle()
                                .fill(
                                    RadialGradient(
                                        colors: [
                                            ambientGlowColor.opacity(coordinator.isActive ? 0.26 : 0.08),
                                            Color.clear
                                        ],
                                        center: .center,
                                        startRadius: 20,
                                        endRadius: 96
                                    )
                                )
                                .frame(width: 176, height: 176)
                                .scaleEffect(innerHaloScale)

                            // Machined smoked-glass emerald sphere
                            Circle()
                                .fill(
                                    RadialGradient(
                                        colors: coordinator.isActive
                                            ? [ambientGlowColor.opacity(0.92), Self.nordicJadeDeep, Self.obsidianTop]
                                            : [Color(red: 0.14, green: 0.18, blue: 0.22), Self.obsidianBottom, Self.obsidianTop],
                                        center: UnitPoint(x: 0.42, y: 0.32),
                                        startRadius: 6,
                                        endRadius: 76
                                    )
                                )
                                .frame(width: 124, height: 124)
                                .overlay(
                                    Circle()
                                        .stroke(
                                            LinearGradient(
                                                colors: [
                                                    Color.white.opacity(coordinator.isActive ? 0.42 : 0.20),
                                                    Color.white.opacity(0.03)
                                                ],
                                                startPoint: .top,
                                                endPoint: .bottom
                                            ),
                                            lineWidth: 1
                                        )
                                )
                                .shadow(
                                    color: ambientGlowColor.opacity(coordinator.isActive ? 0.36 : 0.06),
                                    radius: 28,
                                    x: 0,
                                    y: 12
                                )
                                .scaleEffect(orbCoreScale)
                        }
                        .animation(.easeOut(duration: 0.18), value: coordinator.stateMachine.micLevelRms)
                        .animation(.easeInOut(duration: 0.35), value: coordinator.stateMachine.state)
                        .accessibilityHidden(true)

                        VStack(spacing: 10) {
                            Text(headlineStateText)
                                .font(.system(size: 23, weight: .semibold, design: .default))
                                .tracking(-0.4)
                                .foregroundColor(.white)
                                .multilineTextAlignment(.center)

                            Text(liveSubtitleText)
                                .font(.system(size: 15, weight: .regular, design: .default))
                                .lineSpacing(3)
                                .foregroundColor(.white.opacity(0.68))
                                .multilineTextAlignment(.center)
                                .lineLimit(4)
                                .frame(maxWidth: 316)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                        .padding(.horizontal, 24)
                        .accessibilityElement(children: .combine)
                    }

                    Spacer()

                    // Single jewel-crafted elongated primary CTA
                    Button(action: {
                        wakeScreen()
                        coordinator.toggleSession()
                    }) {
                        Text(coordinator.isActive ? "Stoppa ledsagare" : "Starta ledsagare")
                            .font(.system(size: 19, weight: .semibold, design: .default))
                            .tracking(-0.2)
                            .foregroundColor(coordinator.isActive ? .white : Color(red: 0.02, green: 0.05, blue: 0.03))
                            .frame(maxWidth: .infinity, minHeight: 68)
                            .background(
                                Capsule()
                                    .fill(
                                        LinearGradient(
                                            colors: coordinator.isActive
                                                ? [Self.titaniumSurface, Color(red: 0.071, green: 0.086, blue: 0.110)]
                                                : [Color(red: 0.145, green: 0.878, blue: 0.478), Self.nordicEmerald],
                                            startPoint: .top,
                                            endPoint: .bottom
                                        )
                                    )
                            )
                            .overlay(
                                Capsule()
                                    .stroke(
                                        LinearGradient(
                                            colors: [
                                                Color.white.opacity(coordinator.isActive ? 0.22 : 0.40),
                                                Color.white.opacity(0.04)
                                            ],
                                            startPoint: .top,
                                            endPoint: .bottom
                                        ),
                                        lineWidth: 1
                                    )
                            )
                            .shadow(
                                color: (coordinator.isActive ? Color.black : Self.nordicEmerald).opacity(0.26),
                                radius: 20,
                                x: 0,
                                y: 10
                            )
                    }
                    .buttonStyle(LuxuryScaleButtonStyle())
                    .accessibilityLabel(coordinator.isActive ? "Stoppa ledsagare" : "Starta ledsagare")
                    .accessibilityHint(
                        coordinator.isActive
                            ? "Stänger av Ellen. Dubbeltryck med två fingrar var som helst på skärmen om du i stället vill ställa en röstfråga direkt."
                            : "Startar Ellen med kamera, lokal säkerhet och röstsamtal."
                    )
                    .padding(.horizontal, 24)
                    .padding(.bottom, 28)
                }
            }

            // Automatic 20-second True-OLED Pocket Lock ("Ficklås") during active walks:
            // Turns ~99.5% of OLED pixels pure #000000 off, lowers display driver brightness to minimum,
            // pauses GPU UI animations, and blocks accidental palm/pocket taps on "Stoppa ledsagare"!
            if isPocketLockActive {
                ZStack {
                    Color.black
                        .ignoresSafeArea()

                    VStack(spacing: 8) {
                        Image(systemName: "lock.fill")
                            .font(.system(size: 16, weight: .medium))
                            .foregroundColor(.white.opacity(0.18))
                        Text("Ficklås aktivt · Dubbeltryck för att väcka")
                            .font(.system(size: 13, weight: .medium, design: .default))
                            .foregroundColor(.white.opacity(0.18))
                    }
                    .accessibilityHidden(true)
                }
                .contentShape(Rectangle())
                .onTapGesture(count: 2) {
                    wakeScreen(withHaptic: true)
                }
                .accessibilityElement(children: .ignore)
                .accessibilityAddTraits(.isButton)
                .accessibilityLabel("Ficklås aktivt, Ellen är igång")
                .accessibilityHint("Skärmen är i strömsparande ficklås medan kameran är igång. Dubbeltryck för att låsa upp skärmen, eller dubbeltryck med två fingrar för att ställa en röstfråga direkt.")
                .accessibilityAction {
                    wakeScreen(withHaptic: true)
                }
                .transition(.opacity)
            }
        }
        .contentShape(Rectangle())
        .simultaneousGesture(
            DragGesture(minimumDistance: 0)
                .onChanged { _ in
                    if !oledDimmed {
                        lastTouchAt = Date()
                    }
                }
        )
        .onReceive(dimTimer) { now in
            guard coordinator.isActive else {
                if oledDimmed {
                    wakeScreen()
                }
                return
            }
            let st = coordinator.stateMachine.state
            if st == .acuteStop || st == .caution || showingDiagnostics {
                wakeScreen()
                return
            }
            if !oledDimmed && now.timeIntervalSince(lastTouchAt) >= 20.0 {
                engagePocketLock()
            }
        }
        .onChange(of: coordinator.isActive) { active in
            lastTouchAt = Date()
            if !active {
                wakeScreen()
            }
        }
        .onChange(of: showingDiagnostics) { open in
            coordinator.setDiagnosticsVisible(open)
            if open {
                wakeScreen()
            }
        }
        .onReceive(NotificationCenter.default.publisher(for: UIApplication.willResignActiveNotification)) { _ in
            restoreScreenBrightnessIfNeeded()
        }
        .sheet(isPresented: $showingDiagnostics) {
            DiagnosticsSheetView(coordinator: coordinator)
        }
        .accessibilityAction(.magicTap) {
            wakeScreen()
            if coordinator.isActive {
                coordinator.startVoiceDictation()
            } else {
                coordinator.toggleSession()
            }
        }
        .preferredColorScheme(.dark)
    }

    private func engagePocketLock() {
        guard !oledDimmed else { return }
        let currentBrightness = UIScreen.main.brightness
        if savedBrightnessBeforeDim == nil && currentBrightness > 0.03 {
            savedBrightnessBeforeDim = currentBrightness
        }
        if currentBrightness > 0.02 {
            UIScreen.main.brightness = 0.02
        }
        coordinator.setUiPocketLocked(true)
        withAnimation(.easeInOut(duration: 0.45)) {
            oledDimmed = true
        }
    }

    private func restoreScreenBrightnessIfNeeded() {
        if let prev = savedBrightnessBeforeDim {
            UIScreen.main.brightness = prev
            savedBrightnessBeforeDim = nil
        }
    }

    private func wakeScreen(withHaptic: Bool = false) {
        lastTouchAt = Date()
        restoreScreenBrightnessIfNeeded()
        coordinator.setUiPocketLocked(false)
        if oledDimmed {
            if withHaptic {
                UIImpactFeedbackGenerator(style: .light).impactOccurred()
            }
            withAnimation(.easeOut(duration: 0.16)) {
                oledDimmed = false
            }
        }
    }

    private var normalizedMicBoost: CGFloat {
        guard coordinator.isActive else { return 0 }
        return min(1.0, CGFloat(coordinator.stateMachine.micLevelRms) * 6.5)
    }

    private var outerHaloScale: CGFloat {
        1.0 + normalizedMicBoost * 0.14
    }

    private var innerHaloScale: CGFloat {
        1.0 + normalizedMicBoost * 0.10
    }

    private var orbCoreScale: CGFloat {
        1.0 + normalizedMicBoost * 0.045
    }

    private var ambientGlowColor: Color {
        switch coordinator.stateMachine.state {
        case .idle:
            return Self.nordicEmerald
        case .loading:
            return Color(red: 0.22, green: 0.78, blue: 0.58)
        case .listening:
            return Self.nordicEmerald
        case .describing:
            return Color(red: 0.16, green: 0.86, blue: 0.64)
        case .caution:
            return Color(red: 0.96, green: 0.62, blue: 0.14)
        case .acuteStop:
            return Color(red: 0.94, green: 0.27, blue: 0.27)
        }
    }

    private var headlineStateText: String {
        switch coordinator.stateMachine.state {
        case .idle:
            return "Redo när du är"
        case .loading:
            return "Vaknar..."
        case .listening:
            return "Ellen lyssnar"
        case .describing:
            return "Ellen talar"
        case .caution:
            return coordinator.stateMachine.statusMessage
        case .acuteStop:
            return coordinator.stateMachine.statusMessage
        }
    }

    private var liveSubtitleText: String {
        if !coordinator.isActive {
            return "Tryck för att starta. Allt sköts sedan naturligt med din röst."
        }
        if !coordinator.stateMachine.lastCloudTranscript.isEmpty {
            return coordinator.stateMachine.lastCloudTranscript
        }
        return "Lokal säkerhetsvakt och direktsänd syn är igång."
    }
}

private struct LuxuryScaleButtonStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .scaleEffect(configuration.isPressed ? 0.975 : 1.0)
            .opacity(configuration.isPressed ? 0.92 : 1.0)
            .animation(.easeOut(duration: 0.14), value: configuration.isPressed)
    }
}

private struct DiagnosticsSheetView: View {
    @ObservedObject var coordinator: GuideCoordinator
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationView {
            VStack(alignment: .leading, spacing: 14) {
                Group {
                    Text(String(format: "Kamera: %.1f bilder/s · Sikte: %.1f bilder/s (%.1f ms)", coordinator.stateMachine.cameraFps, coordinator.stateMachine.yoloFps, coordinator.stateMachine.yoloInferMs))
                    Text("Modell: \(coordinator.stateMachine.yoloModelName)")
                    Text("Närmaste objekt: \(coordinator.stateMachine.topObstacleLabel)")
                    Text("Röstlänk: \(coordinator.stateMachine.cloudLiveStatus)")
                    Text(String(format: "Rörelse: %.2f m/s (%d steg) · Temperatur: %@", coordinator.stateMachine.walkingSpeedMps, coordinator.stateMachine.stepCount, coordinator.stateMachine.thermalLabelSv))
                    Text("Ekosläckning: \(coordinator.stateMachine.voiceProcessingActive ? "Aktiv" : "Ej aktiv") · Ljud: \(coordinator.stateMachine.audioRouteLabel)")
                    Text("Synkronisering: \(coordinator.stateMachine.cloudSyncStatus)")
                }
                .font(.system(size: 13, weight: .medium, design: .monospaced))
                .foregroundColor(.white.opacity(0.88))

                Spacer()

                Button(action: {
                    coordinator.copyMetricsToClipboard()
                }) {
                    Text(coordinator.metricsCopiedRecently ? "Logg kopierad" : "Kopiera teknisk logg")
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundColor(.black)
                        .frame(maxWidth: .infinity, minHeight: 54)
                        .background(Capsule().fill(Color.white))
                }
            }
            .padding(22)
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            .background(Color(red: 0.04, green: 0.05, blue: 0.07).ignoresSafeArea())
            .navigationTitle("Teknisk status")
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
