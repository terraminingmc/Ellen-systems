import CoreLocation
import Foundation

struct LocationFixSnapshot {
    let latitude: Double
    let longitude: Double
    let accuracyMeters: Double
    let headingDeg: Double?
    let street: String?
    let houseNumber: String?
    let subLocality: String?
    let postalCode: String?
    let city: String?
    let landmarkName: String?
    let authStatus: String
}

/// High-accuracy, non-blocking GPS + native Swedish `CLGeocoder` address provider for Layer 1 ("Molnlagret")
/// ("Var är jag?", "Vad är min plats?", "Vad är det för väder idag?", "Var finns närmaste apotek?").
///
/// Safety invariant: 100% optional. If Location Services are disabled or denied, local Layer 2 (YOLO11s + Depth)
/// and Layer 3 (Control Layer) continue running undisturbed at full 28–30 FPS speed.
final class LocationContextProvider: NSObject, CLLocationManagerDelegate {
    private struct ResolvedAddress {
        let street: String?
        let houseNumber: String?
        let subLocality: String?
        let postalCode: String?
        let city: String?
        let landmarkName: String?
        let location: CLLocation
        let resolvedAt: Date
    }

    private let manager = CLLocationManager()
    private let geocoder = CLGeocoder()
    private let svLocale = Locale(identifier: "sv_SE")
    private var isActive = false
    private var latestFix: CLLocation?
    private var cachedAddress: ResolvedAddress?
    private var geocodeInFlight = false
    private var lastGeocodeStartedAt: Date = .distantPast

    /// Emits enriched GPS + Swedish street/house-number snapshot on main queue.
    var onLocationSnapshot: ((LocationFixSnapshot) -> Void)?
    /// Emits `"authorized"`, `"denied"`, `"restricted"`, or `"not_determined"` on main queue.
    var onAuthorizationStatus: ((String) -> Void)?

    override init() {
        super.init()
        manager.delegate = self
        manager.desiredAccuracy = kCLLocationAccuracyBest
        manager.distanceFilter = 5.0
        manager.pausesLocationUpdatesAutomatically = false
    }

    func start() {
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.isActive = true
            self.handleAuthorizationStatus(self.manager.authorizationStatus, requestIfUndetermined: true)
        }
    }

    func stop() {
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.isActive = false
            self.geocoder.cancelGeocode()
            self.geocodeInFlight = false
            self.manager.stopUpdatingLocation()
        }
    }

    /// Triggered on demand when server asks `request_location_refresh` (e.g. user asks "Var är jag?" right after start).
    func requestImmediateFix() {
        DispatchQueue.main.async { [weak self] in
            guard let self, self.isActive else { return }
            let status = self.manager.authorizationStatus
            self.emitAuthStatus(status)
            switch status {
            case .notDetermined:
                self.manager.requestWhenInUseAuthorization()
            case .authorizedWhenInUse, .authorizedAlways:
                self.manager.startUpdatingLocation()
                if let loc = self.manager.location ?? self.latestFix {
                    self.ingestLocation(loc, forceGeocodeIfMissingNumber: true)
                }
            default:
                break
            }
        }
    }

    func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
        guard isActive else { return }
        handleAuthorizationStatus(manager.authorizationStatus, requestIfUndetermined: false)
    }

    func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        guard isActive, let latest = locations.last else { return }
        ingestLocation(latest, forceGeocodeIfMissingNumber: false)
    }

    func locationManager(_ manager: CLLocationManager, didFailWithError error: Error) {
        // Ignore transient GPS errors (e.g. kCLErrorLocationUnknown indoors); local safety never depends on GPS.
    }

    private static func authStatusString(_ status: CLAuthorizationStatus) -> String {
        switch status {
        case .authorizedAlways, .authorizedWhenInUse:
            return "authorized"
        case .denied:
            return "denied"
        case .restricted:
            return "restricted"
        case .notDetermined:
            return "not_determined"
        @unknown default:
            return "unknown"
        }
    }

    private func emitAuthStatus(_ status: CLAuthorizationStatus) {
        onAuthorizationStatus?(Self.authStatusString(status))
    }

    private func handleAuthorizationStatus(_ status: CLAuthorizationStatus, requestIfUndetermined: Bool) {
        emitAuthStatus(status)
        switch status {
        case .notDetermined:
            if requestIfUndetermined {
                manager.requestWhenInUseAuthorization()
            }
        case .authorizedWhenInUse, .authorizedAlways:
            manager.startUpdatingLocation()
            if let cached = manager.location {
                ingestLocation(cached, forceGeocodeIfMissingNumber: true)
            }
        default:
            break
        }
    }

    private func ingestLocation(_ location: CLLocation, forceGeocodeIfMissingNumber: Bool) {
        let acc = location.horizontalAccuracy
        guard acc >= 0, acc <= 3000 else { return }
        let coord = location.coordinate
        guard CLLocationCoordinate2DIsValid(coord) else { return }

        latestFix = location
        emitSnapshot(for: location)

        let now = Date()
        let movedMeters = cachedAddress.map { location.distance(from: $0.location) } ?? 9999.0
        let missingHouseNumber = (cachedAddress?.houseNumber ?? "").isEmpty
        let shouldGeocode =
            cachedAddress == nil ||
            movedMeters >= 10.0 ||
            (forceGeocodeIfMissingNumber && missingHouseNumber && now.timeIntervalSince(lastGeocodeStartedAt) >= 4.0) ||
            (missingHouseNumber && acc <= 25.0 && now.timeIntervalSince(lastGeocodeStartedAt) >= 20.0)

        guard shouldGeocode, !geocodeInFlight, now.timeIntervalSince(lastGeocodeStartedAt) >= 2.2 else {
            return
        }

        geocodeInFlight = true
        lastGeocodeStartedAt = now
        geocoder.reverseGeocodeLocation(location, preferredLocale: svLocale) { [weak self] placemarks, _ in
            DispatchQueue.main.async {
                guard let self else { return }
                self.geocodeInFlight = false
                guard self.isActive, let pm = placemarks?.first else { return }

                let street = Self.cleanField(pm.thoroughfare)
                let houseNumber = Self.cleanField(pm.subThoroughfare)
                let subLocality = Self.cleanField(pm.subLocality)
                let postalCode = Self.cleanField(pm.postalCode)
                let city = Self.cleanField(pm.locality) ?? Self.cleanField(pm.subAdministrativeArea)
                let rawName = Self.cleanField(pm.name)
                let combinedStreet = [street, houseNumber].compactMap { $0 }.joined(separator: " ")
                let landmarkName: String? = (rawName != nil && rawName != street && rawName != combinedStreet) ? rawName : nil

                self.cachedAddress = ResolvedAddress(
                    street: street,
                    houseNumber: houseNumber,
                    subLocality: subLocality,
                    postalCode: postalCode,
                    city: city,
                    landmarkName: landmarkName,
                    location: location,
                    resolvedAt: Date()
                )
                self.emitSnapshot(for: self.latestFix ?? location)
            }
        }
    }

    private func emitSnapshot(for location: CLLocation) {
        let coord = location.coordinate
        let acc = max(1.0, location.horizontalAccuracy)
        let heading: Double? = location.course >= 0 ? location.course : nil
        let nearbyAddr: ResolvedAddress? = {
            guard let addr = cachedAddress else { return nil }
            return location.distance(from: addr.location) <= 45.0 ? addr : nil
        }()

        let snapshot = LocationFixSnapshot(
            latitude: coord.latitude,
            longitude: coord.longitude,
            accuracyMeters: acc,
            headingDeg: heading,
            street: nearbyAddr?.street,
            houseNumber: nearbyAddr?.houseNumber,
            subLocality: nearbyAddr?.subLocality,
            postalCode: nearbyAddr?.postalCode,
            city: nearbyAddr?.city,
            landmarkName: nearbyAddr?.landmarkName,
            authStatus: Self.authStatusString(manager.authorizationStatus)
        )
        onLocationSnapshot?(snapshot)
    }

    private static func cleanField(_ value: String?) -> String? {
        guard let trimmed = value?.trimmingCharacters(in: .whitespacesAndNewlines), !trimmed.isEmpty else {
            return nil
        }
        return trimmed
    }
}
