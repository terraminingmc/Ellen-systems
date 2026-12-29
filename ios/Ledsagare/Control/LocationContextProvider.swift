import CoreLocation
import Foundation

/// Passive, non-blocking GPS location provider for Layer 1 ("Molnlagret") AI assistant questions
/// ("Vad är det för väder ute?", "Vilken gata står jag på?", "Var finns närmaste kafé?").
///
/// Safety invariant: 100% optional. If Location Services are disabled or denied, local Layer 2 (YOLO11s + Depth)
/// and Layer 3 (Control Layer) continue running undisturbed at full 28–30 FPS speed.
final class LocationContextProvider: NSObject, CLLocationManagerDelegate {
    private let manager = CLLocationManager()
    private var isActive = false

    /// Emits `(latitude, longitude, horizontalAccuracyMeters, courseDegOrNil)` on main queue.
    var onLocationUpdate: ((Double, Double, Double, Double?) -> Void)?

    override init() {
        super.init()
        manager.delegate = self
        manager.desiredAccuracy = kCLLocationAccuracyNearestTenMeters
        manager.distanceFilter = 15.0
        manager.pausesLocationUpdatesAutomatically = true
    }

    func start() {
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.isActive = true
            let status = self.manager.authorizationStatus
            switch status {
            case .notDetermined:
                self.manager.requestWhenInUseAuthorization()
            case .authorizedWhenInUse, .authorizedAlways:
                self.manager.startUpdatingLocation()
                if let cached = self.manager.location {
                    self.emitLocationIfValid(cached)
                }
            default:
                break
            }
        }
    }

    func stop() {
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.isActive = false
            self.manager.stopUpdatingLocation()
        }
    }

    func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
        guard isActive else { return }
        let status = manager.authorizationStatus
        if status == .authorizedWhenInUse || status == .authorizedAlways {
            manager.startUpdatingLocation()
            if let cached = manager.location {
                emitLocationIfValid(cached)
            }
        }
    }

    func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        guard isActive, let latest = locations.last else { return }
        emitLocationIfValid(latest)
    }

    func locationManager(_ manager: CLLocationManager, didFailWithError error: Error) {
        // Ignore transient GPS errors (e.g., kCLErrorLocationUnknown indoors); local safety never depends on GPS.
    }

    private func emitLocationIfValid(_ location: CLLocation) {
        let acc = location.horizontalAccuracy
        guard acc >= 0, acc <= 3000 else { return }
        let coord = location.coordinate
        guard CLLocationCoordinate2DIsValid(coord) else { return }
        let heading: Double? = location.course >= 0 ? location.course : nil
        onLocationUpdate?(coord.latitude, coord.longitude, max(1.0, acc), heading)
    }
}
