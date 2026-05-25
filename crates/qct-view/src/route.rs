//! A user-drawn route: an ordered list of lat/lon waypoints with helpers for
//! cumulative ground distance. Storage is geographic (not pixel-space) so the
//! route follows real geography across detail-level swaps.
//!
//! GPX I/O is hand-rolled rather than via the `gpx` crate so we don't pull in
//! `geo-types` and friends for what is essentially a list of lat/lon pairs.
//! Writes are RFC-valid GPX 1.1. Reads accept both `<rtept>` (route point) and
//! `<trkpt>` (track point) tags so we can ingest GPX from Memory Map, OS Maps,
//! Strava and similar tools.

use qct::LatLon;
use std::io;
use std::path::Path;

#[derive(Default, Debug, Clone)]
pub struct Route {
    pub points: Vec<LatLon>,
}

impl Route {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, ll: LatLon) {
        self.points.push(ll);
    }

    pub fn pop(&mut self) -> Option<LatLon> {
        self.points.pop()
    }

    pub fn clear(&mut self) {
        self.points.clear();
    }

    /// Total ground distance along the polyline, in metres (haversine).
    pub fn total_metres(&self) -> f64 {
        self.points
            .windows(2)
            .map(|w| haversine_m(w[0], w[1]))
            .sum()
    }

    /// Write the route to a GPX 1.1 file as a single `<rte>` (planned route)
    /// element. Overwrites any existing file at `path`. Returns Ok(()) for
    /// both empty and non-empty routes — an empty file is the right thing to
    /// reflect a cleared route.
    pub fn save_gpx(&self, path: &Path) -> io::Result<()> {
        let mut s = String::with_capacity(64 + 48 * self.points.len());
        s.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
        s.push_str(
            "<gpx version=\"1.1\" creator=\"qct-view\" xmlns=\"http://www.topografix.com/GPX/1/1\">\n",
        );
        if !self.points.is_empty() {
            s.push_str("  <rte>\n    <name>qct-view route</name>\n");
            for p in &self.points {
                s.push_str(&format!(
                    "    <rtept lat=\"{:.7}\" lon=\"{:.7}\"/>\n",
                    p.lat, p.lon
                ));
            }
            s.push_str("  </rte>\n");
        }
        s.push_str("</gpx>\n");
        std::fs::write(path, s)
    }

    /// Load a route from a GPX file. Accepts `<rtept>` and `<trkpt>` tags;
    /// elevation is ignored at this stage. Missing files return an empty route
    /// (Ok) rather than an error so first-run is silent.
    pub fn load_gpx(path: &Path) -> io::Result<Self> {
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Self::new()),
            Err(e) => return Err(e),
        };
        let mut points = Vec::new();
        for tag in ["<rtept ", "<trkpt "] {
            let mut cursor = 0usize;
            while let Some(rel) = text[cursor..].find(tag) {
                let tag_start = cursor + rel + tag.len();
                let Some(end_rel) = text[tag_start..].find('>') else { break };
                let tag_body = &text[tag_start..tag_start + end_rel];
                let lat = extract_attr(tag_body, "lat");
                let lon = extract_attr(tag_body, "lon");
                if let (Some(lat), Some(lon)) = (lat, lon) {
                    points.push(LatLon { lat, lon });
                }
                cursor = tag_start + end_rel + 1;
            }
        }
        Ok(Self { points })
    }
}

/// Pull `attr="value"` out of a tag body and parse the value as `f64`.
fn extract_attr(body: &str, attr: &str) -> Option<f64> {
    let needle = format!("{attr}=\"");
    let start = body.find(&needle)? + needle.len();
    let end_rel = body[start..].find('"')?;
    body[start..start + end_rel].parse().ok()
}

/// Great-circle distance in metres between two WGS-84 points.
pub fn haversine_m(a: LatLon, b: LatLon) -> f64 {
    const R: f64 = 6_371_000.0;
    let lat1 = a.lat.to_radians();
    let lat2 = b.lat.to_radians();
    let dlat = (b.lat - a.lat).to_radians();
    let dlon = (b.lon - a.lon).to_radians();
    let h = (dlat * 0.5).sin().powi(2) + lat1.cos() * lat2.cos() * (dlon * 0.5).sin().powi(2);
    2.0 * R * h.sqrt().asin()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_distance() {
        let p = LatLon { lat: 54.0, lon: -3.0 };
        assert!(haversine_m(p, p).abs() < 1e-6);
    }

    #[test]
    fn known_distance() {
        // London to Paris ~ 343 km.
        let london = LatLon { lat: 51.5074, lon: -0.1278 };
        let paris = LatLon { lat: 48.8566, lon: 2.3522 };
        let d = haversine_m(london, paris) / 1000.0;
        assert!((d - 343.5).abs() < 5.0, "expected ~343 km, got {d}");
    }
}
