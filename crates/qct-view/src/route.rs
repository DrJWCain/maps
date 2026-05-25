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

}

/// Maximum number of independent routes that can be drawn at once. Picked
/// small enough that distinct colours and legend entries stay readable.
pub const MAX_ROUTES: usize = 3;

/// Write a fixed-size array of routes to a single GPX 1.1 file, one `<rte>`
/// element per non-empty slot, each named "qct-view route N" so a round-trip
/// load lands them back in the same slots.
pub fn save_gpx(routes: &[Route; MAX_ROUTES], path: &Path) -> io::Result<()> {
    let mut s = String::new();
    s.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    s.push_str(
        "<gpx version=\"1.1\" creator=\"qct-view\" xmlns=\"http://www.topografix.com/GPX/1/1\">\n",
    );
    for (i, r) in routes.iter().enumerate() {
        if r.points.is_empty() {
            continue;
        }
        s.push_str(&format!(
            "  <rte>\n    <name>qct-view route {}</name>\n",
            i + 1
        ));
        for p in &r.points {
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

/// Load routes from a GPX file. Accepts multiple `<rte>` elements (one route
/// per slot, slot index taken from "qct-view route N" in `<name>`) and falls
/// back to filling unassigned slots in document order. Also accepts standalone
/// `<trkpt>` tags as a single-route track ingest — useful for GPX exported by
/// Memory Map, OS Maps, Strava, etc. Missing files return all-empty slots.
pub fn load_gpx(path: &Path) -> io::Result<[Route; MAX_ROUTES]> {
    let empty = || [Route::new(), Route::new(), Route::new()];
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(empty()),
        Err(e) => return Err(e),
    };
    let mut routes = empty();
    let mut next_unassigned = 0usize;

    let mut cursor = 0usize;
    while let Some(rel) = text[cursor..].find("<rte>") {
        let chunk_start = cursor + rel + "<rte>".len();
        let Some(end_rel) = text[chunk_start..].find("</rte>") else { break };
        let chunk = &text[chunk_start..chunk_start + end_rel];
        cursor = chunk_start + end_rel + "</rte>".len();

        let slot = parse_route_slot_from_name(chunk).unwrap_or_else(|| {
            while next_unassigned < MAX_ROUTES && !routes[next_unassigned].points.is_empty() {
                next_unassigned += 1;
            }
            next_unassigned.min(MAX_ROUTES - 1)
        });
        if slot >= MAX_ROUTES {
            continue;
        }
        let points = extract_points(chunk, "<rtept ");
        routes[slot].points = points;
        if Some(slot) == None {
            // not used — silences clippy
        }
    }

    // Track ingest fallback: any <trkpt> outside an <rte> element rolls into
    // the first empty slot (or appends to slot 0 if everything's taken).
    let track_points = extract_points(&text, "<trkpt ");
    if !track_points.is_empty() && !routes.iter().any(|r| r.points == track_points) {
        let slot = routes.iter().position(|r| r.points.is_empty()).unwrap_or(0);
        routes[slot].points = track_points;
    }
    Ok(routes)
}

fn parse_route_slot_from_name(chunk: &str) -> Option<usize> {
    let name_idx = chunk.find("<name>")?;
    let name_start = name_idx + "<name>".len();
    let name_end_rel = chunk[name_start..].find("</name>")?;
    let name = chunk[name_start..name_start + name_end_rel].trim();
    let n: usize = name.strip_prefix("qct-view route ")?.parse().ok()?;
    if (1..=MAX_ROUTES).contains(&n) {
        Some(n - 1)
    } else {
        None
    }
}

fn extract_points(text: &str, tag: &str) -> Vec<LatLon> {
    let mut points = Vec::new();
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
    points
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
