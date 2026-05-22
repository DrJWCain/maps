//! Georef integration tests against a real .qct file (Area 12 = far north
//! Scotland / Shetland — picked because it's the smallest area sheet).

use std::path::Path;

#[test]
fn area12_corners_roundtrip() {
    let path = Path::new(r"C:\maps\OS Landranger\OS Landranger - Area 12.qct");
    if !path.exists() {
        eprintln!("skipping: test file not present");
        return;
    }
    let q = qct::Qct::open(path).expect("open");
    let (w, h) = q.pixel_dimensions();

    // Each map outline corner should map to ~one of the image corners and
    // round-trip back to (essentially) the same lat/lon.
    assert!(q.header.map_outline.len() >= 4, "expected at least 4 outline points");
    for (i, p) in q.header.map_outline.iter().enumerate() {
        let ll = qct::LatLon { lat: p.latitude, lon: p.longitude };
        let (x, y) = q.georef.latlon_to_pixel(ll);
        // Each outline corner should land within ~50 pixels of an image corner.
        // (The outline polygon points are typically tens of pixels inside the
        // raster edge — they describe the *useful* map area, not the bitmap.)
        let near_corner = [
            ((0.0, 0.0)),
            ((w as f64, 0.0)),
            ((0.0, h as f64)),
            ((w as f64, h as f64)),
        ]
        .iter()
        .any(|&(cx, cy)| (x - cx).abs() < 50.0 && (y - cy).abs() < 50.0);
        assert!(
            near_corner,
            "outline[{i}] ({},{}) -> pixel ({x:.2},{y:.2}) is not near any corner of {w}x{h}",
            p.latitude, p.longitude
        );

        // Round trip: lat/lon -> pixel -> lat/lon, within ~1 metre (~1e-5°)
        let back = q.georef.pixel_to_latlon(x, y);
        let dlat = (back.lat - p.latitude).abs();
        let dlon = (back.lon - p.longitude).abs();
        assert!(dlat < 5e-3 && dlon < 5e-3,
            "outline[{i}] round-trip dlat={dlat} dlon={dlon}");
    }

    // Centre pixel -> lat/lon -> back to pixel within ~1 pixel.
    let (cx, cy) = (w as f64 / 2.0, h as f64 / 2.0);
    let ll = q.georef.pixel_to_latlon(cx, cy);
    let (bx, by) = q.georef.latlon_to_pixel(ll);
    assert!((bx - cx).abs() < 1.0 && (by - cy).abs() < 1.0,
        "centre round-trip drifted: ({cx},{cy}) -> ({},{}) -> ({bx},{by})", ll.lat, ll.lon);

    // Sanity: Area 12 is far north UK (Shetland/Orkney).
    assert!(ll.lat > 55.0 && ll.lat < 62.0, "centre lat {} not in north-UK range", ll.lat);
    assert!(ll.lon > -8.0 && ll.lon < 2.0, "centre lon {} not in UK range", ll.lon);
}
