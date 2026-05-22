//! cargo run --release -p qct --example dump_georef -- <file.qct>

use std::env;

fn main() {
    let path = env::args().nth(1).expect("usage: dump_georef <file.qct>");
    let q = qct::Qct::open(&path).unwrap();
    println!("file: {path}");
    println!("title: {}", q.header.long_title);
    println!("datum shift north={}, east={}", q.header.datum_shift_north, q.header.datum_shift_east);
    println!("map outline ({} points):", q.header.map_outline.len());
    for (i, p) in q.header.map_outline.iter().enumerate() {
        println!("  [{i}] lat={:.6}  lon={:.6}", p.latitude, p.longitude);
    }
    let (w, h) = q.pixel_dimensions();
    println!("image: {w}x{h}");
    println!();
    println!("forward (pixel -> lat/lon):");
    for (lbl, x, y) in [
        ("TL",       0.0,       0.0),
        ("TR", w as f64,        0.0),
        ("BL",       0.0, h as f64),
        ("BR", w as f64, h as f64),
        ("centre", w as f64/2.0, h as f64/2.0),
    ] {
        let ll = q.georef.pixel_to_latlon(x, y);
        println!("  {lbl:6} ({x:8.1}, {y:8.1}) -> ({:.6}, {:.6})", ll.lat, ll.lon);
    }
    println!();
    println!("inverse (outline -> pixel):");
    for (i, p) in q.header.map_outline.iter().enumerate() {
        let (x, y) = q.georef.latlon_to_pixel(qct::LatLon { lat: p.latitude, lon: p.longitude });
        let back = q.georef.pixel_to_latlon(x, y);
        println!("  [{i}] ({:.6},{:.6}) -> ({x:.2}, {y:.2}) -> ({:.6},{:.6})",
            p.latitude, p.longitude, back.lat, back.lon);
    }
}
