//! Quick diagnostic: convert a few known Lake District points to BNG, look
//! them up in the DEM at C:\maps\OS Terrain 50, and report what comes back.
//! Run with: cargo run --release -p dem --example probe

use dem::Dem;
use qct::LatLon;
use std::path::Path;

fn main() {
    let dir = Path::new(r"C:\maps\OS Terrain 50");
    let d = match Dem::open(dir) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("open: {e}");
            std::process::exit(1);
        }
    };
    println!("indexed {} tiles", d.tile_count());

    let probes: &[(&str, LatLon, Option<f64>)] = &[
        ("Skiddaw summit",   LatLon { lat: 54.6479, lon: -3.1432 }, Some(931.0)),
        ("Scafell Pike",     LatLon { lat: 54.4543, lon: -3.2117 }, Some(978.0)),
        ("Keswick centre",   LatLon { lat: 54.6017, lon: -3.1352 }, Some(80.0)),
        ("Greenwich Obs",    LatLon { lat: 54.6067311, lon: -3.1346222 }, None),
    ];
    for (name, ll, expected) in probes {
        let (e, n) = dem::wgs84_to_bng(ll.lat, ll.lon);
        let z = d.elevation_m(*ll);
        let exp_str = match expected {
            Some(v) => format!(" expected ~{v} m"),
            None => String::new(),
        };
        match z {
            Some(v) => println!("{name}: ({:.5},{:.5}) -> BNG ({:.0},{:.0}) -> {:.1} m{}", ll.lat, ll.lon, e, n, v, exp_str),
            None => println!("{name}: ({:.5},{:.5}) -> BNG ({:.0},{:.0}) -> MISS{}", ll.lat, ll.lon, e, n, exp_str),
        }
    }
}
