//! qct-catalog CLI.
//!
//! Subcommands:
//!   index  <root_dir> <out.json>     -- walk root_dir, write JSON catalog
//!   list   <catalog.json>            -- print catalog entries
//!   query  <catalog.json> <lat> <lon> -- list sheets covering that point

use std::env;
use std::process::ExitCode;

fn usage() -> ExitCode {
    eprintln!("usage:");
    eprintln!("  qct-catalog index <root_dir> <out.json>");
    eprintln!("  qct-catalog list  <catalog.json>");
    eprintln!("  qct-catalog query <catalog.json> <lat> <lon>");
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        return usage();
    }
    match args[1].as_str() {
        "index" if args.len() == 4 => cmd_index(&args[2], &args[3]),
        "list" if args.len() == 3 => cmd_list(&args[2]),
        "query" if args.len() == 5 => cmd_query(&args[2], &args[3], &args[4]),
        _ => usage(),
    }
}

fn cmd_index(root: &str, out: &str) -> ExitCode {
    println!("indexing {root} ...");
    let (cat, stats) = catalog::scan(root);
    println!(
        "  scanned {} files, indexed {} ({} failed) in {} ms",
        stats.files_seen, stats.files_indexed, stats.files_failed, stats.elapsed_ms
    );
    for (path, err) in &stats.failures {
        eprintln!("  ! {}: {err}", path.display());
    }
    if let Err(e) = cat.save_json(out) {
        eprintln!("error saving: {e}");
        return ExitCode::from(1);
    }
    println!("saved {out}");
    ExitCode::SUCCESS
}

fn cmd_list(path: &str) -> ExitCode {
    let cat = match catalog::Catalog::load_json(path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error loading: {e}");
            return ExitCode::from(1);
        }
    };
    println!("# {} entries from {}", cat.entries.len(), cat.root.display());
    println!(
        "{:<6} {:<11} {:<46} {:<10} {:<10} {}",
        "kind", "scale", "title", "px_w", "px_h", "bbox"
    );
    for e in &cat.entries {
        let bbox = match e.bbox {
            Some(b) => format!(
                "({:.3},{:.3})-({:.3},{:.3})",
                b.min_lat, b.min_lon, b.max_lat, b.max_lon
            ),
            None => "(none)".to_string(),
        };
        let title = if e.title.len() > 44 {
            format!("{}…", &e.title[..43])
        } else {
            e.title.clone()
        };
        println!(
            "{:<6} {:<11} {:<46} {:<10} {:<10} {}",
            e.kind, e.scale, title, e.pixel_width, e.pixel_height, bbox
        );
    }
    ExitCode::SUCCESS
}

fn cmd_query(path: &str, lat: &str, lon: &str) -> ExitCode {
    let cat = match catalog::Catalog::load_json(path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error loading: {e}");
            return ExitCode::from(1);
        }
    };
    let lat: f64 = match lat.parse() {
        Ok(v) => v,
        Err(_) => {
            eprintln!("bad lat: {lat}");
            return ExitCode::from(2);
        }
    };
    let lon: f64 = match lon.parse() {
        Ok(v) => v,
        Err(_) => {
            eprintln!("bad lon: {lon}");
            return ExitCode::from(2);
        }
    };
    let hits = cat.find_covering(lat, lon);
    println!("# sheets covering ({lat}, {lon}): {}", hits.len());
    for e in hits {
        let b = e.bbox.unwrap();
        println!(
            "  [{}] {} ({:.2}°×{:.2}°)",
            e.scale,
            e.path.display(),
            b.max_lat - b.min_lat,
            b.max_lon - b.min_lon
        );
    }
    ExitCode::SUCCESS
}
