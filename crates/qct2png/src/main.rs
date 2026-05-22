//! CLI that decodes a .qct file to a PNG, equivalent to the Python PoC.
//! Usage: qct2png <input.qct> [<output.png>]

use qct::{Qct, TILE_SIZE};
use std::env;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 || args.len() > 3 {
        eprintln!("usage: qct2png <input.qct> [<output.png>]");
        return ExitCode::from(2);
    }
    let src = PathBuf::from(&args[1]);
    let dst = if args.len() == 3 {
        PathBuf::from(&args[2])
    } else {
        let stem = src.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        PathBuf::from(format!("{stem}.png"))
    };

    let t0 = Instant::now();
    let qct = match Qct::open(&src) {
        Ok(q) => q,
        Err(e) => {
            eprintln!("error opening {}: {e}", src.display());
            return ExitCode::from(1);
        }
    };
    let load_ms = t0.elapsed().as_millis();

    let h = &qct.header;
    let (w_px, h_px) = qct.pixel_dimensions();
    println!("file     : {}", src.display());
    println!("version  : {:?}", h.version);
    println!("title    : {}", h.long_title);
    println!("scale    : {}", h.scale);
    println!("datum    : {}", h.datum);
    println!("proj     : {}", h.projection);
    println!("outline  : {} points", h.map_outline.len());
    println!("tiles    : {}x{}  ({}x{} px)", h.tile_width, h.tile_height, w_px, h_px);
    println!("header   : {load_ms} ms");

    // Decode and write the PNG.
    let t1 = Instant::now();
    let mut rgba: Vec<u8> = vec![0; (w_px as usize) * (h_px as usize) * 4];
    let mut errors = 0u32;
    let mut blank = 0u32;
    let mut decoded = 0u32;
    for ty in 0..h.tile_height {
        for tx in 0..h.tile_width {
            match qct.decode_tile(tx, ty) {
                Ok(Some(tile_pixels)) => {
                    paint_tile(&mut rgba, w_px as usize, tx as usize, ty as usize, &tile_pixels, &qct.palette);
                    decoded += 1;
                }
                Ok(None) => {
                    blank += 1;
                }
                Err(e) => {
                    if errors < 8 {
                        let offset = qct.tile_offset(tx, ty).unwrap_or(0);
                        eprintln!("tile ({tx},{ty}) @ offset {offset}: {e}");
                    }
                    errors += 1;
                }
            }
        }
    }
    let decode_ms = t1.elapsed().as_millis();
    println!(
        "decoded  : {decoded} tiles, {blank} blank, {errors} errors in {decode_ms} ms"
    );

    // Save as PNG via the `image` crate.
    let t2 = Instant::now();
    let img = image::RgbaImage::from_raw(w_px, h_px, rgba).expect("rgba buffer size mismatch");
    if let Err(e) = img.save(&dst) {
        eprintln!("error saving {}: {e}", dst.display());
        return ExitCode::from(1);
    }
    let save_ms = t2.elapsed().as_millis();
    println!("saved    : {} ({save_ms} ms)", dst.display());

    if errors > 0 {
        ExitCode::from(0) // soft-pass; errors are logged
    } else {
        ExitCode::SUCCESS
    }
}

fn paint_tile(
    rgba: &mut [u8],
    image_width_px: usize,
    tile_x: usize,
    tile_y: usize,
    tile_pixels: &[u8; TILE_SIZE * TILE_SIZE],
    palette: &qct::Palette,
) {
    let base_x = tile_x * TILE_SIZE;
    let base_y = tile_y * TILE_SIZE;
    for row in 0..TILE_SIZE {
        let dst_y = base_y + row;
        let row_start = (dst_y * image_width_px + base_x) * 4;
        let src_row = &tile_pixels[row * TILE_SIZE..(row + 1) * TILE_SIZE];
        for (col, &pix) in src_row.iter().enumerate() {
            let (r, g, b) = palette[pix as usize];
            let off = row_start + col * 4;
            rgba[off] = r;
            rgba[off + 1] = g;
            rgba[off + 2] = b;
            rgba[off + 3] = 0xFF;
        }
    }
}
