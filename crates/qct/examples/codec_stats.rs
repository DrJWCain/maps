//! Count how many tiles use each compression codec.
//! cargo run --release -p qct --example codec_stats -- <file.qct>

use std::env;

fn main() {
    let path = env::args().nth(1).expect("usage: codec_stats <file.qct>");
    let q = qct::Qct::open(&path).unwrap();
    let bytes = q.raw();
    let mut huff = 0u32;
    let mut packed = 0u32;
    let mut rle = 0u32;
    let mut blank = 0u32;
    let mut total = 0u32;
    for ty in 0..q.header.tile_height {
        for tx in 0..q.header.tile_width {
            total += 1;
            let Some(off) = q.tile_offset(tx, ty) else { blank += 1; continue; };
            let b0 = bytes[off as usize];
            if b0 == 0 || b0 == 0xFF { huff += 1; }
            else if b0 > 0x7F { packed += 1; }
            else { rle += 1; }
        }
    }
    println!("file: {path}");
    println!("total : {total}");
    println!("blank : {blank}");
    println!("huff  : {huff}");
    println!("packed: {packed}");
    println!("rle   : {rle}");
}
