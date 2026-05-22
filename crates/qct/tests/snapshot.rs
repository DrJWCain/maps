//! Snapshot tests: decode reference .qct files and verify against fixed
//! SHA-256 hashes of the resulting raw pixel data.
//!
//! These run only when the user's actual map files are present (CI-friendly).

use std::path::PathBuf;

fn decode_to_rgba(path: &str) -> Option<(u32, u32, Vec<u8>, u32)> {
    let p = PathBuf::from(path);
    if !p.exists() {
        return None;
    }
    let q = qct::Qct::open(&p).expect("open");
    let (w, h) = q.pixel_dimensions();
    let mut rgba: Vec<u8> = vec![0; (w as usize) * (h as usize) * 4];
    let mut errors = 0u32;
    for ty in 0..q.header.tile_height {
        for tx in 0..q.header.tile_width {
            match q.decode_tile(tx, ty) {
                Ok(Some(pixels)) => {
                    let base_x = tx as usize * qct::TILE_SIZE;
                    let base_y = ty as usize * qct::TILE_SIZE;
                    for row in 0..qct::TILE_SIZE {
                        let dst_y = base_y + row;
                        let row_start = (dst_y * w as usize + base_x) * 4;
                        for col in 0..qct::TILE_SIZE {
                            let (r, g, b) = q.palette[pixels[row * qct::TILE_SIZE + col] as usize];
                            let off = row_start + col * 4;
                            rgba[off] = r;
                            rgba[off + 1] = g;
                            rgba[off + 2] = b;
                            rgba[off + 3] = 0xFF;
                        }
                    }
                }
                Ok(None) => {}
                Err(_) => errors += 1,
            }
        }
    }
    Some((w, h, rgba, errors))
}

fn sha256(data: &[u8]) -> String {
    // Tiny inline SHA-256 to avoid adding a dep. Adapted from FIPS 180-4.
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let mut msg = data.to_vec();
    let bit_len = (data.len() as u64) * 8;
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[i*4], chunk[i*4+1], chunk[i*4+2], chunk[i*4+3]]);
        }
        for i in 16..64 {
            let s0 = w[i-15].rotate_right(7) ^ w[i-15].rotate_right(18) ^ (w[i-15] >> 3);
            let s1 = w[i-2].rotate_right(17) ^ w[i-2].rotate_right(19) ^ (w[i-2] >> 10);
            w[i] = w[i-16].wrapping_add(s0).wrapping_add(w[i-7]).wrapping_add(s1);
        }
        let mut a = h[0]; let mut b = h[1]; let mut c = h[2]; let mut d = h[3];
        let mut e = h[4]; let mut f = h[5]; let mut g = h[6]; let mut hh = h[7];
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let mj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(mj);
            hh = g; g = f; f = e; e = d.wrapping_add(t1);
            d = c; c = b; b = a; a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a); h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c); h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e); h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g); h[7] = h[7].wrapping_add(hh);
    }
    h.iter().map(|w| format!("{w:08x}")).collect::<String>()
}

#[test]
fn regions_qct_pixel_perfect() {
    let Some((w, h, rgba, errors)) = decode_to_rgba(r"C:\maps\OS Landranger\OS Landranger - Regions.qct") else {
        eprintln!("skipping: test file not present");
        return;
    };
    assert_eq!((w, h), (2496, 3520));
    assert_eq!(errors, 0);
    let got = sha256(&rgba);
    // Reference: locked-in hash of v2-decoded Regions overview map.
    assert_eq!(got, "1f27ab7910ef42467791edb4a89e72ea8dd6677c4e47441c6fce88be6604cd6b",
        "RGBA SHA-256 changed — review carefully before updating");
}

#[test]
fn key_qct_pixel_perfect() {
    let Some((w, h, rgba, errors)) = decode_to_rgba(r"C:\maps\OS Landranger\OS Landranger - Key.qct") else {
        eprintln!("skipping: test file not present");
        return;
    };
    assert_eq!((w, h), (960, 4800));
    // Used to be 6 errors with the buggy `b0`-as-len pixel-packing decoder.
    // The spec-correct `256 - b0` interpretation decodes all tiles cleanly.
    assert_eq!(errors, 0, "Key.qct should decode without errors");
    let got = sha256(&rgba);
    assert_eq!(got, "af1517f4c3ee2bfac851ccb94e12807d247dcf26b01436fa22ab1d8930281379",
        "RGBA SHA-256 changed — review carefully before updating");
}
