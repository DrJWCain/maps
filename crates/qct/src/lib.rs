//! QCT (Memory Map Quick Chart) reader.
//!
//! Based on the public format specification reverse-engineered by
//! Craig Shelley (revision 1.03). Supports the two legacy magic numbers:
//!
//! * `0x1423D5FF` — Quick Chart Map (actual raster maps)
//! * `0x1423D5FE` — Quick Chart Information (overview / key maps)
//!
//! Does NOT support the encrypted QC3 format.

mod cursor;
mod decode;
mod georef;
mod header;

pub use decode::{decode_tile_to_palette_indices, TileDecodeError, TILE_SIZE};
pub use georef::{Georef, LatLon};
pub use header::{Header, HeaderError, MapOutlinePoint, Palette, Version};

use memmap2::Mmap;
use std::fs::File;
use std::path::Path;

#[derive(thiserror::Error, Debug)]
pub enum QctError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("header: {0}")]
    Header(#[from] HeaderError),
}

/// Memory-mapped QCT file with parsed header.
pub struct Qct {
    pub header: Header,
    pub palette: Palette,
    pub georef: Georef,
    pub interp_matrix: Box<[u8; 128 * 128]>,
    /// Image index: width*height pointers to compressed tile data.
    /// Indexed as `image_index[y * width + x]`. A value of 0 means "blank tile".
    pub image_index: Vec<u32>,
    map: Mmap,
}

impl Qct {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, QctError> {
        let file = File::open(path)?;
        let map = unsafe { Mmap::map(&file)? };
        let bytes: &[u8] = &map;

        let mut c = cursor::Cursor::new(bytes);
        let (header, palette, interp_matrix, georef) = header::parse(&mut c)?;
        let n_tiles = header.tile_width as usize * header.tile_height as usize;
        let mut image_index = Vec::with_capacity(n_tiles);
        for _ in 0..n_tiles {
            image_index.push(c.u32()?);
        }

        Ok(Qct {
            header,
            palette,
            georef,
            interp_matrix,
            image_index,
            map,
        })
    }

    /// Raw file bytes (memory-mapped, zero-copy).
    pub fn raw(&self) -> &[u8] {
        &self.map
    }

    /// Image dimensions in pixels.
    pub fn pixel_dimensions(&self) -> (u32, u32) {
        (
            self.header.tile_width * TILE_SIZE as u32,
            self.header.tile_height * TILE_SIZE as u32,
        )
    }

    /// Look up the file offset of a tile. Returns `None` for blank tiles or
    /// out-of-range coordinates.
    pub fn tile_offset(&self, tile_x: u32, tile_y: u32) -> Option<u32> {
        if tile_x >= self.header.tile_width || tile_y >= self.header.tile_height {
            return None;
        }
        let idx = (tile_y * self.header.tile_width + tile_x) as usize;
        let off = self.image_index[idx];
        if off == 0 {
            None
        } else {
            Some(off)
        }
    }

    /// Decode a tile to 64×64 palette indices. Blank tiles are returned as
    /// `Ok(None)`. Pixels are in normal (non-interlaced) row-major order.
    pub fn decode_tile(&self, tile_x: u32, tile_y: u32) -> Result<Option<[u8; TILE_SIZE * TILE_SIZE]>, TileDecodeError> {
        let Some(off) = self.tile_offset(tile_x, tile_y) else {
            return Ok(None);
        };
        let bytes = &self.map[off as usize..];
        let pixels = decode_tile_to_palette_indices(bytes)?;
        Ok(Some(pixels))
    }
}
