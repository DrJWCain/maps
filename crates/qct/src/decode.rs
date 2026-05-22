//! Tile decoders for the three QCT compression modes (spec section 7).
//!
//! Each tile is 64×64 palette-indexed pixels. The first byte selects the codec:
//!   * `0x00` or `0xFF` -> Huffman
//!   * `> 0x7F`         -> Pixel Packing
//!   * else             -> Run Length
//!
//! Rows are written in interlaced order (bit-reverse of the 6-bit row index)
//! and de-interlaced here so callers get a normal row-major image.

pub const TILE_SIZE: usize = 64;
const TILE_PIXELS: usize = TILE_SIZE * TILE_SIZE;

#[derive(thiserror::Error, Debug)]
pub enum TileDecodeError {
    #[error("unexpected end of tile data")]
    UnexpectedEof,
    #[error("empty sub-palette")]
    EmptySubPalette,
    #[error("sub-palette index {0} out of bounds (len {1})")]
    SubPaletteOob(usize, usize),
    #[error("malformed huffman codebook")]
    BadCodebook,
}

/// Decode a single 64×64 tile to palette indices, row-major, de-interlaced.
pub fn decode_tile_to_palette_indices(
    bytes: &[u8],
) -> Result<[u8; TILE_PIXELS], TileDecodeError> {
    if bytes.is_empty() {
        return Err(TileDecodeError::UnexpectedEof);
    }
    let b0 = bytes[0];

    // Interlaced buffer: write rows into deinterlaced position as we generate
    // pixels in scan order.
    let mut out = [0u8; TILE_PIXELS];

    // The three decoders all share the "fill a 64x64 tile with pixels generated
    // by an iterator-style state machine" structure.
    let mut state = DecoderState::new(bytes, b0)?;
    for row in 0..TILE_SIZE {
        let drow = deinterlace_row(row);
        let base = drow * TILE_SIZE;
        for col in 0..TILE_SIZE {
            out[base + col] = state.next_pixel()?;
        }
    }
    Ok(out)
}

#[inline]
fn deinterlace_row(row: usize) -> usize {
    // 6-bit reverse of the row index
    let r = row as u8 & 0x3F;
    let r = ((r & 0b000001) << 5)
        | ((r & 0b000010) << 3)
        | ((r & 0b000100) << 1)
        | ((r & 0b001000) >> 1)
        | ((r & 0b010000) >> 3)
        | ((r & 0b100000) >> 5);
    r as usize
}

// ---------------------------------------------------------------------------
// Common iterator-shaped state
// ---------------------------------------------------------------------------

enum DecoderState<'a> {
    Huffman(HuffmanDecoder<'a>),
    Packed(PackedDecoder<'a>),
    Rle(RleDecoder<'a>),
}

impl<'a> DecoderState<'a> {
    fn new(bytes: &'a [u8], b0: u8) -> Result<Self, TileDecodeError> {
        if b0 == 0x00 || b0 == 0xFF {
            Ok(DecoderState::Huffman(HuffmanDecoder::new(&bytes[1..])?))
        } else if b0 > 0x7F {
            Ok(DecoderState::Packed(PackedDecoder::new(bytes)?))
        } else {
            Ok(DecoderState::Rle(RleDecoder::new(bytes)?))
        }
    }

    #[inline]
    fn next_pixel(&mut self) -> Result<u8, TileDecodeError> {
        match self {
            DecoderState::Huffman(d) => d.next_pixel(),
            DecoderState::Packed(d) => d.next_pixel(),
            DecoderState::Rle(d) => d.next_pixel(),
        }
    }
}

// ---------------------------------------------------------------------------
// Pixel Packing (spec 7.2)
// ---------------------------------------------------------------------------
//
// Sub-palette size = 256 - b0. The Python reference implementation (mgd020's
// gist) instead used b0 directly, which crashed on the 6 known pixel-packed
// tiles in the OS Landranger Key — the bug was hiding because Memory Map
// almost never uses this codec for OS maps (it prefers Huffman / RLE).

struct PackedDecoder<'a> {
    bytes: &'a [u8],
    pos: usize,
    sub_palette: Vec<u8>,
    bits_per_pixel: u32,
    mask: u32,
    pixels_per_int: u32,
    /// Pixels left from the current 32-bit packed word.
    current: u32,
    pixels_remaining_in_word: u32,
}

impl<'a> PackedDecoder<'a> {
    fn new(bytes: &'a [u8]) -> Result<Self, TileDecodeError> {
        let b0 = bytes.first().copied().ok_or(TileDecodeError::UnexpectedEof)? as usize;
        // Per spec section 7.2: sub-palette size = 256 - b0
        let sub_palette_len = 256 - b0;
        if sub_palette_len == 0 {
            return Err(TileDecodeError::EmptySubPalette);
        }
        if 1 + sub_palette_len > bytes.len() {
            return Err(TileDecodeError::UnexpectedEof);
        }
        let sub_palette = bytes[1..1 + sub_palette_len].to_vec();
        let bits_per_pixel = bits_needed(sub_palette_len - 1);
        let mask = if bits_per_pixel == 0 { 0 } else { (1u32 << bits_per_pixel) - 1 };
        let pixels_per_int = if bits_per_pixel == 0 { 32 } else { 32 / bits_per_pixel };
        Ok(Self {
            bytes,
            pos: 1 + sub_palette_len,
            sub_palette,
            bits_per_pixel,
            mask,
            pixels_per_int,
            current: 0,
            pixels_remaining_in_word: 0,
        })
    }

    fn next_pixel(&mut self) -> Result<u8, TileDecodeError> {
        if self.pixels_remaining_in_word == 0 {
            if self.pos + 4 > self.bytes.len() {
                return Err(TileDecodeError::UnexpectedEof);
            }
            self.current = u32::from_le_bytes([
                self.bytes[self.pos],
                self.bytes[self.pos + 1],
                self.bytes[self.pos + 2],
                self.bytes[self.pos + 3],
            ]);
            self.pos += 4;
            self.pixels_remaining_in_word = self.pixels_per_int;
        }
        let idx = (self.current & self.mask) as usize;
        if idx >= self.sub_palette.len() {
            return Err(TileDecodeError::SubPaletteOob(idx, self.sub_palette.len()));
        }
        let pixel = self.sub_palette[idx];
        if self.bits_per_pixel > 0 {
            self.current >>= self.bits_per_pixel;
        }
        self.pixels_remaining_in_word -= 1;
        Ok(pixel)
    }
}

// ---------------------------------------------------------------------------
// Run Length (spec 7.3)
// ---------------------------------------------------------------------------

struct RleDecoder<'a> {
    bytes: &'a [u8],
    pos: usize,
    sub_palette: Vec<u8>,
    mask: u32,
    repeat_shift: u32,
    /// Current run state.
    current_color: u8,
    run_left: u32,
}

impl<'a> RleDecoder<'a> {
    fn new(bytes: &'a [u8]) -> Result<Self, TileDecodeError> {
        let sub_palette_len = bytes.first().copied().ok_or(TileDecodeError::UnexpectedEof)? as usize;
        if sub_palette_len == 0 {
            return Err(TileDecodeError::EmptySubPalette);
        }
        if 1 + sub_palette_len > bytes.len() {
            return Err(TileDecodeError::UnexpectedEof);
        }
        let sub_palette = bytes[1..1 + sub_palette_len].to_vec();
        let repeat_shift = bits_needed(sub_palette_len - 1);
        let mask = if repeat_shift == 0 { 0 } else { (1u32 << repeat_shift) - 1 };
        Ok(Self {
            bytes,
            pos: 1 + sub_palette_len,
            sub_palette,
            mask,
            repeat_shift,
            current_color: 0,
            run_left: 0,
        })
    }

    fn next_pixel(&mut self) -> Result<u8, TileDecodeError> {
        while self.run_left == 0 {
            if self.pos >= self.bytes.len() {
                return Err(TileDecodeError::UnexpectedEof);
            }
            let b = self.bytes[self.pos] as u32;
            self.pos += 1;
            let idx = (b & self.mask) as usize;
            if idx >= self.sub_palette.len() {
                return Err(TileDecodeError::SubPaletteOob(idx, self.sub_palette.len()));
            }
            self.current_color = self.sub_palette[idx];
            self.run_left = b >> self.repeat_shift;
            // A repeat count of 0 is legal in the encoding (just emits no pixels);
            // we loop until we find a non-zero run.
        }
        self.run_left -= 1;
        Ok(self.current_color)
    }
}

// ---------------------------------------------------------------------------
// Huffman (spec 7.4)
// ---------------------------------------------------------------------------

struct HuffmanDecoder<'a> {
    /// Codebook entries in the same shape the spec describes:
    /// `code < 128`  => colour
    /// `code == 128` => far branch (next entry is u16 jump distance)
    /// `code > 128`  => near branch (jump = 257 - code)
    codebook: Vec<i32>,
    /// Bit stream starting position in the rest of `bytes`.
    bits: BitReader<'a>,
    /// `Some(c)` when the codebook is a single colour ("blank tile").
    blank_color: Option<u8>,
}

impl<'a> HuffmanDecoder<'a> {
    fn new(bytes: &'a [u8]) -> Result<Self, TileDecodeError> {
        // Walk the codebook until colours > branches (spec 7.4.3).
        let mut codebook: Vec<i32> = Vec::with_capacity(64);
        let mut branches = 0u32;
        let mut colors = 0u32;
        let mut i = 0usize;
        while colors <= branches {
            if i >= bytes.len() {
                return Err(TileDecodeError::BadCodebook);
            }
            let b = bytes[i];
            i += 1;
            codebook.push(b as i32);
            if b == 128 {
                if i + 2 > bytes.len() {
                    return Err(TileDecodeError::BadCodebook);
                }
                let far = u16::from_le_bytes([bytes[i], bytes[i + 1]]);
                i += 2;
                codebook.push(65539 - far as i32);
                codebook.push(-1); // padding placeholder so positions match
                branches += 1;
            } else if b < 128 {
                colors += 1;
            } else {
                branches += 1;
            }
        }

        let blank_color = if codebook.len() == 1 {
            Some(codebook[0] as u8)
        } else {
            None
        };

        Ok(Self {
            codebook,
            bits: BitReader::new(&bytes[i..]),
            blank_color,
        })
    }

    fn next_pixel(&mut self) -> Result<u8, TileDecodeError> {
        if let Some(c) = self.blank_color {
            return Ok(c);
        }
        let mut p = 0usize;
        loop {
            let code = self.codebook[p];
            if code < 128 {
                return Ok(code as u8);
            }
            let bit = self.bits.next_bit()?;
            if bit {
                if code == 128 {
                    // far branch: next entry is the jump distance
                    let jump = self.codebook[p + 1] as isize;
                    p = ((p as isize) + jump) as usize;
                } else {
                    p += (257 - code) as usize;
                }
            } else if code == 128 {
                p += 3;
            } else {
                p += 1;
            }
            if p >= self.codebook.len() {
                return Err(TileDecodeError::BadCodebook);
            }
        }
    }
}

struct BitReader<'a> {
    bytes: &'a [u8],
    pos: usize,
    current: u8,
    bits_left: u8,
}

impl<'a> BitReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0, current: 0, bits_left: 0 }
    }

    fn next_bit(&mut self) -> Result<bool, TileDecodeError> {
        if self.bits_left == 0 {
            if self.pos >= self.bytes.len() {
                return Err(TileDecodeError::UnexpectedEof);
            }
            self.current = self.bytes[self.pos];
            self.pos += 1;
            self.bits_left = 8;
        }
        let bit = (self.current & 1) != 0;
        self.current >>= 1;
        self.bits_left -= 1;
        Ok(bit)
    }
}

#[inline]
fn bits_needed(mut n: usize) -> u32 {
    let mut bits = 0;
    while n > 0 {
        n >>= 1;
        bits += 1;
    }
    bits
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deinterlace_matches_bitreverse() {
        // sample a few rows from the spec table
        assert_eq!(deinterlace_row(0), 0);
        assert_eq!(deinterlace_row(1), 32);
        assert_eq!(deinterlace_row(2), 16);
        assert_eq!(deinterlace_row(3), 48);
        assert_eq!(deinterlace_row(4), 8);
        assert_eq!(deinterlace_row(5), 40);
        assert_eq!(deinterlace_row(63), 63);
    }

    #[test]
    fn bits_needed_basic() {
        assert_eq!(bits_needed(0), 0);
        assert_eq!(bits_needed(1), 1);
        assert_eq!(bits_needed(2), 2);
        assert_eq!(bits_needed(3), 2);
        assert_eq!(bits_needed(7), 3);
        assert_eq!(bits_needed(127), 7);
    }
}
