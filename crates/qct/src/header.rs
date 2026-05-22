//! Parser for the QCT file header (metadata, palette, interpolation matrix,
//! georef coefficients). See spec sections 6.0–6.4.

use crate::cursor::Cursor;
use crate::georef::Georef;

pub const MAGIC_MAP: u32 = 0x1423D5FF;
pub const MAGIC_INFO: u32 = 0x1423D5FE;

#[derive(thiserror::Error, Debug)]
pub enum HeaderError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("bad magic 0x{0:08X} — not a QCT file (or possibly QC3, which is unsupported)")]
    BadMagic(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Version {
    /// Information file (magic 0x1423D5FE) — e.g. key / regions overview maps.
    Information,
    /// Standard map (magic 0x1423D5FF) — version field encodes more detail.
    Map { version_field: u32 },
}

#[derive(Debug, Clone)]
pub struct MapOutlinePoint {
    pub latitude: f64,
    pub longitude: f64,
}

#[derive(Debug, Clone)]
pub struct Header {
    pub version: Version,
    /// Image width in 64×64 tiles.
    pub tile_width: u32,
    /// Image height in 64×64 tiles.
    pub tile_height: u32,

    pub long_title: String,
    pub name: String,
    pub identifier: String,
    pub edition: String,
    pub revision: String,
    pub keywords: String,
    pub copyright: String,
    pub scale: String,
    pub datum: String,
    pub depths: String,
    pub heights: String,
    pub projection: String,

    pub flags: u32,
    pub original_file_name: String,
    pub original_file_size: u32,
    pub original_file_creation_time_unix: u32,

    pub map_type: String,
    pub disk_name: String,
    pub associated_data: String,
    /// Optional datum shift (north, east) in degrees. (0.0, 0.0) when absent.
    pub datum_shift_north: f64,
    pub datum_shift_east: f64,

    /// Bounding polygon of the mapped region in WGS-84 (lat, lon).
    pub map_outline: Vec<MapOutlinePoint>,
}

pub type Palette = Box<[(u8, u8, u8); 256]>;

pub(crate) fn parse(c: &mut Cursor) -> Result<(Header, Palette, Box<[u8; 128 * 128]>, Georef), HeaderError> {
    // ---- Meta Data (spec 6.2) -----------------------------------------
    let magic = c.u32()?;
    let version_field = c.u32()?;
    let version = match magic {
        MAGIC_INFO => Version::Information,
        MAGIC_MAP => Version::Map { version_field },
        m => return Err(HeaderError::BadMagic(m)),
    };
    let tile_width = c.u32()?;
    let tile_height = c.u32()?;

    let long_title_p = c.u32()?;
    let name_p = c.u32()?;
    let identifier_p = c.u32()?;
    let edition_p = c.u32()?;
    let revision_p = c.u32()?;
    let keywords_p = c.u32()?;
    let copyright_p = c.u32()?;
    let scale_p = c.u32()?;
    let datum_p = c.u32()?;
    let depths_p = c.u32()?;
    let heights_p = c.u32()?;
    let projection_p = c.u32()?;
    let flags = c.u32()?;
    let original_file_name_p = c.u32()?;
    let original_file_size = c.u32()?;
    let original_file_creation_time_unix = c.u32()?;
    c.skip(4)?; // reserved
    let ext_p = c.u32()?;
    let map_outline_n = c.u32()?;
    let map_outline_p = c.u32()?;

    // Strings -- pointer 0 yields "" rather than misreading from offset 0.
    //
    // Known quirk: in `OS Landranger - Key.qct` (a v1 Information file) the
    // long_title pointer is off-by-one in the file itself — Memory Map's QCT
    // writer wrote 933186 where the string ("Ordnance Survey Landranger
    // 1:50,000 - Keyy") starts at 933185. We don't try to detect and correct
    // this; it would require heuristics and the metadata is cosmetic.
    let long_title = c.read_string_at(long_title_p as usize);
    let name = c.read_string_at(name_p as usize);
    let identifier = c.read_string_at(identifier_p as usize);
    let edition = c.read_string_at(edition_p as usize);
    let revision = c.read_string_at(revision_p as usize);
    let keywords = c.read_string_at(keywords_p as usize);
    let copyright = c.read_string_at(copyright_p as usize);
    let scale = c.read_string_at(scale_p as usize);
    let datum = c.read_string_at(datum_p as usize);
    let depths = c.read_string_at(depths_p as usize);
    let heights = c.read_string_at(heights_p as usize);
    let projection = c.read_string_at(projection_p as usize);
    let original_file_name = c.read_string_at(original_file_name_p as usize);

    // Extended Data Structure (spec 6.2.1)
    let (map_type, disk_name, associated_data, datum_shift_north, datum_shift_east) =
        parse_extended(c, ext_p)?;

    // Map outline (spec 6.2.2)
    let map_outline = if map_outline_p != 0 && map_outline_n > 0 {
        let saved = c.pos();
        c.seek(map_outline_p as usize)?;
        let mut pts = Vec::with_capacity(map_outline_n as usize);
        for _ in 0..map_outline_n {
            let latitude = c.f64()?;
            let longitude = c.f64()?;
            pts.push(MapOutlinePoint { latitude, longitude });
        }
        c.seek(saved)?;
        pts
    } else {
        Vec::new()
    };

    // ---- Georeferencing Coefficients (spec 6.3) -----------------------
    c.seek(0x60)?;
    let mut coeffs = [0.0f64; 40];
    for v in &mut coeffs {
        *v = c.f64()?;
    }
    let georef = Georef::from_raw(coeffs, datum_shift_north, datum_shift_east);

    // ---- Palette (spec 6.4) -------------------------------------------
    c.seek(0x1A0)?;
    let mut palette = Box::new([(0u8, 0u8, 0u8); 256]);
    for entry in palette.iter_mut() {
        let b = c.u8()?;
        let g = c.u8()?;
        let r = c.u8()?;
        let _pad = c.u8()?;
        *entry = (r, g, b);
    }

    // ---- Interpolation Matrix (spec 6.4.1) ----------------------------
    c.seek(0x5A0)?;
    let mut interp = Box::new([0u8; 128 * 128]);
    for v in interp.iter_mut() {
        *v = c.u8()?;
    }

    // ---- Image Index (spec 6.5) ---------------------------------------
    c.seek(0x45A0)?;
    // (Read by the caller in lib.rs.)

    Ok((
        Header {
            version,
            tile_width,
            tile_height,
            long_title,
            name,
            identifier,
            edition,
            revision,
            keywords,
            copyright,
            scale,
            datum,
            depths,
            heights,
            projection,
            flags,
            original_file_name,
            original_file_size,
            original_file_creation_time_unix,
            map_type,
            disk_name,
            associated_data,
            datum_shift_north,
            datum_shift_east,
            map_outline,
        },
        palette,
        interp,
        georef,
    ))
}

fn parse_extended(
    c: &mut Cursor,
    ext_p: u32,
) -> Result<(String, String, String, f64, f64), HeaderError> {
    if ext_p == 0 {
        return Ok((String::new(), String::new(), String::new(), 0.0, 0.0));
    }
    let saved = c.pos();
    c.seek(ext_p as usize)?;
    let map_type_p = c.u32()?;
    let datum_shift_p = c.u32()?;
    let disk_name_p = c.u32()?;
    c.skip(8)?; // reserved
    let _license_p = c.u32()?;
    let associated_data_p = c.u32()?;
    let _shop_p = c.u32()?;

    let map_type = c.read_string_at(map_type_p as usize);
    let disk_name = c.read_string_at(disk_name_p as usize);
    let associated_data = c.read_string_at(associated_data_p as usize);

    let (datum_shift_north, datum_shift_east) = if datum_shift_p != 0 {
        c.seek(datum_shift_p as usize)?;
        let n = c.f64()?;
        let e = c.f64()?;
        (n, e)
    } else {
        (0.0, 0.0)
    };

    c.seek(saved)?;
    Ok((map_type, disk_name, associated_data, datum_shift_north, datum_shift_east))
}
