//! Catalog of QCT map sheets on disk.
//!
//! Walks a directory tree, opens each `.qct` file just enough to read its
//! header + map outline, and produces a serialisable list of entries.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::Instant;
use walkdir::WalkDir;

#[derive(thiserror::Error, Debug)]
pub enum CatalogError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
}

/// Bounding box in WGS-84 lat/lon (degrees).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct BBox {
    pub min_lat: f64,
    pub max_lat: f64,
    pub min_lon: f64,
    pub max_lon: f64,
}

impl BBox {
    pub fn contains(&self, lat: f64, lon: f64) -> bool {
        lat >= self.min_lat && lat <= self.max_lat
            && lon >= self.min_lon && lon <= self.max_lon
    }

    /// Width in degrees longitude × height in degrees latitude.
    pub fn area_degrees_sq(&self) -> f64 {
        (self.max_lat - self.min_lat) * (self.max_lon - self.min_lon)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MapEntry {
    pub path: PathBuf,
    pub title: String,
    pub identifier: String,
    pub scale: String,
    pub datum: String,
    pub projection: String,
    pub edition: String,
    /// "Information" or "Map" — see qct::Version.
    pub kind: String,
    pub tile_width: u32,
    pub tile_height: u32,
    pub pixel_width: u32,
    pub pixel_height: u32,
    /// `None` for non-geographic sheets (zero outline or zero georef).
    pub bbox: Option<BBox>,
    pub outline_points: u32,
    pub original_file_size: u32,
    pub original_file_creation_time_unix: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Catalog {
    pub root: PathBuf,
    pub entries: Vec<MapEntry>,
}

impl Catalog {
    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<(), CatalogError> {
        let s = serde_json::to_string_pretty(self)?;
        std::fs::write(path, s)?;
        Ok(())
    }

    pub fn load_json(path: impl AsRef<Path>) -> Result<Self, CatalogError> {
        let bytes = std::fs::read(path)?;
        let c: Catalog = serde_json::from_slice(&bytes)?;
        Ok(c)
    }

    /// Linear scan for sheets covering a point. Returns smallest-area first so
    /// the most-detailed sheet at a location comes back at the top.
    pub fn find_covering(&self, lat: f64, lon: f64) -> Vec<&MapEntry> {
        let mut hits: Vec<&MapEntry> = self
            .entries
            .iter()
            .filter(|e| e.bbox.map_or(false, |b| b.contains(lat, lon)))
            .collect();
        hits.sort_by(|a, b| {
            let aa = a.bbox.unwrap().area_degrees_sq();
            let bb = b.bbox.unwrap().area_degrees_sq();
            aa.partial_cmp(&bb).unwrap_or(std::cmp::Ordering::Equal)
        });
        hits
    }
}

#[derive(Debug, Default)]
pub struct ScanStats {
    pub files_seen: u32,
    pub files_indexed: u32,
    pub files_failed: u32,
    pub elapsed_ms: u128,
    pub failures: Vec<(PathBuf, String)>,
}

/// Walk `root`, parse every `.qct` file's header, return a Catalog and stats.
pub fn scan(root: impl AsRef<Path>) -> (Catalog, ScanStats) {
    let root = root.as_ref().to_path_buf();
    let mut entries = Vec::new();
    let mut stats = ScanStats::default();
    let t0 = Instant::now();

    for dirent in WalkDir::new(&root).follow_links(false) {
        let Ok(dirent) = dirent else { continue };
        if !dirent.file_type().is_file() {
            continue;
        }
        let path = dirent.path();
        let is_qct = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("qct"))
            .unwrap_or(false);
        if !is_qct {
            continue;
        }
        stats.files_seen += 1;
        match index_one(path) {
            Ok(entry) => {
                entries.push(entry);
                stats.files_indexed += 1;
            }
            Err(e) => {
                stats.files_failed += 1;
                stats.failures.push((path.to_path_buf(), e.to_string()));
            }
        }
    }

    stats.elapsed_ms = t0.elapsed().as_millis();
    (Catalog { root, entries }, stats)
}

fn index_one(path: &Path) -> Result<MapEntry, qct::QctError> {
    let q = qct::Qct::open(path)?;
    let h = &q.header;
    let (px_w, px_h) = q.pixel_dimensions();
    let bbox = compute_bbox(&h.map_outline);
    let kind = match h.version {
        qct::Version::Information => "Information".to_string(),
        qct::Version::Map { .. } => "Map".to_string(),
    };
    Ok(MapEntry {
        path: path.to_path_buf(),
        title: h.long_title.clone(),
        identifier: h.identifier.clone(),
        scale: h.scale.clone(),
        datum: h.datum.clone(),
        projection: h.projection.clone(),
        edition: h.edition.clone(),
        kind,
        tile_width: h.tile_width,
        tile_height: h.tile_height,
        pixel_width: px_w,
        pixel_height: px_h,
        bbox,
        outline_points: h.map_outline.len() as u32,
        original_file_size: h.original_file_size,
        original_file_creation_time_unix: h.original_file_creation_time_unix,
    })
}

fn compute_bbox(outline: &[qct::MapOutlinePoint]) -> Option<BBox> {
    if outline.is_empty() {
        return None;
    }
    let mut min_lat = f64::INFINITY;
    let mut max_lat = f64::NEG_INFINITY;
    let mut min_lon = f64::INFINITY;
    let mut max_lon = f64::NEG_INFINITY;
    let mut all_zero = true;
    for p in outline {
        if p.latitude != 0.0 || p.longitude != 0.0 {
            all_zero = false;
        }
        min_lat = min_lat.min(p.latitude);
        max_lat = max_lat.max(p.latitude);
        min_lon = min_lon.min(p.longitude);
        max_lon = max_lon.max(p.longitude);
    }
    if all_zero {
        return None;
    }
    Some(BBox { min_lat, max_lat, min_lon, max_lon })
}
