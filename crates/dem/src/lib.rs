//! UK Digital Elevation Model: WGS-84 → BNG conversion and OS Terrain 50
//! ASCII Grid lookup with a small LRU tile cache.

pub mod asc;
pub mod osgb;

use qct::LatLon;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

pub use asc::{AscHeader, AscTile};
pub use osgb::wgs84_to_bng;

#[derive(thiserror::Error, Debug)]
pub enum DemError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("dem directory does not exist: {0}")]
    DirMissing(PathBuf),
    #[error("no .asc files found under {0}")]
    Empty(PathBuf),
}

/// A directory of OS Terrain 50 `.asc` tiles, indexed by their south-west
/// corner so a BNG point can be routed to the right tile in O(1).
pub struct Dem {
    /// Spatial index — `(xllcorner / TILE_SIZE_M, yllcorner / TILE_SIZE_M)`
    /// (each rounded down) → path to the `.asc` file. The key uniquely
    /// identifies the 10 km grid cell.
    tiles: std::collections::HashMap<(i32, i32), PathBuf>,
    /// Small LRU cache of recently-parsed tiles. Mutex-free because the
    /// caller is single-threaded at the moment.
    cache: RefCell<TileCache>,
}

/// Tile-data cache. Holds the most-recently-loaded N tiles in memory.
struct TileCache {
    cap: usize,
    order: VecDeque<(i32, i32)>,
    by_key: std::collections::HashMap<(i32, i32), AscTile>,
}

impl TileCache {
    fn new(cap: usize) -> Self {
        Self {
            cap,
            order: VecDeque::new(),
            by_key: std::collections::HashMap::new(),
        }
    }

    fn get_or_load(&mut self, key: (i32, i32), path: &Path) -> std::io::Result<&AscTile> {
        if !self.by_key.contains_key(&key) {
            let tile = asc::read_tile(path)?;
            if self.by_key.len() >= self.cap {
                if let Some(old) = self.order.pop_front() {
                    self.by_key.remove(&old);
                }
            }
            self.by_key.insert(key, tile);
            self.order.push_back(key);
        }
        Ok(self.by_key.get(&key).unwrap())
    }
}

/// Tile size in metres — OS Terrain 50 is a 10 km grid.
const TILE_SIZE_M: f64 = 10_000.0;

impl Dem {
    /// Walk `dir` recursively, parse the header of every `.asc` file, and
    /// build the spatial index. Tile bodies are loaded lazily as queries
    /// touch them.
    pub fn open(dir: &Path) -> Result<Self, DemError> {
        if !dir.exists() {
            return Err(DemError::DirMissing(dir.to_path_buf()));
        }
        let mut tiles = std::collections::HashMap::new();
        for entry in WalkDir::new(dir).follow_links(false) {
            let entry = match entry {
                Ok(e) => e,
                Err(_) => continue,
            };
            if !entry.file_type().is_file() {
                continue;
            }
            let is_asc = entry
                .path()
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("asc"))
                .unwrap_or(false);
            if !is_asc {
                continue;
            }
            let header = match asc::read_header(entry.path()) {
                Ok(h) => h,
                Err(e) => {
                    eprintln!(
                        "dem: skipping {} ({e})",
                        entry.path().display()
                    );
                    continue;
                }
            };
            let key = tile_key(header.xllcorner, header.yllcorner);
            tiles.insert(key, entry.path().to_path_buf());
        }
        if tiles.is_empty() {
            return Err(DemError::Empty(dir.to_path_buf()));
        }
        Ok(Dem {
            tiles,
            cache: RefCell::new(TileCache::new(16)),
        })
    }

    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    /// Elevation in metres at the given WGS-84 lat/lon, or None if the point
    /// falls outside any loaded tile or hits NODATA cells.
    pub fn elevation_m(&self, ll: LatLon) -> Option<f64> {
        let (e, n) = wgs84_to_bng(ll.lat, ll.lon);
        let key = tile_key(e, n);
        let path = self.tiles.get(&key)?;
        let mut cache = self.cache.borrow_mut();
        let parsed = cache.get_or_load(key, path).ok()?;
        parsed.sample_bilinear(e, n)
    }
}

fn tile_key(xll: f64, yll: f64) -> (i32, i32) {
    let x_idx = (xll / TILE_SIZE_M).floor() as i32;
    let y_idx = (yll / TILE_SIZE_M).floor() as i32;
    (x_idx, y_idx)
}
