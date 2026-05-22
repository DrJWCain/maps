//! Lazy decode + LRU GPU-resident cache of map tiles.

use std::collections::HashMap;
use std::sync::Arc;

pub struct GpuTile {
    pub bind_group: Arc<wgpu::BindGroup>,
    last_used: u64,
}

pub struct TileCache {
    qct: Arc<qct::Qct>,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    layout: Arc<wgpu::BindGroupLayout>,
    sampler: Arc<wgpu::Sampler>,
    tiles: HashMap<(u32, u32), GpuTile>,
    pub max_tiles: usize,
    pub frame: u64,
}

impl TileCache {
    pub fn new(
        qct: Arc<qct::Qct>,
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        layout: Arc<wgpu::BindGroupLayout>,
        sampler: Arc<wgpu::Sampler>,
        max_tiles: usize,
    ) -> Self {
        Self {
            qct,
            device,
            queue,
            layout,
            sampler,
            tiles: HashMap::new(),
            max_tiles,
            frame: 0,
        }
    }

    pub fn tick(&mut self) {
        self.frame += 1;
    }

    /// Cheap lookup — does NOT upload. Returns the cached bind group, if any.
    pub fn try_get(&mut self, tx: u32, ty: u32) -> Option<Arc<wgpu::BindGroup>> {
        let t = self.tiles.get_mut(&(tx, ty))?;
        t.last_used = self.frame;
        Some(t.bind_group.clone())
    }

    pub fn get_or_upload(&mut self, tx: u32, ty: u32) -> Option<Arc<wgpu::BindGroup>> {
        if !self.tiles.contains_key(&(tx, ty)) {
            self.upload(tx, ty)?;
        }
        let t = self.tiles.get_mut(&(tx, ty))?;
        t.last_used = self.frame;
        Some(t.bind_group.clone())
    }

    pub fn contains(&self, tx: u32, ty: u32) -> bool {
        self.tiles.contains_key(&(tx, ty))
    }

    fn upload(&mut self, tx: u32, ty: u32) -> Option<()> {
        while self.tiles.len() >= self.max_tiles {
            self.evict_one();
        }

        let tile_pixels = self.qct.decode_tile(tx, ty).ok()??;
        let palette = &self.qct.palette;
        let mut rgba = vec![0u8; qct::TILE_SIZE * qct::TILE_SIZE * 4];
        for (i, &idx) in tile_pixels.iter().enumerate() {
            let (r, g, b) = palette[idx as usize];
            rgba[i * 4] = r;
            rgba[i * 4 + 1] = g;
            rgba[i * 4 + 2] = b;
            rgba[i * 4 + 3] = 0xFF;
        }

        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tile"),
            size: wgpu::Extent3d {
                width: qct::TILE_SIZE as u32,
                height: qct::TILE_SIZE as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &rgba,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(4 * qct::TILE_SIZE as u32),
                rows_per_image: Some(qct::TILE_SIZE as u32),
            },
            wgpu::Extent3d {
                width: qct::TILE_SIZE as u32,
                height: qct::TILE_SIZE as u32,
                depth_or_array_layers: 1,
            },
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tile bg"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            ],
        });
        self.tiles.insert((tx, ty), GpuTile { bind_group: Arc::new(bind_group), last_used: self.frame });
        Some(())
    }

    fn evict_one(&mut self) {
        let Some((&key, _)) = self.tiles.iter().min_by_key(|(_, t)| t.last_used) else { return };
        self.tiles.remove(&key);
    }

    pub fn len(&self) -> usize {
        self.tiles.len()
    }
}
