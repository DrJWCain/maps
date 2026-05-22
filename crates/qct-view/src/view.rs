//! 2D view transform: a centre point in *map pixels* plus a zoom in *screen
//! pixels per map pixel*. All viewer coordinate math lives here.

#[derive(Debug, Clone, Copy)]
pub struct ViewTransform {
    /// Map-pixel coordinate at the centre of the viewport.
    pub center_x: f64,
    pub center_y: f64,
    /// screen_px = map_px * zoom (after centring)
    pub zoom: f64,
    /// Logical viewport size in screen pixels (post-DPI).
    pub viewport_w: f64,
    pub viewport_h: f64,
}

impl ViewTransform {
    pub fn new(center_x: f64, center_y: f64, zoom: f64, viewport_w: f64, viewport_h: f64) -> Self {
        Self { center_x, center_y, zoom, viewport_w, viewport_h }
    }

    /// Map pixel -> screen pixel (origin top-left).
    pub fn map_to_screen(&self, mx: f64, my: f64) -> (f64, f64) {
        let sx = (mx - self.center_x) * self.zoom + self.viewport_w * 0.5;
        let sy = (my - self.center_y) * self.zoom + self.viewport_h * 0.5;
        (sx, sy)
    }

    /// Screen pixel -> map pixel (origin top-left).
    pub fn screen_to_map(&self, sx: f64, sy: f64) -> (f64, f64) {
        let mx = (sx - self.viewport_w * 0.5) / self.zoom + self.center_x;
        let my = (sy - self.viewport_h * 0.5) / self.zoom + self.center_y;
        (mx, my)
    }

    /// Zoom by `factor` keeping the map point under `(anchor_sx, anchor_sy)`
    /// stationary on screen.
    pub fn zoom_about(&mut self, factor: f64, anchor_sx: f64, anchor_sy: f64) {
        let (mx, my) = self.screen_to_map(anchor_sx, anchor_sy);
        self.zoom = (self.zoom * factor).clamp(1.0 / 256.0, 8.0);
        let (new_sx, new_sy) = self.map_to_screen(mx, my);
        let dx = new_sx - anchor_sx;
        let dy = new_sy - anchor_sy;
        // Adjust centre so the anchor returns to its old position.
        self.center_x += dx / self.zoom;
        self.center_y += dy / self.zoom;
    }

    /// Pan by a screen-space delta (e.g. mouse drag).
    pub fn pan_screen(&mut self, dx_screen: f64, dy_screen: f64) {
        self.center_x -= dx_screen / self.zoom;
        self.center_y -= dy_screen / self.zoom;
    }

    /// Compute the inclusive range of visible tile indices `(min, max)` for a
    /// map with the given tile dimensions. Includes a 1-tile margin so prefetch
    /// can reuse the same iteration.
    pub fn visible_tile_range(
        &self,
        tile_size: u32,
        tile_w: u32,
        tile_h: u32,
        margin: i32,
    ) -> ((i32, i32), (i32, i32)) {
        let (mx0, my0) = self.screen_to_map(0.0, 0.0);
        let (mx1, my1) = self.screen_to_map(self.viewport_w, self.viewport_h);
        let ts = tile_size as f64;
        let tx0 = (mx0 / ts).floor() as i32 - margin;
        let ty0 = (my0 / ts).floor() as i32 - margin;
        let tx1 = (mx1 / ts).floor() as i32 + margin;
        let ty1 = (my1 / ts).floor() as i32 + margin;
        // Clip to valid tile range
        let tx0 = tx0.max(0);
        let ty0 = ty0.max(0);
        let tx1 = tx1.min(tile_w as i32 - 1);
        let ty1 = ty1.min(tile_h as i32 - 1);
        ((tx0, ty0), (tx1, ty1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let v = ViewTransform::new(100.0, 200.0, 0.5, 800.0, 600.0);
        let (sx, sy) = v.map_to_screen(123.0, 456.0);
        let (mx, my) = v.screen_to_map(sx, sy);
        assert!((mx - 123.0).abs() < 1e-9);
        assert!((my - 456.0).abs() < 1e-9);
    }

    #[test]
    fn zoom_about_keeps_anchor_fixed() {
        let mut v = ViewTransform::new(0.0, 0.0, 1.0, 800.0, 600.0);
        let anchor = (200.0, 150.0);
        let (mx, my) = v.screen_to_map(anchor.0, anchor.1);
        v.zoom_about(2.0, anchor.0, anchor.1);
        let (sx, sy) = v.map_to_screen(mx, my);
        assert!((sx - anchor.0).abs() < 1e-6, "sx drift: {sx}");
        assert!((sy - anchor.1).abs() < 1e-6, "sy drift: {sy}");
    }
}
