// Route overlay: takes a stream of NDC-space vertices (computed CPU-side from
// route point lat/lons via the active map's georef and the current view
// transform) and emits a solid red fill. Triangles are arranged so consecutive
// triples form the quads that thicken each segment and the squares at each
// waypoint marker.

@vertex
fn vs_main(@location(0) pos: vec2<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(pos, 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(0.95, 0.10, 0.10, 1.0);
}
