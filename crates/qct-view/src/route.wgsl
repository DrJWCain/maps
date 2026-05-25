// Route overlay: takes a stream of NDC-space vertices with per-vertex colour
// (computed CPU-side from route point lat/lons via the active map's georef
// and the current view transform). Triangles are arranged so consecutive
// triples form the quads that thicken each segment and the squares at each
// waypoint marker. Per-vertex colour lets us draw all three route slots in
// one draw call, with the active route in its full-saturation hue and the
// inactive ones in pastel shades.

struct Vsout {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec3<f32>,
};

@vertex
fn vs_main(@location(0) pos: vec2<f32>, @location(1) color: vec3<f32>) -> Vsout {
    var out: Vsout;
    out.clip = vec4<f32>(pos, 0.0, 1.0);
    out.color = color;
    return out;
}

@fragment
fn fs_main(in: Vsout) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color, 1.0);
}
