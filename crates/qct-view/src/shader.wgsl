// Tile rendering shader.
//
// Each tile is drawn as a quad of 2 triangles (6 vertices). Per-instance
// inputs are the tile origin in map pixels and its width/height in map pixels.
// The view uniform converts map pixels -> NDC.

struct ViewUniform {
    // X scale and offset to convert map_x -> NDC x:   ndc_x = map_x * x_scale + x_offset
    // Y scale and offset to convert map_y -> NDC y:   ndc_y = map_y * y_scale + y_offset
    // (Y is flipped in the scale.)
    x_scale: f32,
    x_offset: f32,
    y_scale: f32,
    y_offset: f32,
};

@group(0) @binding(0) var<uniform> view: ViewUniform;

@group(1) @binding(0) var tile_tex: texture_2d<f32>;
@group(1) @binding(1) var tile_smp: sampler;

struct Vsin {
    // Quad-local position in [0,1]
    @location(0) local: vec2<f32>,
    // Tile origin in map pixels
    @location(1) origin: vec2<f32>,
    // Tile size in map pixels (typically 64,64)
    @location(2) size: vec2<f32>,
};

struct Vsout {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(in: Vsin) -> Vsout {
    let map_pos = in.origin + in.local * in.size;
    let ndc_x = map_pos.x * view.x_scale + view.x_offset;
    let ndc_y = map_pos.y * view.y_scale + view.y_offset;
    var out: Vsout;
    out.clip = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.uv = in.local;
    return out;
}

@fragment
fn fs_main(in: Vsout) -> @location(0) vec4<f32> {
    return textureSample(tile_tex, tile_smp, in.uv);
}
