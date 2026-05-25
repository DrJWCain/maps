// Fullscreen-ish textured quad used to blit a CPU-rendered image (currently
// the elevation profile chart) over the top of the map. Vertex positions are
// already in NDC; the fragment just samples the bound texture.

@group(0) @binding(0) var overlay_tex: texture_2d<f32>;
@group(0) @binding(1) var overlay_smp: sampler;

struct Vsin {
    @location(0) pos: vec2<f32>,
    @location(1) uv: vec2<f32>,
};

struct Vsout {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(in: Vsin) -> Vsout {
    var out: Vsout;
    out.clip = vec4<f32>(in.pos, 0.0, 1.0);
    out.uv = in.uv;
    return out;
}

@fragment
fn fs_main(in: Vsout) -> @location(0) vec4<f32> {
    return textureSample(overlay_tex, overlay_smp, in.uv);
}
