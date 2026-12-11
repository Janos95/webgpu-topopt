// copy of the internal studio image to the color attachment (encodeTo with present: blit)
@group(0) @binding(0) var S: texture_2d<f32>;
#include "render/fullscreen_vs.wgsl"
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f { return vec4f(textureLoad(S, vec2i(pos.xy), 0).rgb, 1.0); }
