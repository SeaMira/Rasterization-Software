// Depth/color output shared by the draw shaders of the first parallel version.
// ComputeShader inserts this file right after the #version line.
//
// Depth is the distance along the normalized view ray (always positive for a hit,
// so it orders correctly both as float and as uint bits). Cleared pixels hold `far`.
//
// One 64-bit word per pixel, so the depth test and the write of the winner are a
// single atomicMin:
//   bits 36..63  depth (float bits without the sign bit and the 3 lowest mantissa bits)
//   bits  8..35  entity id
//   bits  0..7   diffuse shade
// resolve.compute turns that word into color, entity id and depth.
//
// Without 64-bit atomics the entities are drawn twice: a pass that only keeps the
// nearest depth, then a pass that writes the word of the fragment owning that depth.

#if defined(GL_ARB_gpu_shader_int64) && defined(GL_NV_shader_atomic_int64)
#extension GL_ARB_gpu_shader_int64 : require
#extension GL_NV_shader_atomic_int64 : require
#define HAS_ATOMIC64 1
#endif

#define PASS_ATOMIC64 0
#define PASS_DEPTH 1
#define PASS_COLOR 2

// only used by the two pass path
layout(std430, binding = 3) buffer DepthBuffer
{
    uint depthBuffer[];
};

layout(std430, binding = 12) buffer VisibilityBuffer
{
#ifdef HAS_ATOMIC64
    uint64_t visibility[];
#else
    uvec2 visibility[];
#endif
};

uniform int drawPass;
uniform float far;

void emitFragment(int pixel, float depth, uint id, float shade)
{
    if (!(depth < far)) return;
    const uint depthBits = floatBitsToUint(depth);

    if (drawPass == PASS_DEPTH)
    {
        atomicMin(depthBuffer[pixel], depthBits);
        return;
    }

    const uint shade8 = uint(clamp(shade, 0.0, 1.0) * 255.0 + 0.5);
    // low word, high word
    const uvec2 word = uvec2((id << 8) | shade8, ((depthBits >> 3) << 4) | (id >> 24));

#ifdef HAS_ATOMIC64
    if (drawPass == PASS_ATOMIC64)
        atomicMin(visibility[pixel], packUint2x32(word));
    else if (depthBuffer[pixel] == depthBits)
        visibility[pixel] = packUint2x32(word);
#else
    if (depthBuffer[pixel] == depthBits)
        visibility[pixel] = word;
#endif
}
