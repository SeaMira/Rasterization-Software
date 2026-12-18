#version 460

struct CylinderIndex
{
    uint sphereIndexA;
    uint sphereIndexB;
    float radius;
    uint _padding;
};

layout(std430, binding = 1) buffer SphereBuffer
{
    vec4 spheres[];
};

layout(std430, binding = 4) buffer CylinderBuffer 
{
    CylinderIndex cylinderIndices[];
};

layout(std430, binding = 5) buffer VisibleCylindersIndexes 
{
    uint visibilityIndex[];
};


uniform mat4 view;

flat out vec3  pa; // Extreme 1 position
flat out vec3  pb; // Extreme 2 position
flat out vec3  paCamPos; // Sphere position in view space.
flat out vec3  pbCamPos; // Sphere position in view space.
flat out float cylinderRad;
flat out uint  id;
flat out uvec2 sphereIds; // A and B, as stored in the cylinder

void main()
{
    id = visibilityIndex[gl_VertexID];
    CylinderIndex cylinder = cylinderIndices[id];
    pa = spheres[cylinder.sphereIndexA].xyz;
    pb = spheres[cylinder.sphereIndexB].xyz;
    sphereIds = uvec2(cylinder.sphereIndexA, cylinder.sphereIndexB);
    cylinderRad = cylinder.radius;
    paCamPos = vec3( view * vec4( pa, 1. ) );
    pbCamPos = vec3( view * vec4( pb, 1. ) );

    gl_Position = vec4( (paCamPos + pbCamPos) * 0.5f, 1.f );
}