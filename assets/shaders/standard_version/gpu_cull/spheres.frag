#version 460

// gl_FragDepth is window space depth ([0,1], what the depth buffer holds and what the Hi-Z
// culling compares with). Unlike the billboard depth, the hit of the impostor can be farther
// or nearer than the billboard, so no conservative depth layout is promised.

flat in vec3	f_spherePos; // Sphere position.
flat in vec3	f_sphereCamPos; // Sphere position in view space.
smooth in vec3 f_impCamPos;	   // Impostor position in view space.
flat in float	f_sphereRad;
flat in uint   f_id;

// Locations 1 and 2 only reach memory when the FBO lists them in glDrawBuffers.
layout(location = 0) out vec4 FragColor;
layout(location = 1) out uint FragID;
layout(location = 2) out float FragViewDepth;

layout(std430, binding = 8) readonly buffer ColorBuffer
{
    uint colors[]; // 0xAABBGGRR per sphere
};

uniform mat4 proj;
uniform uint indexOffset;
uniform bool hasColors;

const vec3 lightColor = vec3(0.01, 1.0, 0.05);
const float diffuseI = 0.9;

void main()
{
    float a, b, delta;

    a = dot( f_impCamPos, f_impCamPos );
    b = dot( f_impCamPos, f_sphereCamPos );
    const float c = dot(f_sphereCamPos, f_sphereCamPos) - f_sphereRad * f_sphereRad;
    delta = b * b - a * c;

    if ( delta >= 0.f )
	{
        const float t = ( b - sqrt( delta ) ) / a;

        const vec3 hit	  = f_impCamPos * t;
		const vec3 normal = normalize( hit - f_sphereCamPos );

        gl_FragDepth = 0.5f * ((hit.z * proj[2].z + proj[3].z) / -hit.z) + 0.5f;

        const vec3 baseColor = hasColors ? unpackUnorm4x8(colors[f_id]).rgb : lightColor;
        const float lambertCos = dot(normal, -normalize(hit));
        FragColor = vec4(lambertCos * baseColor * diffuseI, 1.0);
        FragID = indexOffset + f_id;
        FragViewDepth = -hit.z;
    } else discard;
}
