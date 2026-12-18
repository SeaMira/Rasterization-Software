#version 460

// gl_FragDepth is window space depth ([0,1], what the depth buffer holds and what the Hi-Z
// culling compares with). Unlike the billboard depth, the hit of the impostor can be farther
// or nearer than the billboard, so no conservative depth layout is promised.

flat in vec3	f_paCamPos; // Extreme 1 position.
flat in vec3	f_pbCamPos; // Extreme 2 position.
smooth in vec3 f_impCamPos;	   // Impostor position in view space.
flat in float	f_cylinderRad;
flat in uint   f_id;
flat in uvec2  f_sphereIds; // Sphere of extreme 1 (x) and extreme 2 (y).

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
uniform bool caps;

const vec3 lightColor = vec3(0.01, 1.0, 0.05);
const float diffuseI = 0.9;

void main()
{
	const vec3 v1v0	  = f_pbCamPos - f_paCamPos;
	const vec3 v0	  =  -f_paCamPos;
	const vec3 rayDir = normalize( f_impCamPos );

	const float d0 = dot( v1v0, v1v0 );
	const float d1 = dot( v1v0, rayDir );
	const float d2 = dot( v1v0, v0 );

	const float a = d0 - d1 * d1;
	const float b = d0 * dot( v0, rayDir ) - d2 * d1;
	const float c = d0 * dot( v0, v0 ) - d2 * d2 - f_cylinderRad * f_cylinderRad * d0;

	const float h = b * b - a * c;

    if ( h < 0.f ) discard;

    float t = ( -b - sqrt( h ) ) / a;
    const float y = d2 + t * d1;

    vec3 normal;
    float along; // 0 at extreme 1, 1 at extreme 2

    // Cylinder body.
    if ( !(y < 0.f || y > d0) )
    {
        const vec3 hit = rayDir * t;
        normal = normalize( v0 + hit - v1v0 * y / d0 );
        along = y / d0;
    }
    else if ( caps )
    {
        // The ray entered through a disc: the nearest valid disc hit is the surface.
        const vec3 axis = v1v0 * inversesqrt( d0 );
        const float dn = dot( rayDir, axis );
        float bestT = 1e30f;
        along = 0.f;
        normal = -axis;
        if ( abs( dn ) > 1e-6f )
        {
            const float tA = dot( f_paCamPos, axis ) / dn;
            const vec3 pA = rayDir * tA - f_paCamPos;
            if ( tA > 0.f && dot( pA, pA ) <= f_cylinderRad * f_cylinderRad )
            {
                bestT = tA;
            }
            const float tB = dot( f_pbCamPos, axis ) / dn;
            const vec3 pB = rayDir * tB - f_pbCamPos;
            if ( tB > 0.f && tB < bestT && dot( pB, pB ) <= f_cylinderRad * f_cylinderRad )
            {
                bestT = tB;
                along = 1.f;
                normal = axis;
            }
        }
        if ( bestT == 1e30f ) discard;
        t = bestT;
    }
    else discard;

    const vec3 hitPoint = rayDir * t;
    gl_FragDepth = 0.5f * ((hitPoint.z * proj[2].z + proj[3].z) / -hitPoint.z) + 0.5f;

    // Each half takes the color of the sphere at its end.
    const vec3 baseColor = hasColors
        ? unpackUnorm4x8(colors[along < 0.5f ? f_sphereIds.x : f_sphereIds.y]).rgb
        : lightColor;
    const float lambertCos = dot(normal, -normalize(hitPoint));
    FragColor = vec4(lambertCos * baseColor * diffuseI, 1.0);
    FragID = indexOffset + f_id;
    FragViewDepth = -hitPoint.z;
}
