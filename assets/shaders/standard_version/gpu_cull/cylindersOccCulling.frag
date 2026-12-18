#version 460

// gl_FragDepth is window space depth ([0,1], what the depth buffer holds and what the Hi-Z
// culling compares with). Unlike the billboard depth, the hit of the impostor can be farther
// or nearer than the billboard, so no conservative depth layout is promised.

flat in vec3	f_paCamPos; // Extreme 1 position.
flat in vec3	f_pbCamPos; // Extreme 2 position.
smooth in vec3 f_impCamPos;	   // Impostor position in view space.
flat in float	f_cylinderRad;
flat in uint   f_id;

layout(location = 0) out vec4 FragColor; 
layout(location = 1) out uint FragID;

uniform mat4 proj;
uniform uint indexOffset;

vec3 lightColor = vec3(0.01, 1.0, 0.05);
float diffuseI = 0.9;

void main()
{
    // Only consider cylinder body.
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

    if ( h >= 0.f )
	{
        const float t = ( -b - sqrt( h ) ) / a;

		const float y = d2 + t * d1;

        if ( !(y < 0.f || y > d0) )
        {
            vec3 hit	 = rayDir * t;
			vec3 normal = normalize( v0 + hit - v1v0 * y / d0 );

            gl_FragDepth = 0.5f * ((hit.z * proj[2].z + proj[3].z) / -hit.z) + 0.5f;
            const float lambertCos = dot(normal, -normalize(hit));
            FragColor = vec4(lambertCos * lightColor * diffuseI, 1.0);
            FragID = indexOffset + f_id;

        } else discard;

    } else discard;
}