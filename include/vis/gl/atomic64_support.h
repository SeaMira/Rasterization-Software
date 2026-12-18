#ifndef ATOMIC64_SUPPORT_H
#define ATOMIC64_SUPPORT_H

#include <cstdlib>
#include <cstring>
#include <iostream>

#include <glad/glad.h>

/**
 * @brief Checks whether compute shaders can run atomicMin on 64-bit integers.
 *
 * Requires GL_ARB_gpu_shader_int64 and GL_NV_shader_atomic_int64. Setting the
 * environment variable RS_NO_ATOMIC64 to anything forces the answer to false, so
 * the fallback path can be tested on hardware that has the extensions.
 *
 * Needs a current OpenGL context.
 */
inline bool supportsShaderAtomicInt64()
{
    if (std::getenv("RS_NO_ATOMIC64") != nullptr)
    {
        std::cout << "RS_NO_ATOMIC64 is set: not using 64-bit shader atomics." << std::endl;
        return false;
    }

    bool int64 = false;
    bool atomicInt64 = false;
    GLint extensionCount = 0;
    glGetIntegerv(GL_NUM_EXTENSIONS, &extensionCount);
    for (GLint i = 0; i < extensionCount; ++i)
    {
        const char* name = reinterpret_cast<const char*>(glGetStringi(GL_EXTENSIONS, i));
        if (std::strcmp(name, "GL_ARB_gpu_shader_int64") == 0) int64 = true;
        else if (std::strcmp(name, "GL_NV_shader_atomic_int64") == 0) atomicInt64 = true;
    }

    if (!(int64 && atomicInt64))
        std::cout << "64-bit shader atomics are not supported by this driver." << std::endl;
    return int64 && atomicInt64;
}

#endif // ATOMIC64_SUPPORT_H
