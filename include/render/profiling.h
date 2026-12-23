#ifndef RENDER_PROFILING_H
#define RENDER_PROFILING_H

/**
 * @file profiling.h
 * @brief Marks that tell the profiler where each pass starts and ends (docs/profiler.md).
 *
 * With RASTER_PROFILER=OFF, the default, every mark is empty and the profiler is neither
 * downloaded nor compiled. verification/check_profiler_off.py proves that the machine code is
 * then the one of a copy without marks; it needs each mark alone on its line.
 *
 * Names must be string literals.
 */
#if defined(PF_ENABLED)
#include <rastersoft_profiler/marks.h>
#else
#define PF_SESSION(folder, loader) ((void)0)
#define PF_META(key, value) ((void)0)
#define PF_FRAME() ((void)0)
#define PF_STEP(measured, pathPosition) ((void)0)
#define PF_POSE(position, front, up, fovY) ((void)0)
#define PF_MD_FRAME(frame) ((void)0)
#define PF_CAPTURE() ((void)0)
#define PF_CPU(name) ((void)0)
#define PF_GL(name) ((void)0)
#define PF_CUDA(name) ((void)0)
#define PF_PUSH_CUDA(name) ((void)0)
#define PF_POP() ((void)0)
#define PF_VALUE(name, number) ((void)0)
#define PF_MEMORY(label) ((void)0)
#define PF_SM_RECORD(megabytes) ((void)0)
#define PF_GL_LOADER(loader) (loader)
#endif

#endif // RENDER_PROFILING_H
