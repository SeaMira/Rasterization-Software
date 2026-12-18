#ifndef SND_GL_HANDLES_H
#define SND_GL_HANDLES_H

#include <utility>

#include <glad/glad.h>

namespace snd
{

/** Owns one GL object name; created with the DSA entry points, deleted on destruction. */
template <class Policy>
class GlHandle
{
public:
    GlHandle() = default;
    explicit GlHandle(int) { Policy::create(m_id); }
    ~GlHandle() { reset(); }

    GlHandle(const GlHandle&) = delete;
    GlHandle& operator=(const GlHandle&) = delete;
    GlHandle(GlHandle&& other) noexcept : m_id(std::exchange(other.m_id, 0)) {}
    GlHandle& operator=(GlHandle&& other) noexcept
    {
        if (this != &other)
        {
            reset();
            m_id = std::exchange(other.m_id, 0);
        }
        return *this;
    }

    /** Deletes the current object (if any) and creates a new one. */
    void recreate()
    {
        reset();
        Policy::create(m_id);
    }
    void reset()
    {
        if (m_id != 0) Policy::destroy(m_id);
        m_id = 0;
    }
    GLuint id() const { return m_id; }
    explicit operator bool() const { return m_id != 0; }

private:
    GLuint m_id = 0;
};

struct BufferPolicy
{
    static void create(GLuint& id) { glCreateBuffers(1, &id); }
    static void destroy(GLuint id) { glDeleteBuffers(1, &id); }
};
struct TexturePolicy
{
    static void create(GLuint& id) { glCreateTextures(GL_TEXTURE_2D, 1, &id); }
    static void destroy(GLuint id) { glDeleteTextures(1, &id); }
};
struct FramebufferPolicy
{
    static void create(GLuint& id) { glCreateFramebuffers(1, &id); }
    static void destroy(GLuint id) { glDeleteFramebuffers(1, &id); }
};

using GlBuffer = GlHandle<BufferPolicy>;
using GlTexture = GlHandle<TexturePolicy>;
using GlFramebuffer = GlHandle<FramebufferPolicy>;

} // namespace snd

#endif // SND_GL_HANDLES_H
