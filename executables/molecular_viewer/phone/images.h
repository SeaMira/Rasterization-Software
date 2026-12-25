#ifndef MOLECULAR_VIEWER_PHONE_IMAGES_H
#define MOLECULAR_VIEWER_PHONE_IMAGES_H

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <glad/glad.h>

#include "server.h"

namespace viewer
{

/**
 * Turns images of the card into JPEG without making the drawing wait: the card copies the image to a buffer, the
 * next frame finds it ready, and another thread compresses it. Meanwhile the card may already copy the next one.
 */
class PhoneImages
{
public:
    struct Order
    {
        int width = 0, height = 0;  ///< Of the JPEG.
        float quality = 0.6f;       ///< 0..1
        bool sharp = false;
        bool onlyIfChanged = false; ///< Forget it if it looks like the last sharp one.
        uint32_t gesture = 0;
        uint32_t time = 0;
        size_t window = 0;
    };

    struct Result
    {
        bool changed = true;  ///< False: there is no image, because it was like the last sharp one.
        PhoneImage image;
    };

    /** @param give Gets every result as soon as it is ready, in the other thread. */
    explicit PhoneImages(std::function<void(Result)> give);
    ~PhoneImages();  ///< With the OpenGL context.
    PhoneImages(const PhoneImages&) = delete;
    PhoneImages& operator=(const PhoneImages&) = delete;

    /** True while the card still has a copy that nobody took. */
    bool busy() const { return m_ready != nullptr; }
    /** @param texture GL_RGB8 with row 0 at the bottom, of @p width by @p height. */
    void start(GLuint texture, int width, int height, const Order& order);
    /** Passes to the other thread what the card has copied. Call it every frame. */
    void collect();

private:
    void compress();

    // OpenGL side
    GLuint m_from = 0, m_to = 0, m_small = 0, m_buffer = 0;
    int m_smallWidth = 0, m_smallHeight = 0;
    GLsync m_ready = nullptr;
    Order m_order;  ///< Of the copy that the card is making.

    // Other thread
    std::mutex m_mutex;
    std::condition_variable m_wake;
    bool m_stopping = false;
    struct Work
    {
        Order order;
        std::vector<uint8_t> pixels;  ///< BGR, row 0 at the top, rows of a multiple of 4 bytes.
    };
    std::optional<Work> m_waiting;
    std::vector<uint8_t> m_spare;      ///< Memory of an older image, to use it again.
    std::vector<uint8_t> m_lastSharp;  ///< Only the other thread uses it.
    std::function<void(Result)> m_give;
    std::thread m_thread;
};

}  // namespace viewer

#endif
