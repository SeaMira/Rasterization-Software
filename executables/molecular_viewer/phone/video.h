#ifndef MOLECULAR_VIEWER_PHONE_VIDEO_H
#define MOLECULAR_VIEWER_PHONE_VIDEO_H

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include <glad/glad.h>

namespace viewer
{

/**
 * Turns images of the card into H.264 with the circuit that NVIDIA cards have for it (NVENC), which is not the one
 * that draws. The image never goes to the memory of the computer: OpenGL leaves it at the size that travels, CUDA
 * copies it, and another thread waits for the card and compresses.
 */
class PhoneVideo
{
public:
    struct Order
    {
        int width = 0, height = 0;  ///< Of the video. Even, and not more than most().
        int kbps = 5000;
        int framesPerSecond = 60;
        bool key = false;           ///< Complete, without needing any earlier one.
        uint32_t time = 0;          ///< In 1/90000 s.
        uint32_t gesture = 0;
    };

    struct Frame
    {
        std::string h264;
        Order order;
        double waitMs = 0.0;    ///< Until the card had drawn and copied it.
        double encodeMs = 0.0;
    };

    /**
     * With the OpenGL context.
     * @param most Largest width and height that it will get.
     * @param give Gets each image, in the other thread.
     * @throws std::runtime_error if this card or its driver cannot do it.
     */
    PhoneVideo(int most, std::function<void(Frame)> give);
    ~PhoneVideo();  ///< With the OpenGL context.
    PhoneVideo(const PhoneVideo&) = delete;
    PhoneVideo& operator=(const PhoneVideo&) = delete;

    int most() const;
    /** True while another image would only wait. */
    bool busy() const;
    /** What went wrong in the other thread; empty if all is well. After that nothing else comes out. */
    std::string problem() const;
    /** @param texture GL_RGB8 with row 0 at the bottom. @throws std::runtime_error */
    void start(GLuint texture, int width, int height, const Order& order);

private:
    struct State;
    std::unique_ptr<State> m_state;
};

}  // namespace viewer

#endif
