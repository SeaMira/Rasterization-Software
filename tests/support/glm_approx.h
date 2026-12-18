#pragma once

#include <glm/glm.hpp>
#include "doctest/doctest.h"

#define CHECK_VEC3(actual, expected)                                   \
    do {                                                               \
        const glm::vec3 a_ = (actual);                                 \
        const glm::vec3 e_ = (expected);                               \
        CAPTURE(a_.x); CAPTURE(a_.y); CAPTURE(a_.z);                   \
        CHECK(glm::length(a_ - e_) <= 1e-4f);                          \
    } while (false)
