// What launches take of a few picks among their arguments, which spares the picks a copy to the GPU.

#pragma once

#include <cstdint>

// Most picks that a launch takes so, and what is no pick.
constexpr int GIVEN_PICKS = 64;
constexpr unsigned NO_PICK = 255;

// The weights of a launch's rows, and for each the Rounding it alone takes, or EVERY for all that the launch writes.
constexpr uint8_t EVERY = 2;
struct GivenRows {
    float weights[GIVEN_PICKS];
    uint8_t taken[GIVEN_PICKS];
};

// Each token's picks in the order they add up, NO_PICK past its last.
struct GivenOrder {
    uint8_t picks[GIVEN_PICKS];
};
