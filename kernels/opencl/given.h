// What launches take of a few picks among their arguments, which spares the picks a copy to the GPU.

#pragma once

// Most picks that a launch takes so, and what is no pick.
#define GIVEN_PICKS 64
#define NO_PICK 255

// The weights of a launch's rows, and for each the Rounding it alone takes, or EVERY for all that the launch writes.
#define EVERY 2
typedef struct {
    float weights[GIVEN_PICKS];
    uchar taken[GIVEN_PICKS];
} GivenRows;

// Each token's picks in the order they add up, NO_PICK past its last.
typedef struct {
    uchar picks[GIVEN_PICKS];
} GivenOrder;
