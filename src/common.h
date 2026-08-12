#ifndef RY_COMMON_H
#define RY_COMMON_H

    #include "math.h"
    
    typedef float mfloat_t;
    typedef int mint_t;
    typedef unsigned int muint_t;

    #ifdef RY_DOUBLE_PRECISION
        #define RY_MPRECISE(N) (N)
        #define MROUND round
        #define MCEIL ceil
        #define MFMAX fmax
        #define RY_MPOW pow
    #else
        #define RY_MPRECISE(N) (N##f)
        #define MROUND roundf
        #define MCEIL ceilf
        #define MFMAX fmaxf
        #define RY_MPOW powf
    #endif

#endif