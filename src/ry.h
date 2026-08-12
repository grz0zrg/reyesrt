#ifndef RY_H
#define RY_H

    #include "renderer.h"
    #include "3dobject.h"
    #include "3dmath.h"
    #include "geom.h"
    #include "sampler.h"

    struct ryPointLight {
        vec3 position;
        vec3 color;

        vec3 ambientColor;
        vec3 diffuseColor;
        mfloat_t diffusePower;
        vec3 specularColor;
        mfloat_t shininess;

        mfloat_t power;
    };

#endif