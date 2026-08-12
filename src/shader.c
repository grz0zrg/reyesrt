#include <stdlib.h>

#include "common.h"
#include "shader.h"
#include "camera.h"

struct ryShader *ry_newShader(
    void (*eval)(mfloat_t *rgba_output, struct ryShader *shader, struct ryCamera *camera, struct ryShaderParams *params)) {
    struct ryShader *shader = (struct ryShader *)malloc(sizeof(struct ryShader));

    shader->side = BACK;

    shader->mode = FILL;
    shader->shading = FLAT;
    shader->blend = NORMAL;
    shader->transparent = 0;
    shader->alpha_test = 0;

    shader->depth_write = 1;
    shader->depth_test = 1;

    shader->user_data = NULL;
    shader->eval = eval;

    return shader;
}

void ry_delShader(struct ryShader *shader) {
    free(shader);
}