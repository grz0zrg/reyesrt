#include <stdlib.h>

#include "3dobject.h"

struct ryObject *ry_newObject(mfloat_t *position, mfloat_t *scale, mfloat_t *rotation) {
    struct ryObject *obj = (struct ryObject *)calloc(1, sizeof(struct ryObject));

    glm_vec3_copy(position, obj->position);
    glm_vec3_copy(rotation, obj->rotation);
    glm_vec3_copy(scale, obj->scale);

    ry_updateObject(obj, position, scale, rotation);

    obj->visible = 1;

    obj->shader = NULL;
    obj->user_data = NULL;

    return obj;
}

void ry_updateObject(struct ryObject *obj, mfloat_t *position, mfloat_t *scale, mfloat_t *rotation) {
    if (!position) {
        position = obj->position;
    } else {
        glm_vec3_copy(position, obj->position);
    }

    if (!scale) {
        scale = obj->scale;
    } else {
        glm_vec3_copy(scale, obj->scale);
    }

    if (!rotation) {
        rotation = obj->rotation;
    } else {
        glm_vec3_copy(rotation, obj->rotation);
    }

    glm_translate_make(obj->mpos, position);

    glm_mat4_identity(obj->mrot);
    glm_rotate_x(obj->mrot, glm_rad(rotation[0]), obj->mrot);
    glm_rotate_y(obj->mrot, glm_rad(rotation[1]), obj->mrot);
    glm_rotate_z(obj->mrot, glm_rad(rotation[2]), obj->mrot);

    glm_scale_make(obj->msca, scale);

    // model = T * R * S
    glm_mat4_mul(obj->mrot, obj->msca, obj->model);
    glm_mat4_mul(obj->mpos, obj->model, obj->model);
}

void ry_delObject(struct ryObject *obj) {
    free(obj);
}