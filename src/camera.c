#include <stdlib.h>

#include "3dmath.h"
#include "common.h"
#include "camera.h"

struct ryCamera *ry_newCamera(mfloat_t fov_y_degree, mfloat_t aspect, mfloat_t n, mfloat_t f) {
    struct ryCamera *cam = (struct ryCamera *)malloc(sizeof(struct ryCamera));

    cam->aspect = aspect;
    cam->near = n;
    cam->far = f;
    cam->fov = fov_y_degree;

    cam->zoom = 1;

    glm_mat4_identity(cam->projection);
    glm_mat4_identity(cam->view);

    glm_vec3_zero(cam->position);
    glm_vec3_zero(cam->target);
    glm_vec3_zero(cam->up);

    cam->viewBox = (vec3 *)malloc(sizeof(vec3) * 2);

    // build
    ry_updCamera(cam);

    vec3 position = { 0.0, 0.0, -1.0 };
    vec3 target = { 0.0, 0.0, 0.0 };
    vec3 up = { 0.0, 1.0, 0.0 };

    // default setup
    glm_lookat(position, target, up, cam->view);

    return cam;
}

void ry_updCamera(struct ryCamera *cam) {
    // the way three.js compute a perspective matrix (so we can have a reference point)
    mfloat_t top = cam->near * tan(glm_rad(cam->fov) * RY_MPRECISE(0.5)) / cam->zoom;
    mfloat_t height = 2 * top;
    mfloat_t width = cam->aspect * height;
    mfloat_t left = -0.5 * width;

    ry_makePerspective(left, left + width, top, top - height, cam->near, cam->far, cam->projection);
    // alternative (works but give slightly different result for the coord system vs three.js cam setup) :
    //glm_perspective(glm_rad(cam->fov), cam->aspect, cam->near, cam->far, cam->projection);

    // setup view frustrum for clipping later on (z bounds are in reversed-Z depth space [0, 1] : far -> 0, near -> 1)
    // min
    cam->viewBox[0][0] = -1;
    cam->viewBox[0][1] = -1;
    cam->viewBox[0][2] = 0;

    // max
    cam->viewBox[1][0] = 1;
    cam->viewBox[1][1] = 1;
    cam->viewBox[1][2] = 1;
}

void ry_updCameraAspect(struct ryCamera *cam, unsigned int width, unsigned int height) {
    cam->aspect = (mfloat_t) width / (mfloat_t) height;

    ry_updCamera(cam);
}

void ry_updCameraLookAt(struct ryCamera *cam, mfloat_t *position, mfloat_t *target, mfloat_t *up) {
    glm_lookat(position, target, up, cam->view);
}

// recover the eye-space distance from a reversed-Z NDC depth (see ry_makePerspective); useful for fog etc. in shaders
mfloat_t ry_cameraEyeDistance(const struct ryCamera *cam, mfloat_t ndc_z) {
    const mfloat_t c = cam->near / (cam->far - cam->near);
    const mfloat_t d = (cam->far * cam->near) / (cam->far - cam->near);

    return d / MFMAX(ndc_z + c, RY_MPRECISE(0.000001));
}

void ry_delCamera(struct ryCamera *cam) {
    free(cam->viewBox);
    free(cam);
}