#ifndef RY_CAMERA_H
#define RY_CAMERA_H

    #include "cglm/cglm.h"
    #include "common.h"

    struct ryCamera {
        vec3 *viewBox; // frustrum

        vec3 position;
        vec3 target;
        vec3 up;

        mat4 projection;
        mat4 view;

        mfloat_t aspect;
        mfloat_t near;
        mfloat_t far;
        mfloat_t fov;

        mfloat_t zoom;
    };

    extern struct ryCamera *ry_newCamera(mfloat_t fov_y_degree, mfloat_t aspect, mfloat_t n, mfloat_t f);
    // update projection matrix: Must be called after any parameters change.
    extern void ry_updCamera(struct ryCamera *cam);
    extern void ry_updCameraAspect(struct ryCamera *cam, unsigned int width, unsigned int height);
    extern void ry_updCameraLookAt(struct ryCamera *cam, mfloat_t *position, mfloat_t *target, mfloat_t *up);
    // recover the eye-space distance from a reversed-Z NDC depth (useful for fog etc. in shaders)
    extern mfloat_t ry_cameraEyeDistance(const struct ryCamera *cam, mfloat_t ndc_z);
    extern void ry_delCamera(struct ryCamera *cam);

#endif