#ifndef RY_3DOBJECT_H
#define RY_3DOBJECT_H

    #include "shader.h"
    #include "mesh.h"
    #include "grid.h"

    struct ryObject {
        vec3 position;
        vec3 scale;
        vec3 rotation;

        mat4 mpos;
        mat4 mrot;
        mat4 msca;
        mat4 model;

        // associated shader (material)
        struct ryShader *shader;

        // associated mesh
        struct ryMesh *mesh;
        // associated grid
        struct ryGrid *grid;

        // when 0, the object is skipped at render time
        mint_t visible;

        // user data
        void *user_data;
    };

    extern struct ryObject *ry_newObject(mfloat_t *position, mfloat_t *scale, mfloat_t *rotation);
    extern void ry_updateObject(struct ryObject *obj, mfloat_t *position, mfloat_t *scale, mfloat_t *rotation);
    extern void ry_delObject(struct ryObject *obj);

#endif