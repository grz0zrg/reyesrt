#ifndef RY_MESH_H
#define RY_MESH_H

    #include "common.h"

    struct ryMesh {
        mfloat_t *vertices;
        unsigned int vertices_len;
        mfloat_t *normals;
        unsigned int normals_len;
        mfloat_t *colors;
        unsigned int colors_len;
        mfloat_t *uvs;
        unsigned int uvs_len;
        unsigned int *indices;
        unsigned int indices_len;
    };

    extern struct ryMesh *ry_newMesh();
    extern void ry_delMesh(struct ryMesh *obj);
    extern void ry_loadMesh(struct ryMesh *mesh,
        mfloat_t *vertices, unsigned int vertices_len, 
        mfloat_t *colors, unsigned int colors_len,
        mfloat_t *normals, unsigned int normals_len,
        mfloat_t *uv, unsigned int uv_len,
        unsigned int *indices, unsigned int indices_len, int indices_type_size);

#endif