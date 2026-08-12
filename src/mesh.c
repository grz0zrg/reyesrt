#include <stdlib.h>
#include <string.h>

#include "common.h"

#include "mesh.h"

struct ryMesh *ry_newMesh() {
    struct ryMesh *mesh = (struct ryMesh *)calloc(1, sizeof(struct ryMesh));

    return mesh;
}

void ry_delMesh(struct ryMesh *mesh) {
    if (mesh->vertices) {
        free(mesh->vertices);
    }
    if (mesh->colors) {
        free(mesh->colors);
    }
    if (mesh->normals) {
        free(mesh->normals);
    }
    if (mesh->uvs) {
        free(mesh->uvs);
    }
    if (mesh->indices) {
        free(mesh->indices);
    }
    free(mesh);
}

void ry_loadMesh(struct ryMesh *mesh,
    mfloat_t *vertices, unsigned int vertices_len, 
    mfloat_t *colors, unsigned int colors_len,
    mfloat_t *normals, unsigned int normals_len,
    mfloat_t *uvs, unsigned int uvs_len,
    unsigned int *indices, unsigned int indices_len, int indices_type_size) {
    if (vertices) {
        mesh->vertices = (mfloat_t *)malloc(sizeof(mfloat_t) * vertices_len * 3);
        memcpy(mesh->vertices, vertices, sizeof(mfloat_t) * vertices_len * 3);
        mesh->vertices_len = vertices_len;
    }
    if (colors) {
        mesh->colors = (mfloat_t *)malloc(sizeof(mfloat_t) * colors_len * 3);
        memcpy(mesh->colors, colors, sizeof(mfloat_t) * colors_len * 3);
        mesh->colors_len = colors_len;
    }
    if (normals) {
        mesh->normals = (mfloat_t *)malloc(sizeof(mfloat_t) * normals_len * 3);
        memcpy(mesh->normals, normals, sizeof(mfloat_t) * normals_len * 3);
        mesh->normals_len = normals_len;
    }
    if (uvs) {
        mesh->uvs = (mfloat_t *)malloc(sizeof(mfloat_t) * uvs_len * 2);
        memcpy(mesh->uvs, uvs, sizeof(mfloat_t) * uvs_len * 2);
        mesh->uvs_len = uvs_len;
    }
    if (indices) {
        mesh->indices = (unsigned int *)malloc(indices_type_size * indices_len);
        memcpy(mesh->indices, indices, indices_type_size * indices_len);
        mesh->indices_len = indices_len;
    }
}