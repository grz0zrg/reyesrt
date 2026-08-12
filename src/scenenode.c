#include <stdlib.h>

#include "scenenode.h"

struct rySceneNode *ry_newSceneNode() {
    struct rySceneNode *sn = (struct rySceneNode *)calloc(1, sizeof(struct rySceneNode));

    // allocate for 2 childs at first
    sn->children_count = 2;
    sn->children_index = 0;
    sn->children = (struct rySceneNode **)calloc(sn->children_count, sizeof(struct rySceneNode *));

    sn->objects = NULL;
    sn->object_count = 0;

    sn->visible = 1;

    glm_mat4_identity(sn->world);
    glm_mat4_identity(sn->transform);

    return sn;
}

void ry_addSceneNode(struct rySceneNode *sn, struct rySceneNode *child) {
    if (sn->children_index >= sn->children_count) {
        // grow children array
        sn->children = (struct rySceneNode **)realloc(sn->children, (sn->children_count * 2) * sizeof(struct rySceneNode *));
        sn->children_count = sn->children_count * 2;
    }

    sn->children[sn->children_index++] = child;

    child->parent = sn;
}

void ry_updSceneNode(struct rySceneNode *sn) {
    if (sn->parent) {
        glm_mat4_mul(sn->parent->world, sn->transform, sn->world);
    } else {
        glm_mat4_copy(sn->transform, sn->world);
    }

    for (int i = 0; i < sn->children_index; i += 1) {
        struct rySceneNode *children = sn->children[i];
        if (children) {
            ry_updSceneNode(children);
        }
    }
}

void ry_addSceneNodeObject(struct rySceneNode *sn, struct ryObject *object) {
    sn->objects = (struct ryObject **)realloc(sn->objects, (sn->object_count + 1) * sizeof(struct ryObject *));
    sn->objects[sn->object_count] = object;

    sn->object_count += 1;
}

void ry_delSceneNodeObject(struct rySceneNode *sn, struct ryObject *object) {
    for (int i = 0; i < sn->object_count; i += 1) {
        struct ryObject *o = sn->objects[i];
        if (o == object) {
            sn->objects[i] = NULL;

            struct ryObject **newObjects = NULL;
            newObjects = (struct ryObject **)realloc(newObjects, (sn->object_count - 1) * sizeof(struct ryObject *));
            int k = 0;
            for (int j = 0; j < sn->object_count; j += 1) {
                if (sn->objects[j]) {
                    newObjects[k] = sn->objects[j];
                    k += 1;
                }
            }

            sn->object_count -= 1;

            free(sn->objects);
            sn->objects = newObjects;
        }
    }
}

void ry_delSceneNode(struct rySceneNode *sn) {
    for (int i = 0; i < sn->children_index; i += 1) {
        struct rySceneNode *children = sn->children[i];
        if (children) {
            ry_delSceneNode(children);
        }
    }

    free(sn->objects);
    free(sn->children);
    free(sn);
}