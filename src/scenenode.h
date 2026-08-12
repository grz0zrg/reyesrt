// Scene node.
#ifndef RY_SCENENODE_H
#define RY_SCENENODE_H

    #include "3dobject.h"

    /** 
     * @brief a scene node; scene graph primitive
     **/
    struct rySceneNode {
        struct rySceneNode *parent; /**< parent node */
        struct rySceneNode **children; /**< children nodes */
        mint_t children_count; /**< number of children the node contains */
        mint_t children_index;

        struct ryObject **objects; /**< objects contained by this node */
        mint_t object_count; /**< number of objects contained by this node */

        mint_t visible; /**< when 0, the node and its whole subtree are skipped at render time */

        mat4 world;
        mat4 transform;
        mat4 model; /**< world * object */
    };

    extern struct rySceneNode *ry_newSceneNode();
    extern void ry_addSceneNode(struct rySceneNode *sn, struct rySceneNode *child);
    extern void ry_updSceneNode(struct rySceneNode *sn);
    extern void ry_addSceneNodeObject(struct rySceneNode *sn, struct ryObject *object);
    extern void ry_delSceneNodeObject(struct rySceneNode *sn, struct ryObject *object);
    extern void ry_delSceneNode(struct rySceneNode *sn);

#endif