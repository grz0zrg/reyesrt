/**
 * Showcase scene: a micropolygon planetarium.
 *
 * - displaced heightmap terrain (static grid, bilinear displacement, blinn-phong)
 * - planet (adaptive realtime dicing, checker texture) with a morphing
 *   superellipsoid moon on a nested scene node
 * - emissive sun (additive blend + OIT) which carries the point light
 * - asteroid ring rendered as a POINTS torus
 * - waving bézier patch flag on a cylinder + cone mast
 * - tumbling möbius strip
 * - suzanne mesh (SMOOTH shading, vertex colors, perspective correct)
 * - per-vertex depth fog, orbiting camera steered by the mouse
 *
 * Keys : W cycle terrain render mode, T toggle planet transparency,
 *        F toggle depth fog, D toggle depth buffer preview, ESC quit.
 */
#include <sys/stat.h>
#include <signal.h>
#if defined(__x86_64__) || defined(__i386__)
#include <x86intrin.h>
#endif

#include "glfw/fbg_glfw.h"
#include "utils.h"

#include "cwobj.h"

#include "ry.h"

int show_depth_buffer = 0;

struct _fbg *fbg = NULL;
struct _fbg_glfw_context *glfw_context = NULL;

// stuff that must change on window resize
struct _fbg_img *depthbuffer_image = NULL;
mfloat_t *restrict main_depthbuffer = NULL;
struct _fbg_img *renderbuffer_image = NULL;

int keep_running = 1;
void int_handler(int dummy) {
    keep_running = 0;
}

// resources
struct _fbg_font *bbfont = NULL;
struct _fbg_img *bb_font_img = NULL;
struct _fbg_img *colormap = NULL;
struct _fbg_img *heightmap = NULL;
struct _fbg_img *checker = NULL;

struct ryPointLight light;

// depth fog; applied in the shading stage (per vertex like everything else)
int fog_enabled = 1;
vec3 fog_color = { 0.008, 0.01, 0.03 }; // linear
mfloat_t fog_start = 1.5, fog_end = 4.5; // eye-space distances

double xpos = 0, ypos = 0;

struct ryRendererStats stats;

// per-object shading data for the shared shader
struct showcase_shader_data {
    // surface eval function to differentiate for the normals (NULL = mesh / no eval)
    void (*eval_geom)(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv);
    void *eval_user_data;
    mat4 model; // object -> world (updated each frame)

    struct _fbg_img *texture; // NULL = plain white base
    vec3 tint;
    int emissive; // skip lighting
    int use_vertex_color; // multiply by the mesh color attribute
    mfloat_t normal_sign; // orientation of the eval-derived normal (surface dependent)
    int two_sided; // sheet surfaces: light whichever side faces the viewer
    mfloat_t alpha; // premultiplied output alpha when the shader is transparent
};

struct showcase_object {
    struct ryObject *obj;
    struct ryGrid *grid;
    struct ryShader *shader;
    struct showcase_shader_data *data;
    struct rySceneNode *node; // the node the object is attached to
};

#define SHOWCASE_MAX_OBJECTS 12

struct _fragment_user_data {
    struct ryRenderer *renderer;
    struct ryCamera *camera;
    struct rySceneNode *scene;

    struct rySceneNode *sun_node;
    struct rySceneNode *planet_node;
    struct rySceneNode *moon_node;
    struct rySceneNode *ring_node;

    struct showcase_object items[SHOWCASE_MAX_OBJECTS];
    int item_count;

    // named handles into items (animation / toggles)
    struct showcase_object *terrain;
    struct showcase_object *planet;
    struct showcase_object *moon;
    struct showcase_object *sun;
    struct showcase_object *ring;
    struct showcase_object *mobius;
    struct showcase_object *flag;
    struct showcase_object *suzanne;

    struct ryMesh *suzanne_mesh;

    struct _fbg *fbg;

    mint_t frame;
};

void updateDepthBufferPreview(struct _fbg *fbg) {
    if (depthbuffer_image) {
        fbg_freeImage(depthbuffer_image);
    }

    if (renderbuffer_image) {
        fbg_freeImage(renderbuffer_image);
    }

    if (main_depthbuffer) {
        free(main_depthbuffer);
    }

    depthbuffer_image = fbg_createImage(fbg, fbg->width, fbg->height);
    renderbuffer_image = fbg_createImage(fbg, fbg->width, fbg->height);
    main_depthbuffer = calloc(1, fbg->width * fbg->height * sizeof(mfloat_t));
}

void loadResources(struct _fbg *fbg) {
    bb_font_img = fbg_loadPNG(fbg, "32px_roboto_mono_bitmap_font.png");
    bbfont = fbg_createFont(fbg, bb_font_img, 24, 24, 33);
    fbg_textFont(fbg, bbfont);

    colormap = fbg_loadImage(fbg, "colormap.png");
    heightmap = fbg_loadImage(fbg, "heightmap.png");
    checker = fbg_loadImage(fbg, "checker.png");
}

void freeResources() {
    fbg_freeFont(bbfont);
    fbg_freeImage(bb_font_img);

    fbg_freeImage(colormap);
    fbg_freeImage(heightmap);
    fbg_freeImage(checker);
}

// geometry / surface evaluation functions
void terrainEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    ry_planePoint(p, nu, nv);

    // bilinear displacement so the heightfield is smooth in-between texels
    vec4 h;
    ry_sampleBilinear(heightmap->data, heightmap->width, heightmap->height, fbg->components, nu, nv, h);
    p[1] += 0.5 * h[0];
}

void sphereEvalW(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    ry_spherePoint(p, nu, nv);
}

struct moon_params {
    mfloat_t e1, e2;
};
struct moon_params moon_params = { 1, 1 };

void moonEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct moon_params *mp = (struct moon_params *)user_data;
    ry_superellipsoidPoint(p, nu, nv, mp->e1, mp->e2);
}

// stable pseudo-random per grid point
mfloat_t hashUV(mfloat_t u, mfloat_t v, mfloat_t seed) {
    mfloat_t s = sin(u * 127.1 + v * 311.7 + seed) * 43758.5453;
    return s - floor(s);
}

void ringEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    ry_torusPoint(p, nu, nv, 1.0, 0.1);

    // scatter the grid points into a believable dust cloud (POINTS mode)
    p[0] += (hashUV(nu, nv, 1.0) - 0.5) * 0.2;
    p[1] += (hashUV(nu, nv, 2.0) - 0.5) * 0.12;
    p[2] += (hashUV(nu, nv, 3.0) - 0.5) * 0.2;
}

void mobiusEvalW(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    ry_mobiusPoint(p, nu, nv, 0.16, 0.14);
}

void mastEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    ry_cylinderPoint(p, nu, nv, 0.02, 1.0);
}

void tipEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    ry_conePoint(p, nu, nv, 0.06, 0.18);
}

// waving flag; control points animated every frame
mfloat_t flag_cp[16][3];

// blinn-phong on a linear base color (in place), two-sided
void applyLighting(mfloat_t *base, mfloat_t *wp, mfloat_t *normal, struct ryCamera *camera) {
    glm_vec3_normalize(normal);

    vec3 viewDir;
    glm_vec3_sub(camera->position, wp, viewDir);
    glm_vec3_normalize(viewDir);

    vec3 lightDir;
    glm_vec3_sub(light.position, wp, lightDir);
    mfloat_t distance2 = glm_vec3_norm2(lightDir);
    glm_vec3_normalize(lightDir);

    mfloat_t lambertian = fmax(glm_vec3_dot(lightDir, normal), 0);
    mfloat_t specular = 0;

    if (lambertian > 0) {
        vec3 halfDir;
        glm_vec3_add(lightDir, viewDir, halfDir);
        glm_vec3_normalize(halfDir);

        mfloat_t specAngle = fmax(glm_vec3_dot(halfDir, normal), 0);
        specular = pow(specAngle, light.shininess);
    }

    vec3 rdif;
    glm_vec3_scale(light.diffuseColor, lambertian, rdif);
    glm_vec3_mul(light.color, rdif, rdif);
    glm_vec3_scale(rdif, light.power, rdif);
    glm_vec3_divs(rdif, distance2, rdif);
    glm_vec3_add(light.ambientColor, rdif, rdif);

    vec3 rspe;
    glm_vec3_scale(light.specularColor, specular, rspe);
    glm_vec3_mul(light.color, rspe, rspe);
    glm_vec3_scale(rspe, light.power, rspe);
    glm_vec3_divs(rspe, distance2, rspe);

    base[0] = fmin(base[0] * rdif[0] + rspe[0], 1);
    base[1] = fmin(base[1] * rdif[1] + rspe[1], 1);
    base[2] = fmin(base[2] * rdif[2] + rspe[2], 1);
}

// shared shader; texture * tint (* vertex color) then lighting then fog
void showcaseShader(mfloat_t *rgba_result, struct ryShader *shader, struct ryCamera *camera, struct ryShaderParams *params) {
    struct showcase_shader_data *data = (struct showcase_shader_data *)shader->user_data;

    vec4 base = { 1, 1, 1, 1 };
    if (data->texture) {
        ry_sampleBilinear(data->texture->data, data->texture->width, data->texture->height, fbg->components, params->uv[0], params->uv[1], base);

        // decode the sRGB texture to linear (the renderer encodes back on output)
        base[0] = pow(base[0], 2.2);
        base[1] = pow(base[1], 2.2);
        base[2] = pow(base[2], 2.2);
    }

    base[0] *= data->tint[0];
    base[1] *= data->tint[1];
    base[2] *= data->tint[2];

    if (data->use_vertex_color && params->color) {
        base[0] *= params->color[0];
        base[1] *= params->color[1];
        base[2] *= params->color[2];
    }

    if (!data->emissive) {
        vec3 normal = { 0, 0, 0 };
        vec4 wp = { 0, 0, 0, 1 };
        int lit = 0;

        if (data->eval_geom) {
            // normal from finite differences of the surface eval (displacement aware)
            const mfloat_t eps = 0.001;
            vec4 p0, pu, pv;
            data->eval_geom(data->eval_user_data, p0, params->uv[0], params->uv[1]);
            data->eval_geom(data->eval_user_data, pu, params->uv[0] + eps, params->uv[1]);
            data->eval_geom(data->eval_user_data, pv, params->uv[0], params->uv[1] + eps);

            // world space position and normal (tangents cross product)
            glm_mat4_mulv(data->model, p0, wp);

            vec3 tu, tv;
            glm_vec3_sub(pu, p0, tu);
            glm_vec3_sub(pv, p0, tv);
            glm_vec3_cross(tu, tv, normal);
            glm_mat4_mulv3(data->model, normal, 0, normal);
            glm_vec3_scale(normal, data->normal_sign, normal);

            // poles / degenerate tangents give a null normal; skip lighting there
            lit = glm_vec3_norm2(normal) > 1e-12;
        } else if (params->vertice_normal) {
            // mesh path; world position approximated by the object origin (light is far)
            glm_mat4_mulv3(data->model, params->vertice_normal, 0, normal);
            glm_vec3_copy(data->model[3], wp);

            lit = glm_vec3_norm2(normal) > 1e-12;
        }

        if (lit) {
            // sheets (möbius, flag) light whichever side faces the viewer
            if (data->two_sided) {
                vec3 toView;
                glm_vec3_sub(camera->position, wp, toView);
                if (glm_vec3_dot(normal, toView) < 0) {
                    glm_vec3_negate(normal);
                }
            }

            applyLighting(base, wp, normal, camera);
        }
    }

    // premultiplied alpha (transparency toggle / additive sun)
    mfloat_t alpha = shader->transparent ? data->alpha : 1;
    rgba_result[0] = base[0] * alpha;
    rgba_result[1] = base[1] * alpha;
    rgba_result[2] = base[2] * alpha;
    rgba_result[3] = alpha;

    // depth fog; position is the NDC post-divide position so z is reversed-Z depth
    // (additive surfaces fade to nothing instead of to the fog color)
    if (fog_enabled) {
        mfloat_t f = (ry_cameraEyeDistance(camera, params->position[2]) - fog_start) / (fog_end - fog_start);
        f = f < 0 ? 0 : (f > 1 ? 1 : f);

        const int additive = shader->blend == ADDITIVE;
        rgba_result[0] += ((additive ? 0 : fog_color[0] * alpha) - rgba_result[0]) * f;
        rgba_result[1] += ((additive ? 0 : fog_color[1] * alpha) - rgba_result[1]) * f;
        rgba_result[2] += ((additive ? 0 : fog_color[2] * alpha) - rgba_result[2]) * f;
    }
}

// build a grid object + shader + shading data and attach it to a scene node
struct showcase_object *addGridObject(struct _fragment_user_data *fud, struct rySceneNode *node,
    void (*eval)(void *, mfloat_t *, mfloat_t, mfloat_t), void *eval_ud,
    enum RY_GRID_TYPE type, mfloat_t step, mfloat_t shading_rate,
    struct _fbg_img *texture, mfloat_t tr, mfloat_t tg, mfloat_t tb, int emissive,
    enum RenderMode mode, enum CullFace side, enum BlendMode blend, int transparent, mfloat_t alpha,
    mfloat_t *pos, mfloat_t *scale, mfloat_t *rot) {
    struct showcase_object *it = &fud->items[fud->item_count++];

    it->node = node;

    it->grid = ry_newGrid(step, step, type);
    it->grid->eval_geom = eval;
    it->grid->user_data = eval_ud;
    it->grid->shading_rate = shading_rate;
    if (type == RY_GRID_STATIC) {
        ry_computeGrid(it->grid, 0, 0, 1, 1);
    }

    it->data = (struct showcase_shader_data *)calloc(1, sizeof(struct showcase_shader_data));
    it->data->eval_geom = eval;
    it->data->eval_user_data = eval_ud;
    it->data->texture = texture;
    it->data->tint[0] = tr; it->data->tint[1] = tg; it->data->tint[2] = tb;
    it->data->emissive = emissive;
    it->data->normal_sign = 1;
    it->data->alpha = alpha;
    glm_mat4_identity(it->data->model);

    it->shader = ry_newShader(showcaseShader);
    it->shader->mode = mode;
    it->shader->side = side;
    it->shader->shading = FLAT;
    it->shader->blend = blend;
    it->shader->transparent = transparent;
    it->shader->depth_write = (transparent || blend != NORMAL) ? 0 : 1;
    it->shader->user_data = (void *)it->data;

    it->obj = ry_newObject(pos, scale, rot);
    it->obj->grid = it->grid;
    it->obj->shader = it->shader;

    ry_addSceneNodeObject(node, it->obj);

    return it;
}

void *fragmentStart(struct _fbg *fbg) {
    struct _fragment_user_data *fud = calloc(1, sizeof(struct _fragment_user_data));

    fud->fbg = fbg;

    // renderer / camera / scene
    enum RY_RENDERER_OPTIONS options = RY_ENABLE_RENDER_BUFFER | RY_ENABLE_DEPTH_BUFFER | RY_ENABLE_RASTERIZER_BUFFER;
    fud->renderer = ry_newRenderer(fbg->width, fbg->height, options);

    fud->camera = ry_newCamera(50, (mfloat_t)fbg->width / (mfloat_t)fbg->height, 0.01, 1000);
    glm_vec3_copy((vec3){ 0, 0.6, 2.1 }, fud->camera->position);
    glm_vec3_copy((vec3){ 0, 0.2, 0 }, fud->camera->target);
    glm_vec3_copy((vec3){ 0, 1, 0 }, fud->camera->up);
    ry_updCameraLookAt(fud->camera, fud->camera->position, fud->camera->target, fud->camera->up);

    fud->scene = ry_newSceneNode();

    // nodes: sun and planet orbit the scene, the moon orbits the planet (nested)
    fud->sun_node = ry_newSceneNode();
    ry_addSceneNode(fud->scene, fud->sun_node);
    fud->planet_node = ry_newSceneNode();
    ry_addSceneNode(fud->scene, fud->planet_node);
    fud->moon_node = ry_newSceneNode();
    ry_addSceneNode(fud->planet_node, fud->moon_node);
    fud->ring_node = ry_newSceneNode();
    ry_addSceneNode(fud->scene, fud->ring_node);

    // displaced terrain (static grid; W cycles its render mode)
    fud->terrain = addGridObject(fud, fud->scene, terrainEval, NULL,
        RY_GRID_STATIC, 1.0 / 128.0, 0,
        colormap, 1, 1, 1, 0,
        FILL, BACK, NORMAL, 0, 1,
        (vec3){ 0, -0.15, 0 }, (vec3){ 1.1, 1, 1.1 }, (vec3){ 0, 0, 0 });
    fud->terrain->data->normal_sign = -1; // plane tangents cross points down

    // planet (adaptive realtime dicing; T toggles OIT transparency)
    fud->planet = addGridObject(fud, fud->planet_node, sphereEvalW, NULL,
        RY_GRID_DYNAMIC, 1.0 / 32.0, 3,
        checker, 1.0, 0.62, 0.45, 0,
        FILL, DOUBLE, NORMAL, 0, 0.5,
        (vec3){ 0, 0, 0 }, (vec3){ 0.22, 0.22, 0.22 }, (vec3){ 0, 0, 0 });

    // morphing superellipsoid moon (nested orbit)
    fud->moon = addGridObject(fud, fud->moon_node, moonEval, &moon_params,
        RY_GRID_DYNAMIC, 1.0 / 24.0, 3,
        NULL, 0.75, 0.78, 0.85, 0,
        FILL, DOUBLE, NORMAL, 0, 1,
        (vec3){ 0, 0, 0 }, (vec3){ 0.085, 0.085, 0.085 }, (vec3){ 0, 0, 0 });

    // emissive sun; additive blend through the A-buffer, carries the point light
    fud->sun = addGridObject(fud, fud->sun_node, sphereEvalW, NULL,
        RY_GRID_DYNAMIC, 1.0 / 16.0, 6,
        NULL, 1.0, 0.85, 0.4, 1,
        FILL, DOUBLE, ADDITIVE, 1, 0.55,
        (vec3){ 0, 0, 0 }, (vec3){ 0.09, 0.09, 0.09 }, (vec3){ 0, 0, 0 });

    // asteroid ring; a torus rendered as a point cloud
    // (fixed step: adaptive dicing would reshuffle the points whenever the rate changes)
    fud->ring = addGridObject(fud, fud->ring_node, ringEval, NULL,
        RY_GRID_DYNAMIC, 1.0 / 64.0, 0,
        NULL, 0.9, 0.6, 0.3, 1,
        POINTS, DOUBLE, NORMAL, 0, 1,
        (vec3){ 0, 0.25, 0 }, (vec3){ 1.35, 1.35, 1.35 }, (vec3){ 0, 0, 0 });

    // tumbling möbius strip
    fud->mobius = addGridObject(fud, fud->scene, mobiusEvalW, NULL,
        RY_GRID_DYNAMIC, 1.0 / 48.0, 3,
        NULL, 0.3, 0.9, 0.9, 0,
        FILL, DOUBLE, NORMAL, 0, 1,
        (vec3){ -0.45, 0.5, 0.55 }, (vec3){ 1, 1, 1 }, (vec3){ 0, 0, 0 });
    fud->mobius->data->two_sided = 1;

    // flag mast (cylinder + cone tip, static grids)
    struct showcase_object *mast = addGridObject(fud, fud->scene, mastEval, NULL,
        RY_GRID_STATIC, 1.0 / 20.0, 0,
        NULL, 0.8, 0.8, 0.85, 0,
        FILL, DOUBLE, NORMAL, 0, 1,
        (vec3){ -0.72, -0.12, -0.45 }, (vec3){ 1, 0.85, 1 }, (vec3){ 0, 0, 0 });
    mast->data->normal_sign = -1; // cylinder tangents cross points inward
    struct showcase_object *tip = addGridObject(fud, fud->scene, tipEval, NULL,
        RY_GRID_STATIC, 1.0 / 16.0, 0,
        NULL, 0.8, 0.8, 0.85, 0,
        FILL, DOUBLE, NORMAL, 0, 1,
        (vec3){ -0.72, 0.73, -0.45 }, (vec3){ 1, 1, 1 }, (vec3){ 0, 0, 0 });
    tip->data->normal_sign = -1; // cone tangents cross points inward

    // waving bézier patch flag (control points animated per frame)
    for (int i = 0; i < 4; i += 1) {
        for (int j = 0; j < 4; j += 1) {
            flag_cp[ry_bezierPathIndex(i, j)][0] = (mfloat_t)i / 3.0 * 0.55;
            flag_cp[ry_bezierPathIndex(i, j)][1] = (mfloat_t)j / 3.0 * 0.35;
            flag_cp[ry_bezierPathIndex(i, j)][2] = 0;
        }
    }
    fud->flag = addGridObject(fud, fud->scene, ry_bezierPatchEval, flag_cp,
        RY_GRID_DYNAMIC, 1.0 / 24.0, 4,
        NULL, 0.9, 0.15, 0.2, 0,
        FILL, DOUBLE, NORMAL, 0, 1,
        (vec3){ -0.70, 0.38, -0.45 }, (vec3){ 1, 1, 1 }, (vec3){ 0, 20, 0 });
    fud->flag->data->two_sided = 1;

    // suzanne (mesh path; SMOOTH shading + vertex colors, perspective correct)
    cwobj *suzanne = cwobj_load("suzanne.obj", NULL);
    if (suzanne && suzanne->geometry &&
        suzanne->geometry->vertice_n && suzanne->geometry->indice_n &&
        suzanne->geometry->color_n && suzanne->geometry->normal_n && suzanne->geometry->texcoord_n) {
        fud->suzanne_mesh = ry_newMesh();
        ry_loadMesh(fud->suzanne_mesh,
                    &suzanne->geometry->vertice[0], suzanne->geometry->vertice_n,
                    &suzanne->geometry->color[0], suzanne->geometry->color_n,
                    &suzanne->geometry->normal[0], suzanne->geometry->normal_n,
                    &suzanne->geometry->texcoord[0], suzanne->geometry->texcoord_n,
                    &suzanne->geometry->indice[0], suzanne->geometry->indice_n, sizeof(CWOBJ_INDICE_TYPE));

        struct showcase_object *it = &fud->items[fud->item_count++];
        it->node = fud->scene;
        it->grid = NULL;

        it->data = (struct showcase_shader_data *)calloc(1, sizeof(struct showcase_shader_data));
        it->data->texture = NULL;
        it->data->tint[0] = it->data->tint[1] = it->data->tint[2] = 1;
        it->data->use_vertex_color = 1;
        it->data->normal_sign = 1;
        it->data->alpha = 1;
        glm_mat4_identity(it->data->model);

        it->shader = ry_newShader(showcaseShader);
        it->shader->mode = FILL;
        // closed mesh + depth test: DOUBLE renders like correct front-face culling
        // whatever the winding convention of the obj is, back faces lose the depth test
        it->shader->side = DOUBLE;
        it->shader->shading = SMOOTH;
        it->shader->user_data = (void *)it->data;

        it->obj = ry_newObject((vec3){ 0.45, 0.5, 0.5 }, (vec3){ 0.22, 0.22, 0.22 }, (vec3){ 0, 0, 0 });
        it->obj->mesh = fud->suzanne_mesh;
        it->obj->shader = it->shader;

        ry_addSceneNodeObject(fud->scene, it->obj);

        fud->suzanne = it;
    }
    if (suzanne) {
        cwobj_free(suzanne);
    }

    fud->frame = 0;

    return fud;
}

void fragment(struct _fbg *fbg, void *user_data) {
    struct _fragment_user_data *fud = (struct _fragment_user_data *)user_data;

    mfloat_t t = (mfloat_t)fud->frame * 0.01f;

    // orbiting camera; the mouse steers the angle and height
    mfloat_t cam_angle = t * 0.12f + xpos * 0.004f;
    mfloat_t cam_height = 0.6f + ((mfloat_t)ypos - 300.0f) * 0.003f;
    cam_height = cam_height < 0.1f ? 0.1f : (cam_height > 1.6f ? 1.6f : cam_height);
    glm_vec3_copy((vec3){ sin(cam_angle) * 2.1f, cam_height, cos(cam_angle) * 2.1f }, fud->camera->position);
    ry_updCameraLookAt(fud->camera, fud->camera->position, (vec3){ 0, 0.2f, 0 }, (vec3){ 0, 1, 0 });

    // sun orbit (the point light rides it)
    glm_mat4_identity(fud->sun_node->transform);
    glm_rotate_y(fud->sun_node->transform, t * 0.7f, fud->sun_node->transform);
    glm_translate(fud->sun_node->transform, (vec3){ 1.05f, 0.85f + 0.1f * sin(t * 1.3f), 0 });
    mfloat_t pulse = 0.09f * (1.0f + 0.12f * sin(t * 5.0f));
    ry_updateObject(fud->sun->obj, NULL, (vec3){ pulse, pulse, pulse }, NULL);

    // planet orbit + spin, moon nested orbit
    glm_mat4_identity(fud->planet_node->transform);
    glm_rotate_y(fud->planet_node->transform, t * 0.45f, fud->planet_node->transform);
    glm_translate(fud->planet_node->transform, (vec3){ 0.85f, 0.42f, 0 });
    ry_updateObject(fud->planet->obj, NULL, NULL, (vec3){ 0, t * 60.0f, 0 });

    glm_mat4_identity(fud->moon_node->transform);
    glm_rotate_y(fud->moon_node->transform, t * 1.8f, fud->moon_node->transform);
    glm_translate(fud->moon_node->transform, (vec3){ 0.34f, 0.05f, 0 });

    // morphing moon
    moon_params.e1 = 0.9f + 0.6f * sin(t * 0.8f);
    moon_params.e2 = 0.9f + 0.6f * sin(t * 0.63f + 1.7f);

    // asteroid ring slow rotation (slightly tilted)
    glm_mat4_identity(fud->ring_node->transform);
    glm_rotate_x(fud->ring_node->transform, 0.16f, fud->ring_node->transform);
    glm_rotate_y(fud->ring_node->transform, t * 0.1f, fud->ring_node->transform);

    // tumbling möbius / spinning suzanne
    ry_updateObject(fud->mobius->obj, NULL, NULL, (vec3){ t * 30.0f, t * 45.0f, 0 });
    if (fud->suzanne) {
        ry_updateObject(fud->suzanne->obj, NULL, NULL, (vec3){ 0, t * 40.0f, 0 });
    }

    // waving flag; the wave grows toward the free end, the mast end stays fixed
    for (int i = 0; i < 4; i += 1) {
        for (int j = 0; j < 4; j += 1) {
            flag_cp[ry_bezierPathIndex(i, j)][2] = 0.06f * (mfloat_t)i / 3.0f * sin(t * 4.0f + i * 1.4f + j * 0.6f);
        }
    }

    ry_updSceneNode(fud->scene);

    // the point light rides the sun node
    glm_vec3_copy(fud->sun_node->world[3], light.position);

    // object -> world matrices for the shading stage (world space lighting)
    for (int i = 0; i < fud->item_count; i += 1) {
        struct showcase_object *it = &fud->items[i];
        glm_mat4_mul(it->node->world, it->obj->model, it->data->model);
    }

    ry_clrRendererStats(fud->renderer);

    ry_clrRendererDepthBuffer(fud->renderer);
    ry_clrRendererRenderBuffer(fud->renderer);
    ry_clrRendererAlphaBuffer(fud->renderer);

    ry_render(fud->renderer, fud->camera, fud->scene);

    fud->frame += 1;
}

void fragmentStop(struct _fbg *fbg, void *user_data) {
    struct _fragment_user_data *fud = (struct _fragment_user_data *)user_data;

    for (int i = 0; i < fud->item_count; i += 1) {
        struct showcase_object *it = &fud->items[i];
        if (it->grid) {
            ry_delGrid(it->grid);
        }
        ry_delShader(it->shader);
        free(it->data);
        ry_delObject(it->obj);
    }

    if (fud->suzanne_mesh) {
        ry_delMesh(fud->suzanne_mesh);
    }

    ry_delRenderer(fud->renderer);
    ry_delSceneNode(fud->scene);
    ry_delCamera(fud->camera);

    free(fud);
}

void onWindowResize(struct _fbg *fbg, unsigned int new_width, unsigned new_height) {
    updateDepthBufferPreview(fbg);

    int i = 0;
    for (i = 0; i < fbg->parallel_tasks; i += 1) {
        struct _fragment_user_data *user_data = (struct _fragment_user_data *)fbg->fragments[i]->user_data;
        if (user_data) {
            if (user_data->renderer) {
                ry_updRendererBuffer(user_data->renderer, new_width, new_height);
            }
            if (user_data->camera) {
                ry_updCameraAspect(user_data->camera, new_width, new_height);
            }
        }
    }
}

// just like _mm256_shuffle_epi8 but shuffle across lanes
// source : https://github.com/clausecker/24puzzle/blob/master/transposition.c#L111C1-L124C2
#if (defined(__x86_64__) || defined(__i386__)) && defined(__AVX2__) && defined(RY_SINGLE_FLOATING_POINT) && defined(RY_OPTIMIZED) && RY_BPP == 3
static __m256i avxShuffle(__m256i p, __m256i q) {
	__m256i fifteen = _mm256_set1_epi8(15), sixteen = _mm256_set1_epi8(16);
	__m256i plo, phi, qlo, qhi;

	plo = _mm256_permute2x128_si256(p, p, 0x00);
	phi = _mm256_permute2x128_si256(p, p, 0x11);

	qlo = _mm256_or_si256(q, _mm256_cmpgt_epi8(q, fifteen));
	qhi = _mm256_sub_epi8(q, sixteen);

	return _mm256_or_si256(_mm256_shuffle_epi8(plo, qlo), _mm256_shuffle_epi8(phi, qhi));
}
#endif

void copyDepthBuffer(struct _fbg *fbg, const mfloat_t *input_depth_buffer, const mfloat_t *output_depth_buffer, unsigned char *output_buffer) {
    mfloat_t min_depth = 1.0f;
    mfloat_t max_depth = 0.0f;
    for (int i = 0; i < fbg->width * fbg->height; i += 1) {
        mfloat_t depth = input_depth_buffer[i];
        if (depth > 0.0f) {
            if (depth < min_depth) min_depth = depth;
            if (depth > max_depth) max_depth = depth;
        }
    }
    mfloat_t depth_range = max_depth - min_depth;

    int di = 0;
    for (int j = 0; j < fbg->size; j += fbg->components) {
        mfloat_t depth = input_depth_buffer[di];

        if (depth > output_depth_buffer[di]) {
            mfloat_t normalized = (depth_range > 0.0f) ? (depth - min_depth) / depth_range : 1.0f;
            unsigned char d = min(255, normalized * 255.0f);
            output_buffer[j+0] = d;
            output_buffer[j+1] = d;
            output_buffer[j+2] = d;
        }

        di += 1;
    }
}

void fragmentMix(struct _fbg *fbg, unsigned char *buffer, int task_id) {
    const int fragment_index = task_id - 1;

    const struct _fragment_user_data *const fud = (struct _fragment_user_data *)fbg->fragments[fragment_index]->user_data;

    unsigned char *restrict output_buffer = renderbuffer_image->data;
    unsigned char *restrict input_buffer = fud->renderer->renderbuffer;
    mfloat_t *restrict input_depth_buffer = fud->renderer->depthbuffer;
    mfloat_t *restrict output_depth_buffer = main_depthbuffer;

    if (show_depth_buffer) {
        copyDepthBuffer(fbg, input_depth_buffer, output_depth_buffer, depthbuffer_image->data);
    }

#if (defined(__x86_64__) || defined(__i386__)) && defined(__AVX2__) && defined(RY_SINGLE_FLOATING_POINT) && defined(RY_OPTIMIZED)
    const mint_t float_type = sizeof(mfloat_t) / 4;
    const mint_t vec_step = (3 - float_type) * 4;
    const mint_t loop_step = fbg->components * vec_step;
    const mint_t loop_rest = fbg->size % loop_step;
    const mint_t loop_len = fbg->size - loop_rest;
#if RY_BPP == 3
    const __m256i mask_24bpp = _mm256_set_epi8(-1, -1, -1, -1, -1, -1, -1, -1, 28, 28, 28, 24, 24, 24, 20, 20, 20, 16, 16, 16, 12, 12, 12, 8, 8, 8, 4, 4, 4, 0, 0, 0);
#endif
    for (mint_t i = 0; i < loop_len; i += loop_step) {
        // compare z value
        __m256 ymm0 = _mm256_loadu_ps((const mfloat_t *)input_depth_buffer);
        __m256 ymm1 = _mm256_loadu_ps((const mfloat_t *)output_depth_buffer);
        __m256 ymm2 = _mm256_cmp_ps(ymm0, ymm1, _CMP_GT_OS);
#if RY_BPP == 4
        // copy render buffer following mask value
        __m256i ymm3 = _mm256_loadu_si256((const __m256i_u *)input_buffer);
        _mm256_maskstore_epi32((int *)output_buffer, _mm256_castps_si256(ymm2), ymm3);
#else
        __m256i ymm11 = avxShuffle(_mm256_castps_si256(ymm2), mask_24bpp);

        // copy render buffer following mask value
        __m256i ymm3 = _mm256_loadu_si256((const __m256i_u *)input_buffer);
        __m256i ymm12 = _mm256_loadu_si256((const __m256i_u *)output_buffer);
        __m256i ymm13 = _mm256_blendv_epi8(ymm12, ymm3, ymm11);
        _mm256_storeu_si256((__m256i_u *)output_buffer, ymm13);
#endif
        // copy depth
        _mm256_maskstore_ps(output_depth_buffer, _mm256_castps_si256(ymm2), ymm0);

        input_depth_buffer += vec_step;
        output_depth_buffer += vec_step;

        input_buffer += loop_step;
        output_buffer += loop_step;
    }

    // handle arbitrary buffers length; copy rest in case length is not divisible by 24 or 32
    int di = 0;
    for (mint_t i = 0; i < loop_rest; i += fbg->components) {
        mfloat_t depth = input_depth_buffer[di];

        if (depth > output_depth_buffer[di]) {
            output_buffer[i+0] = input_buffer[i+0];
            output_buffer[i+1] = input_buffer[i+1];
            output_buffer[i+2] = input_buffer[i+2];
#if RY_BPP == 4
            output_buffer[i+3] = input_buffer[i+3];
#endif

            output_depth_buffer[di] = depth;
        }

        di += 1;
    }
#else
    int di = 0;
    for (int j = 0; j < fbg->size; j += fbg->components) {
        mfloat_t depth = input_depth_buffer[di];

        if (depth > output_depth_buffer[di]) {
            output_buffer[j+0] = input_buffer[j+0];
            output_buffer[j+1] = input_buffer[j+1];
            output_buffer[j+2] = input_buffer[j+2];

            output_depth_buffer[di] = depth;
        }

        di += 1;
    }
#endif

    stats.tri_count += fud->renderer->stats->tri_count;
    stats.cull_count += fud->renderer->stats->cull_count;
    stats.clip_count += fud->renderer->stats->clip_count;
    stats.skip_count += fud->renderer->stats->skip_count;
}

int main(int argc, char* argv[]) {
    signal(SIGINT, int_handler);

    fbg = fbg_glfwSetup(800, 600, RY_BPP, "REYES RT showcase", 0, 0, 1);
    if (fbg == NULL) {
        return 0;
    }

    glfw_context = fbg->user_context;

    loadResources(fbg);

    fbg_createFragment(fbg, fragmentStart, fragment, fragmentStop, 1);

    fbg_setResizeCallback(fbg, onWindowResize);
    onWindowResize(fbg, fbg->width, fbg->height);

    // light colors; the position rides the sun node (see the fragment function)
    glm_vec3_copy((vec3){ 0, 1, 0 }, light.position);
    glm_vec3_copy((vec3){ 1, 1, 1 }, light.color);
    glm_vec3_copy((vec3){ 0.16, 0.16, 0.2 }, light.ambientColor);
    glm_vec3_copy((vec3){ 1, 0.9, 0.75 }, light.diffuseColor);
    glm_vec3_copy((vec3){ 1, 1, 1 }, light.specularColor);
    light.diffusePower = 0.5;
    light.shininess = 200;
    light.power = 1.5; // distance squared attenuation, the sun orbits ~1.4 unit from the terrain

    int d_key_was = 0, w_key_was = 0, t_key_was = 0, f_key_was = 0;

    do {
        glfwGetCursorPos(glfw_context->window, &xpos, &ypos);

        int escapeKey = glfwGetKey(glfw_context->window, GLFW_KEY_ESCAPE);
        if (escapeKey == GLFW_PRESS) {
            break;
        }

        // toggles; note : shader changes race the worker thread by a frame which is fine for a demo
        int d_key = glfwGetKey(glfw_context->window, GLFW_KEY_D) == GLFW_PRESS;
        if (d_key && !d_key_was) {
            show_depth_buffer = !show_depth_buffer;
        }
        d_key_was = d_key;

        // toggle depth fog
        int f_key = glfwGetKey(glfw_context->window, GLFW_KEY_F) == GLFW_PRESS;
        if (f_key && !f_key_was) {
            fog_enabled = !fog_enabled;
        }
        f_key_was = f_key;

        struct _fragment_user_data *fud0 = (struct _fragment_user_data *)fbg->fragments[0]->user_data;
        if (fud0) {
            // cycle the terrain render mode
            int w_key = glfwGetKey(glfw_context->window, GLFW_KEY_W) == GLFW_PRESS;
            if (w_key && !w_key_was) {
                struct ryShader *ts = fud0->terrain->shader;
                if (ts->mode == FILL) {
                    ts->mode = WIREFRAME_SIDE1; // quad wireframe
                } else if (ts->mode == WIREFRAME_SIDE1) {
                    ts->mode = ALL;
                } else if (ts->mode == ALL) {
                    ts->mode = POINTS;
                } else {
                    ts->mode = FILL;
                }
            }
            w_key_was = w_key;

            // toggle planet transparency (A-buffer OIT path)
            int t_key = glfwGetKey(glfw_context->window, GLFW_KEY_T) == GLFW_PRESS;
            if (t_key && !t_key_was) {
                struct ryShader *ps = fud0->planet->shader;
                ps->transparent = !ps->transparent;
                ps->depth_write = !ps->transparent;
            }
            t_key_was = t_key;
        }

        fbg_glfwClear();

        fbg_clear(fbg, 0);

        fbg_image(fbg, renderbuffer_image, 0, 0);
        if (show_depth_buffer) {
            fbg_imageScale(fbg, depthbuffer_image, 0, 0, 0.25, 0.25);
        }

        fbg_write(fbg, "FPS:", 4, 6);
        fbg_write(fbg, fbg->fps_char, fbg->current_font.glyph_width * 4 + 4, 6);
        fbg_writeValue(fbg, 4, 6 + fbg->current_font.glyph_height * 1, 0, 255, 255, 255, "Triangles: %li", stats.tri_count);
        fbg_writeValue(fbg, 4, 6 + fbg->current_font.glyph_height * 2, 0, 255, 255, 255, "Culled: %li", stats.cull_count);
        fbg_writeValue(fbg, 4, 6 + fbg->current_font.glyph_height * 3, 0, 255, 255, 255, "Clipped: %li", stats.clip_count);

        memset(&stats, 0, sizeof(struct ryRendererStats)); // reset stats

        if (show_depth_buffer) {
            // clear depthbuffer preview
            fbg_drawInto(fbg, depthbuffer_image->data);
            fbg_clear(fbg, 0);
            fbg_drawInto(fbg, NULL);
        }

        // clear renderbuffer
        fbg_drawInto(fbg, renderbuffer_image->data);
        fbg_clear(fbg, 0);
        fbg_drawInto(fbg, NULL);

        memset(main_depthbuffer, 0, fbg->width * fbg->height * sizeof(mfloat_t));

        fbg_draw(fbg, fragmentMix);
        fbg_flip(fbg);
    } while (keep_running && !fbg_glfwShouldClose(fbg));

    fbg_close(fbg);

    freeResources();

    fbg_freeImage(depthbuffer_image);
}
