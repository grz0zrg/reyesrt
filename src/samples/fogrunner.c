/**
 * FOGRUNNER : a small game built on the renderer strongest features.
 *
 * Hover over an endless displaced terrain and collect the glowing orbs
 * before the timer runs out; each orb gives points and a few seconds.
 *
 * - endless terrain: a realtime grid whose eval function samples the
 *   heightmap at a scrolling offset (mirror wrap so it tiles seamlessly),
 *   re-diced and re-lit every frame; the ship hovers by sampling the very
 *   same function so it matches the displacement exactly
 * - orbs and collect bursts: emissive additive spheres through the A-buffer
 *   (OIT), the bursts are POINTS mode spheres expanding and fading out
 * - adaptive dicing everywhere (orbs / bursts LOD with distance)
 * - depth fog as gameplay: pickups and terrain emerge from the fog
 * - the point light rides the ship (headlight pool in the fog)
 * - ship assembled from parametric parts (superellipsoid + cone + glows)
 *   on a scene node, banking and pitching with the controls
 * - delta-time simulation (frame rate independent)
 *
 * Keys : LEFT / RIGHT steer, UP / DOWN speed, SPACE restart,
 *        F toggle fog, D depth buffer preview, W terrain render mode, ESC quit.
 */
#include <sys/stat.h>
#include <signal.h>
#include <string.h>
#include <time.h>
#if defined(__x86_64__) || defined(__i386__)
#include <x86intrin.h>
#endif

#include "glfw/fbg_glfw.h"
#include "utils.h"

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

struct ryPointLight light;

// depth fog; applied in the shading stage (per vertex like everything else)
int fog_enabled = 1;
vec3 fog_color = { 0.008, 0.01, 0.03 }; // linear
mfloat_t fog_start = 1.0, fog_end = 3.2; // eye-space distances

struct ryRendererStats stats;

// ---- game tuning ----
#define TERRAIN_SCALE 1.4f
#define TERRAIN_Y -0.25f
#define TERRAIN_STEP (1.0 / 128.0)
#define SHIP_V 0.62f
#define SHIP_HOVER 0.12f
#define ORB_COUNT 5
#define BURST_COUNT 3
#define START_TIME 45.0f
#define ORB_TIME_BONUS 4.0f
#define ORB_RADIUS 0.11f
#define BASE_SPEED 0.12f
#define STEER_SPEED 0.35f
//

// inputs / hud state shared between the main loop and the worker (benign demo races)
int g_steer = 0; // -1 / 0 / 1
int g_accel = 0; // -1 / 0 / 1
int g_restart = 0;
int g_score = 0;
mfloat_t g_time_left = START_TIME;
mfloat_t g_speed_mul = 1;
int g_game_over = 0;

// terrain scrolling offset (in heightmap v space; advanced by the worker)
mfloat_t g_scroll = 0;
// scroll snapped to whole grid cells; the lattice only ever samples cell-aligned
// offsets so each quad keeps a frozen shading while the fractional cell rides
// the terrain object transform (kills the FLAT shading shimmer on scroll)
mfloat_t g_scroll_snap = 0;

// per-object shading data for the shared shader
struct game_shader_data {
    // surface eval function to differentiate for the normals (NULL = unlit-only paths)
    void (*eval_geom)(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv);
    void *eval_user_data;
    mat4 model; // object -> world (updated each frame)

    struct _fbg_img *texture; // NULL = plain white base
    vec3 tint;
    int emissive; // skip lighting
    mfloat_t normal_sign; // orientation of the eval-derived normal (surface dependent)
    mfloat_t normal_eps; // finite differences step for the normals (>= a heightmap texel or bilinear gradients snap)
    mfloat_t specular; // specular multiplier
    int scroll_uv; // sample the texture in the scrolling terrain feature space
    mfloat_t alpha; // premultiplied output alpha when the shader is transparent
};

struct game_object {
    struct ryObject *obj;
    struct ryGrid *grid;
    struct ryShader *shader;
    struct game_shader_data *data;
    struct rySceneNode *node; // the node the object is attached to
};

#define GAME_MAX_OBJECTS 16

struct orb {
    struct game_object *vis;
    mfloat_t u; // heightmap space
    mfloat_t v;
    mfloat_t y; // world height (cached at spawn)
};

struct burst {
    struct game_object *vis;
    vec3 pos;
    mfloat_t life; // seconds remaining, <= 0 inactive
};

struct _fragment_user_data {
    struct ryRenderer *renderer;
    struct ryCamera *camera;
    struct rySceneNode *scene;
    struct rySceneNode *ship_node;

    struct game_object items[GAME_MAX_OBJECTS];
    int item_count;

    struct game_object *terrain;
    struct game_object *glow_left;
    struct game_object *glow_right;

    struct orb orbs[ORB_COUNT];
    struct burst bursts[BURST_COUNT];

    // ship state
    mfloat_t ship_u;
    mfloat_t ship_alt;
    mfloat_t bank;
    mfloat_t pitch;

    // smoothed camera
    mfloat_t cam_x;
    mfloat_t cam_y;

    double last_time;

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
}

void freeResources() {
    fbg_freeFont(bbfont);
    fbg_freeImage(bb_font_img);

    fbg_freeImage(colormap);
    fbg_freeImage(heightmap);
}

// ---- terrain ----
// mirror wrap so the (non tileable) heightmap repeats seamlessly
mfloat_t mirrorWrap(mfloat_t x) {
    x = fmod(x, 2.0);
    if (x < 0) {
        x += 2.0;
    }
    return x > 1 ? 2 - x : x;
}

// displacement height in plane-local space (before the terrain object transform)
mfloat_t terrainHeight(mfloat_t nu, mfloat_t hv) {
    vec4 h;
    ry_sampleBilinear(heightmap->data, heightmap->width, heightmap->height, fbg->components, mirrorWrap(nu), mirrorWrap(hv), h);
    return h[0] * 0.5;
}

// endless terrain: grid v scrolls through the heightmap (world flows toward the camera)
void terrainEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    ry_planePoint(p, nu, nv);
    p[1] += terrainHeight(nu, nv - g_scroll_snap);
}

// world position of a point standing on the terrain (u plane-local, hv heightmap space)
void terrainWorld(mfloat_t u, mfloat_t hv, mfloat_t *out) {
    out[0] = (u * 2 - 1) * TERRAIN_SCALE;
    out[1] = TERRAIN_Y + terrainHeight(u, hv);
    out[2] = ((hv + g_scroll) * 2 - 1) * TERRAIN_SCALE;
}

// ---- ship / pickups surface evals ----
void shipBodyEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    ry_superellipsoidPoint(p, nu, nv, 0.55, 0.85);
}

void noseEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    ry_conePoint(p, nu, nv, 0.028, 0.075);
}

void sphereEvalW(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    ry_spherePoint(p, nu, nv);
}

// blinn-phong on a linear base color (in place)
void applyLighting(mfloat_t *base, mfloat_t *wp, mfloat_t *normal, struct ryCamera *camera, mfloat_t spec_mul) {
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
    glm_vec3_scale(light.specularColor, specular * spec_mul, rspe);
    glm_vec3_mul(light.color, rspe, rspe);
    glm_vec3_scale(rspe, light.power, rspe);
    glm_vec3_divs(rspe, distance2, rspe);

    base[0] = fmin(base[0] * rdif[0] + rspe[0], 1);
    base[1] = fmin(base[1] * rdif[1] + rspe[1], 1);
    base[2] = fmin(base[2] * rdif[2] + rspe[2], 1);
}

// shared shader; texture * tint then lighting then fog
void gameShader(mfloat_t *rgba_result, struct ryShader *shader, struct ryCamera *camera, struct ryShaderParams *params) {
    struct game_shader_data *data = (struct game_shader_data *)shader->user_data;

    vec4 base = { 1, 1, 1, 1 };
    if (data->texture) {
        mfloat_t tu = params->uv[0];
        mfloat_t tv = params->uv[1];
        if (data->scroll_uv) {
            // the texture rides the scrolling terrain (same feature space as the displacement)
            tu = mirrorWrap(tu);
            tv = mirrorWrap(tv - g_scroll_snap);
        }
        ry_sampleBilinear(data->texture->data, data->texture->width, data->texture->height, fbg->components, tu, tv, base);

        // decode the sRGB texture to linear (the renderer encodes back on output)
        base[0] = pow(base[0], 2.2);
        base[1] = pow(base[1], 2.2);
        base[2] = pow(base[2], 2.2);
    }

    base[0] *= data->tint[0];
    base[1] *= data->tint[1];
    base[2] *= data->tint[2];

    if (!data->emissive && data->eval_geom) {
        // normal from finite differences of the surface eval (displacement aware)
        const mfloat_t eps = data->normal_eps;
        vec4 p0, pu, pv;
        data->eval_geom(data->eval_user_data, p0, params->uv[0], params->uv[1]);
        data->eval_geom(data->eval_user_data, pu, params->uv[0] + eps, params->uv[1]);
        data->eval_geom(data->eval_user_data, pv, params->uv[0], params->uv[1] + eps);

        // world space position and normal (tangents cross product)
        vec4 wp;
        glm_mat4_mulv(data->model, p0, wp);

        vec3 tu, tv, normal;
        glm_vec3_sub(pu, p0, tu);
        glm_vec3_sub(pv, p0, tv);
        glm_vec3_cross(tu, tv, normal);
        glm_mat4_mulv3(data->model, normal, 0, normal);
        glm_vec3_scale(normal, data->normal_sign, normal);

        // poles / degenerate tangents give a null normal; skip lighting there
        if (glm_vec3_norm2(normal) > 1e-12) {
            applyLighting(base, wp, normal, camera, data->specular);
        }
    }

    // premultiplied alpha (additive orbs / bursts)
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
struct game_object *addGridObject(struct _fragment_user_data *fud, struct rySceneNode *node,
    void (*eval)(void *, mfloat_t *, mfloat_t, mfloat_t), void *eval_ud,
    mfloat_t step, mfloat_t shading_rate,
    struct _fbg_img *texture, mfloat_t tr, mfloat_t tg, mfloat_t tb, int emissive,
    enum RenderMode mode, enum BlendMode blend, int transparent, mfloat_t alpha,
    mfloat_t *pos, mfloat_t *scale, mfloat_t *rot) {
    struct game_object *it = &fud->items[fud->item_count++];

    it->node = node;

    it->grid = ry_newGrid(step, step, RY_GRID_DYNAMIC);
    it->grid->eval_geom = eval;
    it->grid->user_data = eval_ud;
    it->grid->shading_rate = shading_rate;

    it->data = (struct game_shader_data *)calloc(1, sizeof(struct game_shader_data));
    it->data->eval_geom = eval;
    it->data->eval_user_data = eval_ud;
    it->data->texture = texture;
    it->data->tint[0] = tr; it->data->tint[1] = tg; it->data->tint[2] = tb;
    it->data->emissive = emissive;
    it->data->normal_sign = 1;
    it->data->normal_eps = 0.001;
    it->data->specular = 1;
    it->data->alpha = alpha;
    glm_mat4_identity(it->data->model);

    it->shader = ry_newShader(gameShader);
    it->shader->mode = mode;
    it->shader->side = DOUBLE;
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

mfloat_t randf(mfloat_t a, mfloat_t b) {
    return a + (b - a) * ((mfloat_t)rand() / (mfloat_t)RAND_MAX);
}

void spawnOrb(struct orb *orb, mfloat_t local_v) {
    orb->u = randf(0.18, 0.82);
    orb->v = local_v - g_scroll; // heightmap space; the orb sticks to the terrain feature
    orb->y = TERRAIN_Y + terrainHeight(orb->u, orb->v) + SHIP_HOVER;
}

void resetGame(struct _fragment_user_data *fud) {
    g_score = 0;
    g_time_left = START_TIME;
    g_speed_mul = 1;
    g_game_over = 0;

    fud->ship_u = 0.5;
    fud->ship_alt = TERRAIN_Y + 0.4;
    fud->bank = 0;
    fud->pitch = 0;

    for (int i = 0; i < ORB_COUNT; i += 1) {
        spawnOrb(&fud->orbs[i], 0.05 + (mfloat_t)i * (0.85 / (mfloat_t)ORB_COUNT));
    }

    for (int i = 0; i < BURST_COUNT; i += 1) {
        fud->bursts[i].life = 0;
        fud->bursts[i].vis->data->alpha = 0; // discarded through the alpha test
    }
}

void *fragmentStart(struct _fbg *fbg) {
    struct _fragment_user_data *fud = calloc(1, sizeof(struct _fragment_user_data));

    fud->fbg = fbg;

    srand((unsigned int)time(NULL));

    enum RY_RENDERER_OPTIONS options = RY_ENABLE_RENDER_BUFFER | RY_ENABLE_DEPTH_BUFFER | RY_ENABLE_RASTERIZER_BUFFER;
    fud->renderer = ry_newRenderer(fbg->width, fbg->height, options);

    fud->camera = ry_newCamera(50, (mfloat_t)fbg->width / (mfloat_t)fbg->height, 0.01, 1000);
    glm_vec3_copy((vec3){ 0, 0.55, 1.5 }, fud->camera->position);
    glm_vec3_copy((vec3){ 0, 0, 0 }, fud->camera->target);
    glm_vec3_copy((vec3){ 0, 1, 0 }, fud->camera->up);
    ry_updCameraLookAt(fud->camera, fud->camera->position, fud->camera->target, fud->camera->up);

    fud->scene = ry_newSceneNode();
    fud->ship_node = ry_newSceneNode();
    ry_addSceneNode(fud->scene, fud->ship_node);

    // endless terrain (realtime; the eval function scrolls, W cycles its render mode)
    fud->terrain = addGridObject(fud, fud->scene, terrainEval, NULL,
        TERRAIN_STEP, 0,
        colormap, 1, 1, 1, 0,
        FILL, NORMAL, 0, 1,
        (vec3){ 0, TERRAIN_Y, 0 }, (vec3){ TERRAIN_SCALE, 1, TERRAIN_SCALE }, (vec3){ 0, 0, 0 });
    fud->terrain->shader->side = BACK;
    fud->terrain->data->normal_sign = -1; // plane tangents cross points down
    fud->terrain->data->scroll_uv = 1; // the texture scrolls with the displacement
    // wider differences (half a grid cell) so the normal averages across heightmap
    // texel boundaries; at sub-texel eps the bilinear gradient snaps per texel
    // while scrolling and the flat-shaded quads blink
    fud->terrain->data->normal_eps = TERRAIN_STEP * 0.5;
    fud->terrain->data->specular = 0.15; // shininess 200 amplifies any normal jump

    // ship: superellipsoid body + cone nose + two additive engine glows
    addGridObject(fud, fud->ship_node, shipBodyEval, NULL,
        1.0 / 16.0, 3,
        NULL, 0.55, 0.65, 0.8, 0,
        FILL, NORMAL, 0, 1,
        (vec3){ 0, 0, 0 }, (vec3){ 0.055, 0.018, 0.075 }, (vec3){ 0, 0, 0 });
    struct game_object *nose = addGridObject(fud, fud->ship_node, noseEval, NULL,
        1.0 / 12.0, 3,
        NULL, 0.85, 0.35, 0.3, 0,
        FILL, NORMAL, 0, 1,
        (vec3){ 0, 0.004, -0.06 }, (vec3){ 1, 1, 1 }, (vec3){ -90, 0, 0 });
    nose->data->normal_sign = -1; // cone tangents cross points inward
    fud->glow_left = addGridObject(fud, fud->ship_node, sphereEvalW, NULL,
        1.0 / 8.0, 5,
        NULL, 0.4, 0.7, 1.0, 1,
        FILL, ADDITIVE, 1, 0.6,
        (vec3){ -0.028, 0, 0.07 }, (vec3){ 0.012, 0.012, 0.012 }, (vec3){ 0, 0, 0 });
    fud->glow_right = addGridObject(fud, fud->ship_node, sphereEvalW, NULL,
        1.0 / 8.0, 5,
        NULL, 0.4, 0.7, 1.0, 1,
        FILL, ADDITIVE, 1, 0.6,
        (vec3){ 0.028, 0, 0.07 }, (vec3){ 0.012, 0.012, 0.012 }, (vec3){ 0, 0, 0 });

    // orbs (emissive additive pickups, adaptive dicing)
    for (int i = 0; i < ORB_COUNT; i += 1) {
        fud->orbs[i].vis = addGridObject(fud, fud->scene, sphereEvalW, NULL,
            1.0 / 12.0, 4,
            NULL, 1.0, 0.8, 0.3, 1,
            FILL, ADDITIVE, 1, 0.7,
            (vec3){ 0, 0, 0 }, (vec3){ 0.05, 0.05, 0.05 }, (vec3){ 0, 0, 0 });
    }

    // collect bursts (POINTS spheres expanding through the A-buffer)
    for (int i = 0; i < BURST_COUNT; i += 1) {
        fud->bursts[i].vis = addGridObject(fud, fud->scene, sphereEvalW, NULL,
            1.0 / 12.0, 3,
            NULL, 1.0, 0.75, 0.35, 1,
            POINTS, ADDITIVE, 1, 0,
            (vec3){ 0, -10, 0 }, (vec3){ 0.001, 0.001, 0.001 }, (vec3){ 0, 0, 0 });
    }

    resetGame(fud);

    fud->last_time = 0;
    fud->frame = 0;

    return fud;
}

void fragment(struct _fbg *fbg, void *user_data) {
    struct _fragment_user_data *fud = (struct _fragment_user_data *)user_data;

    // frame rate independent simulation
    double now = glfwGetTime();
    mfloat_t dt = fud->last_time > 0 ? (mfloat_t)(now - fud->last_time) : 0.016f;
    dt = dt > 0.1f ? 0.1f : dt;
    fud->last_time = now;

    if (g_restart) {
        g_restart = 0;
        resetGame(fud);
    }

    // ---- simulation ----
    if (!g_game_over) {
        // speed control + scrolling world
        g_speed_mul += (mfloat_t)g_accel * 0.8f * dt;
        g_speed_mul = g_speed_mul < 0.6f ? 0.6f : (g_speed_mul > 2.2f ? 2.2f : g_speed_mul);
        g_scroll += BASE_SPEED * g_speed_mul * dt;

        // steering
        fud->ship_u += (mfloat_t)g_steer * STEER_SPEED * dt;
        fud->ship_u = fud->ship_u < 0.12f ? 0.12f : (fud->ship_u > 0.88f ? 0.88f : fud->ship_u);

        g_time_left -= dt;
        if (g_time_left <= 0) {
            g_time_left = 0;
            g_game_over = 1;
        }
    }

    // grid-snapped scrolling: whole cells go into the eval offset, the fractional
    // cell translates the terrain object (world position stays exactly continuous)
    g_scroll_snap = floor(g_scroll / TERRAIN_STEP) * TERRAIN_STEP;
    mfloat_t scroll_frac = g_scroll - g_scroll_snap;
    ry_updateObject(fud->terrain->obj, (vec3){ 0, TERRAIN_Y, scroll_frac * 2 * TERRAIN_SCALE }, NULL, NULL);

    // ship hovers over the terrain (sampling the very same displacement function)
    vec3 ship_pos;
    terrainWorld(fud->ship_u, SHIP_V - g_scroll, ship_pos);
    ship_pos[1] += SHIP_HOVER + 0.015f * sin((mfloat_t)now * 3.0f); // hover bob
    fud->ship_alt += (ship_pos[1] - fud->ship_alt) * fmin(10.0f * dt, 1);
    ship_pos[1] = fud->ship_alt;

    // banking / pitching toward the controls
    fud->bank += ((mfloat_t)-g_steer * 0.45f - fud->bank) * fmin(6.0f * dt, 1);
    fud->pitch += ((g_speed_mul - 1.0f) * 0.18f - fud->pitch) * fmin(4.0f * dt, 1);

    glm_mat4_identity(fud->ship_node->transform);
    glm_translate(fud->ship_node->transform, ship_pos);
    glm_rotate_z(fud->ship_node->transform, fud->bank, fud->ship_node->transform);
    glm_rotate_x(fud->ship_node->transform, fud->pitch, fud->ship_node->transform);

    // engine glows pulse with speed
    mfloat_t glow = 0.012f * (1.0f + 0.3f * (g_speed_mul - 1.0f) + 0.15f * sin((mfloat_t)now * 20.0f));
    ry_updateObject(fud->glow_left->obj, NULL, (vec3){ glow, glow, glow }, NULL);
    ry_updateObject(fud->glow_right->obj, NULL, (vec3){ glow, glow, glow }, NULL);

    // orbs: drift with the world, collect on contact, respawn behind the fog
    for (int i = 0; i < ORB_COUNT; i += 1) {
        struct orb *orb = &fud->orbs[i];

        mfloat_t local_v = orb->v + g_scroll;
        if (local_v > 1.02f) {
            spawnOrb(orb, randf(0.0f, 0.12f)); // missed; back into the fog
            local_v = orb->v + g_scroll;
        }

        vec3 pos = { (orb->u * 2 - 1) * TERRAIN_SCALE, orb->y, (local_v * 2 - 1) * TERRAIN_SCALE };

        // pulse
        mfloat_t s = 0.05f * (1.0f + 0.12f * sin((mfloat_t)now * 6.0f + (mfloat_t)i));
        ry_updateObject(orb->vis->obj, pos, (vec3){ s, s, s }, NULL);

        if (!g_game_over) {
            vec3 d;
            glm_vec3_sub(pos, ship_pos, d);
            if (glm_vec3_norm2(d) < ORB_RADIUS * ORB_RADIUS) {
                g_score += 1;
                g_time_left += ORB_TIME_BONUS;

                // fire a burst at the orb position
                for (int k = 0; k < BURST_COUNT; k += 1) {
                    if (fud->bursts[k].life <= 0) {
                        fud->bursts[k].life = 0.5f;
                        glm_vec3_copy(pos, fud->bursts[k].pos);
                        break;
                    }
                }

                spawnOrb(orb, randf(0.0f, 0.12f));
            }
        }
    }

    // bursts: POINTS spheres expanding and fading out
    for (int i = 0; i < BURST_COUNT; i += 1) {
        struct burst *burst = &fud->bursts[i];
        if (burst->life > 0) {
            burst->life -= dt;

            mfloat_t k = 1.0f - burst->life / 0.5f; // 0 -> 1
            k = k < 0 ? 0 : (k > 1 ? 1 : k);
            mfloat_t s = 0.03f + k * 0.28f;
            burst->vis->data->alpha = 0.7f * (1.0f - k);
            ry_updateObject(burst->vis->obj, burst->pos, (vec3){ s, s, s }, NULL);
        } else {
            // alpha 0 is discarded by the alpha test before rasterization
            burst->vis->data->alpha = 0;
            ry_updateObject(burst->vis->obj, NULL, (vec3){ 0.001f, 0.001f, 0.001f }, NULL);
        }
    }

    // headlight pool: the point light rides the ship
    glm_vec3_copy((vec3){ ship_pos[0], ship_pos[1] + 0.4f, ship_pos[2] + 0.25f }, light.position);

    // smoothed chase camera
    fud->cam_x += (ship_pos[0] * 0.55f - fud->cam_x) * fmin(4.0f * dt, 1);
    fud->cam_y += ((fud->ship_alt * 0.5f + 0.42f) - fud->cam_y) * fmin(4.0f * dt, 1);
    glm_vec3_copy((vec3){ fud->cam_x, fud->cam_y, 1.5f }, fud->camera->position);
    ry_updCameraLookAt(fud->camera, fud->camera->position,
        (vec3){ ship_pos[0] * 0.85f, fud->ship_alt * 0.6f, -0.1f }, (vec3){ 0, 1, 0 });

    ry_updSceneNode(fud->scene);

    // object -> world matrices for the shading stage (world space lighting)
    for (int i = 0; i < fud->item_count; i += 1) {
        struct game_object *it = &fud->items[i];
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
        struct game_object *it = &fud->items[i];
        ry_delGrid(it->grid);
        ry_delShader(it->shader);
        free(it->data);
        ry_delObject(it->obj);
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

    fbg = fbg_glfwSetup(800, 600, RY_BPP, "FOGRUNNER", 0, 0, 1);
    if (fbg == NULL) {
        return 0;
    }

    glfw_context = fbg->user_context;

    loadResources(fbg);

    fbg_createFragment(fbg, fragmentStart, fragment, fragmentStop, 1);

    fbg_setResizeCallback(fbg, onWindowResize);
    onWindowResize(fbg, fbg->width, fbg->height);

    // light colors; the position rides the ship (see the fragment function)
    glm_vec3_copy((vec3){ 0, 1, 0 }, light.position);
    glm_vec3_copy((vec3){ 1, 1, 1 }, light.color);
    glm_vec3_copy((vec3){ 0.1, 0.1, 0.13 }, light.ambientColor);
    glm_vec3_copy((vec3){ 1, 0.9, 0.75 }, light.diffuseColor);
    glm_vec3_copy((vec3){ 1, 1, 1 }, light.specularColor);
    light.diffusePower = 0.5;
    light.shininess = 200;
    light.power = 0.35; // distance squared attenuation, the light hovers ~0.5 unit above the terrain

    int d_key_was = 0, w_key_was = 0, f_key_was = 0, space_was = 0;

    do {
        int escapeKey = glfwGetKey(glfw_context->window, GLFW_KEY_ESCAPE);
        if (escapeKey == GLFW_PRESS) {
            break;
        }

        // continuous controls
        int left = glfwGetKey(glfw_context->window, GLFW_KEY_LEFT) == GLFW_PRESS;
        int right = glfwGetKey(glfw_context->window, GLFW_KEY_RIGHT) == GLFW_PRESS;
        g_steer = right - left;

        int up = glfwGetKey(glfw_context->window, GLFW_KEY_UP) == GLFW_PRESS;
        int down = glfwGetKey(glfw_context->window, GLFW_KEY_DOWN) == GLFW_PRESS;
        g_accel = up - down;

        int space = glfwGetKey(glfw_context->window, GLFW_KEY_SPACE) == GLFW_PRESS;
        if (space && !space_was && g_game_over) {
            g_restart = 1;
        }
        space_was = space;

        // toggles; note : shader changes race the worker thread by a frame which is fine for a demo
        int d_key = glfwGetKey(glfw_context->window, GLFW_KEY_D) == GLFW_PRESS;
        if (d_key && !d_key_was) {
            show_depth_buffer = !show_depth_buffer;
        }
        d_key_was = d_key;

        int f_key = glfwGetKey(glfw_context->window, GLFW_KEY_F) == GLFW_PRESS;
        if (f_key && !f_key_was) {
            fog_enabled = !fog_enabled;
        }
        f_key_was = f_key;

        struct _fragment_user_data *fud0 = (struct _fragment_user_data *)fbg->fragments[0]->user_data;
        if (fud0) {
            // cycle the terrain render mode (debug fun)
            int w_key = glfwGetKey(glfw_context->window, GLFW_KEY_W) == GLFW_PRESS;
            if (w_key && !w_key_was) {
                struct ryShader *ts = fud0->terrain->shader;
                if (ts->mode == FILL) {
                    ts->mode = WIREFRAME_SIDE1;
                } else if (ts->mode == WIREFRAME_SIDE1) {
                    ts->mode = POINTS;
                } else {
                    ts->mode = FILL;
                }
            }
            w_key_was = w_key;
        }

        fbg_glfwClear();

        fbg_clear(fbg, 0);

        fbg_image(fbg, renderbuffer_image, 0, 0);
        if (show_depth_buffer) {
            fbg_imageScale(fbg, depthbuffer_image, 0, 0, 0.25, 0.25);
        }

        // HUD
        fbg_writeValue(fbg, 4, 6, 0, 255, 255, 255, "SCORE %i", g_score);
        fbg_writeValue(fbg, 4, 6 + fbg->current_font.glyph_height, 0, 255, 255, 255, "TIME %.1f", g_time_left);
        fbg_writeValue(fbg, 4, 6 + fbg->current_font.glyph_height * 2, 0, 255, 255, 255, "SPEED x%.1f", g_speed_mul);
        fbg_write(fbg, "FPS:", 4, 6 + fbg->current_font.glyph_height * 3);
        fbg_write(fbg, fbg->fps_char, fbg->current_font.glyph_width * 4 + 4, 6 + fbg->current_font.glyph_height * 3);
        fbg_writeValue(fbg, 4, 6 + fbg->current_font.glyph_height * 4, 0, 255, 255, 255, "TRI %li", stats.tri_count);

        if (g_game_over) {
            fbg_writeValue(fbg, 0, fbg->height / 2 - fbg->current_font.glyph_height, 2, 255, 255, 255, "GAME OVER - SCORE %i", g_score);
            fbg_writeValue(fbg, 0, fbg->height / 2 + 4, 2, 255, 255, 255, "SPACE TO RESTART");
        }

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
