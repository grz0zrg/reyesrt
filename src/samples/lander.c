/**
 * PLANETFALL : a lunar-lander around a whole displaced planet.
 *
 * Drop from orbit and touch down softly on one of the beacon pads with the
 * fuel you have; slow (< 0.13) and upright (< 10 degrees) or you crash.
 *
 * - the planet is ONE adaptive-diced realtime grid: a sphere displaced by
 *   the heightmap (radially, mirror wrapped), so the surface is a genuinely
 *   curved function at any zoom, refined as you descend with no LOD pop.
 *   note : a single grid caps the touchdown density at max_dice (this is
 *   the REYES split stage the renderer intentionally lacks), so close-up
 *   terrain is deliberately chunky / retro; PLANET_MAX_DICE below.
 * - the landing pads are flattened inside the eval function itself
 *   (geodesic smoothstep toward the pad height), physics samples the very
 *   same function so collision matches the picture exactly
 * - additive OIT sun (which is the point light: approach on the night side,
 *   land on the terminator), point-cloud dust ring you fall through,
 *   POINTS starfield sphere seen from inside, POINTS explosion on crash
 * - camera zooms with altitude, up vector is the local radial direction
 * - delta-time physics (gravity, thrust, rotation)
 *
 * Keys : LEFT / RIGHT rotate, UP thrust, SPACE next drop,
 *        F fog, D depth buffer preview, W planet render mode, ESC quit.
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

// depth fog (off by default: space is clear; F turns it into descent haze)
int fog_enabled = 0;
vec3 fog_color = { 0.01, 0.012, 0.03 }; // linear
mfloat_t fog_start = 0.6, fog_end = 2.6; // eye-space distances

struct ryRendererStats stats;

// ---- game tuning ----
#define PLANET_AMP 0.08f            // radial displacement amount
#define PLANET_MAX_DICE 192         // dice cap = touchdown terrain density (perf knob)
#define PAD_COUNT 2
#define PAD_ANG 0.05f               // pad angular radius (radians)
#define SHIP_HALF 0.03f             // ship collision half height
#define GRAVITY 0.12f
#define THRUST 0.32f
#define ROT_SPEED 1.8f
#define FUEL_BURN 9.0f
#define START_FUEL 100.0f
#define START_ALT 1.2f
#define LAND_SPEED 0.13f
#define LAND_TILT 0.985f            // cos(~10 degrees)
#define CAM_MIN 0.55f
#define CAM_MAX 3.6f
//

enum { STATE_FLYING = 0, STATE_LANDED, STATE_CRASHED };

// inputs / hud state shared between the main loop and the worker (benign demo races)
int g_rot = 0; // -1 / 0 / 1
int g_thrust = 0;
int g_restart = 0;
int g_score = 0;
int g_state = STATE_FLYING;
int g_landed_on_pad = 0;
mfloat_t g_fuel = START_FUEL;
mfloat_t g_alt = 0;
mfloat_t g_vspeed = 0;
mfloat_t g_hspeed = 0;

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

struct pad {
    vec3 dir; // unit direction from the planet center
    mfloat_t h; // terrain height the pad is flattened to
};
struct pad pads[PAD_COUNT];

struct _fragment_user_data {
    struct ryRenderer *renderer;
    struct ryCamera *camera;
    struct rySceneNode *scene;
    struct rySceneNode *ship_node;
    struct rySceneNode *ring_node;

    struct game_object items[GAME_MAX_OBJECTS];
    int item_count;

    struct game_object *planet;
    struct game_object *exhaust;
    struct game_object *burst_vis;

    // ship state (the gameplay lives in the XZ plane, the planet equator)
    mfloat_t px, pz; // position
    mfloat_t vx, vz; // velocity
    mfloat_t phi;    // orientation relative to the local radial direction

    mfloat_t burst_life;
    vec3 burst_pos;

    // smoothed camera distance
    mfloat_t cam_dist;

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

// ---- planet ----
// mirror wrap so the (non tileable) heightmap repeats seamlessly
mfloat_t mirrorWrap(mfloat_t x) {
    x = fmod(x, 2.0);
    if (x < 0) {
        x += 2.0;
    }
    return x > 1 ? 2 - x : x;
}

// raw terrain height (no pads) in [0, 1]
mfloat_t rawHeight(mfloat_t nu, mfloat_t nv) {
    vec4 h;
    // the heightmap repeats a few times around the sphere (mirrored so the u seam is continuous)
    ry_sampleBilinear(heightmap->data, heightmap->width, heightmap->height, fbg->components, mirrorWrap(nu * 4), mirrorWrap(nv * 2), h);
    return h[0];
}

// terrain height with the landing pads flattened in (geodesic smoothstep)
mfloat_t planetHeight(mfloat_t nu, mfloat_t nv, const mfloat_t *dir) {
    mfloat_t h = rawHeight(nu, nv);

    for (int i = 0; i < PAD_COUNT; i += 1) {
        mfloat_t d = dir[0] * pads[i].dir[0] + dir[1] * pads[i].dir[1] + dir[2] * pads[i].dir[2];
        d = d > 1 ? 1 : (d < -1 ? -1 : d);
        mfloat_t ang = acos(d);
        if (ang < PAD_ANG) {
            mfloat_t t = ang / PAD_ANG;
            t = t * t * (3 - 2 * t);
            h = pads[i].h + (h - pads[i].h) * t;
        }
    }

    return h;
}

// the whole planet: a sphere displaced radially by the heightmap
void planetEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    ry_spherePoint(p, nu, nv);

    mfloat_t r = 1 + PLANET_AMP * planetHeight(nu, nv, p);
    p[0] *= r;
    p[1] *= r;
    p[2] *= r;
}

// surface radius under an arbitrary direction (physics samples the same function)
mfloat_t surfaceRadius(const mfloat_t *dir) {
    mfloat_t nu = atan2(dir[0], dir[2]) / (2 * M_PI);
    if (nu < 0) {
        nu += 1;
    }
    mfloat_t dy = dir[1] > 1 ? 1 : (dir[1] < -1 ? -1 : dir[1]);
    mfloat_t nv = asin(dy) / M_PI + 0.5;

    return 1 + PLANET_AMP * planetHeight(nu, nv, dir);
}

// ---- other surface evals ----
void sphereEvalW(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    ry_spherePoint(p, nu, nv);
}

// stable pseudo-random per grid point
mfloat_t hashUV(mfloat_t u, mfloat_t v, mfloat_t seed) {
    mfloat_t s = sin(u * 127.1 + v * 311.7 + seed) * 43758.5453;
    return s - floor(s);
}

void ringEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    ry_torusPoint(p, nu, nv, 1.0, 0.12);

    // scatter the grid points into a believable dust cloud (POINTS mode)
    p[0] += (hashUV(nu, nv, 1.0) - 0.5) * 0.22;
    p[1] += (hashUV(nu, nv, 2.0) - 0.5) * 0.1;
    p[2] += (hashUV(nu, nv, 3.0) - 0.5) * 0.22;
}

// starfield: jitter the sphere lattice so the stars don't line up in rows
void starEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    mfloat_t ju = nu + (hashUV(nu, nv, 4.0) - 0.5) * (2.0 / 36.0);
    mfloat_t jv = nv + (hashUV(nu, nv, 5.0) - 0.5) * (2.0 / 36.0);
    ry_spherePoint(p, ju, jv);
}

void podEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    ry_superellipsoidPoint(p, nu, nv, 0.8, 0.9);
}

void bellEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    ry_conePoint(p, nu, nv, 0.014, 0.03);
}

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

// shared shader; texture * tint then lighting then fog
void gameShader(mfloat_t *rgba_result, struct ryShader *shader, struct ryCamera *camera, struct ryShaderParams *params) {
    struct game_shader_data *data = (struct game_shader_data *)shader->user_data;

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

    if (!data->emissive && data->eval_geom) {
        // normal from finite differences of the surface eval (displacement aware)
        const mfloat_t eps = 0.001;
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
            applyLighting(base, wp, normal, camera);
        }
    }

    // premultiplied alpha (additive sun / beacons / bursts)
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

void newDrop(struct _fragment_user_data *fud) {
    mfloat_t a = randf(0, 2 * M_PI);
    mfloat_t d = 1 + PLANET_AMP + START_ALT;

    fud->px = sin(a) * d;
    fud->pz = cos(a) * d;

    // slight orbital drift to kill
    mfloat_t drift = randf(0.1, 0.2) * (rand() & 1 ? 1 : -1);
    fud->vx = cos(a) * drift;
    fud->vz = -sin(a) * drift;

    fud->phi = 0;

    g_fuel = START_FUEL;
    g_state = STATE_FLYING;
    g_landed_on_pad = 0;

    fud->burst_life = 0;
    fud->burst_vis->data->alpha = 0;
}

void *fragmentStart(struct _fbg *fbg) {
    struct _fragment_user_data *fud = calloc(1, sizeof(struct _fragment_user_data));

    fud->fbg = fbg;

    srand((unsigned int)time(NULL));

    enum RY_RENDERER_OPTIONS options = RY_ENABLE_RENDER_BUFFER | RY_ENABLE_DEPTH_BUFFER | RY_ENABLE_RASTERIZER_BUFFER;
    fud->renderer = ry_newRenderer(fbg->width, fbg->height, options);

    fud->camera = ry_newCamera(50, (mfloat_t)fbg->width / (mfloat_t)fbg->height, 0.01, 1000);
    glm_vec3_copy((vec3){ 0, 3, 0 }, fud->camera->position);
    glm_vec3_copy((vec3){ 0, 0, 0 }, fud->camera->target);
    glm_vec3_copy((vec3){ 0, 0, 1 }, fud->camera->up);
    ry_updCameraLookAt(fud->camera, fud->camera->position, fud->camera->target, fud->camera->up);

    fud->scene = ry_newSceneNode();
    fud->ship_node = ry_newSceneNode();
    ry_addSceneNode(fud->scene, fud->ship_node);
    fud->ring_node = ry_newSceneNode();
    ry_addSceneNode(fud->scene, fud->ring_node);

    // landing pads on the equator (the gameplay plane); flattened by the eval itself
    mfloat_t pad_angles[PAD_COUNT] = { 0.9, -2.0 };
    for (int i = 0; i < PAD_COUNT; i += 1) {
        glm_vec3_copy((vec3){ sin(pad_angles[i]), 0, cos(pad_angles[i]) }, pads[i].dir);
        mfloat_t nu = pad_angles[i] / (2 * M_PI);
        if (nu < 0) {
            nu += 1;
        }
        pads[i].h = rawHeight(nu, 0.5);
    }

    // the planet (one adaptive-diced displaced sphere; W cycles its render mode)
    fud->planet = addGridObject(fud, fud->scene, planetEval, NULL,
        1.0 / 48.0, 4,
        colormap, 1, 1, 1, 0,
        FILL, NORMAL, 0, 1,
        (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, (vec3){ 0, 0, 0 });
    fud->planet->grid->max_dice = PLANET_MAX_DICE;

    // additive sun; also the point light (approach on the night side)
    addGridObject(fud, fud->scene, sphereEvalW, NULL,
        1.0 / 12.0, 5,
        NULL, 1.0, 0.85, 0.45, 1,
        FILL, ADDITIVE, 1, 0.6,
        (vec3){ 2.6, -0.4, 2.6 }, (vec3){ 0.3, 0.3, 0.3 }, (vec3){ 0, 0, 0 });

    // point-cloud dust ring (the descent falls through it)
    // (fixed step: adaptive dicing would reshuffle the points whenever the rate changes)
    addGridObject(fud, fud->ring_node, ringEval, NULL,
        1.0 / 72.0, 0,
        NULL, 0.55, 0.5, 0.45, 1,
        POINTS, NORMAL, 0, 1,
        (vec3){ 0, 0, 0 }, (vec3){ 1.8, 1.8, 1.8 }, (vec3){ 0, 0, 0 });

    // starfield: a big POINTS sphere seen from inside (jittered lattice)
    addGridObject(fud, fud->scene, starEval, NULL,
        1.0 / 36.0, 0,
        NULL, 0.7, 0.75, 0.9, 1,
        POINTS, NORMAL, 0, 1,
        (vec3){ 0, 0, 0 }, (vec3){ 10, 10, 10 }, (vec3){ 0, 0, 0 });

    // pad beacons (visible from orbit)
    for (int i = 0; i < PAD_COUNT; i += 1) {
        mfloat_t r = 1 + PLANET_AMP * pads[i].h + 0.045;
        addGridObject(fud, fud->scene, sphereEvalW, NULL,
            1.0 / 10.0, 5,
            NULL, 0.3, 0.9, 1.0, 1,
            FILL, ADDITIVE, 1, 0.8,
            (vec3){ pads[i].dir[0] * r, pads[i].dir[1] * r, pads[i].dir[2] * r },
            (vec3){ 0.018, 0.018, 0.018 }, (vec3){ 0, 0, 0 });
    }

    // ship: pod + engine bell + exhaust glow
    addGridObject(fud, fud->ship_node, podEval, NULL,
        1.0 / 14.0, 3,
        NULL, 0.7, 0.72, 0.8, 0,
        FILL, NORMAL, 0, 1,
        (vec3){ 0, 0, 0 }, (vec3){ 0.03, 0.024, 0.03 }, (vec3){ 0, 0, 0 });
    struct game_object *bell = addGridObject(fud, fud->ship_node, bellEval, NULL,
        1.0 / 10.0, 3,
        NULL, 0.55, 0.45, 0.4, 0,
        FILL, NORMAL, 0, 1,
        (vec3){ 0, -0.045, 0 }, (vec3){ 1, 1, 1 }, (vec3){ 0, 0, 0 });
    bell->data->normal_sign = -1; // cone tangents cross points inward
    fud->exhaust = addGridObject(fud, fud->ship_node, sphereEvalW, NULL,
        1.0 / 8.0, 5,
        NULL, 1.0, 0.7, 0.35, 1,
        FILL, ADDITIVE, 1, 0,
        (vec3){ 0, -0.065, 0 }, (vec3){ 0.01, 0.022, 0.01 }, (vec3){ 0, 0, 0 });

    // crash burst (POINTS sphere expanding through the A-buffer)
    fud->burst_vis = addGridObject(fud, fud->scene, sphereEvalW, NULL,
        1.0 / 12.0, 3,
        NULL, 1.0, 0.6, 0.3, 1,
        POINTS, ADDITIVE, 1, 0,
        (vec3){ 0, -10, 0 }, (vec3){ 0.001, 0.001, 0.001 }, (vec3){ 0, 0, 0 });

    fud->cam_dist = CAM_MAX;

    newDrop(fud);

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
        newDrop(fud);
    }

    // local frame (gameplay lives in the XZ plane, the planet equator)
    mfloat_t dist = sqrt(fud->px * fud->px + fud->pz * fud->pz);
    mfloat_t alpha_ang = atan2(fud->px, fud->pz);
    vec3 radial = { fud->px / dist, 0, fud->pz / dist };
    vec3 tangent = { radial[2], 0, -radial[0] };

    // ---- simulation ----
    if (g_state == STATE_FLYING) {
        // rotation
        fud->phi += (mfloat_t)-g_rot * ROT_SPEED * dt;
        fud->phi = fud->phi > M_PI ? fud->phi - 2 * M_PI : (fud->phi < -M_PI ? fud->phi + 2 * M_PI : fud->phi);

        // gravity
        fud->vx -= radial[0] * GRAVITY * dt;
        fud->vz -= radial[2] * GRAVITY * dt;

        // thrust along the ship up axis
        if (g_thrust && g_fuel > 0) {
            mfloat_t beta = alpha_ang + fud->phi;
            fud->vx += sin(beta) * THRUST * dt;
            fud->vz += cos(beta) * THRUST * dt;
            g_fuel -= FUEL_BURN * dt;
            g_fuel = g_fuel < 0 ? 0 : g_fuel;
        }

        fud->px += fud->vx * dt;
        fud->pz += fud->vz * dt;

        // altitude over the very same displacement function the planet renders
        dist = sqrt(fud->px * fud->px + fud->pz * fud->pz);
        radial[0] = fud->px / dist; radial[2] = fud->pz / dist;
        tangent[0] = radial[2]; tangent[2] = -radial[0];

        mfloat_t surface = surfaceRadius(radial);
        g_alt = dist - surface - SHIP_HALF;
        g_vspeed = fud->vx * radial[0] + fud->vz * radial[2];
        g_hspeed = fud->vx * tangent[0] + fud->vz * tangent[2];

        if (g_alt <= 0) {
            // touchdown: slow and upright?
            mfloat_t speed2 = fud->vx * fud->vx + fud->vz * fud->vz;
            int upright = cos(fud->phi) > LAND_TILT;

            // snap onto the surface
            fud->px = radial[0] * (surface + SHIP_HALF);
            fud->pz = radial[2] * (surface + SHIP_HALF);
            fud->vx = fud->vz = 0;

            if (speed2 < LAND_SPEED * LAND_SPEED && upright) {
                g_state = STATE_LANDED;
                g_landed_on_pad = 0;
                for (int i = 0; i < PAD_COUNT; i += 1) {
                    mfloat_t d = radial[0] * pads[i].dir[0] + radial[2] * pads[i].dir[2];
                    if (d > cos(PAD_ANG * 0.7)) {
                        g_landed_on_pad = 1;
                    }
                }
                g_score += g_landed_on_pad ? 100 : 25;
            } else {
                g_state = STATE_CRASHED;
                fud->burst_life = 0.7f;
                glm_vec3_copy((vec3){ fud->px, 0, fud->pz }, fud->burst_pos);
            }
        }
    }

    // ---- visuals ----
    vec3 ship_pos = { fud->px, 0, fud->pz };
    mfloat_t beta = alpha_ang + fud->phi;

    glm_mat4_identity(fud->ship_node->transform);
    glm_translate(fud->ship_node->transform, ship_pos);
    glm_rotate_y(fud->ship_node->transform, beta, fud->ship_node->transform);
    glm_rotate_x(fud->ship_node->transform, M_PI / 2, fud->ship_node->transform);

    // exhaust flicker
    int thrusting = g_state == STATE_FLYING && g_thrust && g_fuel > 0;
    fud->exhaust->data->alpha = thrusting ? 0.55f + 0.25f * sin((mfloat_t)now * 40.0f) : 0;

    // crash burst
    if (fud->burst_life > 0) {
        fud->burst_life -= dt;

        mfloat_t k = 1.0f - fud->burst_life / 0.7f;
        k = k < 0 ? 0 : (k > 1 ? 1 : k);
        mfloat_t s = 0.03f + k * 0.35f;
        fud->burst_vis->data->alpha = 0.8f * (1.0f - k);
        ry_updateObject(fud->burst_vis->obj, fud->burst_pos, (vec3){ s, s, s }, NULL);
    } else {
        fud->burst_vis->data->alpha = 0;
    }

    // dust ring slow drift
    glm_mat4_identity(fud->ring_node->transform);
    glm_rotate_x(fud->ring_node->transform, 0.25f, fud->ring_node->transform);
    glm_rotate_y(fud->ring_node->transform, (mfloat_t)now * 0.06f, fud->ring_node->transform);

    // camera zooms with altitude, up vector is the local radial direction
    mfloat_t target_dist = 0.35f + g_alt * 1.4f;
    target_dist = target_dist < CAM_MIN ? CAM_MIN : (target_dist > CAM_MAX ? CAM_MAX : target_dist);
    fud->cam_dist += (target_dist - fud->cam_dist) * fmin(3.0f * dt, 1);
    glm_vec3_copy((vec3){ fud->px, fud->cam_dist, fud->pz }, fud->camera->position);
    ry_updCameraLookAt(fud->camera, fud->camera->position, ship_pos, radial);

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

    fbg = fbg_glfwSetup(800, 600, RY_BPP, "PLANETFALL", 0, 0, 1);
    if (fbg == NULL) {
        return 0;
    }

    glfw_context = fbg->user_context;

    loadResources(fbg);

    fbg_createFragment(fbg, fragmentStart, fragment, fragmentStop, 1);

    fbg_setResizeCallback(fbg, onWindowResize);
    onWindowResize(fbg, fbg->width, fbg->height);

    // the sun is the light
    glm_vec3_copy((vec3){ 2.6, -0.4, 2.6 }, light.position);
    glm_vec3_copy((vec3){ 1, 1, 1 }, light.color);
    glm_vec3_copy((vec3){ 0.05, 0.05, 0.07 }, light.ambientColor);
    glm_vec3_copy((vec3){ 1, 0.92, 0.8 }, light.diffuseColor);
    glm_vec3_copy((vec3){ 1, 1, 1 }, light.specularColor);
    light.diffusePower = 0.5;
    light.shininess = 200;
    light.power = 5; // distance squared attenuation, the sun is ~2.7 units from the surface

    int d_key_was = 0, w_key_was = 0, f_key_was = 0, space_was = 0;

    do {
        int escapeKey = glfwGetKey(glfw_context->window, GLFW_KEY_ESCAPE);
        if (escapeKey == GLFW_PRESS) {
            break;
        }

        // continuous controls
        int left = glfwGetKey(glfw_context->window, GLFW_KEY_LEFT) == GLFW_PRESS;
        int right = glfwGetKey(glfw_context->window, GLFW_KEY_RIGHT) == GLFW_PRESS;
        g_rot = right - left;

        g_thrust = glfwGetKey(glfw_context->window, GLFW_KEY_UP) == GLFW_PRESS;

        int space = glfwGetKey(glfw_context->window, GLFW_KEY_SPACE) == GLFW_PRESS;
        if (space && !space_was && g_state != STATE_FLYING) {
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
            // cycle the planet render mode (debug fun)
            int w_key = glfwGetKey(glfw_context->window, GLFW_KEY_W) == GLFW_PRESS;
            if (w_key && !w_key_was) {
                struct ryShader *ps = fud0->planet->shader;
                if (ps->mode == FILL) {
                    ps->mode = WIREFRAME_SIDE1;
                } else if (ps->mode == WIREFRAME_SIDE1) {
                    ps->mode = POINTS;
                } else {
                    ps->mode = FILL;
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
        fbg_writeValue(fbg, 4, 6, 0, 255, 255, 255, "FUEL %.0f", g_fuel);
        fbg_writeValue(fbg, 4, 6 + fbg->current_font.glyph_height, 0, 255, 255, 255, "ALT %.2f", g_alt);
        fbg_writeValue(fbg, 4, 6 + fbg->current_font.glyph_height * 2, 0, 255, 255, 255, "VS %.2f", g_vspeed);
        fbg_writeValue(fbg, 4, 6 + fbg->current_font.glyph_height * 3, 0, 255, 255, 255, "HS %.2f", g_hspeed);
        fbg_writeValue(fbg, 4, 6 + fbg->current_font.glyph_height * 4, 0, 255, 255, 255, "SCORE %i", g_score);
        fbg_write(fbg, "FPS:", 4, 6 + fbg->current_font.glyph_height * 5);
        fbg_write(fbg, fbg->fps_char, fbg->current_font.glyph_width * 4 + 4, 6 + fbg->current_font.glyph_height * 5);

        if (g_state == STATE_LANDED) {
            fbg_writeValue(fbg, 0, fbg->height / 2 - fbg->current_font.glyph_height, 2, 255, 255, 255,
                g_landed_on_pad ? "TOUCHDOWN ON PAD +100" : "TOUCHDOWN +25");
            fbg_writeValue(fbg, 0, fbg->height / 2 + 4, 2, 255, 255, 255, "SPACE FOR NEXT DROP");
        } else if (g_state == STATE_CRASHED) {
            fbg_writeValue(fbg, 0, fbg->height / 2 - fbg->current_font.glyph_height, 2, 255, 255, 255, "CRASHED");
            fbg_writeValue(fbg, 0, fbg->height / 2 + 4, 2, 255, 255, 255, "SPACE FOR NEXT DROP");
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
