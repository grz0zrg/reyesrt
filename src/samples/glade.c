/**
 * GLADE : a summer night in an overgrown graveyard, walked at eye level.
 *
 * Like ABYSS there is not a single mesh or texture here, only eval functions
 * the renderer dices into micropolygons and a shader stage that colors them.
 * The theme is greenery, and the interesting part is that every green thing in
 * frame is the *same* three ideas repeated at different scales.
 *
 * - the GROUND is one displaced plane. The displacement is value noise (an
 *   integer hash, no image), and the very same groundHeight() the eval calls is
 *   what roots the grass, plants the trees, floats the mist and carries the
 *   camera : nothing is ever placed against a surface that was authored twice.
 * - GRASS is one grid per blade, a few thousand of them. A blade is a ribbon
 *   swept along a circular arc, folded into a shallow keel across its width so
 *   it catches the light instead of reading as a flat sliver. The wind is a
 *   travelling wave sampled once per blade per frame at its root, so a gust
 *   crosses the clearing as a wave rather than shaking everything in unison.
 *   The blade frame is analytic, so the shader gets an exact normal out of one
 *   sincos rather than the three eval_geom calls a finite-difference normal
 *   costs : at this object count that is the whole ball game.
 * - TREES are grown at startup by a small recursive routine into tapered tubes
 *   (a quadratic bezier axis, a ridged radius) plus lumpy canopy blobs. Trunk
 *   and canopy sway from one shared function of height, evaluated per vertex in
 *   the branch eval and per object for the blobs, so the crown never slides off
 *   the branch that carries it.
 * - FIREFLIES are the point of the whole thing. They are a point cloud, but
 *   they are also the only interesting light in the scene : the sample keeps
 *   its own little array of them and the shader accumulates the nearest few as
 *   real attenuated point lights on top of the moon. Grass and bark actually
 *   flicker as they drift past, which no amount of additive blending would buy.
 * - the HEADSTONES are superellipsoids, which is the one primitive that gives
 *   you a flat faced slab and a round shouldered top out of two exponents. They
 *   are laid in rows and then knocked about, because a random scatter of stones
 *   reads as rubble and it is the surviving regularity that says somebody put
 *   them there. Each is its own scene node, so a cross hangs its bar off the
 *   same transform as its post.
 * - the MOON is lit as an actual sphere rather than drawn as a shape: its light
 *   arrives from near enough across our line of sight to read as a half, rolled
 *   off upright and tipped a few degrees past half on purpose, which is what
 *   bows the terminator into an ellipse instead of a straight cut.
 * - MIST is a transparent sheet riding the ground contour, alpha carved out of
 *   the same noise, through the A-buffer.
 *
 * The scene graph carries the visibility switches : each layer hangs off its
 * own node so G / T / B / M turn grass, trees, fireflies and mist off at the
 * node, and the grass additionally switches individual blade objects off by
 * distance and by facing every frame. The HUD shows how many of the objects
 * survived that pass.
 *
 * Keys : UP / DOWN walk, LEFT / RIGHT turn (idle drifts on its own),
 *        G grass, T trees, B fireflies, M mist, W ground render mode,
 *        SPACE pause, F fog, D depth preview, ESC quit.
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

struct ryRendererStats stats;

// ---- tuning ----
#define GROUND_SCALE 30.0f      // half extent of the ground plane, in meters
#define GROUND_SPLIT 5          // ... cut into this many patches per axis, see below
#define MIST_SCALE 18.0f

#define GRASS_BLADES 6000
#define GRASS_FIELD 9.0f        // blades are scattered over this radius
#define GRASS_CULL 6.5f         // and switched off past this distance
#define GRASS_NEAR 2.5f         // finer dice inside this one
#define GRASS_MID 4.5f

#define TREE_COUNT 8
#define TREE_BRANCHES 12        // 1 trunk + 3 limbs + 6 twigs, with room to spare
#define TREE_CANOPY 8

#define FIREFLY_COUNT 72
#define FIREFLY_LIGHTS 6        // how many of them actually light the scene
#define FIREFLY_RANGE 3.4f      // and how far each one reaches

// one sheet, not two: measured over ten second averages the mist was the single
// most expensive layer in the scene (+29% frame rate with it off) for by far the
// least on screen, which is what a full screen transparent surface costs when
// every fragment it covers is an A-buffer allocation
#define MIST_SHEETS 1

#define STONE_ROWS 4
#define STONE_COLS 4
#define STONE_COUNT (STONE_ROWS * STONE_COLS)

#define WALK_LIMIT 4.5f         // the camera stays in the clearing
#define EYE_HEIGHT 1.55f

// sky + stars + moon + fireflies + ground + mist + grass + trees
#define FX_MAX_OBJECTS (8 + GROUND_SPLIT * GROUND_SPLIT + MIST_SHEETS + FIREFLY_COUNT \
    + STONE_COUNT * 2 + GRASS_BLADES + TREE_COUNT * (TREE_BRANCHES + TREE_CANOPY))

// depth fog; the horizon of the sky dome is this color, so the clearing just
// dissolves into it
int fog_enabled = 1;
vec3 fog_color = { 0.020, 0.034, 0.030 }; // linear
mfloat_t fog_start = 3.5, fog_end = 26.0; // eye-space distances

struct ryPointLight light; // the moon

// shared clock (the evals are pure functions of it) and wind envelope
mfloat_t g_now = 0;
mfloat_t g_gust = 1;
int g_paused = 0;

// camera basis, republished each frame for the camera facing firefly glow
vec3 g_cam_right = { 1, 0, 0 };
vec3 g_cam_up = { 0, 1, 0 };

enum { KIND_SKY = 0, KIND_STARS, KIND_MOON, KIND_HALO, KIND_GROUND, KIND_GRASS,
       KIND_BARK, KIND_LEAF, KIND_STONE, KIND_FIREFLY, KIND_MIST };

// the moon: where it hangs, and where its own light comes from. That second
// direction is what makes it a half moon rather than a disc -- it is built
// perpendicular to the line of sight, so the terminator runs straight down the
// middle of the face we see.
vec3 g_moon_pos;
vec3 g_moon_sun;

struct fx_data {
    void (*eval_geom)(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv);
    void *eval_user_data;
    mat4 model; // object -> world, refreshed each frame for world space shading

    int kind;
    vec3 tint;
    mfloat_t alpha;
    mfloat_t emission;  // skips lighting entirely at 1
    mfloat_t specular;
    mfloat_t wrap;      // wrapped diffuse width; thin things light from behind
    mfloat_t normal_eps;
};

struct fx_object {
    struct ryObject *obj;
    struct ryGrid *grid;
    struct ryShader *shader;
    struct fx_data *data;
    struct rySceneNode *node;
};

// one grass blade. The object transform is a pure translation to `root`, which
// is why the shader can treat local space as world space plus that offset and
// skip the matrix entirely.
struct blade_conf {
    vec3 root;
    mfloat_t cyaw, syaw;  // the horizontal direction the blade leans toward
    mfloat_t height;
    mfloat_t width;
    mfloat_t bend;        // total lean over the blade, radians (wind included)
    mfloat_t keel;        // fold depth across the width, as a fraction of it
    mfloat_t hue;         // 0 deep and blue-green .. 1 dry and yellow
};

// one branch: a tapered tube swept along a quadratic bezier, in tree local space
struct branch_conf {
    vec3 base;
    vec3 ctrl;
    vec3 tip;
    vec3 ref;             // stable reference for the tube frame
    mfloat_t r0, r1;
    mfloat_t ridges;      // bark ridge count around the trunk
    mfloat_t phase;       // sway phase, shared with the rest of the tree
    mfloat_t sway;        // sway amplitude
};

// one canopy blob: a lumpy sphere, centered by its object transform
struct canopy_conf {
    vec3 center;          // tree local, before sway
    mfloat_t radius;
    mfloat_t squash;
    mfloat_t seed;
};

struct tree {
    struct rySceneNode *node;
    vec3 pos;             // world, for the facing cull

    struct branch_conf branch[TREE_BRANCHES];
    int branch_count;

    struct canopy_conf canopy[TREE_CANOPY];
    struct fx_object *canopy_obj[TREE_CANOPY];
    int canopy_count;

    mfloat_t phase;
    mfloat_t sway;
};

struct firefly {
    vec3 home;
    vec3 pos;
    mfloat_t phase;
    mfloat_t rate;
    mfloat_t bright;      // blink envelope, 0 .. 1
    mfloat_t glow;        // world radius of the plotted halo, kept screen sized
};

// the handful of fireflies promoted to real lights this frame
struct firefly_light {
    vec3 pos;
    mfloat_t bright;
};

struct mist_conf {
    mfloat_t height;
    mfloat_t phase;
    mfloat_t drift;
};

// one ground patch: which slice of the plane it covers
struct ground_conf {
    mfloat_t u0, v0, span;
};

// One piece of cut stone. The half extents live here rather than in the object
// scale on purpose: a headstone is a very anisotropic box, and a non uniform
// scale in the model matrix would need an inverse transpose to carry normals
// through it. Baking the size into the eval leaves the transform a rotation and
// a translation, which normals survive untouched.
struct stone_conf {
    mfloat_t w, h, d;
    mfloat_t e1, e2;   // superellipsoid roundness: domed or flat top, flat faces
    mfloat_t seed;
    mfloat_t lichen;
};

// a camera facing disc, used for the moon's halo
struct halo_conf {
    vec3 pos;
    mfloat_t radius;
};

struct _fragment_user_data {
    struct ryRenderer *renderer;
    struct ryCamera *camera;
    struct rySceneNode *scene;

    // one node per layer, so a key press can hide a whole layer at the node
    struct rySceneNode *sky_node;
    struct rySceneNode *grass_node;
    struct rySceneNode *tree_node;
    struct rySceneNode *fly_node;
    struct rySceneNode *grave_node;
    struct rySceneNode *mist_node;

    struct fx_object items[FX_MAX_OBJECTS];
    int item_count;

    struct ground_conf ground[GROUND_SPLIT * GROUND_SPLIT];
    struct fx_object *ground_obj[GROUND_SPLIT * GROUND_SPLIT];

    struct blade_conf blade[GRASS_BLADES];
    struct fx_object *blade_obj[GRASS_BLADES];

    struct fx_object *fly_obj[FIREFLY_COUNT];

    struct tree tree[TREE_COUNT];

    struct stone_conf stone[STONE_COUNT * 2];
    int stone_count;

    struct rySceneNode *stone_node[STONE_COUNT];
    vec3 stone_pos[STONE_COUNT];
    int stone_node_count;

    struct halo_conf moon_halo;

    struct mist_conf mist[MIST_SHEETS];

    // walk state
    mfloat_t cam_x, cam_z, cam_yaw;
    mfloat_t bob;

    int visible_items;

    double last_time;

    struct _fbg *fbg;

    mint_t frame;
};

// inputs, shared with the worker (benign demo races)
int g_walk = 0;
int g_turn = 0;

struct firefly g_fly[FIREFLY_COUNT];
struct firefly_light g_light[FIREFLY_LIGHTS];
int g_light_count = 0;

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
}

void freeResources() {
    fbg_freeFont(bbfont);
    fbg_freeImage(bb_font_img);
}

// ---- small math ----
mfloat_t clamp01(mfloat_t x) {
    return x < 0 ? 0 : (x > 1 ? 1 : x);
}

mfloat_t smooth01(mfloat_t x) {
    x = clamp01(x);
    return x * x * (3.0f - 2.0f * x);
}

mfloat_t mixf(mfloat_t a, mfloat_t b, mfloat_t t) {
    return a + (b - a) * t;
}

// integer hash. The sin() hash the other samples use is fine for a few thousand
// point sprites but the ground noise calls this several times per vertex over a
// grid that dices into five figures, and there it is worth the swap.
mfloat_t hash2i(int x, int y) {
    unsigned int h = (unsigned int)x * 374761393u + (unsigned int)y * 668265263u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= h >> 16;

    return (mfloat_t)(h & 0xFFFFFFu) / (mfloat_t)0xFFFFFFu;
}

// value noise, smooth-interpolated
mfloat_t vnoise(mfloat_t x, mfloat_t y) {
    const mfloat_t fx = floor(x), fy = floor(y);
    const int ix = (int)fx, iy = (int)fy;

    const mfloat_t tx = smooth01(x - fx);
    const mfloat_t ty = smooth01(y - fy);

    const mfloat_t a = hash2i(ix, iy);
    const mfloat_t b = hash2i(ix + 1, iy);
    const mfloat_t c = hash2i(ix, iy + 1);
    const mfloat_t d = hash2i(ix + 1, iy + 1);

    return mixf(mixf(a, b, tx), mixf(c, d, tx), ty);
}

mfloat_t fbm2(mfloat_t x, mfloat_t y, int octaves) {
    mfloat_t sum = 0, amp = 0.5f, norm = 0;

    for (int i = 0; i < octaves; i += 1) {
        sum += vnoise(x, y) * amp;
        norm += amp;
        amp *= 0.5f;
        x *= 2.03f;
        y *= 2.01f;
    }

    return sum / norm;
}

// deterministic build time randomness, so the glade is the same every run
unsigned int g_seed = 1u;

mfloat_t rnd() {
    g_seed = g_seed * 1103515245u + 12345u;

    return (mfloat_t)((g_seed >> 8) & 0xFFFFu) / (mfloat_t)0xFFFFu;
}

mfloat_t rndr(mfloat_t a, mfloat_t b) {
    return a + (b - a) * rnd();
}

// ---- the ground ----
// One function, in world meters. The plane eval displaces with it, the grass
// and the trees are rooted with it, the mist rides it and the camera walks on
// it : there is only ever one surface.
mfloat_t groundHeight(mfloat_t x, mfloat_t z) {
    const mfloat_t r2 = x * x + z * z;

    // rolling noise, plus a gentle bowl so the clearing has a rim to frame it
    return fbm2(x * 0.075f + 13.0f, z * 0.075f + 7.0f, 3) * 2.2f + r2 * 0.0045f;
}

// The ground is cut into GROUND_SPLIT^2 patches rather than left as one plane,
// which is the split stage the dicing heuristic does not have: it derives one
// dice rate from a patch's whole projected extent, so a single ground plane
// spanning far more than the screen can only ever give the near end enormous
// micropolygons. Cutting it up by hand costs a couple of dozen objects and lets
// each patch pick its own rate -- the one under your feet dices fine, the ones
// out at the treeline collapse to almost nothing. Press W to watch it happen.
void groundEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct ground_conf *c = (struct ground_conf *)user_data;

    if (c) {
        nu = c->u0 + nu * c->span;
        nv = c->v0 + nv * c->span;
    }

    ry_planePoint(p, nu, nv);

    // the object scales x / z by GROUND_SCALE and leaves y alone, so the
    // displacement is already in world units here
    p[1] = groundHeight(p[0] * GROUND_SCALE, p[2] * GROUND_SCALE);
}

void groundNormal(mfloat_t x, mfloat_t z, mfloat_t *out) {
    const mfloat_t e = 0.35f;
    const mfloat_t h = groundHeight(x, z);

    out[0] = -(groundHeight(x + e, z) - h) / e;
    out[1] = 1;
    out[2] = -(groundHeight(x, z + e) - h) / e;

    glm_vec3_normalize(out);
}

// ---- wind ----
// A travelling wave over the clearing rather than a global shake, so a gust
// crosses the grass instead of hitting all of it at once. Sampled once per
// blade per frame at its root, on the CPU, and baked into the blade bend.
mfloat_t windAt(mfloat_t x, mfloat_t z) {
    return sin(x * 0.36f + z * 0.21f - g_now * 1.15f) * 0.5f
         + sin(x * 0.11f - z * 0.16f - g_now * 0.62f) * 0.5f;
}

// how much a tree bends at a given height above its root
void swayOffset(mfloat_t local_y, mfloat_t phase, mfloat_t amp, mfloat_t *out) {
    const mfloat_t k = local_y > 0 ? local_y * local_y * 0.02f : 0;
    const mfloat_t a = amp * k * g_gust;

    out[0] = a * sin(g_now * 0.9f + phase);
    out[1] = 0;
    out[2] = a * sin(g_now * 0.71f + phase * 1.7f);
}

// ---- grass ----
// The blade centerline is the arc of a curve of constant curvature : tilt grows
// linearly with the distance travelled along the blade, so integrating the
// tangent gives the position in closed form and the blade keeps its length no
// matter how far the wind lays it over.
//
// S is across the width, T along the blade, N the face. All three are exact and
// cost one sincos, which is what lets the shader have a real normal at this
// object count.
void bladeFrame(struct blade_conf *c, mfloat_t v, mfloat_t *center, mfloat_t *s, mfloat_t *t, mfloat_t *n) {
    const mfloat_t a = c->bend * v;
    const mfloat_t sa = sin(a), ca = cos(a);

    // arc integrals, with the small bend limit handled so a straight blade is
    // not a division by zero
    mfloat_t lat, up;
    if (c->bend > -1e-4f && c->bend < 1e-4f) {
        lat = c->height * v * a * 0.5f;
        up = c->height * v;
    } else {
        lat = c->height * (1 - ca) / c->bend;
        up = c->height * sa / c->bend;
    }

    center[0] = c->cyaw * lat;
    center[1] = up;
    center[2] = c->syaw * lat;

    s[0] = -c->syaw; s[1] = 0; s[2] = c->cyaw;
    t[0] = c->cyaw * sa; t[1] = ca; t[2] = c->syaw * sa;
    // n = s x t, already unit
    n[0] = -c->cyaw * ca; n[1] = sa; n[2] = -c->syaw * ca;
}

mfloat_t bladeWidth(struct blade_conf *c, mfloat_t v) {
    // wide at the sheath, drawn out to a point at the tip
    return c->width * (1 - v * v * v * 0.55f) * (1 - v * 0.45f);
}

void bladeEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct blade_conf *c = (struct blade_conf *)user_data;

    vec3 center, s, t, n;
    bladeFrame(c, nv, center, s, t, n);

    const mfloat_t w = bladeWidth(c, nv);
    const mfloat_t x = nu - 0.5f;
    // shallow keel, so the blade is a channel and not a flat sliver
    const mfloat_t fold = c->keel * w * (1 - 4 * x * x);

    p[0] = center[0] + s[0] * (x * w) + n[0] * fold;
    p[1] = center[1] + s[1] * (x * w) + n[1] * fold;
    p[2] = center[2] + s[2] * (x * w) + n[2] * fold;
    p[3] = 1;
}

// dP/du is S*w + N*(dfold/du) and dP/dv is T, and S x T = N while N x T = -S,
// so the surface normal falls out without a single extra eval
void bladeNormal(struct blade_conf *c, mfloat_t nu, mfloat_t nv, mfloat_t *out) {
    vec3 center, s, t, n;
    bladeFrame(c, nv, center, s, t, n);

    const mfloat_t k = 8.0f * c->keel * (nu - 0.5f);

    out[0] = n[0] - k * s[0];
    out[1] = n[1] - k * s[1];
    out[2] = n[2] - k * s[2];

    glm_vec3_normalize(out);
}

// ---- trees ----
void branchAxis(struct branch_conf *c, mfloat_t v, mfloat_t *axis, mfloat_t *tang) {
    const mfloat_t mt = 1 - v;

    for (int i = 0; i < 3; i += 1) {
        axis[i] = mt * mt * c->base[i] + 2 * mt * v * c->ctrl[i] + v * v * c->tip[i];
        tang[i] = 2 * mt * (c->ctrl[i] - c->base[i]) + 2 * v * (c->tip[i] - c->ctrl[i]);
    }

    glm_vec3_normalize(tang);
}

// the tube frame around the axis at v
void branchFrame(struct branch_conf *c, mfloat_t v, mfloat_t *axis, mfloat_t *s, mfloat_t *n) {
    vec3 tang;
    branchAxis(c, v, axis, tang);

    glm_vec3_cross(c->ref, tang, s);
    glm_vec3_normalize(s);
    glm_vec3_cross(tang, s, n);

    // the whole tree leans with the wind, and it leans more the higher up you
    // are; the canopy blobs are moved by the same function so they stay put on
    // the branch that carries them
    vec3 off;
    swayOffset(axis[1], c->phase, c->sway, off);
    glm_vec3_add(axis, off, axis);
}

mfloat_t branchRadius(struct branch_conf *c, mfloat_t u, mfloat_t v) {
    const mfloat_t r = c->r0 + (c->r1 - c->r0) * v;

    // bark ridges running up the trunk
    return r * (1 + 0.10f * sin(u * (mfloat_t)M_PI * 2 * c->ridges + v * 7.0f));
}

void branchEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct branch_conf *c = (struct branch_conf *)user_data;

    vec3 axis, s, n;
    branchFrame(c, nv, axis, s, n);

    const mfloat_t a = nu * (mfloat_t)M_PI * 2;
    const mfloat_t ca = cos(a), sa = sin(a);
    const mfloat_t r = branchRadius(c, nu, nv);

    p[0] = axis[0] + (ca * s[0] + sa * n[0]) * r;
    p[1] = axis[1] + (ca * s[1] + sa * n[1]) * r;
    p[2] = axis[2] + (ca * s[2] + sa * n[2]) * r;
    p[3] = 1;
}

// a canopy blob: a sphere pushed around by a wobble that is a function of the
// direction rather than of (u, v), so it stays seamless across the sphere seam
mfloat_t canopyBulge(mfloat_t *d, mfloat_t seed) {
    return 1
        + 0.22f * sin(d[0] * 4.1f + seed) * sin(d[1] * 3.7f + seed * 1.3f) * sin(d[2] * 4.6f + seed * 0.7f)
        + 0.09f * sin(d[0] * 9.3f - seed) * sin(d[2] * 8.1f + seed * 1.9f);
}

void canopyEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct canopy_conf *c = (struct canopy_conf *)user_data;

    vec4 d;
    ry_spherePoint(d, nu, nv);

    const mfloat_t b = canopyBulge(d, c->seed) * c->radius;

    p[0] = d[0] * b;
    p[1] = d[1] * b * c->squash;
    p[2] = d[2] * b;
    p[3] = 1;
}

// ---- fireflies ----
// One camera facing billboard each, rather than the one big POINTS cloud the
// other samples use for their sparkles: POINTS plots a single pixel per vertex,
// which can make a starfield but cannot make something glow. A hundred and ten
// tiny grids is nothing next to the grass, and it buys a real radial falloff.
// The eval reads the same array the simulation writes and the lighting picks
// its lights out of, so the glow you see and the pool on the grass under it can
// never disagree.
void fireflyEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    const struct firefly *f = (struct firefly *)user_data;

    const mfloat_t x = (nu - 0.5f) * 2 * f->glow;
    const mfloat_t y = (nv - 0.5f) * 2 * f->glow;

    p[0] = f->pos[0] + g_cam_right[0] * x + g_cam_up[0] * y;
    p[1] = f->pos[1] + g_cam_right[1] * x + g_cam_up[1] * y;
    p[2] = f->pos[2] + g_cam_right[2] * x + g_cam_up[2] * y;
    p[3] = 1;
}

void updateFireflies(struct ryCamera *camera) {
    for (int i = 0; i < FIREFLY_COUNT; i += 1) {
        struct firefly *f = &g_fly[i];

        // a slow lissajous wander around a home station
        const mfloat_t t = g_now;
        f->pos[0] = f->home[0] + sin(t * 0.31f + f->phase) * 1.6f + sin(t * 0.77f + f->phase * 2.1f) * 0.4f;
        f->pos[2] = f->home[2] + cos(t * 0.27f + f->phase * 1.4f) * 1.6f + cos(t * 0.83f + f->phase) * 0.4f;
        f->pos[1] = groundHeight(f->pos[0], f->pos[2]) + f->home[1]
                  + sin(t * 0.53f + f->phase * 3.1f) * 0.28f;

        // the blink: a soft pulse that never quite goes out
        const mfloat_t s = clamp01(sin(t * f->rate + f->phase));
        f->bright = 0.12f + 0.88f * s * s;

        // keep the billboard roughly screen sized, so a distant firefly is
        // still a glow and not a lone pixel
        vec3 d;
        glm_vec3_sub(f->pos, camera->position, d);
        f->glow = 0.022f + 0.011f * sqrt(glm_vec3_norm2(d));
    }

    // promote the nearest few to real lights; a partial selection is plenty for
    // a handful out of a hundred, and it puts the pools where you are looking
    mfloat_t best[FIREFLY_LIGHTS];
    int idx[FIREFLY_LIGHTS];
    g_light_count = 0;

    for (int i = 0; i < FIREFLY_COUNT; i += 1) {
        vec3 d;
        glm_vec3_sub(g_fly[i].pos, camera->position, d);
        const mfloat_t d2 = glm_vec3_norm2(d);

        int at = g_light_count;
        while (at > 0 && best[at - 1] > d2) {
            if (at < FIREFLY_LIGHTS) {
                best[at] = best[at - 1];
                idx[at] = idx[at - 1];
            }
            at -= 1;
        }

        if (at < FIREFLY_LIGHTS) {
            best[at] = d2;
            idx[at] = i;
            if (g_light_count < FIREFLY_LIGHTS) {
                g_light_count += 1;
            }
        }
    }

    for (int i = 0; i < g_light_count; i += 1) {
        glm_vec3_copy(g_fly[idx[i]].pos, g_light[i].pos);
        // a floor under the blink so a light does not snap out mid frame
        g_light[i].bright = 0.15f + 0.85f * g_fly[idx[i]].bright;
    }
}

// ---- headstones ----
// A superellipsoid is the whole trick: e2 near zero squares off the plan so the
// faces are flat slabs, and e1 chooses what the top does -- around 0.8 it domes
// over into a round shouldered headstone, near 0.2 it squares off into a plain
// marker. The bottom is buried either way, so nothing there has to be right.
void stoneEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct stone_conf *c = (struct stone_conf *)user_data;

    vec4 s;
    ry_superellipsoidPoint(s, nu, nv, c->e1, c->e2);

    p[0] = s[0] * c->w;
    p[1] = s[1] * c->h;
    p[2] = s[2] * c->d;
    p[3] = 1;
}

// ---- sky, stars, moon, mist ----
void domeEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    ry_spherePoint(p, nu, nv);
}

// a disc that always faces you, for the moon's halo
void haloEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct halo_conf *c = (struct halo_conf *)user_data;

    const mfloat_t x = (nu - 0.5f) * 2 * c->radius;
    const mfloat_t y = (nv - 0.5f) * 2 * c->radius;

    p[0] = c->pos[0] + g_cam_right[0] * x + g_cam_up[0] * y;
    p[1] = c->pos[1] + g_cam_right[1] * x + g_cam_up[1] * y;
    p[2] = c->pos[2] + g_cam_right[2] * x + g_cam_up[2] * y;
    p[3] = 1;
}

void starEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    // jittered off the lattice, otherwise the constellations are a grid
    ry_spherePoint(p, nu + hash2i((int)(nu * 4096), 11) * 0.02f, nv + hash2i((int)(nv * 4096), 23) * 0.02f);
}

void mistEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct mist_conf *c = (struct mist_conf *)user_data;

    ry_planePoint(p, nu, nv);

    const mfloat_t x = p[0] * MIST_SCALE, z = p[2] * MIST_SCALE;

    // the sheet lies on the ground contour rather than flat, so it pools in the
    // hollows the way it should
    p[1] = groundHeight(x, z) + c->height
         + 0.22f * sin(x * 0.22f + g_now * 0.13f + c->phase) * cos(z * 0.19f - g_now * 0.09f);
}

// ---- lighting ----
// The moon is effectively directional (it sits far outside the clearing) and
// every firefly in range adds a small warm pool on top. `wrap` widens the
// diffuse terminator: grass blades and leaves are thin enough to light from
// behind, and that is most of what stops them reading as cardboard.
void applyLighting(mfloat_t *base, mfloat_t *wp, mfloat_t *normal, struct ryCamera *camera,
    mfloat_t spec_mul, mfloat_t wrap) {
    vec3 lightDir;
    glm_vec3_sub(light.position, wp, lightDir);
    glm_vec3_normalize(lightDir);

    mfloat_t lam = clamp01((glm_vec3_dot(lightDir, normal) + wrap) / (1 + wrap));

    // sky ambient: an upward face picks up the night sky, an underside stays dark
    const mfloat_t sky = 0.35f + 0.65f * (0.5f + 0.5f * normal[1]);

    vec3 acc;
    acc[0] = light.ambientColor[0] * sky + light.diffuseColor[0] * lam * light.power;
    acc[1] = light.ambientColor[1] * sky + light.diffuseColor[1] * lam * light.power;
    acc[2] = light.ambientColor[2] * sky + light.diffuseColor[2] * lam * light.power;

    vec3 add = { 0, 0, 0 };

    if (spec_mul > 0 && lam > 0) {
        vec3 viewDir, halfDir;
        glm_vec3_sub(camera->position, wp, viewDir);
        glm_vec3_normalize(viewDir);
        glm_vec3_add(lightDir, viewDir, halfDir);
        glm_vec3_normalize(halfDir);

        const mfloat_t spec = pow(MFMAX(glm_vec3_dot(halfDir, normal), 0), light.shininess) * spec_mul * light.power;
        add[0] += light.specularColor[0] * spec;
        add[1] += light.specularColor[1] * spec;
        add[2] += light.specularColor[2] * spec;
    }

    // the fireflies, as actual attenuated point lights
    const mfloat_t range2 = FIREFLY_RANGE * FIREFLY_RANGE;

    for (int i = 0; i < g_light_count; i += 1) {
        vec3 d;
        glm_vec3_sub(g_light[i].pos, wp, d);

        const mfloat_t d2 = glm_vec3_norm2(d);
        if (d2 > range2) {
            continue;
        }

        // Inverse square, windowed to zero at the cutoff so nothing pops when a
        // firefly drifts out of range. The softening constant in the
        // denominator is doing real work: at a tenth of it the near field went
        // hyperbolic and any pale surface a firefly drifted past -- the
        // headstones especially -- blew straight out to white.
        const mfloat_t edge = 1 - d2 / range2;
        mfloat_t att = g_light[i].bright * 0.85f * edge * edge / (d2 + 0.45f);

        glm_vec3_scale(d, 1.0f / sqrt(d2 + 1e-6f), d);
        att *= clamp01((glm_vec3_dot(d, normal) + wrap) / (1 + wrap));

        acc[0] += 1.00f * att;
        acc[1] += 0.85f * att;
        acc[2] += 0.30f * att;
    }

    base[0] = fmin(base[0] * acc[0] + add[0], 1);
    base[1] = fmin(base[1] * acc[1] + add[1], 1);
    base[2] = fmin(base[2] * acc[2] + add[2], 1);
}

// ---- the shader stage ----
void gladeShader(mfloat_t *rgba_result, struct ryShader *shader, struct ryCamera *camera, struct ryShaderParams *params) {
    struct fx_data *data = (struct fx_data *)shader->user_data;

    const mfloat_t u = params->uv[0], v = params->uv[1];

    mfloat_t alpha = shader->transparent ? data->alpha : 1;
    vec4 base = { data->tint[0], data->tint[1], data->tint[2], 1 };

    int lit = data->emission < 1;
    vec3 wp = { 0, 0, 0 };
    vec3 normal = { 0, 1, 0 };

    if (data->kind == KIND_SKY) {
        // horizon is the fog color, so the clearing dissolves into the dome
        const mfloat_t h = clamp01(v * 2 - 1);
        base[0] = mixf(fog_color[0], 0.004f, smooth01(h * 1.4f));
        base[1] = mixf(fog_color[1], 0.009f, smooth01(h * 1.4f));
        base[2] = mixf(fog_color[2], 0.024f, smooth01(h * 1.4f));
        lit = 0;
    } else if (data->kind == KIND_STARS) {
        // below the horizon there is no sky to put stars in
        const mfloat_t up = v * 2 - 1;
        if (up < 0.02f) {
            alpha = 0;
        } else {
            const mfloat_t tw = hash2i((int)(u * 8192), (int)(v * 8192));
            alpha *= smooth01(up * 3.0f) * (0.25f + 0.75f * clamp01(sin(g_now * (0.6f + tw) + tw * 40.0f)));
            base[0] = 0.75f; base[1] = 0.82f + tw * 0.18f; base[2] = 1.0f;
        }
        lit = 0;
    } else if (data->kind == KIND_MOON) {
        vec4 d;
        ry_spherePoint(d, u, v);

        // Half moon: light it as an actual sphere against g_moon_sun and let
        // the dark half go to nothing. Because that direction was built
        // perpendicular to our line of sight, the terminator lands as a
        // straight vertical edge down the middle of the disc, and the round
        // limb on the other side is the sphere's own silhouette.
        const mfloat_t k = glm_vec3_dot(d, g_moon_sun);
        // soft enough to span several micropolygons; a hard cutoff here would
        // land the terminator on the dice lattice and staircase down it
        const mfloat_t limb = smooth01(k * 3.0f);

        // maria, low frequency enough to survive the coarse dice
        const mfloat_t mare = 0.86f + 0.14f * sin(d[0] * 5.3f + 1.1f) * sin(d[1] * 6.7f) * sin(d[2] * 4.9f);

        base[0] = 0.88f * mare; base[1] = 0.91f * mare; base[2] = 0.84f * mare;
        alpha = limb;
        lit = 0;
    } else if (data->kind == KIND_HALO) {
        const mfloat_t dx = (u - 0.5f) * 2, dy = (v - 0.5f) * 2;
        const mfloat_t r = clamp01(1 - sqrt(dx * dx + dy * dy));

        base[0] = 0.42f; base[1] = 0.52f; base[2] = 0.70f;
        alpha *= r * r;
        lit = 0;
    } else if (data->kind == KIND_GROUND) {
        vec4 p;
        groundEval(data->eval_user_data, p, u, v);
        wp[0] = p[0] * GROUND_SCALE; wp[1] = p[1]; wp[2] = p[2] * GROUND_SCALE;
        groundNormal(wp[0], wp[2], normal);

        // moss in the hollows, bare dry earth on the exposed slopes. Everything
        // here has to stay low frequency: the shader runs once per micropolygon
        // and any detail finer than one of those just reads as a checkerboard.
        const mfloat_t patch = fbm2(wp[0] * 0.22f + 3.0f, wp[2] * 0.22f - 5.0f, 3);
        const mfloat_t bare = smooth01((0.86f - normal[1]) * 9.0f);
        const mfloat_t moss = clamp01((patch - 0.25f) * 2.2f) * (1 - bare);

        base[0] = mixf(0.048f, 0.020f, moss);
        base[1] = mixf(0.042f, 0.078f, moss);
        base[2] = mixf(0.028f, 0.024f, moss);
    } else if (data->kind == KIND_GRASS) {
        struct blade_conf *c = (struct blade_conf *)data->eval_user_data;

        // the blade object transform is a pure translation, so local + root is
        // already world space and the normal needs no rotation at all
        vec4 p;
        bladeEval(c, p, u, v);
        wp[0] = p[0] + c->root[0]; wp[1] = p[1] + c->root[1]; wp[2] = p[2] + c->root[2];
        bladeNormal(c, u, v, normal);

        // dark and blue at the sheath, drying out toward the tip
        const mfloat_t up = v * v;
        base[0] = mixf(0.028f, mixf(0.14f, 0.30f, c->hue), up);
        base[1] = mixf(0.075f, mixf(0.34f, 0.40f, c->hue), up);
        base[2] = mixf(0.040f, mixf(0.10f, 0.09f, c->hue), up);

        // the midrib, straight out of the keel parameter
        const mfloat_t x = u - 0.5f;
        const mfloat_t rib = 1 - 0.35f * smooth01(1 - fabs(x) * 7.0f);
        base[0] *= rib; base[1] *= rib; base[2] *= rib;
    } else if (data->kind == KIND_BARK) {
        struct branch_conf *c = (struct branch_conf *)data->eval_user_data;

        vec3 axis, s, n;
        branchFrame(c, v, axis, s, n);

        const mfloat_t a = u * (mfloat_t)M_PI * 2;
        const mfloat_t ca = cos(a), sa = sin(a);
        const mfloat_t r = branchRadius(c, u, v);

        vec4 local = { axis[0] + (ca * s[0] + sa * n[0]) * r,
                       axis[1] + (ca * s[1] + sa * n[1]) * r,
                       axis[2] + (ca * s[2] + sa * n[2]) * r, 1 };
        glm_mat4_mulv(data->model, local, wp);

        vec3 radial = { ca * s[0] + sa * n[0], ca * s[1] + sa * n[1], ca * s[2] + sa * n[2] };
        glm_mat4_mulv3(data->model, radial, 0, normal);
        glm_vec3_normalize(normal);

        // ridged bark, and mossier the closer to the roots
        const mfloat_t ridge = 0.72f + 0.28f * sin(a * c->ridges * 2 + v * 14.0f);
        const mfloat_t damp = smooth01((0.35f - v) * 3.0f);

        base[0] = mixf(0.115f, 0.055f, damp) * ridge;
        base[1] = mixf(0.090f, 0.105f, damp) * ridge;
        base[2] = mixf(0.062f, 0.048f, damp) * ridge;
    } else if (data->kind == KIND_LEAF) {
        struct canopy_conf *c = (struct canopy_conf *)data->eval_user_data;

        vec4 d;
        ry_spherePoint(d, u, v);

        // the blob is small next to its distance from the eye, so the sphere
        // direction stands in for the displaced normal and saves the evals
        vec4 local = { d[0], d[1], d[2], 1 };
        const mfloat_t b = canopyBulge(d, c->seed) * c->radius;
        local[0] *= b; local[1] *= b * c->squash; local[2] *= b;
        glm_mat4_mulv(data->model, local, wp);

        vec3 nd = { d[0], d[1] * 0.7f, d[2] };
        glm_mat4_mulv3(data->model, nd, 0, normal);
        glm_vec3_normalize(normal);

        // leaf mottling, and the underside of a canopy is always the darker green
        const mfloat_t mot = 0.5f + 0.5f * sin(d[0] * 11.0f + c->seed) * sin(d[1] * 9.0f) * sin(d[2] * 13.0f - c->seed);
        const mfloat_t under = smooth01(-d[1] * 1.5f + 0.4f);

        base[0] = mixf(0.055f, 0.115f, mot) * mixf(1.0f, 0.45f, under);
        base[1] = mixf(0.150f, 0.265f, mot) * mixf(1.0f, 0.50f, under);
        base[2] = mixf(0.045f, 0.070f, mot) * mixf(1.0f, 0.55f, under);
    } else if (data->kind == KIND_STONE) {
        struct stone_conf *c = (struct stone_conf *)data->eval_user_data;

        // finite differences here rather than an analytic normal: the
        // superellipsoid gradient is a mess of powers and there are sixteen
        // stones against seventeen hundred blades of grass, so it is the one
        // place in the scene where three evals per vertex is simply not worth
        // avoiding
        const mfloat_t eps = 0.02f;
        vec4 p0, pu, pv;
        stoneEval(c, p0, u, v);
        stoneEval(c, pu, u + eps, v);
        stoneEval(c, pv, u, v + eps);

        glm_mat4_mulv(data->model, p0, wp);

        vec3 tu, tv, n;
        glm_vec3_sub(pu, p0, tu);
        glm_vec3_sub(pv, p0, tv);

        // Normalize the tangents BEFORE crossing them. A superellipsoid with a
        // low exponent is almost perfectly flat across a face, so dP/du there is
        // a very short vector pointing the right way, and crossing the raw
        // differences gives an area that underflows any sane degeneracy test --
        // which silently left every flat face of every stone on the fallback
        // normal, and lit the whole graveyard like flat cardboard.
        const mfloat_t lu = glm_vec3_norm2(tu), lv = glm_vec3_norm2(tv);

        if (lu > 1e-20f && lv > 1e-20f) {
            glm_vec3_normalize(tu);
            glm_vec3_normalize(tv);
            glm_vec3_cross(tu, tv, n);
        } else {
            glm_vec3_zero(n);
        }

        if (glm_vec3_norm2(n) > 1e-8f) {
            glm_mat4_mulv3(data->model, n, 0, normal);
            glm_vec3_normalize(normal);

            // the parameterization degenerates at the poles and flips sign
            // across the quadrants, and a stone is convex, so just face it at
            // the viewer and be done
            vec3 toView;
            glm_vec3_sub(camera->position, wp, toView);
            if (glm_vec3_dot(normal, toView) < 0) {
                glm_vec3_negate(normal);
            }
        }

        // weathered granite, in the stone's own space so the grain does not
        // crawl when it leans
        // two octaves, not three: the third lands at about the size of a
        // micropolygon on a stone you are standing next to, and a FLAT shader
        // turns detail that fine into banding
        const mfloat_t grain = fbm2(p0[0] * 3.5f + c->seed, p0[1] * 3.5f - c->seed, 2);
        const mfloat_t g = mixf(0.052f, 0.112f, grain);
        base[0] = g * 1.02f; base[1] = g * 1.00f; base[2] = g * 0.92f;

        // lichen, creeping up from the buried end
        const mfloat_t low = smooth01((0.45f - p0[1] / c->h) * 1.3f);
        const mfloat_t lich = clamp01((fbm2(p0[0] * 3.0f - c->seed, p0[1] * 3.0f + c->seed, 2) - 0.34f) * 3.0f)
                            * low * c->lichen;

        base[0] = mixf(base[0], 0.055f, lich);
        base[1] = mixf(base[1], 0.115f, lich);
        base[2] = mixf(base[2], 0.048f, lich);
    } else if (data->kind == KIND_FIREFLY) {
        const struct firefly *f = (struct firefly *)data->eval_user_data;

        // radial falloff across the billboard: a hot core bleeding out to
        // nothing at the rim, so the additive blend reads as a glow
        const mfloat_t dx = (u - 0.5f) * 2, dy = (v - 0.5f) * 2;
        const mfloat_t r = clamp01(1 - sqrt(dx * dx + dy * dy));
        const mfloat_t core = r * r;

        // green at the rim going to a warm white core; additive plus the gamma
        // curve blows the middle out to white on its own, so the color has to
        // live in the falloff or it never reads at all
        base[0] = mixf(0.30f, 1.00f, core);
        base[1] = mixf(0.80f, 0.94f, core);
        base[2] = mixf(0.10f, 0.45f, core);

        alpha *= f->bright * core * (0.35f + 0.65f * r);
        lit = 0;
    } else if (data->kind == KIND_MIST) {
        struct mist_conf *c = (struct mist_conf *)data->eval_user_data;

        vec4 p;
        mistEval(c, p, u, v);
        wp[0] = p[0] * MIST_SCALE; wp[1] = p[1]; wp[2] = p[2] * MIST_SCALE;

        // Torn out of the same noise as everything else, drifting downwind. The
        // threshold is deliberately high: a sheet that is mostly holes is the
        // whole point, and it is also what makes the alpha_test on this shader
        // pay -- a micropolygon that comes out empty is dropped before it ever
        // reaches the A-buffer, and a full screen sheet that allocated a
        // fragment per pixel per layer is what a night scene cannot afford.
        const mfloat_t m = fbm2(wp[0] * 0.11f + c->drift * g_now, wp[2] * 0.11f, 3);
        alpha *= clamp01((m - 0.52f) * 3.4f);

        vec3 dv;
        glm_vec3_sub(wp, camera->position, dv);
        const mfloat_t dist = sqrt(glm_vec3_norm2(dv));
        // nothing right on the lens, nothing past the fog
        alpha *= smooth01((dist - 1.6f) * 0.4f) * smooth01((fog_end - dist) * 0.12f);

        // and fade out where the sheet comes up level with the eye. The sheet
        // follows the ground contour, so over a rise it climbs to head height,
        // and there it is edge on: it would smear across the whole frame and
        // cost a fragment on every pixel of it. You cannot see fog you are
        // standing inside of anyway.
        alpha *= smooth01((fabs(camera->position[1] - wp[1]) - 0.25f) * 2.2f);

        base[0] = 0.030f; base[1] = 0.048f; base[2] = 0.044f;
        lit = 0;
    }

    if (lit) {
        applyLighting(base, wp, normal, camera, data->specular, data->wrap);
    } else if (data->emission > 1) {
        base[0] *= data->emission; base[1] *= data->emission; base[2] *= data->emission;
    }

    // premultiplied alpha
    rgba_result[0] = base[0] * alpha;
    rgba_result[1] = base[1] * alpha;
    rgba_result[2] = base[2] * alpha;
    rgba_result[3] = alpha;

    // depth fog; the dome is the fog, and additive surfaces fade to nothing
    // rather than to the fog color
    if (fog_enabled && data->kind != KIND_SKY && data->kind != KIND_STARS && data->kind != KIND_MOON) {
        mfloat_t f = (ry_cameraEyeDistance(camera, params->position[2]) - fog_start) / (fog_end - fog_start);
        f = clamp01(f);

        const int additive = shader->blend == ADDITIVE;
        rgba_result[0] += ((additive ? 0 : fog_color[0] * alpha) - rgba_result[0]) * f;
        rgba_result[1] += ((additive ? 0 : fog_color[1] * alpha) - rgba_result[1]) * f;
        rgba_result[2] += ((additive ? 0 : fog_color[2] * alpha) - rgba_result[2]) * f;
    }
}

// build a grid object + shader + shading data and attach it to a scene node
struct fx_object *addGridObject(struct _fragment_user_data *fud, struct rySceneNode *node,
    void (*eval)(void *, mfloat_t *, mfloat_t, mfloat_t), void *eval_ud,
    mfloat_t step_u, mfloat_t step_v, mfloat_t shading_rate, mint_t max_dice,
    int kind, enum RenderMode mode, enum BlendMode blend, int transparent, mfloat_t alpha,
    mfloat_t *pos, mfloat_t *scale, mfloat_t *rot) {
    struct fx_object *it = &fud->items[fud->item_count++];

    it->node = node;

    it->grid = ry_newGrid(step_u, step_v, RY_GRID_DYNAMIC);
    it->grid->eval_geom = eval;
    it->grid->user_data = eval_ud;
    it->grid->shading_rate = shading_rate;
    it->grid->max_dice = max_dice;

    it->data = (struct fx_data *)calloc(1, sizeof(struct fx_data));
    it->data->eval_geom = eval;
    it->data->eval_user_data = eval_ud;
    it->data->kind = kind;
    it->data->alpha = alpha;
    it->data->emission = 1;
    it->data->specular = 0;
    it->data->wrap = 0;
    it->data->normal_eps = 0.004;
    glm_vec3_copy((vec3){ 1, 1, 1 }, it->data->tint);
    glm_mat4_identity(it->data->model);

    it->shader = ry_newShader(gladeShader);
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

// ---- building the glade ----
void buildGrass(struct _fragment_user_data *fud) {
    for (int i = 0; i < GRASS_BLADES; i += 1) {
        struct blade_conf *c = &fud->blade[i];

        // uniform over the disc
        const mfloat_t a = rndr(0, (mfloat_t)M_PI * 2);
        const mfloat_t r = GRASS_FIELD * sqrt(rnd());

        c->root[0] = cos(a) * r;
        c->root[2] = sin(a) * r;
        c->root[1] = groundHeight(c->root[0], c->root[2]) - 0.02f;

        const mfloat_t yaw = rndr(0, (mfloat_t)M_PI * 2);
        c->cyaw = cos(yaw);
        c->syaw = sin(yaw);

        c->height = rndr(0.28f, 0.70f);
        c->width = rndr(0.022f, 0.042f);
        c->bend = rndr(0.35f, 1.25f);
        c->keel = rndr(0.5f, 1.1f);
        c->hue = rnd();

        fud->blade_obj[i] = addGridObject(fud, fud->grass_node, bladeEval, c,
            1.0f / 2.0f, 1.0f / 6.0f, 0, 32,
            KIND_GRASS, FILL, NORMAL, 0, 1,
            c->root, (vec3){ 1, 1, 1 }, (vec3){ 0, 0, 0 });

        fud->blade_obj[i]->data->specular = 0.25f;
        fud->blade_obj[i]->data->wrap = 0.65f; // a blade is thin, it lights from behind
    }
}

void growBranch(struct _fragment_user_data *fud, struct tree *t, mfloat_t *base, mfloat_t *dir,
    mfloat_t len, mfloat_t r0, int depth) {
    if (t->branch_count >= TREE_BRANCHES) {
        return;
    }

    struct branch_conf *c = &t->branch[t->branch_count++];

    glm_vec3_copy(base, c->base);

    vec3 step;
    glm_vec3_scale(dir, len, step);
    glm_vec3_add(base, step, c->tip);

    // a little sag away from the straight line, more of it out at the twigs
    const mfloat_t sag = depth == 0 ? 0.10f : 0.28f;
    c->tip[0] += rndr(-sag, sag);
    c->tip[1] += rndr(-sag * 0.4f, sag * 0.2f);
    c->tip[2] += rndr(-sag, sag);

    glm_vec3_scale(dir, len * 0.5f, step);
    glm_vec3_add(base, step, c->ctrl);

    c->r0 = r0;
    c->r1 = r0 * (depth == 0 ? 0.55f : 0.62f);
    c->ridges = 5 + (mfloat_t)(int)(rnd() * 5);
    c->phase = t->phase;
    c->sway = t->sway;

    // a reference the tube frame can cross against; anything not parallel to
    // the branch will do, and a branch is never horizontal here
    glm_vec3_copy((vec3){ 0.31f, 0.09f, 0.95f }, c->ref);

    struct fx_object *it = addGridObject(fud, t->node, branchEval, c,
        1.0f / 8.0f, 1.0f / 5.0f, 11.0f, 26,
        KIND_BARK, FILL, NORMAL, 0, 1,
        (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, (vec3){ 0, 0, 0 });
    it->data->specular = 0.12f;

    if (depth >= 2) {
        // the twigs carry the foliage
        if (t->canopy_count < TREE_CANOPY) {
            struct canopy_conf *cc = &t->canopy[t->canopy_count];

            glm_vec3_copy(c->tip, cc->center);
            cc->center[1] += len * 0.25f;
            cc->radius = rndr(0.85f, 1.35f);
            cc->squash = rndr(0.62f, 0.85f);
            cc->seed = rndr(0, 12.0f);

            t->canopy_obj[t->canopy_count] = addGridObject(fud, t->node, canopyEval, cc,
                1.0f / 10.0f, 1.0f / 8.0f, 12.0f, 28,
                KIND_LEAF, FILL, NORMAL, 0, 1,
                cc->center, (vec3){ 1, 1, 1 }, (vec3){ 0, 0, 0 });

            t->canopy_obj[t->canopy_count]->data->wrap = 0.9f; // leaves are translucent
            t->canopy_count += 1;
        }

        return;
    }

    // children, spread around the parent direction
    const int n = depth == 0 ? 3 : 2;
    const mfloat_t az0 = rndr(0, (mfloat_t)M_PI * 2);

    // a frame around dir to aim them with
    vec3 ref = { 0.19f, 0.0f, 0.98f };
    vec3 s, n2;
    glm_vec3_cross(ref, dir, s);
    glm_vec3_normalize(s);
    glm_vec3_cross(dir, s, n2);

    for (int k = 0; k < n; k += 1) {
        const mfloat_t az = az0 + (mfloat_t)k * (mfloat_t)M_PI * 2 / (mfloat_t)n + rndr(-0.4f, 0.4f);
        const mfloat_t tilt = rndr(0.45f, 0.85f);
        const mfloat_t ct = cos(tilt), st = sin(tilt);
        const mfloat_t ca = cos(az), sa = sin(az);

        vec3 nd;
        for (int i = 0; i < 3; i += 1) {
            nd[i] = dir[i] * ct + (s[i] * ca + n2[i] * sa) * st;
        }
        glm_vec3_normalize(nd);

        growBranch(fud, t, c->tip, nd, len * rndr(0.60f, 0.75f), c->r1, depth + 1);
    }
}

void buildTree(struct _fragment_user_data *fud, int index) {
    struct tree *t = &fud->tree[index];

    t->node = ry_newSceneNode();
    ry_addSceneNode(fud->tree_node, t->node);

    t->branch_count = 0;
    t->canopy_count = 0;
    t->phase = rndr(0, (mfloat_t)M_PI * 2);
    t->sway = rndr(0.16f, 0.30f);

    // ringed around the clearing, far enough back that a crown still fits in
    // frame from the middle of it
    const mfloat_t a = (mfloat_t)index * (mfloat_t)M_PI * 2 / TREE_COUNT + rndr(-0.25f, 0.25f);
    const mfloat_t r = rndr(15.0f, 22.0f);
    const mfloat_t x = cos(a) * r, z = sin(a) * r;

    glm_vec3_copy((vec3){ x, groundHeight(x, z), z }, t->pos);

    glm_mat4_identity(t->node->transform);
    glm_translate(t->node->transform, (vec3){ x, groundHeight(x, z) - 0.25f, z });
    glm_rotate_y(t->node->transform, rndr(0, (mfloat_t)M_PI * 2), t->node->transform);

    const mfloat_t scale = rndr(0.85f, 1.25f);

    growBranch(fud, t, (vec3){ 0, 0, 0 }, (vec3){ 0, 1, 0 },
        3.6f * scale, 0.21f * scale, 0);
}

// ---- the graveyard ----
// Laid out in rows and then knocked about, rather than scattered: a random
// spread of stones reads as rubble, and it is the surviving regularity that
// says somebody put them there. Each stone is its own scene node so a cross can
// hang its bar off the same transform as its post.
struct stone_conf *addStone(struct _fragment_user_data *fud, struct rySceneNode *node,
    mfloat_t w, mfloat_t h, mfloat_t d, mfloat_t e1, mfloat_t e2, mfloat_t *pos) {
    struct stone_conf *c = &fud->stone[fud->stone_count++];

    c->w = w; c->h = h; c->d = d;
    c->e1 = e1; c->e2 = e2;
    c->seed = rndr(0, 20.0f);
    c->lichen = rndr(0.35f, 1.0f);

    struct fx_object *it = addGridObject(fud, node, stoneEval, c,
        1.0f / 12.0f, 1.0f / 12.0f, 13.0f, 26,
        KIND_STONE, FILL, NORMAL, 0, 1,
        pos, (vec3){ 1, 1, 1 }, (vec3){ 0, 0, 0 });
    it->data->specular = 0.30f;

    return c;
}

void buildGraveyard(struct _fragment_user_data *fud) {
    // off to one side of the clearing, so you come upon it rather than start in it
    const mfloat_t plot_yaw = 0.62f;
    const mfloat_t cy = cos(plot_yaw), sy = sin(plot_yaw);
    const mfloat_t px = -2.8f, pz = -3.8f;

    for (int r = 0; r < STONE_ROWS; r += 1) {
        for (int k = 0; k < STONE_COLS; k += 1) {
            // the rows, then the centuries of frost heave
            const mfloat_t lx = ((mfloat_t)k - (STONE_COLS - 1) * 0.5f) * 1.55f + rndr(-0.22f, 0.22f);
            const mfloat_t lz = ((mfloat_t)r - (STONE_ROWS - 1) * 0.5f) * 1.95f + rndr(-0.28f, 0.28f);

            const mfloat_t x = px + lx * cy - lz * sy;
            const mfloat_t z = pz + lx * sy + lz * cy;

            struct rySceneNode *node = ry_newSceneNode();
            ry_addSceneNode(fud->grave_node, node);

            fud->stone_node[fud->stone_node_count] = node;
            glm_vec3_copy((vec3){ x, 0, z }, fud->stone_pos[fud->stone_node_count]);
            fud->stone_node_count += 1;

            // the eval spans +/- h, so this is a stone twice that tall, a third
            // of it in the ground. It has to stand clear of grass that grows to
            // 0.7, which is what sets the scale of the whole plot.
            const mfloat_t h = rndr(0.60f, 0.92f);

            glm_mat4_identity(node->transform);
            glm_translate(node->transform, (vec3){ x, groundHeight(x, z) + h * 0.30f, z });
            glm_rotate_y(node->transform, plot_yaw + rndr(-0.30f, 0.30f), node->transform);
            glm_rotate_x(node->transform, rndr(-0.16f, 0.16f), node->transform);
            glm_rotate_z(node->transform, rndr(-0.20f, 0.20f), node->transform);

            const mfloat_t pick = rnd();

            if (pick < 0.22f) {
                // a cross: a post and a bar, both under the one node
                const mfloat_t t = rndr(0.052f, 0.070f);
                addStone(fud, node, t, h * 1.15f, t * 0.85f, 0.22f, 0.20f, (vec3){ 0, 0, 0 });
                addStone(fud, node, h * 0.52f, t, t * 0.80f, 0.22f, 0.20f,
                    (vec3){ 0, h * 0.62f, 0 });
            } else if (pick < 0.62f) {
                // round shouldered headstone
                addStone(fud, node, rndr(0.30f, 0.40f), h, rndr(0.060f, 0.090f),
                    rndr(0.70f, 0.92f), 0.18f, (vec3){ 0, 0, 0 });
            } else {
                // plain squared marker
                addStone(fud, node, rndr(0.26f, 0.36f), h * 0.85f, rndr(0.055f, 0.085f),
                    rndr(0.18f, 0.30f), 0.16f, (vec3){ 0, 0, 0 });
            }
        }
    }
}

void buildFireflies() {
    for (int i = 0; i < FIREFLY_COUNT; i += 1) {
        struct firefly *f = &g_fly[i];

        const mfloat_t a = rndr(0, (mfloat_t)M_PI * 2);
        const mfloat_t r = 11.0f * sqrt(rnd());

        f->home[0] = cos(a) * r;
        f->home[2] = sin(a) * r;
        f->home[1] = rndr(0.35f, 2.60f); // height above the ground, not a world y

        f->phase = rndr(0, (mfloat_t)M_PI * 2);
        f->rate = rndr(0.75f, 1.55f);
        f->bright = 0;
        f->glow = 0.03f;
    }
}

void *fragmentStart(struct _fbg *fbg) {
    struct _fragment_user_data *fud = calloc(1, sizeof(struct _fragment_user_data));

    fud->fbg = fbg;

    g_seed = 20260807u;

    enum RY_RENDERER_OPTIONS options = RY_ENABLE_RENDER_BUFFER | RY_ENABLE_DEPTH_BUFFER | RY_ENABLE_RASTERIZER_BUFFER;
    fud->renderer = ry_newRenderer(fbg->width, fbg->height, options);

    fud->camera = ry_newCamera(60, (mfloat_t)fbg->width / (mfloat_t)fbg->height, 0.05, 1000);
    glm_vec3_copy((vec3){ 0, 1.6, 3 }, fud->camera->position);
    glm_vec3_copy((vec3){ 0, 1.2, 0 }, fud->camera->target);
    glm_vec3_copy((vec3){ 0, 1, 0 }, fud->camera->up);
    ry_updCameraLookAt(fud->camera, fud->camera->position, fud->camera->target, fud->camera->up);

    fud->scene = ry_newSceneNode();

    fud->sky_node = ry_newSceneNode();
    fud->grass_node = ry_newSceneNode();
    fud->tree_node = ry_newSceneNode();
    fud->fly_node = ry_newSceneNode();
    fud->grave_node = ry_newSceneNode();
    fud->mist_node = ry_newSceneNode();
    ry_addSceneNode(fud->scene, fud->sky_node);
    ry_addSceneNode(fud->scene, fud->grass_node);
    ry_addSceneNode(fud->scene, fud->tree_node);
    ry_addSceneNode(fud->scene, fud->grave_node);
    ry_addSceneNode(fud->scene, fud->fly_node);
    ry_addSceneNode(fud->scene, fud->mist_node);

    // the night dome, seen from inside
    addGridObject(fud, fud->sky_node, domeEval, NULL,
        1.0f / 24.0f, 1.0f / 24.0f, 0, 32,
        KIND_SKY, FILL, NORMAL, 0, 1,
        (vec3){ 0, 0, 0 }, (vec3){ 70, 70, 70 }, (vec3){ 0, 0, 0 });

    addGridObject(fud, fud->sky_node, starEval, NULL,
        1.0f / 64.0f, 1.0f / 26.0f, 0, 128,
        KIND_STARS, POINTS, ADDITIVE, 1, 0.5f,
        (vec3){ 0, 0, 0 }, (vec3){ 65, 65, 65 }, (vec3){ 0, 0, 0 });

    // the moon, up where the key light comes from. Kept low, around seventeen
    // degrees: any higher and it sits above the top of the frame from eye level,
    // and it rakes the grass better from down there anyway.
    vec3 moon = { 0.45f, 0.30f, -0.84f };
    glm_vec3_normalize(moon);

    // Its own light comes in roughly across our line of sight, which is what
    // makes a half moon. Two deliberate departures from exactly across, because
    // exactly across looks drawn rather than observed:
    //
    //  - TILT rolls the light around the line of sight, so the terminator leans
    //    instead of standing perfectly upright in frame.
    //  - PHASE tips it a little toward us, past half. This is the one that
    //    matters: at dead half the terminator is a straight line, and a
    //    straight line is what reads as a shape someone cut out. A few degrees
    //    over and it becomes the ellipse it should be, and the moon stops
    //    looking like a half and starts looking like a sphere.
    const mfloat_t moon_tilt = 0.44f;  // ~25 degrees off upright
    const mfloat_t moon_phase = 0.20f; // ~60% lit rather than 50

    vec3 mright, mup;
    glm_vec3_cross(moon, (vec3){ 0, 1, 0 }, mright);
    glm_vec3_normalize(mright);
    glm_vec3_cross(mright, moon, mup);
    glm_vec3_normalize(mup);

    for (int i = 0; i < 3; i += 1) {
        g_moon_sun[i] = cos(moon_phase) * (cos(moon_tilt) * mright[i] + sin(moon_tilt) * mup[i])
                      - sin(moon_phase) * moon[i];
    }
    glm_vec3_normalize(g_moon_sun);

    glm_vec3_scale(moon, 58.0f, g_moon_pos);

    struct fx_object *moon_obj = addGridObject(fud, fud->sky_node, domeEval, NULL,
        1.0f / 20.0f, 1.0f / 20.0f, 0, 60,
        KIND_MOON, FILL, NORMAL, 1, 1,
        g_moon_pos, (vec3){ 3.2f, 3.2f, 3.2f }, (vec3){ 0, 0, 0 });
    // SMOOTH so the terminator interpolates across each micropolygon instead of
    // stepping down the dice lattice one flat quad at a time
    moon_obj->shader->shading = SMOOTH;
    // the unlit side is transparent, drop it rather than composite nothing
    moon_obj->shader->alpha_test = 0.02f;

    // and the haze around it
    glm_vec3_copy(g_moon_pos, fud->moon_halo.pos);
    fud->moon_halo.radius = 14.0f;
    addGridObject(fud, fud->sky_node, haloEval, &fud->moon_halo,
        1.0f / 8.0f, 1.0f / 8.0f, 0, 10,
        KIND_HALO, FILL, ADDITIVE, 1, 0.55f,
        (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, (vec3){ 0, 0, 0 });

    // the ground, split by hand into patches that can each pick their own rate
    for (int j = 0; j < GROUND_SPLIT; j += 1) {
        for (int i = 0; i < GROUND_SPLIT; i += 1) {
            const int k = j * GROUND_SPLIT + i;
            struct ground_conf *c = &fud->ground[k];

            c->span = 1.0f / GROUND_SPLIT;
            c->u0 = (mfloat_t)i * c->span;
            c->v0 = (mfloat_t)j * c->span;

            fud->ground_obj[k] = addGridObject(fud, fud->scene, groundEval, c,
                1.0f / 8.0f, 1.0f / 8.0f, 13.0f, 30,
                KIND_GROUND, FILL, NORMAL, 0, 1,
                (vec3){ 0, 0, 0 }, (vec3){ GROUND_SCALE, 1, GROUND_SCALE }, (vec3){ 0, 0, 0 });
            fud->ground_obj[k]->data->specular = 0.05f;
        }
    }

    buildGrass(fud);

    for (int i = 0; i < TREE_COUNT; i += 1) {
        buildTree(fud, i);
    }

    buildGraveyard(fud);

    // the fireflies themselves, one billboard apiece
    buildFireflies();
    for (int i = 0; i < FIREFLY_COUNT; i += 1) {
        fud->fly_obj[i] = addGridObject(fud, fud->fly_node, fireflyEval, &g_fly[i],
            1.0f / 5.0f, 1.0f / 5.0f, 0, 8,
            KIND_FIREFLY, FILL, ADDITIVE, 1, 0.80f,
            (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, (vec3){ 0, 0, 0 });
        // SMOOTH so the falloff interpolates across each micropolygon: a glow is
        // all gradient, and at FLAT it would just be a staircase of flat squares
        fud->fly_obj[i]->shader->shading = SMOOTH;
        // the rim of the billboard shades to nothing, drop it before the A-buffer
        fud->fly_obj[i]->shader->alpha_test = 0.01f;
    }

    // ground mist
    for (int i = 0; i < MIST_SHEETS; i += 1) {
        fud->mist[i].height = 0.30f + (mfloat_t)i * 0.45f;
        fud->mist[i].phase = (mfloat_t)i * 2.1f;
        fud->mist[i].drift = 0.03f + (mfloat_t)i * 0.017f;

        struct fx_object *sheet = addGridObject(fud, fud->mist_node, mistEval, &fud->mist[i],
            1.0f / 40.0f, 1.0f / 40.0f, 18.0f, 48,
            KIND_MIST, FILL, NORMAL, 1, 0.55f - (mfloat_t)i * 0.16f,
            (vec3){ 0, 0, 0 }, (vec3){ MIST_SCALE, 1, MIST_SCALE }, (vec3){ 0, 0, 0 });
        // drop the empty micropolygons before they cost an A-buffer fragment
        sheet->shader->alpha_test = 0.015f;
    }

    fud->cam_x = 0;
    fud->cam_z = 3.0f;
    fud->cam_yaw = -0.39f; // start facing the graves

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

    if (!g_paused) {
        g_now += dt;
    }

    // wind envelope: long lulls, then it picks up
    g_gust = 0.55f + 0.45f * sin(g_now * 0.21f) * sin(g_now * 0.077f + 1.3f);

    // ---- walking ----
    // no input drifts on its own, so the demo has something to show when left be
    // Left alone it sweeps its heading back and forth over about a minute
    // rather than holding a steady turn: a constant rate just walks a tight
    // circle staring off the tangent of it, and never once looks at the moon.
    const mfloat_t turn = g_turn != 0 ? (mfloat_t)g_turn * 0.9f : 0.26f * sin(g_now * 0.10f);
    const mfloat_t walk = g_walk != 0 ? (mfloat_t)g_walk * 1.9f : 0.42f;

    fud->cam_yaw += turn * dt;

    const mfloat_t fx = sin(fud->cam_yaw), fz = -cos(fud->cam_yaw);
    fud->cam_x += fx * walk * dt;
    fud->cam_z += fz * walk * dt;

    // stay in the clearing
    const mfloat_t rad = sqrt(fud->cam_x * fud->cam_x + fud->cam_z * fud->cam_z);
    if (rad > WALK_LIMIT) {
        fud->cam_x *= WALK_LIMIT / rad;
        fud->cam_z *= WALK_LIMIT / rad;
    }

    fud->bob += dt * (walk > 0 ? walk : -walk) * 3.2f;

    vec3 eye = { fud->cam_x,
                 groundHeight(fud->cam_x, fud->cam_z) + EYE_HEIGHT + sin(fud->bob) * 0.022f,
                 fud->cam_z };
    // barely tilted down: enough to keep the grass in frame, not so much that
    // the crowns walk out of the top of it
    vec3 target = { eye[0] + fx * 3.0f, eye[1] - 0.30f, eye[2] + fz * 3.0f };

    glm_vec3_copy(eye, fud->camera->position);
    ry_updCameraLookAt(fud->camera, fud->camera->position, target, (vec3){ 0, 1, 0 });

    // camera basis for the firefly halos
    glm_vec3_copy((vec3){ -fz, 0, fx }, g_cam_right);
    glm_vec3_normalize(g_cam_right);
    vec3 fwd = { fx, 0, fz };
    glm_vec3_cross(g_cam_right, fwd, g_cam_up);
    glm_vec3_normalize(g_cam_up);

    updateFireflies(fud->camera);

    // ---- grass: wind, dice tier and visibility ----
    // Every blade is its own object, so this is where the `visible` flag earns
    // its keep : a blade behind the camera or out past GRASS_CULL never reaches
    // the renderer at all, and the ones that do are diced by distance.
    const mfloat_t cull2 = GRASS_CULL * GRASS_CULL;
    const mfloat_t near2 = GRASS_NEAR * GRASS_NEAR;
    const mfloat_t mid2 = GRASS_MID * GRASS_MID;

    for (int i = 0; i < GRASS_BLADES; i += 1) {
        struct blade_conf *c = &fud->blade[i];
        struct fx_object *it = fud->blade_obj[i];

        const mfloat_t dx = c->root[0] - eye[0];
        const mfloat_t dz = c->root[2] - eye[2];
        const mfloat_t d2 = dx * dx + dz * dz;

        // behind the camera, with enough slack that a blade at the edge of
        // frame is still there when you turn toward it
        const int ahead = (dx * fx + dz * fz) > -1.5f;

        it->obj->visible = (d2 < cull2) && ahead;
        if (!it->obj->visible) {
            continue;
        }

        // dice by distance, by hand. A blade is far too small for the adaptive
        // rate to be worth its 81 probe evals, and three tiers is all the range
        // there is between "fills a tenth of the screen" and "two pixels".
        // past arm's reach the keel is not resolvable, so the middle column
        // goes too and the blade drops to a flat two vertex ribbon
        if (d2 < near2) {
            it->grid->step_u = 1.0f / 2.0f;
            it->grid->step_v = 1.0f / 7.0f;
        } else if (d2 < mid2) {
            it->grid->step_u = 1.0f;
            it->grid->step_v = 1.0f / 4.0f;
        } else {
            it->grid->step_u = 1.0f;
            it->grid->step_v = 1.0f / 2.0f;
        }

        // one wind sample per blade, at its root
        c->bend = c->keel * 0.15f + 0.35f
                + 0.55f * g_gust * (0.6f + 0.4f * c->hue) * windAt(c->root[0], c->root[2])
                + 0.10f * sin(g_now * 4.1f + c->hue * 30.0f) * g_gust;
    }

    // same for the stones: each is a node, so one flag takes a cross and its
    // bar together
    for (int i = 0; i < fud->stone_node_count; i += 1) {
        const mfloat_t dx = fud->stone_pos[i][0] - eye[0];
        const mfloat_t dz = fud->stone_pos[i][2] - eye[2];

        fud->stone_node[i]->visible = (dx * fx + dz * fz) > -1.2f;
    }

    // fireflies behind you are pure A-buffer cost for nothing
    for (int i = 0; i < FIREFLY_COUNT; i += 1) {
        const mfloat_t dx = g_fly[i].pos[0] - eye[0];
        const mfloat_t dz = g_fly[i].pos[2] - eye[2];

        fud->fly_obj[i]->obj->visible = (dx * fx + dz * fz) > -0.6f;
    }

    // ---- trees: the canopy blobs ride the same sway as the branches ----
    for (int i = 0; i < TREE_COUNT; i += 1) {
        struct tree *t = &fud->tree[i];

        // a tree is sixteen objects and its canopy dices into the heaviest
        // patches in the scene, so the ones at your back are worth switching
        // off at the node: one flag, whole subtree. Generous slack, because a
        // crown is wide and its root is not where it ends.
        const mfloat_t dx = t->pos[0] - eye[0];
        const mfloat_t dz = t->pos[2] - eye[2];
        // (the T key hides their shared parent, which wins over this either way)
        t->node->visible = (dx * fx + dz * fz) > -5.0f;

        if (!t->node->visible) {
            continue;
        }

        for (int k = 0; k < t->canopy_count; k += 1) {
            struct canopy_conf *cc = &t->canopy[k];

            vec3 off, pos;
            swayOffset(cc->center[1], t->phase, t->sway, off);
            glm_vec3_add(cc->center, off, pos);

            ry_updateObject(t->canopy_obj[k]->obj, pos, NULL, NULL);
        }
    }

    ry_updSceneNode(fud->scene);

    // object -> world matrices for the shading stage (world space lighting)
    fud->visible_items = 0;
    for (int i = 0; i < fud->item_count; i += 1) {
        struct fx_object *it = &fud->items[i];
        glm_mat4_mul(it->node->world, it->obj->model, it->data->model);

        if (it->obj->visible && it->node->visible) {
            fud->visible_items += 1;
        }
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
        struct fx_object *it = &fud->items[i];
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
            unsigned char d = (unsigned char)(clamp01(normalized) * 255.0f);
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

    fbg = fbg_glfwSetup(1024, 640, RY_BPP, "GLADE", 0, 0, 1);
    if (fbg == NULL) {
        return 0;
    }

    glfw_context = fbg->user_context;

    loadResources(fbg);

    fbg_createFragment(fbg, fragmentStart, fragment, fragmentStop, 1);

    fbg_setResizeCallback(fbg, onWindowResize);
    onWindowResize(fbg, fbg->width, fbg->height);

    // moonlight; the position is far enough out that it reads as directional
    glm_vec3_copy((vec3){ 27.0, 18.0, -50.4 }, light.position);
    glm_vec3_copy((vec3){ 1, 1, 1 }, light.color);
    glm_vec3_copy((vec3){ 0.055, 0.075, 0.105 }, light.ambientColor);
    glm_vec3_copy((vec3){ 0.42, 0.55, 0.78 }, light.diffuseColor);
    glm_vec3_copy((vec3){ 0.55, 0.65, 0.85 }, light.specularColor);
    light.diffusePower = 1;
    light.shininess = 48;
    light.power = 0.55;

    int d_was = 0, w_was = 0, f_was = 0, space_was = 0;
    int g_was = 0, t_was = 0, b_was = 0, m_was = 0;

    do {
        if (glfwGetKey(glfw_context->window, GLFW_KEY_ESCAPE) == GLFW_PRESS) {
            break;
        }

        struct _fragment_user_data *fud0 = (struct _fragment_user_data *)fbg->fragments[0]->user_data;

        // continuous controls
        const int left = glfwGetKey(glfw_context->window, GLFW_KEY_LEFT) == GLFW_PRESS;
        const int right = glfwGetKey(glfw_context->window, GLFW_KEY_RIGHT) == GLFW_PRESS;
        g_turn = right - left;

        const int up = glfwGetKey(glfw_context->window, GLFW_KEY_UP) == GLFW_PRESS;
        const int down = glfwGetKey(glfw_context->window, GLFW_KEY_DOWN) == GLFW_PRESS;
        g_walk = up - down;

        int space = glfwGetKey(glfw_context->window, GLFW_KEY_SPACE) == GLFW_PRESS;
        if (space && !space_was) {
            g_paused = !g_paused;
        }
        space_was = space;

        int d_key = glfwGetKey(glfw_context->window, GLFW_KEY_D) == GLFW_PRESS;
        if (d_key && !d_was) {
            show_depth_buffer = !show_depth_buffer;
        }
        d_was = d_key;

        int f_key = glfwGetKey(glfw_context->window, GLFW_KEY_F) == GLFW_PRESS;
        if (f_key && !f_was) {
            fog_enabled = !fog_enabled;
        }
        f_was = f_key;

        // note : these race the worker thread by a frame, fine for a demo
        if (fud0) {
            // a whole layer off at its scene node, subtree and all
            int g_key = glfwGetKey(glfw_context->window, GLFW_KEY_G) == GLFW_PRESS;
            if (g_key && !g_was) {
                fud0->grass_node->visible = !fud0->grass_node->visible;
            }
            g_was = g_key;

            int t_key = glfwGetKey(glfw_context->window, GLFW_KEY_T) == GLFW_PRESS;
            if (t_key && !t_was) {
                fud0->tree_node->visible = !fud0->tree_node->visible;
            }
            t_was = t_key;

            int b_key = glfwGetKey(glfw_context->window, GLFW_KEY_B) == GLFW_PRESS;
            if (b_key && !b_was) {
                fud0->fly_node->visible = !fud0->fly_node->visible;
            }
            b_was = b_key;

            int m_key = glfwGetKey(glfw_context->window, GLFW_KEY_M) == GLFW_PRESS;
            if (m_key && !m_was) {
                fud0->mist_node->visible = !fud0->mist_node->visible;
            }
            m_was = m_key;

            // the ground patches are where the dicing shows, cycle how they draw
            int w_key = glfwGetKey(glfw_context->window, GLFW_KEY_W) == GLFW_PRESS;
            if (w_key && !w_was) {
                for (int i = 0; i < GROUND_SPLIT * GROUND_SPLIT; i += 1) {
                    struct ryShader *s = fud0->ground_obj[i]->shader;
                    s->mode = (s->mode == FILL) ? WIREFRAME_SIDE1 : ((s->mode == WIREFRAME_SIDE1) ? POINTS : FILL);
                }
            }
            w_was = w_key;
        }

        fbg_glfwClear();

        fbg_clear(fbg, 0);

        fbg_image(fbg, renderbuffer_image, 0, 0);
        if (show_depth_buffer) {
            fbg_imageScale(fbg, depthbuffer_image, 0, 0, 0.25, 0.25);
        }

        // HUD
        const int gh = fbg->current_font.glyph_height;
        fbg_write(fbg, "GLADE", 4, 6);
        fbg_writeValue(fbg, 4, 6 + gh, 0, 160, 210, 170, "TRI %li", stats.tri_count);
        if (fud0) {
            fbg_writeValue(fbg, 4, 6 + gh * 2, 0, 160, 210, 170, "VIS %i/%i", fud0->visible_items, fud0->item_count);
        }
        fbg_write(fbg, "FPS:", 4, 6 + gh * 3);
        fbg_write(fbg, fbg->fps_char, fbg->current_font.glyph_width * 4 + 4, 6 + gh * 3);
        if (g_paused) {
            fbg_write(fbg, "PAUSED", 4, 6 + gh * 4);
        }
        fbg_write(fbg, "ARROWS G T B M W SPACE F D", 4, fbg->height - gh - 6);

        memset(&stats, 0, sizeof(struct ryRendererStats));

        if (show_depth_buffer) {
            fbg_drawInto(fbg, depthbuffer_image->data);
            fbg_clear(fbg, 0);
            fbg_drawInto(fbg, NULL);
        }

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
