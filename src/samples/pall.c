/**
 * PALL : an offline render. A street, some weeks after.
 *
 * Whatever went up is still coming down. Ash has been falling long enough to
 * have drifted -- against the kerbs, over the cars, into the doorways -- and it
 * is still falling now, thickly enough that the far end of the street is a
 * suggestion. The sun is up there somewhere behind it, orange and about as
 * bright as a streetlamp.
 *
 * The scene is built out of four ideas.
 *
 * ONE FUNCTION MAKES THE GROUND AND EVERYTHING ON IT. ashDepth(x, z) says how
 * deep the fall is at a place, and everything asks it: the ground is that depth
 * on top of the road, the kerbs and the cars are buried to exactly the line it
 * gives, the tracks worn through it are cut out of it, and the drift banked
 * against a wall is the same function knowing there is a wall there. Nothing is
 * placed on top of the ash -- things emerge from it.
 *
 * AND EVERY SURFACE IN THE FRAME ACCUMULATES. There is one accumulation term,
 * written once, that every solid shader calls: how much ash has settled here is
 * how flat the surface is, times how exposed to the sky it is, times a little
 * noise so the edge of it is ragged. A car roof takes it, a car door does not.
 * A window ledge takes it, the wall under the ledge does not. It costs four
 * lines and it is most of why the picture reads as buried rather than as grey.
 *
 * THE CANYON DOES THE LIGHTING. There is no shadow map and no shadow ray, but
 * there are three closed-form terms that between them put the light where a
 * street would put it. sunVis() runs the ray to the sun through the building
 * boxes and softens on the chord it cuts, so the low sun rakes the tops and the
 * road stays out of it. skyOpen() measures the wedge of sky a point can still
 * see between the two frontages, which is what makes the middle of the road
 * paler than the gutters and the base of every wall darker than its parapet.
 * contactAO() darkens the fall where something is sitting in it, so the cars
 * and the rubble are in the ash rather than on it. None of the three costs more
 * than a few dozen flops and together they are most of the depth in the frame.
 *
 * AND ONE FACADE FUNCTION IS BOTH THE MODEL AND THE MATERIAL. facadeFeat()
 * returns how far the wall steps in or out at a place and what that place is --
 * pilaster, sill, reveal, glass. massEval() displaces the box by the first and
 * the shader paints the second, so a window is a real recess with a real sill
 * over it and the dark pane is at the bottom of the hole rather than printed on
 * a flat slab.
 *
 * Everything else follows from those:
 *
 *  - the ash falling is thousands of additive motes in front of the lens, moved
 *    across the shutter so they draw as streaks, and the same ones nearer the
 *    fires come out orange because the fires are point lights and the motes
 *    read them;
 *  - the things that read against the smear at the end of the street are all
 *    silhouette -- lamp standards, the wires between them, aerials, a bus, the
 *    slabs hanging out of the buildings that lost their tops;
 *  - a few things are still burning, which is the only saturated colour left,
 *    and the reason the ash near them is warm; each one carries a plume of
 *    smoke that is lit from below by the fire under it;
 *  - and the air is doing most of the work: at forty metres the far side of the
 *    street is already half gone.
 *
 * Usage : pall [--preview] [--passes N] [--width N] [-o out.png]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#include "lodepng/lodepng.h"

#include "ry.h"

// ---- quality ----
static int out_w = 1280;
static int out_h = 800;
static int ss = 2;
static int passes = 22;
static mfloat_t shade_rate = 1.30f;
static const char *out_path = "pall.png";

// ---- camera ----
#define CAM_FOV 44.0f
#define APERTURE 0.055f
#define SHUTTER 0.090f

static vec3 cam_pos = { -3.10f, 1.64f, 15.0f };
static vec3 cam_look = { 1.60f, 5.20f, -44.0f };

// ---- the street ----
#define KERB_L (-7.4f)
#define KERB_R 7.4f
#define FRONT_X 11.2f
#define WALK_Y 0.145f

#define SUN_X 0.2400f
#define SUN_Y 0.1450f
#define SUN_Z (-0.9600f)

#define BLOCKS 12
#define CARS 9
#define TREES 14
#define PEOPLE 5
#define LAMPS 14
#define MOTES 1600
#define GLINTS 64
#define OCCLUDERS 200

#define FLOOR_H 3.30f

#define HAZE_DIST 72.0f
#define GRAIN_FADE 26.0f

static mfloat_t g_t = 0;
static vec3 g_cam_right = { 1, 0, 0 };
static vec3 g_cam_up = { 0, 1, 0 };
static vec3 g_cam_fwd = { 0, 0, -1 };
static vec3 g_eye = { 0, 0, 0 };

enum { KIND_ASH = 0, KIND_FACADE, KIND_CONCRETE, KIND_CAR, KIND_GLASS,
       KIND_TREE, KIND_PERSON, KIND_RUBBLE, KIND_FIRE, KIND_GLOW, KIND_MOTE,
       KIND_METAL, KIND_SMOKE, KIND_TYRE };

struct fx_data {
    void (*eval_geom)(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv);
    void *eval_user_data;
    mat4 model;

    int kind;
    vec3 albedo;
    vec3 emit;
    mfloat_t alpha;
    mfloat_t normal_eps;
    mfloat_t normal_eps_v;
    mfloat_t seed;
    mfloat_t k0, k1;
};

struct fx_object {
    struct ryObject *obj;
    struct ryGrid *grid;
    struct ryShader *shader;
    struct fx_data *data;
    struct rySceneNode *node;
};

#define FX_MAX_OBJECTS 4200

struct patch_conf {
    mfloat_t x0, x1, z0, z1;
};

struct box_conf {
    mfloat_t w, h, d;
    mfloat_t e1, e2;
};

struct mass_conf {
    mfloat_t w, d, h;
    mfloat_t bay, floors;
    mfloat_t seed;
    mfloat_t shear;          // where the top is broken off, or 1
    mfloat_t lit;            // how many windows still have fire behind them
    mfloat_t cx, cz;         // where it stands, so the sky term can find it
    int side;                // -1 left of the street, +1 right, 0 neither
};

struct car_conf {
    mfloat_t len, wid, hgt;
    mfloat_t cabin;
    mfloat_t seed;
    mfloat_t kind;           // 0 a saloon, 1 a van; the profile lerps between
};

// a tyre, kept in the body's own space so the yaw the car was placed with
// carries it round too
struct wheel_conf {
    vec3 pos;
    mfloat_t rad, half;
};

struct tree_conf {
    mfloat_t h, rad;
    mfloat_t seed;
};

struct figure_conf {
    mfloat_t h, girth, bulk, seed;
};

struct tube_conf {
    vec3 a, b;
    mfloat_t rad, sag;
};

struct glint {
    vec3 pos;
    vec3 color;
    mfloat_t power;
};

struct mote {
    struct rySceneNode *node;
    vec3 p0;
    mfloat_t fall, drift, size, bright, phase;
};

// a box the sun has to get past
struct blocker {
    vec3 lo, hi;
};

// something sitting in the fall, for the contact darkening under it
struct occluder {
    vec3 pos;
    mfloat_t rad, weight;
};

static struct fx_object g_items[FX_MAX_OBJECTS];
static int g_item_count = 0;

static struct rySceneNode *g_scene;

static struct patch_conf g_patch[300];
static int g_patch_count = 0;

static struct box_conf g_box[1100];
static int g_box_count = 0;

static struct tube_conf g_tube[900];
static int g_tube_count = 0;

static struct mass_conf g_mass[BLOCKS + 4];
static int g_mass_count = 0;

static struct car_conf g_carbody[CARS + 4];
static int g_car_count = 0;

static struct wheel_conf g_wheel[(CARS + 4) * 4];
static int g_wheel_count = 0;

static struct tree_conf g_tree[TREES];
static struct figure_conf g_figure[PEOPLE];

static struct glint g_glint[GLINTS];
static int g_glint_count = 0;

static struct mote g_mote[MOTES];
static int g_mote_count = 0;

static struct blocker g_blocker[BLOCKS + 8];
static int g_blocker_count = 0;

static struct occluder g_occluder[OCCLUDERS];
static int g_occluder_count = 0;

// ---- small math ----
static mfloat_t clamp01(mfloat_t x) { return x < 0 ? 0 : (x > 1 ? 1 : x); }
static mfloat_t mixf(mfloat_t a, mfloat_t b, mfloat_t t) { return a + (b - a) * t; }
static mfloat_t fract(mfloat_t x) { return x - floor(x); }
static mfloat_t maxf(mfloat_t a, mfloat_t b) { return a > b ? a : b; }

static mfloat_t smooth01(mfloat_t x) {
    x = clamp01(x);
    return x * x * (3.0f - 2.0f * x);
}

static mfloat_t sstep(mfloat_t e0, mfloat_t e1, mfloat_t x) {
    return smooth01((x - e0) / (e1 - e0));
}

// see ORRERY: rasterizer.c casts to unsigned char with no clamp
#define EXPOSURE 1.05f

static void tonemap3(mfloat_t *c) {
    for (int i = 0; i < 3; i += 1) {
        const mfloat_t x = c[i] < 0 ? 0 : c[i] * EXPOSURE;
        c[i] = x / (1 + x);
    }
}

static mfloat_t hash2i(int x, int y) {
    unsigned int h = (unsigned int)x * 374761393u + (unsigned int)y * 668265263u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= h >> 16;

    return (mfloat_t)(h & 0xFFFFFFu) / (mfloat_t)0xFFFFFFu;
}

static mfloat_t hash1(mfloat_t n) {
    const mfloat_t s = sin(n * 127.1f + 311.7f) * 43758.5453f;
    return s - floor(s);
}

static mfloat_t vnoise2(mfloat_t x, mfloat_t y) {
    const mfloat_t fx = floor(x), fy = floor(y);
    const int ix = (int)fx, iy = (int)fy;
    const mfloat_t tx = smooth01(x - fx), ty = smooth01(y - fy);

    return mixf(mixf(hash2i(ix, iy), hash2i(ix + 1, iy), tx),
                mixf(hash2i(ix, iy + 1), hash2i(ix + 1, iy + 1), tx), ty);
}

static mfloat_t fbm2(mfloat_t x, mfloat_t y, int octaves) {
    mfloat_t sum = 0, amp = 0.5f, norm = 0;

    for (int i = 0; i < octaves; i += 1) {
        sum += vnoise2(x, y) * amp;
        norm += amp;
        amp *= 0.5f;
        x *= 2.03f; y *= 2.01f;
    }

    return sum / norm;
}

static mfloat_t halton(int i, int base) {
    mfloat_t f = 1, r = 0;

    while (i > 0) {
        f /= (mfloat_t)base;
        r += f * (mfloat_t)(i % base);
        i /= base;
    }

    return r;
}

static void sunDir(mfloat_t *out) {
    out[0] = SUN_X; out[1] = SUN_Y; out[2] = SUN_Z;
}

// ============================================================================
// THE CANYON
// ============================================================================
//
// Three closed-form terms that put the light where a street puts it. None of
// them traces anything but a handful of boxes, and between them they are most
// of the depth in the picture.

// ---- how much of the sun a place can still see ----
//
// The ray to the sun, run through the building boxes. Rather than a hit test --
// which at this sun angle would give a hard line straight across the road and
// nothing a sun behind forty kilometres of ash would ever cast -- it measures
// the chord the ray cuts through each box and softens on that, so a ray that
// only clips the corner of a parapet comes back half lit.
#define SHADOW_SOFT 4.2f

static mfloat_t sunVis(mfloat_t *wp) {
    static const mfloat_t inv[3] = { 1.0f / SUN_X, 1.0f / SUN_Y, 1.0f / SUN_Z };

    mfloat_t vis = 1;

    for (int i = 0; i < g_blocker_count; i += 1) {
        const struct blocker *b = &g_blocker[i];

        mfloat_t t0 = -1e30f, t1 = 1e30f;

        for (int k = 0; k < 3; k += 1) {
            mfloat_t a = (b->lo[k] - wp[k]) * inv[k];
            mfloat_t c = (b->hi[k] - wp[k]) * inv[k];

            if (a > c) {
                const mfloat_t s = a; a = c; c = s;
            }

            t0 = a > t0 ? a : t0;
            t1 = c < t1 ? c : t1;
        }

        // behind us, or missed
        if (t1 <= t0 || t1 <= 0) {
            continue;
        }

        const mfloat_t enter = t0 > 0 ? t0 : 0;
        vis *= 1 - smooth01((t1 - enter) / SHADOW_SOFT);

        if (vis < 0.004f) {
            return 0;
        }
    }

    return vis;
}

// ---- how much sky is left ----
//
// A street is a slot. The wedge of sky a point can see is bounded by the two
// parapets either side of it, and that one angle is why the crown of the road
// is pale, the gutters are not, and every wall gets darker all the way down
// without anything having to cast anything.
static mfloat_t frontHeight(int side, mfloat_t z) {
    mfloat_t h = 0;

    for (int i = 0; i < g_mass_count; i += 1) {
        const struct mass_conf *m = &g_mass[i];

        if (m->side != side) {
            continue;
        }
        if (z < m->cz - m->d || z > m->cz + m->d) {
            continue;
        }

        const mfloat_t mh = m->h * (m->shear < 0.999f ? m->shear : 1.0f);
        h = mh > h ? mh : h;
    }

    return h;
}

static mfloat_t skyOpen(mfloat_t *wp) {
    const mfloat_t hl = frontHeight(-1, wp[2]);
    const mfloat_t hr = frontHeight(1, wp[2]);

    const mfloat_t dl = maxf(wp[0] + FRONT_X, 0.35f);
    const mfloat_t dr = maxf(FRONT_X - wp[0], 0.35f);

    const mfloat_t al = atan2(maxf(hl - wp[1], 0), dl);
    const mfloat_t ar = atan2(maxf(hr - wp[1], 0), dr);

    // and the fall itself is a lid: even out in the middle of the road there is
    // never a whole hemisphere of it. The floor is what keeps the base of a
    // wall a wall rather than a black band -- a canyon this deep would go to
    // nothing without one and take all the modelling with it.
    return clamp01(1 - (al + ar) / (mfloat_t)M_PI) * 0.84f + 0.16f;
}

// ---- what is sitting in the fall ----
//
// A car half buried in ash has no dark under it unless something puts one
// there. Every solid registers a sphere when it is built and the ash reads the
// list, which is the whole of the contact shadow in this picture.
static mfloat_t contactAO(mfloat_t *wp, mfloat_t *n) {
    mfloat_t k = 0;

    for (int i = 0; i < g_occluder_count; i += 1) {
        struct occluder *o = &g_occluder[i];

        vec3 d;
        glm_vec3_sub(o->pos, wp, d);

        const mfloat_t r2 = o->rad * o->rad * 4.4f;
        const mfloat_t d2 = glm_vec3_norm2(d);

        if (d2 > r2) {
            continue;
        }

        // straight overhead occludes; off to one side barely does
        const mfloat_t up = clamp01(glm_vec3_dot(d, n) / (sqrt(d2) + 1e-4f));

        k += o->weight * up * (1 - d2 / r2);
    }

    return clamp01(1 - k * 0.85f);
}

// ============================================================================
// THE FALL
// ============================================================================
//
// How deep the ash is at a place. Everything in the scene asks this: it is the
// ground, it is the waterline the cars and the kerbs are buried to, it is where
// the tracks are worn through, and it is the drift standing against every wall.
//
// It is written as a depth rather than as a height on purpose. Ash falls on
// what is already there, so what it wants to know is how sheltered a place is
// and how long it has had -- not what the terrain used to be.
static mfloat_t ashDepth(mfloat_t x, mfloat_t z) {
    // the general fall, deeper in the lee of the buildings on the right
    mfloat_t d = 0.34f + 0.10f * fbm2(x * 0.055f + 3.0f, z * 0.055f, 4);

    // Drifts bank against anything vertical. The street is a canyon, so the
    // deepest ash is up against the frontages and the shallowest is out in the
    // middle where the wind has had a run at it.
    const mfloat_t to_r = clamp01((x - (KERB_R - 1.0f)) / (FRONT_X - KERB_R + 1.0f));
    const mfloat_t to_l = clamp01(((KERB_L + 1.0f) - x) / (FRONT_X - KERB_R + 1.0f));

    d += 0.62f * pow(to_r, 1.7f);
    d += 0.40f * pow(to_l, 1.9f);

    // scoured down the middle
    d -= 0.14f * smooth01(1 - fabs(x) / 4.2f);

    // dunes along the street, because that is what a wind does to a loose fall
    d += 0.115f * (fbm2(x * 0.145f, z * 0.052f + 9.0f, 3) - 0.5f) * 2;

    // ---- the tracks ----
    // Somebody drove down here once, and later somebody walked. The ruts are
    // shallower than they were and the footprints are nearly gone, which is
    // most of what says how long ago.
    const mfloat_t rut = exp(-pow((fabs(x - 1.1f) - 0.85f) / 0.34f, 2.0f))
                       + exp(-pow((fabs(x - 1.1f) - 2.55f) / 0.34f, 2.0f));
    d -= 0.085f * rut * smooth01((z + 62.0f) / 24.0f);

    const mfloat_t wander = sin(z * 0.11f) * 1.4f + sin(z * 0.043f) * 2.6f;
    const mfloat_t walk = exp(-pow((x - (-4.6f + wander * 0.30f)) / 0.42f, 2.0f));
    d -= 0.055f * walk * smooth01((z + 50.0f) / 30.0f)
       * (0.55f + 0.45f * sin(z * 2.9f));

    return maxf(d, 0.02f);
}

// the surface itself: the road, plus what is lying on it
static mfloat_t groundY(mfloat_t x, mfloat_t z) {
    // the road, cambered, with the kerbs either side
    mfloat_t y = -0.075f * pow(clamp01(fabs(x) / KERB_R), 2.0f);

    if (fabs(x) > KERB_R) {
        y = WALK_Y;
    }

    return y + ashDepth(x, z);
}

// ============================================================================
// what has settled on a surface
// ============================================================================
//
// One term, called by every solid in the scene. How much ash is lying here is
// how flat this bit of surface is, times how much sky it can see, times enough
// noise that the edge of the deposit is ragged instead of a contour line. A car
// roof takes it and a car door does not, and that difference is doing more work
// in this picture than any amount of material variation.
static mfloat_t ashOn(mfloat_t *n, mfloat_t *wp, mfloat_t hold, mfloat_t seed) {
    const mfloat_t flat = smooth01((n[1] - 0.16f) / 0.55f);

    // under a ledge or inside a doorway it never gets there
    const mfloat_t sky = clamp01(0.45f + 0.55f * n[1]);

    const mfloat_t patch = fbm2(wp[0] * 2.4f + seed, wp[2] * 2.4f, 4);
    const mfloat_t fine = fbm2(wp[0] * 11.0f, wp[2] * 11.0f + seed, 3);
    const mfloat_t bare = fbm2(wp[0] * 34.0f + 17.0f, wp[2] * 34.0f + seed, 3);

    mfloat_t k = flat * sky * hold;
    k *= 0.55f + 0.75f * patch;

    // The edge wants to be torn at three scales, and the finest of them has to
    // be fine enough to bite on something two metres long. With one scale it
    // came out as a smooth contour and a car roof turned into a single unbroken
    // white plate, which was the loudest wrong note in the first version.
    k = smooth01((k - 0.18f) * 2.6f + (fine - 0.5f) * 0.80f + (bare - 0.5f) * 0.55f);

    return clamp01(k);
}

// ---- ground ----
static void patchEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct patch_conf *c = (struct patch_conf *)user_data;

    const mfloat_t x = c->x0 + (c->x1 - c->x0) * nu;
    const mfloat_t z = c->z0 + (c->z1 - c->z0) * nv;

    mfloat_t y = groundY(x, z);

    // the grain of the fall, retired with distance since there is nothing here
    // to mipmap
    const mfloat_t dx = x - g_eye[0], dz = z - g_eye[2];
    const mfloat_t d = sqrt(dx * dx + dz * dz);
    const mfloat_t fine = 1 - smooth01((d - GRAIN_FADE * 0.4f) / GRAIN_FADE);

    y += (fbm2(x * 3.4f, z * 3.4f + 5.0f, 3) - 0.5f) * 0.022f * fine;
    y += (fbm2(x * 14.0f, z * 14.0f, 2) - 0.5f) * 0.0055f * fine;

    // ---- the ripples ----
    // A loose fall that has had wind over it goes into ripples across the run
    // of the wind, and it is the single clearest thing that says the ground is
    // ash rather than snow. They wander with the same noise the dunes use, so
    // they bend round the drifts instead of running straight over them.
    const mfloat_t wander = fbm2(x * 0.09f + 21.0f, z * 0.09f, 3);
    const mfloat_t phase = x * 2.7f + z * 0.55f + wander * 9.0f;

    y += sin(phase) * 0.0075f * fine
       * smooth01((ashDepth(x, z) - 0.18f) * 6.0f);

    p[0] = x;
    p[1] = y;
    p[2] = z;
    p[3] = 1;
}

// ---- solids ----
static void boxEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct box_conf *c = (struct box_conf *)user_data;

    vec4 s;
    ry_superellipsoidPoint(s, nu, nv, c->e1, c->e2);

    p[0] = s[0] * c->w;
    p[1] = s[1] * c->h;
    p[2] = s[2] * c->d;
    p[3] = 1;
}

static void panelEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    p[0] = (nu - 0.5f) * 2;
    p[1] = (nv - 0.5f) * 2;
    p[2] = 0;
    p[3] = 1;
}

static void billboardEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    const mfloat_t x = (nu - 0.5f) * 2;
    const mfloat_t y = (nv - 0.5f) * 2;

    p[0] = g_cam_right[0] * x + g_cam_up[0] * y;
    p[1] = g_cam_right[1] * x + g_cam_up[1] * y;
    p[2] = g_cam_right[2] * x + g_cam_up[2] * y;
    p[3] = 1;
}

// a falling mote: a short streak, kept vertical and broadside to the lens
static void moteEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    vec3 side;
    glm_vec3_cross((vec3){ 0, 1, 0 }, g_cam_fwd, side);
    if (glm_vec3_norm2(side) < 1e-8f) {
        glm_vec3_copy(g_cam_right, side);
    }
    glm_vec3_normalize(side);

    const mfloat_t x = (nu - 0.5f) * 2 * 0.0075f;

    p[0] = side[0] * x;
    p[1] = (nv - 0.5f) * 2 * 0.038f;
    p[2] = side[2] * x;
    p[3] = 1;
}

static void tubeEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct tube_conf *c = (struct tube_conf *)user_data;

    vec3 pos, tang;
    for (int i = 0; i < 3; i += 1) {
        pos[i] = c->a[i] + (c->b[i] - c->a[i]) * nv;
        tang[i] = c->b[i] - c->a[i];
    }
    pos[1] -= c->sag * 4 * nv * (1 - nv);
    tang[1] -= c->sag * 4 * (1 - 2 * nv);

    glm_vec3_normalize(tang);

    vec3 sv, nn;
    glm_vec3_cross((vec3){ 0.17f, 0.0f, 0.985f }, tang, sv);
    if (glm_vec3_norm2(sv) < 1e-8f) {
        glm_vec3_cross((vec3){ 1, 0, 0 }, tang, sv);
    }
    glm_vec3_normalize(sv);
    glm_vec3_cross(tang, sv, nn);

    const mfloat_t a = nu * (mfloat_t)M_PI * 2;

    p[0] = pos[0] + (cos(a) * sv[0] + sin(a) * nn[0]) * c->rad;
    p[1] = pos[1] + (cos(a) * sv[1] + sin(a) * nn[1]) * c->rad;
    p[2] = pos[2] + (cos(a) * sv[2] + sin(a) * nn[2]) * c->rad;
    p[3] = 1;
}

// ---- the facade, which is one function used twice ----
//
// Given a place on a wall it says how far that place steps in or out of the
// nominal plane, and what it is: glass, a shelf you could stand a cup on, or
// masonry. massEval() displaces by the first and the shader paints the second,
// so the dark pane is at the bottom of a real hole with a real sill over it
// instead of being a rectangle printed on a slab.
struct facade_feat {
    mfloat_t off;            // metres proud of the wall plane, negative is in
    mfloat_t pane;           // 0..1 how much of this is glass
    mfloat_t shelf;          // 0..1 how much of this is a horizontal ledge
    mfloat_t recess;         // 0..1 how deep in the hole, for the ambient
};

static void facadeFeat(struct mass_conf *c, mfloat_t bu, mfloat_t y,
    struct facade_feat *o) {
    const mfloat_t cu = fract(bu);
    const mfloat_t fy = y / FLOOR_H;
    const mfloat_t cv = fract(fy);

    o->off = 0;
    o->pane = 0;
    o->shelf = 0;
    o->recess = 0;

    // the pilaster: the strip of wall between one bay and the next runs the
    // whole height and stands a little proud of both
    const mfloat_t bay_w = sstep(0.13f, 0.17f, cu) * sstep(0.87f, 0.83f, cu);
    o->off += 0.13f * (1 - bay_w);

    // ---- the ground floor is a different building ----
    // Shopfronts: one big opening per bay, a heavy fascia over it, and a plinth
    // under it. It is what stops a tower from looking like it was extruded.
    if (fy < 1.42f) {
        const mfloat_t shop = sstep(0.08f, 0.14f, cu) * sstep(0.92f, 0.86f, cu)
                            * sstep(0.10f, 0.20f, fy) * sstep(1.06f, 0.96f, fy);

        o->off -= 0.30f * shop;
        o->pane = shop;
        o->recess = shop;

        // the fascia over the shopfront, and the plinth it stands on
        const mfloat_t fascia = sstep(1.06f, 1.14f, fy) * sstep(1.40f, 1.32f, fy);
        o->off += 0.34f * fascia;
        o->shelf = fascia;

        o->off += 0.13f * sstep(0.20f, 0.10f, fy);

        return;
    }

    // ---- the windows above ----
    const mfloat_t win_u = sstep(0.20f, 0.24f, cu) * sstep(0.80f, 0.76f, cu);
    const mfloat_t win_v = sstep(0.31f, 0.35f, cv) * sstep(0.83f, 0.79f, cv);
    const mfloat_t win = win_u * win_v;

    o->off -= 0.30f * win;
    o->pane = win;
    o->recess = win;

    // The sill under it, which is the shelf the fall collects on. There are
    // several hundred of them in the frame and the line of white each one
    // carries is most of what makes a wall read as a wall from forty metres --
    // far more than the window itself, which is only a dark rectangle.
    const mfloat_t sill = sstep(0.14f, 0.20f, cu) * sstep(0.86f, 0.80f, cu)
                        * sstep(0.20f, 0.24f, cv) * sstep(0.325f, 0.305f, cv);
    o->off += 0.21f * sill;
    o->shelf = maxf(o->shelf, sill);

    // and the lintel above
    o->off += 0.10f * win_u * sstep(0.79f, 0.83f, cv) * sstep(0.92f, 0.88f, cv);

    // ---- the top ----
    // Only the ones that still have a top get a cornice; there is no point
    // detailing an edge that has been torn off.
    if (c->shear > 0.999f) {
        const mfloat_t d2t = c->h - y;

        const mfloat_t band = sstep(1.80f, 1.55f, d2t) * sstep(0.42f, 0.60f, d2t);
        o->off += 0.46f * band;
        o->shelf = maxf(o->shelf, sstep(0.72f, 0.50f, d2t) * sstep(0.30f, 0.42f, d2t));

        // the parapet standing above the cornice
        o->off += 0.14f * sstep(0.44f, 0.34f, d2t);
    }
}

// a building: four walls with something on them, and a top that may not be
// there any more
static void massEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct mass_conf *c = (struct mass_conf *)user_data;

    const mfloat_t t = nu * 4;
    int side = (int)t;
    side = side < 0 ? 0 : (side > 3 ? 3 : side);
    const mfloat_t f = t - (mfloat_t)side;

    mfloat_t ux, uz, nx = 0, nz = 0;
    switch (side) {
        case 0:  ux = -1 + 2 * f; uz = -1;         nz = -1; break;
        case 1:  ux =  1;         uz = -1 + 2 * f; nx =  1; break;
        case 2:  ux =  1 - 2 * f; uz =  1;         nz =  1; break;
        default: ux = -1;         uz =  1 - 2 * f; nx = -1; break;
    }

    mfloat_t y = nv * c->h;
    mfloat_t shear_k = 0;

    // the break, raked across the plan and torn along its edge
    if (c->shear < 0.999f) {
        const mfloat_t across = ux * 0.7f + uz * 0.7f;
        const mfloat_t lip = c->shear + across * 0.045f
                           + (fbm2(nu * 11.0f + c->seed, 0.0f, 3) - 0.5f) * 0.055f;

        if (nv > lip) {
            y = lip * c->h;
            shear_k = clamp01((nv - lip) * 40.0f);
        }
    }

    struct facade_feat ft;
    facadeFeat(c, (mfloat_t)side * c->bay + f * c->bay, y, &ft);

    // The relief is applied along the wall's own outward normal rather than by
    // scaling the box, so a sill is 15 cm everywhere instead of 15 cm on the
    // narrow face and half a metre on the wide one. Corners land on a pilaster
    // by construction -- the bay index is an integer there -- so the two walls
    // meet at the same offset and there is no seam.
    const mfloat_t off = ft.off * (1 - shear_k);

    p[0] = ux * c->w * (1 - 0.6f * shear_k) + nx * off;
    p[1] = y;
    p[2] = uz * c->d * (1 - 0.6f * shear_k) + nz * off;
    p[3] = 1;
}

// Where the greenhouse is. A car is a box with a smaller box set back on it;
// one superellipsoid is a bar of soap, which is what the first version of this
// was and what it looked like. cabin() is the only thing standing between the
// two, so it is worth having: it is what gives a bonnet, a screen, a roof and a
// boot instead of one curve from end to end.
static mfloat_t carCabin(struct car_conf *c, mfloat_t a) {
    const mfloat_t saloon = sstep(-0.70f, -0.42f, a) * sstep(0.46f, 0.14f, a);
    const mfloat_t van = sstep(-0.96f, -0.88f, a) * sstep(0.66f, 0.30f, a);

    return mixf(saloon, van, c->kind);
}

// The glazing. A first attempt drew it as a second slightly larger copy of the
// body in black, which poked through wherever the roof had sagged and read as a
// slash across the car. It is the same problem the facade has and it wants the
// same answer: recess the geometry and paint the hole.
static mfloat_t carGlass(struct car_conf *c, mfloat_t *s) {
    const mfloat_t band = sstep(0.12f, 0.30f, s[1]) * sstep(0.90f, 0.74f, s[1]);

    return carCabin(c, s[2]) * band;
}

static void carEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct car_conf *c = (struct car_conf *)user_data;

    vec4 s;
    ry_superellipsoidPoint(s, nu, nv, 0.26f, 0.20f);

    const mfloat_t a = s[2];                     // -1 at the tail, +1 at the nose
    const mfloat_t up = clamp01(s[1]);
    const mfloat_t dn = clamp01(-s[1]);

    const mfloat_t cab = carCabin(c, a);

    // full height only over the cabin; over the bonnet and the boot the deck
    // drops to the waist
    const mfloat_t deck = mixf(mixf(0.26f, 0.40f, c->kind), 1.00f, cab);

    // burnt out: the roof has sagged onto the pillars and the panels have gone
    const mfloat_t sag = 0.13f * up * (0.35f + 0.65f * cab)
                       * (0.62f + 0.38f * sin(a * 4.0f + c->seed));
    const mfloat_t buckle = 1 + 0.055f * sin(a * 9.0f + c->seed * 2.0f)
                                       * sin(s[1] * 7.0f);

    // the shoulder: widest at the waist, tucked in above and below
    const mfloat_t tuck = 1 - 0.22f * up * up * mixf(1.0f, 0.30f, c->kind)
                            - 0.18f * dn * dn;

    // the arches the wheels stand in
    const mfloat_t arch = 0.19f * (exp(-pow((a - 0.60f) / 0.19f, 2.0f))
                                 + exp(-pow((a + 0.64f) / 0.19f, 2.0f)))
                        * clamp01(-s[1] - 0.08f);

    mfloat_t y = s[1] * c->hgt * (s[1] > 0 ? deck : 1.0f);
    y = y * (1 - sag) + arch * c->hgt;

    // the windows are set in behind the pillars, so the pillars are the only
    // thing left holding the roof up and they read as such
    const mfloat_t win = 1 - 0.11f * carGlass(c, s);

    p[0] = s[0] * c->wid * tuck * buckle * mixf(1.0f, c->cabin, up * cab) * win;
    p[1] = y + c->hgt + 0.28f;
    p[2] = a * c->len * mixf(1.0f, 0.985f, carGlass(c, s));
    p[3] = 1;
}

// a tyre, in the body's own space so the yaw the car was placed with carries it
static void wheelEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct wheel_conf *c = (struct wheel_conf *)user_data;

    const mfloat_t a = nu * (mfloat_t)M_PI * 2;

    mfloat_t x, r;

    if (nv < 0.18f) {
        const mfloat_t t = nv / 0.18f;
        x = -1;
        r = 0.46f + 0.54f * sqrt(t);
    } else if (nv < 0.82f) {
        const mfloat_t t = (nv - 0.18f) / 0.64f;
        x = -1 + 2 * t;
        r = 1 - 0.05f * pow(fabs(2 * t - 1), 4.0f);
    } else {
        const mfloat_t t = (nv - 0.82f) / 0.18f;
        x = 1;
        r = 1 - 0.54f * sqrt(t);
    }

    p[0] = c->pos[0] + x * c->half;
    p[1] = c->pos[1] + cos(a) * r * c->rad;
    p[2] = c->pos[2] + sin(a) * r * c->rad;
    p[3] = 1;
}

// A dead street tree. A surface of revolution cannot fork -- a single lathe
// gives flutes, not limbs, which is what the first attempt produced and why
// they read as poles. So the trunk is what it actually is after this: SNAPPED.
// It tapers, it leans, and it stops raggedly partway up. The boughs are
// separate tubes, because boughs are separate things.
static void treeEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct tree_conf *c = (struct tree_conf *)user_data;

    const mfloat_t a = nu * (mfloat_t)M_PI * 2;
    const mfloat_t t = nv;

    mfloat_t r = c->rad * pow(1 - t * 0.62f, 1.5f)
               * (1 + 0.60f * (1 - t) * (1 - t) * (1 - t));

    // the break: the last tenth is torn off round the circumference
    const mfloat_t tear = 0.90f + 0.08f * sin(a * 3.0f + c->seed)
                                + 0.04f * sin(a * 7.0f - c->seed);
    mfloat_t y = t * c->h;

    if (t > tear) {
        y = tear * c->h;
        r *= 1 - 0.75f * clamp01((t - tear) * 30.0f);
    }

    // the bark, ridged the long way
    r *= 1 + 0.16f * (fbm2(a * 3.0f + c->seed, t * 16.0f, 3) - 0.5f);

    const mfloat_t lean = 0.13f * c->h * t * t;

    p[0] = cos(a) * r + lean;
    p[1] = y;
    p[2] = sin(a) * r + lean * 0.4f;
    p[3] = 1;
}

static mfloat_t figureRadius(struct figure_conf *c, mfloat_t v) {
    const mfloat_t g = c->girth;

    if (v < 0.030f) { return mixf(0.058f, 0.108f, v / 0.030f) * g; }
    if (v < 0.470f) {
        const mfloat_t t = (v - 0.030f) / 0.440f;
        return mixf(0.108f, 0.152f, t * t) * g;
    }
    if (v < 0.760f) {
        const mfloat_t t = (v - 0.470f) / 0.290f;
        return mixf(0.152f + c->bulk, 0.192f + c->bulk * 0.6f, smooth01(t)) * g;
    }
    if (v < 0.820f) {
        const mfloat_t t = (v - 0.760f) / 0.060f;
        return mixf(0.212f, 0.172f, t) * g;
    }
    if (v < 0.868f) { return 0.064f * g; }
    if (v < 0.980f) {
        const mfloat_t t = (v - 0.868f) / 0.112f;
        return sqrt(clamp01(1.0f - (2 * t - 1) * (2 * t - 1)) + 1e-4f) * 0.112f * g;
    }

    const mfloat_t t = (v - 0.980f) / 0.020f;
    return 0.112f * g * sqrt(clamp01(1 - t * t));
}

static void figureEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct figure_conf *c = (struct figure_conf *)user_data;

    const mfloat_t r = figureRadius(c, nv);
    const mfloat_t a = nu * (mfloat_t)M_PI * 2;
    const mfloat_t lean = 0.075f * c->h * (nv - 0.3f);

    p[0] = cos(a) * r * 1.06f + lean;
    p[1] = nv * c->h;
    p[2] = sin(a) * r * 0.62f;
    p[3] = 1;
}

// ============================================================================
// sky
// ============================================================================
static void skyColor(mfloat_t *dir, mfloat_t *out) {
    vec3 sun;
    sunDir(sun);

    const mfloat_t up = clamp01(dir[1]);
    const mfloat_t mu = glm_vec3_dot(dir, sun);

    // There is no sky. There is a ceiling of ash with a light behind it, and it
    // is nearly the same colour everywhere -- which is why the picture has to
    // find its structure somewhere other than the background.
    const mfloat_t g = pow(1 - up, 1.7f);

    out[0] = mixf(0.048f, 0.104f, g);
    out[1] = mixf(0.043f, 0.082f, g);
    out[2] = mixf(0.043f, 0.068f, g);

    // The cloud is a fall, not a fog: it comes down in sheets and the light
    // behind it is unevenly hidden. Without this the vista is a clean airbrushed
    // gradient and reads as an empty background rather than as weather.
    const mfloat_t az = atan2(dir[0], -dir[2]);
    const mfloat_t sheet = fbm2(az * 2.6f, up * 5.0f + 3.0f, 4) - 0.5f;
    const mfloat_t torn = fbm2(az * 7.4f + 11.0f, up * 13.0f, 3) - 0.5f;

    const mfloat_t veil = clamp01(0.62f + sheet * 1.30f + torn * 0.45f);

    // where the sun is: a smear, not a disc, and dimmer than it was -- the old
    // core blew a hole in the middle of the frame that everything else had to
    // compete with
    const mfloat_t glow = pow(clamp01(mu), 4.0f);
    const mfloat_t core = pow(clamp01(mu), 42.0f);

    const mfloat_t s = 0.42f + 0.58f * veil;

    out[0] += (glow * 0.128f + core * 0.235f) * s;
    out[1] += (glow * 0.070f + core * 0.112f) * s;
    out[2] += (glow * 0.028f + core * 0.042f) * s;

    // and the shafts through whatever gaps there are up there
    if (mu > 0.2f) {
        const mfloat_t rays = 0.5f + 0.5f * sin(az * 11.0f + 1.2f)
                                   * sin(az * 4.3f - 0.6f);

        const mfloat_t k = pow(clamp01((mu - 0.2f) / 0.8f), 2.4f) * rays * veil;

        out[0] += k * 0.062f;
        out[1] += k * 0.038f;
        out[2] += k * 0.018f;
    }

    // the ceiling darkens straight overhead, which gives the top of the frame
    // somewhere to go other than flat
    const mfloat_t lid = smooth01((up - 0.28f) * 2.2f);
    for (int i = 0; i < 3; i += 1) {
        out[i] *= 1 - 0.42f * lid;
    }
}

static void applyHaze(mfloat_t *color, mfloat_t dist, mfloat_t *view_dir) {
    const mfloat_t f = 1 - exp(-dist / HAZE_DIST);

    vec3 sky;
    skyColor(view_dir, sky);

    for (int i = 0; i < 3; i += 1) {
        color[i] = mixf(color[i], sky[i], f);
    }
}

// ---- the fires, which are the only real lights left ----
static void glintDiffuse(mfloat_t *wp, mfloat_t *n, mfloat_t gain, mfloat_t maxd2, mfloat_t *acc) {
    for (int i = 0; i < g_glint_count; i += 1) {
        vec3 ld;
        glm_vec3_sub(g_glint[i].pos, wp, ld);

        const mfloat_t d2 = glm_vec3_norm2(ld);
        if (d2 > maxd2) {
            continue;
        }
        glm_vec3_normalize(ld);

        const mfloat_t nd = glm_vec3_dot(ld, n);
        if (nd <= 0) {
            continue;
        }

        // the flicker is per source, so two fires never pulse together
        const mfloat_t fl = 0.78f + 0.22f * sin(g_t * 21.0f + (mfloat_t)i * 2.3f);
        const mfloat_t s = nd * g_glint[i].power * gain * fl / (d2 + 1.2f);

        acc[0] += g_glint[i].color[0] * s;
        acc[1] += g_glint[i].color[1] * s;
        acc[2] += g_glint[i].color[2] * s;
    }
}

// ============================================================================
// shading
// ============================================================================
static void pallShader(mfloat_t *rgba, struct ryShader *shader, struct ryCamera *camera,
    struct ryShaderParams *params) {
    struct fx_data *data = (struct fx_data *)shader->user_data;

    const mfloat_t u = params->uv[0], v = params->uv[1];

    mfloat_t alpha = shader->transparent ? data->alpha : 1;
    vec4 base = { data->albedo[0], data->albedo[1], data->albedo[2], 1 };

    vec3 sun;
    sunDir(sun);

    if (data->kind == KIND_GLOW || data->kind == KIND_FIRE) {
        const mfloat_t dx = (u - 0.5f) * 2, dy = (v - 0.5f) * 2;
        const mfloat_t r = clamp01(1 - sqrt(dx * dx + dy * dy));

        const mfloat_t fl = 0.70f + 0.30f * sin(g_t * 19.0f + data->seed * 5.0f)
                                  * sin(g_t * 31.0f - data->seed * 2.0f);

        vec3 c = { data->emit[0] * fl, data->emit[1] * fl, data->emit[2] * fl };
        tonemap3(c);

        alpha *= pow(r, data->k0);
        rgba[0] = c[0] * alpha; rgba[1] = c[1] * alpha;
        rgba[2] = c[2] * alpha; rgba[3] = alpha;
        return;
    }

    if (data->kind == KIND_SMOKE) {
        // A puff off a fire. Dark against the ceiling, lit from underneath by
        // the thing that made it, and torn enough at the edge that a stack of
        // them reads as one column rather than as a row of discs.
        const mfloat_t dx = (u - 0.5f) * 2, dy = (v - 0.5f) * 2;
        const mfloat_t rr = sqrt(dx * dx + dy * dy);

        const mfloat_t churn = fbm2(u * 4.0f + data->seed,
            v * 4.0f + g_t * 0.6f + data->seed, 4);

        const mfloat_t body = clamp01(1 - rr / (0.55f + 0.55f * churn));

        vec4 wpm;
        glm_mat4_mulv(data->model, (vec4){ 0, 0, 0, 1 }, wpm);

        vec3 c = { 0.046f, 0.042f, 0.041f };
        vec3 lit = { 0, 0, 0 };
        glintDiffuse(wpm, (vec3){ 0, -1, 0 }, 0.85f, 900.0f, lit);

        for (int i = 0; i < 3; i += 1) {
            c[i] = c[i] * (0.55f + 0.75f * churn) + lit[i] * data->k1;
        }

        vec3 vd;
        glm_vec3_sub(wpm, camera->position, vd);
        const mfloat_t dm = sqrt(glm_vec3_norm2(vd));
        glm_vec3_normalize(vd);
        applyHaze(c, dm, vd);

        tonemap3(c);

        alpha *= pow(body, data->k0);
        rgba[0] = c[0] * alpha; rgba[1] = c[1] * alpha;
        rgba[2] = c[2] * alpha; rgba[3] = alpha;
        return;
    }

    if (data->kind == KIND_MOTE) {
        // A flake of ash. Pale, softened at both ends so the streak has no cut,
        // and it reads whatever light is near it -- which is why the ones
        // drifting past a fire come out orange without being told to.
        const mfloat_t across = 1 - fabs(u - 0.5f) * 2;
        const mfloat_t along = sstep(0.0f, 0.18f, v) * sstep(1.0f, 0.82f, v);

        vec4 wpm;
        glm_mat4_mulv(data->model, (vec4){ 0, 0, 0, 1 }, wpm);

        vec3 c = { 0.115f, 0.104f, 0.098f };
        vec3 lit = { 0, 0, 0 };
        glintDiffuse(wpm, g_cam_up, 0.55f, 260.0f, lit);

        for (int i = 0; i < 3; i += 1) {
            c[i] += lit[i];
        }
        tonemap3(c);

        alpha *= pow(clamp01(across), 1.5f) * along;
        rgba[0] = c[0] * alpha; rgba[1] = c[1] * alpha;
        rgba[2] = c[2] * alpha; rgba[3] = alpha;
        return;
    }

    // ---- solids ----
    vec4 p0, pu, pv;
    data->eval_geom(data->eval_user_data, p0, u, v);
    data->eval_geom(data->eval_user_data, pu, u + data->normal_eps, v);
    data->eval_geom(data->eval_user_data, pv, u, v + data->normal_eps_v);

    vec4 wp;
    glm_mat4_mulv(data->model, p0, wp);

    vec3 tu, tv, n = { 0, 1, 0 };
    glm_vec3_sub(pu, p0, tu);
    glm_vec3_sub(pv, p0, tv);

    if (glm_vec3_norm2(tu) > 1e-20f && glm_vec3_norm2(tv) > 1e-20f) {
        glm_vec3_normalize(tu);
        glm_vec3_normalize(tv);
        glm_vec3_cross(tu, tv, n);

        if (glm_vec3_norm2(n) > 1e-10f) {
            glm_mat4_mulv3(data->model, n, 0, n);
            glm_vec3_normalize(n);
        } else {
            glm_vec3_copy((vec3){ 0, 1, 0 }, n);
        }
    }

    vec3 viewDir, toEye;
    glm_vec3_sub(wp, camera->position, viewDir);
    const mfloat_t dist = sqrt(glm_vec3_norm2(viewDir));
    glm_vec3_normalize(viewDir);
    glm_vec3_negate_to(viewDir, toEye);

    if (glm_vec3_dot(n, toEye) < 0) {
        glm_vec3_negate(n);
    }

    vec3 emit = { 0, 0, 0 };
    mfloat_t hold = 1;               // how well this surface holds a deposit
    mfloat_t ash_amt = 0;
    mfloat_t occ = 1;                // extra shut-in, for reveals and doorways

    if (data->kind == KIND_ASH) {
        // The fall itself, seen from on top of it. It is a good deal darker
        // than the first pass had it: burnt building is mid grey and gets
        // dirtier, and at this albedo the street stopped reading as a ski run.
        const mfloat_t grit = fbm2(p0[0] * 8.0f, p0[2] * 8.0f, 4);
        const mfloat_t damp = fbm2(p0[0] * 0.4f + 11.0f, p0[2] * 0.4f, 3);
        const mfloat_t soil = fbm2(p0[0] * 1.6f + 31.0f, p0[2] * 1.6f, 4);

        base[0] = 0.232f * (0.70f + 0.56f * grit);
        base[1] = 0.220f * (0.70f + 0.56f * grit);
        base[2] = 0.213f * (0.70f + 0.56f * grit);

        // where it has been rained on it has set, darker and slightly slick
        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(base[i], base[i] * 0.52f, smooth01((damp - 0.54f) * 4.0f) * 0.8f);
        }

        // and what came down with it was not all ash: there is soot and there
        // is brick dust in this, in patches
        base[0] = mixf(base[0], base[0] * 1.16f, smooth01((soil - 0.62f) * 5.0f));
        base[2] = mixf(base[2], base[2] * 0.84f, smooth01((soil - 0.62f) * 5.0f));

        // and where something has been through it, the road shows
        const mfloat_t depth = ashDepth(p0[0], p0[2]);
        const mfloat_t bare = smooth01((0.13f - depth) / 0.09f);

        base[0] = mixf(base[0], 0.038f, bare);
        base[1] = mixf(base[1], 0.037f, bare);
        base[2] = mixf(base[2], 0.039f, bare);

        ash_amt = 1;
    } else if (data->kind == KIND_FACADE) {
        struct mass_conf *c = (struct mass_conf *)data->eval_user_data;

        const mfloat_t soot = fbm2(p0[0] * 0.55f + c->seed, p0[1] * 0.30f, 4);
        const mfloat_t grime = fbm2(p0[0] * 2.6f, p0[1] * 2.6f + c->seed, 3);

        base[0] = 0.112f * (0.55f + 0.85f * grime) * (0.62f + 0.68f * soot);
        base[1] = 0.106f * (0.55f + 0.85f * grime) * (0.62f + 0.68f * soot);
        base[2] = 0.103f * (0.55f + 0.85f * grime) * (0.62f + 0.68f * soot);

        // the same function the wall was modelled with, asked what this place is
        const mfloat_t wu = u * 4 * c->bay;

        struct facade_feat ft;
        facadeFeat(c, wu, p0[1], &ft);

        const int iu = (int)wu, iv = (int)(p0[1] / FLOOR_H);
        const mfloat_t roll = hash2i(iu + (int)(c->seed * 71.0f),
            iv * 5 + (int)(c->seed * 29.0f));

        // most are simply out and black; a few still have something burning
        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(base[i], 0.007f, ft.pane * 0.96f);
        }

        if (roll < c->lit) {
            const mfloat_t k = hash1(roll * 53.0f + c->seed);
            const mfloat_t fl = 0.62f + 0.38f * sin(g_t * 14.0f + roll * 40.0f);
            const mfloat_t br = ft.pane * (0.30f + 0.70f * k) * fl * 1.35f;

            emit[0] += br * 1.00f;
            emit[1] += br * 0.40f;
            emit[2] += br * 0.11f;
        }

        // a reveal is a hole in a wall and sees very little sky; a sill is a
        // shelf and is where the fall collects
        hold = 0.28f + 1.30f * ft.shelf;
        occ = 1 - 0.68f * ft.recess;
    } else if (data->kind == KIND_METAL) {
        // painted steel, gone to rust under whatever paint is left
        const mfloat_t rust = fbm2(p0[1] * 3.4f + data->seed, u * 6.0f, 4);

        base[0] = mixf(0.028f, 0.062f, rust);
        base[1] = mixf(0.026f, 0.040f, rust);
        base[2] = mixf(0.027f, 0.030f, rust);

        hold = 0.55f;
    } else if (data->kind == KIND_TYRE) {
        base[0] = base[1] = base[2] = 0.013f;
        hold = 0.30f;
    } else if (data->kind == KIND_CAR) {
        struct car_conf *c = (struct car_conf *)data->eval_user_data;

        const mfloat_t rust = fbm2(p0[0] * 4.5f + data->seed, p0[2] * 4.5f, 4);
        const mfloat_t char_ = fbm2(p0[0] * 1.2f, p0[1] * 1.2f + data->seed, 3);

        // burnt out: no paint left, oxide over the char
        base[0] = mixf(0.020f, 0.058f, rust) * (0.6f + 0.7f * char_);
        base[1] = mixf(0.019f, 0.032f, rust) * (0.6f + 0.7f * char_);
        base[2] = mixf(0.020f, 0.021f, rust) * (0.6f + 0.7f * char_);

        // the same recess the body was modelled with, painted out: whatever is
        // in there is either soot-blind glass or the burnt inside of the car
        vec4 s;
        ry_superellipsoidPoint(s, u, v, 0.26f, 0.20f);

        const mfloat_t gl = carGlass(c, s);

        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(base[i], 0.008f, gl * 0.95f);
        }

        hold = mixf(1.15f, 0.22f, gl);
        occ = 1 - 0.55f * gl;
    } else if (data->kind == KIND_GLASS) {
        base[0] = base[1] = base[2] = 0.011f;
        hold = 0.25f;
    } else if (data->kind == KIND_TREE) {
        const mfloat_t bark = fbm2(u * 26.0f + data->seed, p0[1] * 6.0f, 4);

        base[0] = 0.036f * (0.55f + 0.9f * bark);
        base[1] = 0.032f * (0.55f + 0.9f * bark);
        base[2] = 0.030f * (0.55f + 0.9f * bark);

        hold = 0.55f;
    } else if (data->kind == KIND_PERSON) {
        base[0] = 0.030f; base[1] = 0.029f; base[2] = 0.032f;
        hold = 0.75f;
    } else if (data->kind == KIND_RUBBLE || data->kind == KIND_CONCRETE) {
        const mfloat_t grit = fbm2(p0[0] * 3.0f + data->seed, p0[1] * 3.0f, 4);
        const mfloat_t band = fbm2(p0[0] * 0.5f, p0[2] * 0.5f + data->seed, 3);

        base[0] = 0.098f * (0.58f + 0.80f * grit) * (0.72f + 0.5f * band);
        base[1] = 0.094f * (0.58f + 0.80f * grit) * (0.72f + 0.5f * band);
        base[2] = 0.092f * (0.58f + 0.80f * grit) * (0.72f + 0.5f * band);

        hold = 1.0f;
    }

    // ---- THE DEPOSIT ----
    if (data->kind != KIND_ASH) {
        ash_amt = ashOn(n, wp, hold, data->seed);

        // it is very slightly warmer than the things under it, because the only
        // light with any colour in it is the fires
        vec3 dust = { 0.268f, 0.254f, 0.244f };

        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(base[i], dust[i], ash_amt);
        }
    }

    // ---- and the deposit has a surface of its own ----
    // Ash on top of something is not a coat of paint: it is a few centimetres
    // of powder that has settled unevenly and been blown about since. Bending
    // the normal by the slope of a fine noise, in proportion to how much of it
    // is lying here, is what stops a covered car roof reading as a white decal.
    if (ash_amt > 0.02f) {
        const mfloat_t e = 0.035f;

        const mfloat_t h0 = fbm2(wp[0] * 7.0f, wp[2] * 7.0f, 3);
        const mfloat_t hx = fbm2((wp[0] + e) * 7.0f, wp[2] * 7.0f, 3);
        const mfloat_t hz = fbm2(wp[0] * 7.0f, (wp[2] + e) * 7.0f, 3);

        n[0] -= (hx - h0) * ash_amt * 2.6f;
        n[2] -= (hz - h0) * ash_amt * 2.6f;
        glm_vec3_normalize(n);
    }

    // ---- the light ----
    // One weak sun very low down through a very thick sky. The sun term is
    // small but it is the only directional thing in the frame, so it is worth
    // occluding properly: at this elevation the right-hand terrace keeps the
    // whole road out of it and only the parapets and the upper floors on the
    // far side actually catch anything.
    const mfloat_t nl = clamp01(glm_vec3_dot(n, sun));
    const mfloat_t vis = nl > 0.004f ? sunVis(wp) : 0;

    // and the sky is not a hemisphere down here, it is the slot between the two
    // frontages
    const mfloat_t open = skyOpen(wp) * occ
        * (data->kind == KIND_ASH ? contactAO(wp, n) : 1.0f);

    const mfloat_t up = clamp01(0.5f + 0.5f * n[1]) * open;

    vec3 lit = {
        nl * vis * 0.560f + up * 0.300f + 0.030f,
        nl * vis * 0.410f + up * 0.262f + 0.028f,
        nl * vis * 0.235f + up * 0.246f + 0.029f
    };

    // ash is a bright, completely matt powder: it takes the sky and gives it
    // straight back, which is why a buried street reads paler than a wet one
    for (int i = 0; i < 3; i += 1) {
        lit[i] *= 1 + ash_amt * 0.34f;
    }

    glintDiffuse(wp, n, 1.55f, 320.0f, lit);

    for (int i = 0; i < 3; i += 1) {
        base[i] = base[i] * lit[i] + emit[i];
    }

    applyHaze(base, dist, viewDir);
    tonemap3(base);

    rgba[0] = base[0] * alpha;
    rgba[1] = base[1] * alpha;
    rgba[2] = base[2] * alpha;
    rgba[3] = alpha;
}

// ============================================================================
// scene
// ============================================================================
static struct fx_object *addObject(struct rySceneNode *node,
    void (*eval)(void *, mfloat_t *, mfloat_t, mfloat_t), void *eval_ud,
    int kind, enum BlendMode blend, int transparent, mfloat_t alpha,
    mfloat_t rate, mint_t dice, mfloat_t *pos, mfloat_t *scale, mfloat_t *rot) {
    if (g_item_count >= FX_MAX_OBJECTS) {
        fprintf(stderr, "pall: out of object slots (%d)\n", FX_MAX_OBJECTS);
        exit(1);
    }

    struct fx_object *it = &g_items[g_item_count++];

    it->node = node;

    it->grid = ry_newGrid(1.0f / 16.0f, 1.0f / 16.0f, RY_GRID_DYNAMIC);
    it->grid->eval_geom = eval;
    it->grid->user_data = eval_ud;
    it->grid->shading_rate = rate;
    it->grid->max_dice = dice;

    it->data = (struct fx_data *)calloc(1, sizeof(struct fx_data));
    it->data->eval_geom = eval;
    it->data->eval_user_data = eval_ud;
    it->data->kind = kind;
    it->data->alpha = alpha;
    it->data->normal_eps = 0.0009f;
    it->data->normal_eps_v = 0.0009f;
    it->data->seed = hash1((mfloat_t)g_item_count * 3.3f) * 30.0f;
    glm_vec3_copy((vec3){ 0.090f, 0.086f, 0.084f }, it->data->albedo);
    glm_vec3_copy((vec3){ 1, 1, 1 }, it->data->emit);
    glm_mat4_identity(it->data->model);

    it->shader = ry_newShader(pallShader);
    it->shader->mode = FILL;
    it->shader->side = DOUBLE;
    it->shader->shading = FLAT;
    it->shader->blend = blend;
    it->shader->transparent = transparent;
    it->shader->depth_write = (transparent || blend != NORMAL) ? 0 : 1;
    it->shader->user_data = (void *)it->data;

    it->obj = ry_newObject(pos, scale, rot ? rot : (vec3){ 0, 0, 0 });
    it->obj->grid = it->grid;
    it->obj->shader = it->shader;

    ry_addSceneNodeObject(node, it->obj);

    return it;
}

static int addGlint(mfloat_t *pos, mfloat_t *color, mfloat_t power) {
    if (g_glint_count >= GLINTS) {
        return -1;
    }

    struct glint *g = &g_glint[g_glint_count];
    glm_vec3_copy(pos, g->pos);
    glm_vec3_copy(color, g->color);
    g->power = power;

    return g_glint_count++;
}

static void addBlocker(mfloat_t x0, mfloat_t y0, mfloat_t z0,
    mfloat_t x1, mfloat_t y1, mfloat_t z1) {
    if (g_blocker_count >= (int)(sizeof(g_blocker) / sizeof(g_blocker[0]))) {
        return;
    }

    struct blocker *b = &g_blocker[g_blocker_count++];

    glm_vec3_copy((vec3){ x0, y0, z0 }, b->lo);
    glm_vec3_copy((vec3){ x1, y1, z1 }, b->hi);
}

static void addOccluder(mfloat_t x, mfloat_t y, mfloat_t z, mfloat_t rad, mfloat_t weight) {
    if (g_occluder_count >= OCCLUDERS) {
        return;
    }

    struct occluder *o = &g_occluder[g_occluder_count++];

    glm_vec3_copy((vec3){ x, y, z }, o->pos);
    o->rad = rad;
    o->weight = weight;
}

static struct fx_object *addBloom(mfloat_t *pos, mfloat_t r, mfloat_t *color,
    mfloat_t falloff, mfloat_t alpha, int kind) {
    struct fx_object *o = addObject(g_scene, billboardEval, NULL, kind, ADDITIVE, 1, alpha,
        1.0f, 26, pos, (vec3){ r, r, r }, NULL);

    glm_vec3_copy(color, o->data->emit);
    o->data->k0 = falloff;
    o->grid->step_u = 1.0f / 9.0f;
    o->grid->step_v = 1.0f / 9.0f;
    o->shader->shading = SMOOTH;
    o->shader->alpha_test = 0.003f;

    return o;
}

static struct fx_object *addSlab(mfloat_t x, mfloat_t y, mfloat_t z,
    mfloat_t w, mfloat_t h, mfloat_t d, int kind, mfloat_t *albedo, mint_t dice,
    mfloat_t *rot) {
    struct box_conf *b = &g_box[g_box_count++];

    b->w = w; b->h = h; b->d = d;
    b->e1 = 0.10f; b->e2 = 0.10f;

    struct fx_object *o = addObject(g_scene, boxEval, b, kind, NORMAL, 0, 1,
        shade_rate, dice, (vec3){ x, y, z }, (vec3){ 1, 1, 1 }, rot);

    if (albedo) {
        glm_vec3_copy(albedo, o->data->albedo);
    }
    o->data->normal_eps = 0.0035f;
    o->data->normal_eps_v = 0.0035f;

    return o;
}

// a length of something round: a lamp standard, a handrail, a wire, a bar of
// reinforcement standing out of a broken floor
static struct fx_object *addRod(mfloat_t *a, mfloat_t *b, mfloat_t rad,
    mfloat_t sag, int kind, mint_t dice) {
    if (g_tube_count >= (int)(sizeof(g_tube) / sizeof(g_tube[0]))) {
        return &g_items[0];
    }

    struct tube_conf *t = &g_tube[g_tube_count++];

    glm_vec3_copy(a, t->a);
    glm_vec3_copy(b, t->b);
    t->rad = rad;
    t->sag = sag;

    struct fx_object *o = addObject(g_scene, tubeEval, t, kind, NORMAL, 0, 1,
        shade_rate, dice, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
    o->data->normal_eps = 0.004f;
    o->data->normal_eps_v = 0.004f;

    return o;
}

// ---- something still burning ----
//
// A fire is four things: the light it throws, the two haloes that are what a
// flame looks like through this much air, and the column of smoke off it. The
// column is what actually reads at distance -- it is the only vertical in the
// frame that moves.
static void addFire(mfloat_t x, mfloat_t y, mfloat_t z, mfloat_t scale,
    mfloat_t power, int smoke, mfloat_t seed) {
    vec3 flame = { 3.60f, 1.35f, 0.32f };

    addBloom((vec3){ x, y, z }, 1.35f * scale, flame, 2.6f, 0.44f, KIND_FIRE);
    addBloom((vec3){ x, y, z }, 4.0f * scale, flame, 3.0f, 0.11f, KIND_FIRE);
    addGlint((vec3){ x, y, z }, flame, power);

    for (int i = 0; i < smoke; i += 1) {
        const mfloat_t t = (mfloat_t)i / (mfloat_t)smoke;
        const mfloat_t f = seed + (mfloat_t)i * 1.7f;

        // it goes up and it leans off downwind, spreading as it cools
        const mfloat_t rise = 1.6f + t * 26.0f * scale;
        const mfloat_t r = scale * (1.1f + t * 6.5f);

        struct fx_object *o = addObject(g_scene, billboardEval, NULL, KIND_SMOKE,
            NORMAL, 1, mixf(0.62f, 0.16f, t), 1.0f, 22,
            (vec3){ x + rise * 0.30f + sin(f) * r * 0.35f,
                    y + rise,
                    z - rise * 0.42f + cos(f * 1.3f) * r * 0.35f },
            (vec3){ r, r, r }, NULL);

        o->data->k0 = 1.35f;
        o->data->k1 = 1.0f - t * 0.85f;      // only the bottom of it is lit
        o->data->seed = hash1(f * 3.1f) * 30.0f;
        o->shader->shading = SMOOTH;
        o->shader->alpha_test = 0.004f;
    }
}

// ---- the street ----
static void buildGround(void) {
    mfloat_t zs[22];
    int zn = 0;

    zs[zn++] = 22.0f;
    mfloat_t z = 22.0f, step = 2.2f;
    while (z > -140.0f && zn < 21) {
        z -= step;
        step *= 1.40f;
        zs[zn++] = z;
    }

    const mfloat_t xs[7] = { -FRONT_X, KERB_L, -3.4f, 0.6f, 4.2f, KERB_R, FRONT_X };

    for (int i = 0; i < zn - 1; i += 1) {
        const mfloat_t mz = (zs[i] + zs[i + 1]) * 0.5f - cam_pos[2];
        const mfloat_t d = fabs(mz);
        const mint_t dice = d < 20 ? 380 : (d < 60 ? 220 : 110);

        for (int j = 0; j < 6; j += 1) {
            struct patch_conf *c = &g_patch[g_patch_count++];

            c->x0 = xs[j]; c->x1 = xs[j + 1];
            c->z0 = zs[i]; c->z1 = zs[i + 1];

            struct fx_object *o = addObject(g_scene, patchEval, c, KIND_ASH, NORMAL, 0, 1,
                shade_rate, dice, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);

            // a fixed metric step, not a fixed uv step
            o->data->normal_eps = 0.018f / fabs(c->x1 - c->x0);
            o->data->normal_eps_v = 0.018f / fabs(c->z1 - c->z0);
        }
    }
}

static void buildBlocks(void) {
    vec3 concrete = { 0.098f, 0.094f, 0.092f };

    for (int side = 0; side < 2; side += 1) {
        mfloat_t z = 16.0f;

        for (int i = 0; i < BLOCKS / 2; i += 1) {
            const mfloat_t f = (mfloat_t)(side * 31 + i) * 1.37f + 2.0f;

            const mfloat_t wid = 10.0f + hash1(f * 1.7f) * 13.0f;
            const mfloat_t hgt = 16.0f + pow(hash1(f * 3.1f), 1.5f) * 34.0f;
            const mfloat_t dep = 12.0f + hash1(f * 5.3f) * 10.0f;

            const mfloat_t cz = z - wid * 0.5f;
            const mfloat_t cx = (side ? 1 : -1) * (FRONT_X + dep);

            struct mass_conf *m = &g_mass[g_mass_count++];

            m->w = dep; m->d = wid * 0.5f; m->h = hgt;
            m->bay = 3 + (mfloat_t)(int)(hash1(f * 7.1f) * 4);
            m->floors = floor(hgt / FLOOR_H);
            m->seed = hash1(f * 9.7f) * 40.0f;
            m->lit = (hash1(f * 11.3f) < 0.45f) ? (0.006f + hash1(f * 13.9f) * 0.020f) : 0.0f;
            m->cx = cx; m->cz = cz;
            m->side = side ? 1 : -1;

            // a third of them have lost their tops
            m->shear = (hash1(f * 17.3f) < 0.34f)
                ? (0.52f + hash1(f * 19.1f) * 0.40f) : 1.0f;

            const mfloat_t top = m->h * (m->shear < 0.999f ? m->shear : 1.0f);

            struct fx_object *b = addObject(g_scene, massEval, m, KIND_FACADE, NORMAL, 0, 1,
                shade_rate, 900, (vec3){ cx, 0, cz }, (vec3){ 1, 1, 1 }, NULL);
            b->data->normal_eps = 0.030f / (4 * (dep + wid));
            b->data->normal_eps_v = 0.030f / hgt;

            // what the sun has to get past to reach the road
            addBlocker(cx - dep, 0, cz - wid * 0.5f, cx + dep, top, cz + wid * 0.5f);

            // the fires that are still going, and the light they throw
            if (m->lit > 0) {
                const int fires = 1 + (int)(hash1(f * 23.7f) * 2);

                for (int k = 0; k < fires; k += 1) {
                    const mfloat_t fy = 3.0f + hash1(f * 29.3f + k) * (top * 0.55f);
                    const mfloat_t fz = cz + (hash1(f * 31.1f + k) - 0.5f) * wid * 0.6f;
                    const mfloat_t fx = (side ? 1 : -1) * (FRONT_X - 0.5f);

                    addFire(fx, fy, fz, 1.0f, 1.35f, 5, f + (mfloat_t)k * 3.3f);
                }
            }

            // ---- what a building that has lost its top looks like ----
            // The floors do not go with the walls. What is left is a stack of
            // slabs sticking out into the air with the reinforcement standing
            // up out of the broken edge of each one, and it is the clearest
            // signal in the frame that these are buildings rather than blocks.
            if (m->shear < 0.999f) {
                const int slabs = 2 + (int)(hash1(f * 71.3f) * 3);

                for (int k = 0; k < slabs; k += 1) {
                    const mfloat_t sy = top - (mfloat_t)k * FLOOR_H
                                      - hash1(f * 73.1f + k) * 0.6f;
                    const mfloat_t out = 0.8f + hash1(f * 79.3f + k) * 2.6f;
                    const mfloat_t sd = wid * (0.14f + hash1(f * 83.7f + k) * 0.24f);
                    const mfloat_t sx = (side ? 1 : -1) * (FRONT_X + out * 0.5f);

                    addSlab(sx, sy, cz + (hash1(f * 89.1f + k) - 0.5f) * wid * 0.5f,
                        out * 0.5f, 0.16f, sd, KIND_CONCRETE, concrete, 120,
                        (vec3){ hash1(f * 97.3f + k) * 14.0f - 7.0f, 0,
                                (side ? -1 : 1) * (3.0f + hash1(f * 101.1f + k) * 9.0f) });

                    // the bars out of the edge of it
                    for (int r = 0; r < 3; r += 1) {
                        const mfloat_t rf = f * 103.7f + (mfloat_t)(k * 3 + r);
                        const mfloat_t bz = cz + (hash1(rf) - 0.5f) * sd * 1.6f;
                        const mfloat_t bx = (side ? 1 : -1) * (FRONT_X + out * 0.9f);

                        addRod((vec3){ bx, sy, bz },
                            (vec3){ bx + (hash1(rf * 1.3f) - 0.5f) * 1.2f,
                                    sy + 0.7f + hash1(rf * 1.7f) * 1.1f,
                                    bz + (hash1(rf * 2.1f) - 0.5f) * 1.2f },
                            0.024f, 0.20f, KIND_METAL, 26);
                    }
                }
            } else {
                // ---- and what one that still has a top looks like ----
                // A roof is never empty. The tank, the lift overrun and the
                // masts are the only things up there that break the parapet
                // line, and against a lit ceiling that line is all silhouette.
                const mfloat_t rz = cz + (hash1(f * 107.3f) - 0.5f) * wid * 0.4f;
                const mfloat_t rx = (side ? 1 : -1) * (FRONT_X + dep * 0.9f);

                addSlab(rx, top + 1.5f, rz, 1.5f, 1.5f, 1.9f,
                    KIND_CONCRETE, concrete, 90, NULL);

                // the tank on its legs
                const mfloat_t tz = rz + 4.5f + hash1(f * 109.1f) * 3.0f;
                for (int k = 0; k < 4; k += 1) {
                    const mfloat_t lx = rx + ((k & 1) ? 1.1f : -1.1f);
                    const mfloat_t lz = tz + ((k & 2) ? 1.1f : -1.1f);

                    addRod((vec3){ lx, top, lz }, (vec3){ lx, top + 2.3f, lz },
                        0.075f, 0, KIND_METAL, 22);
                }
                addSlab(rx, top + 3.0f, tz, 1.35f, 0.75f, 1.35f,
                    KIND_METAL, NULL, 80, NULL);

                // and the masts, which are almost all of what shows
                const int masts = 1 + (int)(hash1(f * 113.3f) * 3);
                for (int k = 0; k < masts; k += 1) {
                    const mfloat_t mz = cz + (hash1(f * 127.1f + k) - 0.5f) * wid * 0.8f;
                    const mfloat_t mx = (side ? 1 : -1) * (FRONT_X + hash1(f * 131.7f + k) * dep * 1.6f);
                    const mfloat_t mh = 2.5f + hash1(f * 137.3f + k) * 5.5f;
                    const mfloat_t tilt = (hash1(f * 139.1f + k) - 0.5f) * 1.4f;

                    addRod((vec3){ mx, top, mz },
                        (vec3){ mx + tilt, top + mh, mz + tilt * 0.6f },
                        0.045f, 0, KIND_METAL, 22);

                    // the crossbars, which is what makes an aerial an aerial
                    for (int r = 1; r <= 3; r += 1) {
                        const mfloat_t ay = top + mh * (0.45f + (mfloat_t)r * 0.16f);
                        const mfloat_t aw = 0.85f - (mfloat_t)r * 0.16f;
                        const mfloat_t ax = mx + tilt * (ay - top) / mh;

                        addRod((vec3){ ax, ay, mz - aw }, (vec3){ ax, ay, mz + aw },
                            0.022f, 0, KIND_METAL, 14);
                    }
                }
            }

            // the rubble that came off it, banked against the frontage
            const int lumps = 3 + (int)(hash1(f * 37.7f) * 4);

            for (int k = 0; k < lumps; k += 1) {
                const mfloat_t rx = (side ? 1 : -1) * (FRONT_X - hash1(f * 41.3f + k) * 3.2f);
                const mfloat_t rz = cz + (hash1(f * 43.9f + k) - 0.5f) * wid * 0.9f;
                const mfloat_t rs = 0.5f + hash1(f * 47.1f + k) * 1.5f;

                addSlab(rx, groundY(rx, rz) + rs * 0.28f, rz,
                    rs, rs * 0.42f, rs * 0.8f, KIND_RUBBLE, concrete, 90,
                    (vec3){ hash1(f * 53.3f + k) * 40.0f - 20.0f,
                            hash1(f * 59.7f + k) * 360.0f,
                            hash1(f * 61.1f + k) * 30.0f - 15.0f });

                addOccluder(rx, groundY(rx, rz) + rs * 0.3f, rz, rs * 1.2f, 0.8f);
            }

            z -= wid + 1.2f + hash1(f * 67.3f) * 2.4f;
        }
    }

    // ---- the one that came down across the street ----
    // It is the only thing in the frame with a diagonal in it, which is the
    // whole reason for putting it there: everything else is a vertical or a
    // horizontal, and a picture of a buried street needs one line that is not.
    {
        struct mass_conf *m = &g_mass[g_mass_count++];

        m->w = 5.6f; m->d = 5.2f; m->h = 44.0f;
        m->bay = 4;
        m->floors = 13;
        m->seed = 7.0f;
        m->lit = 0.010f;
        m->shear = 0.72f;
        m->cx = 15.0f; m->cz = -74.0f;
        m->side = 0;                     // it is across the street, not beside it

        struct fx_object *o = addObject(g_scene, massEval, m, KIND_FACADE, NORMAL, 0, 1,
            shade_rate, 760, (vec3){ 15.0f, 2.0f, -74.0f }, (vec3){ 1, 1, 1 },
            (vec3){ 0, 24.0f, 61.0f });
        o->data->normal_eps = 0.00035f;
        o->data->normal_eps_v = 0.00035f;

        // it is still alight somewhere inside, and the column off it is the one
        // thing in the frame taller than the buildings
        addFire(6.0f, 15.0f, -64.0f, 2.4f, 2.6f, 8, 21.0f);

        // and the pile where it hit
        for (int k = 0; k < 12; k += 1) {
            const mfloat_t f = (mfloat_t)k * 2.3f + 5.0f;

            const mfloat_t rx = -6.0f + hash1(f * 1.7f) * 16.0f;
            const mfloat_t rz = -64.0f - hash1(f * 3.1f) * 12.0f;
            const mfloat_t rs = 0.9f + hash1(f * 5.3f) * 2.2f;

            addSlab(rx, groundY(rx, rz) + rs * 0.3f, rz,
                rs, rs * 0.45f, rs * 0.9f, KIND_RUBBLE, concrete, 90,
                (vec3){ hash1(f * 7.1f) * 50.0f - 25.0f,
                        hash1(f * 9.7f) * 360.0f,
                        hash1(f * 11.3f) * 40.0f - 20.0f });

            addOccluder(rx, groundY(rx, rz) + rs * 0.3f, rz, rs * 1.3f, 0.8f);

            for (int r = 0; r < 2; r += 1) {
                const mfloat_t rf = f * 13.7f + (mfloat_t)r;

                addRod((vec3){ rx, groundY(rx, rz), rz },
                    (vec3){ rx + (hash1(rf) - 0.5f) * 2.4f,
                            groundY(rx, rz) + 1.0f + hash1(rf * 1.9f) * 1.8f,
                            rz + (hash1(rf * 2.3f) - 0.5f) * 2.4f },
                    0.03f, 0.3f, KIND_METAL, 26);
            }
        }
    }
}

// ---- what was left in the road ----
static void addCar(mfloat_t x, mfloat_t z, mfloat_t yaw, mfloat_t f,
    mfloat_t kind, mfloat_t sc) {
    struct car_conf *c = &g_carbody[g_car_count++];

    c->kind = kind;
    c->len = (2.15f + hash1(f * 1.7f) * 0.55f) * sc;
    c->wid = (0.88f + hash1(f * 3.1f) * 0.12f) * sc;
    c->hgt = (0.58f + hash1(f * 5.3f) * 0.14f) * sc * mixf(1.0f, 1.45f, kind);
    c->cabin = 0.80f + hash1(f * 7.1f) * 0.12f;
    c->seed = hash1(f * 9.7f) * 30.0f;

    // sunk into the fall to whatever line the ash is at here
    const mfloat_t g = groundY(x, z);
    const mfloat_t sink = g - 0.34f - ashDepth(x, z) * 0.42f;
    const mfloat_t roll = hash1(f * 23.7f) * 8.0f - 4.0f;

    struct fx_object *b = addObject(g_scene, carEval, c, KIND_CAR, NORMAL, 0, 1,
        shade_rate, 320, (vec3){ x, sink, z },
        (vec3){ 1, 1, 1 }, (vec3){ 0, yaw, roll });
    b->data->seed = c->seed;
    b->data->normal_eps = 0.0016f;
    b->data->normal_eps_v = 0.0016f;

    // ---- the wheels ----
    // They are half in the ash and you see maybe a third of one, but a rounded
    // shape that meets the ground at a single tangent reads as a stone. Two
    // tyres and it is a vehicle.
    for (int k = 0; k < 4; k += 1) {
        if (g_wheel_count >= (int)(sizeof(g_wheel) / sizeof(g_wheel[0]))) {
            break;
        }

        struct wheel_conf *w = &g_wheel[g_wheel_count++];

        w->rad = 0.30f * sc * mixf(1.0f, 1.15f, kind);
        w->half = 0.11f * sc;

        glm_vec3_copy((vec3){ (k & 1) ? c->wid * 0.92f : -c->wid * 0.92f,
                              w->rad + 0.26f,
                              (k & 2) ? c->len * 0.60f : -c->len * 0.62f }, w->pos);

        struct fx_object *o = addObject(g_scene, wheelEval, w, KIND_TYRE, NORMAL, 0, 1,
            shade_rate, 70, (vec3){ x, sink, z },
            (vec3){ 1, 1, 1 }, (vec3){ 0, yaw, roll });
        o->data->normal_eps = 0.006f;
        o->data->normal_eps_v = 0.006f;
    }

    addOccluder(x, sink + c->hgt + 0.4f, z, c->len * 1.1f, 0.9f);
}

static void buildCars(void) {
    for (int i = 0; i < CARS; i += 1) {
        const mfloat_t f = (mfloat_t)i * 2.31f + 3.0f;

        // abandoned where they stopped: across lanes, up on kerbs, at angles
        const mfloat_t x = -5.4f + hash1(f * 11.3f) * 11.5f;
        const mfloat_t z = 6.0f - hash1(f * 13.9f) * 118.0f;
        const mfloat_t yaw = (hash1(f * 17.3f) - 0.5f) * 120.0f
                           + (hash1(f * 19.1f) < 0.5f ? 0.0f : 180.0f);

        addCar(x, z, yaw, f, hash1(f * 31.1f) < 0.25f ? 1.0f : 0.0f, 1.0f);
    }

    // ---- the bus ----
    // Slewed across the road at thirty metres, which is exactly where the
    // street starts dissolving into the smear. It is there to give that
    // distance something to be measured against.
    addCar(1.4f, -31.0f, 74.0f, 41.0f, 1.0f, 2.35f);

    // and one that never made it out of the near kerb
    addCar(-6.3f, -3.0f, 168.0f, 53.0f, 0.0f, 1.0f);
}

static void buildTrees(void) {
    for (int i = 0; i < TREES; i += 1) {
        const mfloat_t f = (mfloat_t)i * 1.93f + 7.0f;

        struct tree_conf *c = &g_tree[i];
        c->h = 3.4f + hash1(f * 1.7f) * 2.6f;
        c->rad = c->h * 0.070f;
        c->seed = hash1(f * 3.1f) * 30.0f;

        // in the pavement, at the spacing a street planting has
        const int side = (i & 1);
        const mfloat_t x = (side ? 1 : -1) * (KERB_R + 1.5f);
        const mfloat_t z = 8.0f - (mfloat_t)i * 8.5f - hash1(f * 5.3f) * 3.0f;

        const mfloat_t gy = groundY(x, z) - 0.15f;

        struct fx_object *o = addObject(g_scene, treeEval, c, KIND_TREE, NORMAL, 0, 1,
            shade_rate, 300, (vec3){ x, gy, z }, (vec3){ 1, 1, 1 }, NULL);
        o->data->seed = c->seed;
        o->data->normal_eps = 0.0022f;
        o->data->normal_eps_v = 0.0022f;

        addOccluder(x, gy + 0.5f, z, 0.9f, 0.55f);

        // the limbs it still has, going out and up from the break
        const int limbs = 2 + (int)(hash1(f * 7.1f) * 3);

        for (int k = 0; k < limbs; k += 1) {
            const mfloat_t la = hash1(f * 9.7f + k) * 6.283f;
            const mfloat_t at = 0.52f + hash1(f * 11.3f + k) * 0.36f;
            const mfloat_t ll = c->h * (0.28f + hash1(f * 13.9f + k) * 0.30f);

            const mfloat_t bx = x + 0.13f * c->h * at * at;
            const mfloat_t by = gy + c->h * at;

            struct tube_conf *tb = &g_tube[g_tube_count++];

            glm_vec3_copy((vec3){ bx, by, z }, tb->a);
            glm_vec3_copy((vec3){ bx + cos(la) * ll * 0.72f,
                                  by + ll * 0.62f,
                                  z + sin(la) * ll * 0.72f }, tb->b);
            tb->rad = c->rad * (0.34f - (mfloat_t)k * 0.05f);
            tb->sag = ll * 0.10f;

            struct fx_object *bo = addObject(g_scene, tubeEval, tb, KIND_TREE, NORMAL, 0, 1,
                shade_rate, 90, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
            bo->data->seed = c->seed + (mfloat_t)k;

            // and a couple of finer ones off each of those
            if (k < 2) {
                for (int m = 0; m < 2; m += 1) {
                    struct tube_conf *tw = &g_tube[g_tube_count++];

                    const mfloat_t ta = la + (m ? 0.9f : -0.8f);
                    const mfloat_t tl = ll * 0.55f;

                    glm_vec3_copy(tb->b, tw->a);
                    glm_vec3_copy((vec3){ tb->b[0] + cos(ta) * tl * 0.8f,
                                          tb->b[1] + tl * 0.5f,
                                          tb->b[2] + sin(ta) * tl * 0.8f }, tw->b);
                    tw->rad = tb->rad * 0.5f;
                    tw->sag = tl * 0.12f;

                    struct fx_object *tо = addObject(g_scene, tubeEval, tw, KIND_TREE,
                        NORMAL, 0, 1, shade_rate, 60,
                        (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
                    tо->data->seed = c->seed + (mfloat_t)(k * 3 + m);
                }
            }
        }
    }
}

static void buildPeople(void) {
    for (int i = 0; i < PEOPLE; i += 1) {
        const mfloat_t f = (mfloat_t)i * 3.7f + 11.0f;

        struct figure_conf *c = &g_figure[i];
        c->h = 1.60f + hash1(f * 1.7f) * 0.26f;
        c->girth = 0.94f + hash1(f * 3.1f) * 0.22f;
        c->bulk = 0.02f + hash1(f * 5.3f) * 0.05f;
        c->seed = hash1(f * 7.1f) * 30.0f;

        // spread down the street, small, and going away
        const mfloat_t x = -5.0f + hash1(f * 9.7f) * 3.2f;
        const mfloat_t z = -6.0f - (mfloat_t)i * 13.0f - hash1(f * 11.3f) * 8.0f;

        struct fx_object *o = addObject(g_scene, figureEval, c, KIND_PERSON, NORMAL, 0, 1,
            shade_rate, 180, (vec3){ x, groundY(x, z) - 0.05f, z },
            (vec3){ 1, 1, 1 }, (vec3){ 0, hash1(f * 13.9f) * 360.0f, 0 });
        o->data->normal_eps = 0.0018f;
        o->data->normal_eps_v = 0.0018f;

        addOccluder(x, groundY(x, z) + 0.35f, z, 0.55f, 0.5f);
    }
}

// ============================================================================
// the street itself
// ============================================================================
//
// Everything here exists for the same reason: the far end of the road is a lit
// smear, and anything standing in front of it is a black silhouette for free.
// A buried street with nothing in it reads as a snowfield. A buried street with
// a lamp standard, a wire and a traffic head in it reads as a street.
static void buildKerbs(void) {
    vec3 stone = { 0.088f, 0.085f, 0.086f };

    for (int side = 0; side < 2; side += 1) {
        const mfloat_t x = (side ? KERB_R : KERB_L);

        for (int i = 0; i < 34; i += 1) {
            const mfloat_t f = (mfloat_t)(side * 61 + i) * 1.31f + 5.0f;
            const mfloat_t z = 18.0f - (mfloat_t)i * 3.6f;

            // a kerb is only a kerb where the fall has not gone over it, and
            // the tops of the stones that are still showing are what draws the
            // one long straight line this picture has
            addSlab(x, WALK_Y - 0.075f + ashDepth(x, z) * 0.10f, z,
                0.16f, 0.13f, 1.72f, KIND_CONCRETE, stone, 60,
                (vec3){ 0, (hash1(f) - 0.5f) * 2.5f, (hash1(f * 1.7f) - 0.5f) * 3.0f });
        }
    }
}

static void buildLamps(void) {
    static mfloat_t head_x[LAMPS], head_y[LAMPS], head_z[LAMPS];
    int heads = 0;

    for (int i = 0; i < LAMPS; i += 1) {
        const mfloat_t f = (mfloat_t)i * 2.17f + 13.0f;

        const int side = (i & 1);
        const mfloat_t x = (side ? 1 : -1) * (KERB_R + 0.55f);
        const mfloat_t z = 10.0f - (mfloat_t)i * 9.5f - hash1(f * 1.7f) * 2.0f;

        const mfloat_t g = groundY(x, z) - 0.2f;
        const mfloat_t h = 7.2f + hash1(f * 3.1f) * 1.6f;

        // one in five has been knocked over and is lying in the road, which is
        // worth more than the four that are standing
        const int down = (hash1(f * 5.3f) < 0.2f);

        if (down) {
            const mfloat_t la = hash1(f * 7.1f) * 6.283f;

            addRod((vec3){ x, g + 0.4f, z },
                (vec3){ x + cos(la) * h * 0.9f, groundY(x, z) + 0.25f,
                        z + sin(la) * h * 0.9f },
                0.10f, 0, KIND_METAL, 60);

            addOccluder(x + cos(la) * h * 0.45f, g + 0.4f, z + sin(la) * h * 0.45f,
                1.6f, 0.5f);
            continue;
        }

        // the standard, tapered by being two rods
        addRod((vec3){ x, g, z }, (vec3){ x, g + h * 0.55f, z }, 0.105f, 0, KIND_METAL, 70);
        addRod((vec3){ x, g + h * 0.55f, z }, (vec3){ x, g + h, z }, 0.075f, 0, KIND_METAL, 70);

        // the arm out over the road, and the lantern on the end of it
        const mfloat_t reach = (side ? -1 : 1) * (1.5f + hash1(f * 9.7f) * 0.5f);

        addRod((vec3){ x, g + h, z }, (vec3){ x + reach, g + h + 0.55f, z },
            0.062f, -0.35f, KIND_METAL, 50);

        addSlab(x + reach, g + h + 0.52f, z, 0.46f, 0.10f, 0.20f,
            KIND_METAL, NULL, 50, NULL);

        if (heads < LAMPS) {
            head_x[heads] = x + reach;
            head_y[heads] = g + h + 0.55f;
            head_z[heads] = z;
            heads += 1;
        }

        addOccluder(x, g + 0.6f, z, 0.9f, 0.45f);
    }

    // ---- the wires ----
    // Whatever was strung across this street is still strung across it, and it
    // is sagging further than it was. Two catenaries against a lit ceiling do
    // more for the depth of a shot than another building would.
    for (int i = 0; i + 1 < heads; i += 2) {
        addRod((vec3){ head_x[i], head_y[i] - 0.1f, head_z[i] },
               (vec3){ head_x[i + 1], head_y[i + 1] - 0.1f, head_z[i + 1] },
               0.026f, 1.5f + hash1((mfloat_t)i * 3.3f) * 1.4f, KIND_METAL, 90);
    }

    // and a couple running the length of it, which is what gives the vanishing
    // point something to converge on
    for (int i = 0; i < 2; i += 1) {
        const mfloat_t x = (i ? 1 : -1) * (KERB_R + 0.4f);

        for (int k = 0; k < 6; k += 1) {
            const mfloat_t z0 = 8.0f - (mfloat_t)k * 19.0f;

            addRod((vec3){ x, 7.4f, z0 }, (vec3){ x, 7.4f, z0 - 19.0f },
                0.022f, 0.9f, KIND_METAL, 90);
        }
    }
}

static void buildFurniture(void) {
    vec3 stone = { 0.092f, 0.089f, 0.088f };

    // ---- traffic heads, dead ----
    for (int i = 0; i < 3; i += 1) {
        const mfloat_t f = (mfloat_t)i * 4.7f + 23.0f;

        const int side = (i & 1);
        const mfloat_t x = (side ? 1 : -1) * (KERB_R + 0.35f);
        const mfloat_t z = -4.0f - (mfloat_t)i * 26.0f;
        const mfloat_t g = groundY(x, z) - 0.2f;

        const mfloat_t lean = (hash1(f) - 0.5f) * 0.9f;

        addRod((vec3){ x, g, z }, (vec3){ x + lean, g + 3.3f, z + lean * 0.4f },
            0.062f, 0, KIND_METAL, 60);

        addSlab(x + lean, g + 3.75f, z + lean * 0.4f, 0.16f, 0.46f, 0.20f,
            KIND_METAL, NULL, 60,
            (vec3){ 0, hash1(f * 1.7f) * 40.0f - 20.0f, lean * 22.0f });

        addOccluder(x, g + 0.4f, z, 0.7f, 0.4f);
    }

    // ---- bollards and meters along the near pavement ----
    for (int i = 0; i < 16; i += 1) {
        const mfloat_t f = (mfloat_t)i * 1.63f + 31.0f;

        const int side = (i & 1);
        const mfloat_t x = (side ? 1 : -1) * (KERB_R + 1.05f) + (hash1(f) - 0.5f) * 0.3f;
        const mfloat_t z = 12.0f - (mfloat_t)i * 5.5f;
        const mfloat_t g = groundY(x, z);

        const mfloat_t h = 0.42f + hash1(f * 1.7f) * 0.22f;

        addRod((vec3){ x, g - 0.25f, z },
               (vec3){ x + (hash1(f * 2.3f) - 0.5f) * 0.5f, g + h, z },
               0.075f, 0, KIND_METAL, 30);
    }

    // ---- a skip, tipped, and the dumpster beside it ----
    {
        const mfloat_t x = 5.4f, z = -14.0f;

        addSlab(x, groundY(x, z) + 0.55f, z, 1.15f, 0.62f, 2.5f,
            KIND_METAL, NULL, 120, (vec3){ 6.0f, 18.0f, -14.0f });
        addOccluder(x, groundY(x, z) + 0.6f, z, 2.4f, 0.9f);

        addSlab(-6.9f, groundY(-6.9f, -9.0f) + 0.62f, -9.0f, 0.75f, 0.68f, 1.4f,
            KIND_METAL, NULL, 100, (vec3){ 0, 8.0f, 0 });
        addOccluder(-6.9f, groundY(-6.9f, -9.0f) + 0.6f, -9.0f, 1.5f, 0.8f);
    }

    // ---- a sign, still up, and one that is not ----
    for (int i = 0; i < 4; i += 1) {
        const mfloat_t f = (mfloat_t)i * 5.9f + 43.0f;

        const int side = (i & 1);
        const mfloat_t x = (side ? 1 : -1) * (KERB_R + 0.8f);
        const mfloat_t z = -1.0f - (mfloat_t)i * 17.0f;
        const mfloat_t g = groundY(x, z);

        const mfloat_t h = 2.1f + hash1(f) * 0.6f;

        addRod((vec3){ x, g - 0.2f, z }, (vec3){ x, g + h, z }, 0.038f, 0, KIND_METAL, 40);
        addSlab(x, g + h - 0.2f, z, 0.02f, 0.28f, 0.34f, KIND_METAL, stone, 40,
            (vec3){ 0, hash1(f * 1.7f) * 50.0f - 25.0f, hash1(f * 2.3f) * 16.0f - 8.0f });
    }
}

// ---- the fires that are down here rather than up there ----
//
// Every fire used to be a window on a facade thirty metres away, which meant
// nothing in the near half of the frame was ever warm and the whole picture sat
// in one grey. These are at street level and close enough to matter.
static void buildGroundFires(void) {
    static const mfloat_t fx[4] = { 8.2f, -7.6f, 3.1f, -2.4f };
    static const mfloat_t fz[4] = { -18.0f, -27.0f, -47.0f, -9.5f };
    static const mfloat_t fs[4] = { 1.05f, 0.85f, 1.30f, 0.55f };
    static const mfloat_t fp[4] = { 4.2f, 3.2f, 4.6f, 2.6f };

    vec3 charred = { 0.020f, 0.019f, 0.019f };

    for (int i = 0; i < 4; i += 1) {
        const mfloat_t g = groundY(fx[i], fz[i]);

        // whatever is burning: a heap of it
        for (int k = 0; k < 4; k += 1) {
            const mfloat_t f = (mfloat_t)(i * 7 + k) * 1.9f + 3.0f;
            const mfloat_t rs = 0.35f + hash1(f) * 0.55f * fs[i];

            addSlab(fx[i] + (hash1(f * 1.7f) - 0.5f) * 1.6f * fs[i],
                g + rs * 0.3f,
                fz[i] + (hash1(f * 2.3f) - 0.5f) * 1.6f * fs[i],
                rs, rs * 0.5f, rs * 0.85f, KIND_RUBBLE, charred, 60,
                (vec3){ hash1(f * 3.1f) * 60.0f - 30.0f,
                        hash1(f * 4.3f) * 360.0f,
                        hash1(f * 5.7f) * 60.0f - 30.0f });
        }

        addFire(fx[i], g + 0.55f * fs[i], fz[i], fs[i], fp[i], 5,
            (mfloat_t)i * 11.0f + 3.0f);

        addOccluder(fx[i], g + 0.4f, fz[i], 1.4f * fs[i], 0.5f);
    }
}

// ---- what is lying about ----
static void buildDebris(void) {
    vec3 stone = { 0.086f, 0.083f, 0.082f };
    vec3 paper = { 0.180f, 0.172f, 0.162f };

    for (int i = 0; i < 90; i += 1) {
        const mfloat_t f = (mfloat_t)i * 1.29f + 17.0f;

        // packed into the near third, because that is where anything this small
        // is more than one pixel across
        const mfloat_t x = -9.0f + hash1(f * 1.7f) * 18.0f;
        const mfloat_t z = 12.0f - pow(hash1(f * 2.3f), 0.6f) * 46.0f;
        const mfloat_t g = groundY(x, z);

        const int flat = (hash1(f * 3.1f) < 0.35f);
        const mfloat_t s = 0.09f + hash1(f * 4.3f) * 0.20f;

        // a sheet of something, or a lump of something
        addSlab(x, g + (flat ? 0.010f : s * 0.28f), z,
            flat ? s * 1.15f : s, flat ? 0.010f : s * 0.42f, flat ? s * 0.9f : s * 0.8f,
            flat ? KIND_CONCRETE : KIND_RUBBLE, flat ? paper : stone, 40,
            (vec3){ flat ? (hash1(f * 5.7f) - 0.5f) * 22.0f
                         : hash1(f * 5.7f) * 60.0f - 30.0f,
                    hash1(f * 6.1f) * 360.0f,
                    flat ? (hash1(f * 7.3f) - 0.5f) * 22.0f
                         : hash1(f * 7.3f) * 60.0f - 30.0f });
    }
}

// ---- what is still coming down ----
static void buildMotes(void) {
    for (int i = 0; i < MOTES; i += 1) {
        const mfloat_t f = (mfloat_t)i * 1.37f + 3.0f;

        struct mote *m = &g_mote[g_mote_count++];

        // a column standing in front of the lens; past twenty metres a flake is
        // a fraction of a pixel and buys nothing but cost
        const mfloat_t depth = 1.1f + pow(hash1(f * 2.3f), 0.8f) * 19.0f;
        const mfloat_t across = (hash1(f * 4.1f) * 2 - 1) * 0.85f;

        glm_vec3_copy((vec3){ cam_pos[0] + across * depth + 0.16f * depth,
                              0.4f, cam_pos[2] - depth }, m->p0);

        m->fall = 0.85f + hash1(f * 6.7f) * 1.15f;
        m->drift = 0.35f + hash1(f * 8.9f) * 0.55f;
        m->size = 0.55f + hash1(f * 11.1f) * 1.15f;
        m->bright = 0.10f + hash1(f * 13.3f) * 0.30f;
        m->phase = hash1(f * 17.7f);

        m->node = ry_newSceneNode();
        ry_addSceneNode(g_scene, m->node);

        struct fx_object *o = addObject(m->node, moteEval, NULL, KIND_MOTE,
            ADDITIVE, 1, m->bright, 0, 6, (vec3){ 0, 0, 0 },
            (vec3){ m->size, m->size, m->size }, NULL);
        o->grid->step_u = 1.0f / 3.0f;
        o->grid->step_v = 1.0f / 6.0f;
        o->shader->shading = SMOOTH;
        o->shader->alpha_test = 0.003f;
    }
}

static void buildScene(void) {
    g_scene = ry_newSceneNode();
    glm_vec3_copy(cam_pos, g_eye);

    buildGround();
    buildBlocks();
    buildKerbs();
    buildCars();
    buildTrees();
    buildLamps();
    buildFurniture();
    buildGroundFires();
    buildDebris();
    buildPeople();
    buildMotes();
}

static void updateScene(mfloat_t t) {
    g_t = t;

    // Ash does not fall like rain: it is light enough to be pushed sideways and
    // it comes down slowly, so it drifts as much as it drops. Over the shutter
    // each flake moves a couple of centimetres, which is exactly enough to draw
    // as a short soft streak rather than as a dot.
    for (int i = 0; i < g_mote_count; i += 1) {
        struct mote *m = &g_mote[i];

        const mfloat_t h = 7.0f * (1 - fract(m->phase + t * m->fall / 7.0f));
        const mfloat_t w = m->phase * 6.283f + t * 1.7f;

        glm_mat4_identity(m->node->transform);
        glm_translate(m->node->transform,
            (vec3){ m->p0[0] + sin(w) * m->drift * 0.35f,
                    m->p0[1] + h,
                    m->p0[2] + cos(w * 0.7f) * m->drift * 0.25f });
    }

    ry_updSceneNode(g_scene);

    for (int i = 0; i < g_item_count; i += 1) {
        struct fx_object *it = &g_items[i];
        glm_mat4_mul(it->node->world, it->obj->model, it->data->model);
    }
}

static void setupCamera(struct ryCamera *cam, mfloat_t lx, mfloat_t ly, mfloat_t jx, mfloat_t jy,
    int render_h) {
    vec3 fwd;
    glm_vec3_sub(cam_look, cam_pos, fwd);
    const mfloat_t focal = sqrt(glm_vec3_norm2(fwd));
    glm_vec3_normalize(fwd);

    vec3 right, up;
    glm_vec3_cross(fwd, (vec3){ 0, 1, 0 }, right);
    glm_vec3_normalize(right);
    glm_vec3_cross(right, fwd, up);
    glm_vec3_normalize(up);

    glm_vec3_copy(right, g_cam_right);
    glm_vec3_copy(up, g_cam_up);
    glm_vec3_copy(fwd, g_cam_fwd);

    vec3 focus;
    glm_vec3_scale(fwd, focal, focus);
    glm_vec3_add(cam_pos, focus, focus);

    vec3 eye;
    glm_vec3_copy(cam_pos, eye);
    for (int i = 0; i < 3; i += 1) {
        eye[i] += right[i] * lx * APERTURE + up[i] * ly * APERTURE;
    }

    const mfloat_t tanv = tan(CAM_FOV * 0.5f * (mfloat_t)M_PI / 180.0f);
    const mfloat_t py = 2 * tanv * focal / (mfloat_t)render_h;

    vec3 target;
    glm_vec3_copy(focus, target);
    for (int i = 0; i < 3; i += 1) {
        target[i] += right[i] * jx * py + up[i] * jy * py;
    }

    // ry_updCameraLookAt writes only cam->view; the shaders read cam->position
    glm_vec3_copy(eye, cam->position);
    glm_vec3_copy(target, cam->target);

    ry_updCameraLookAt(cam, eye, target, (vec3){ 0, 1, 0 });
}

// see TIDELINE for why this is painted rather than diced onto a dome
static void paintSky(struct ryRenderer *renderer, struct ryCamera *camera) {
    mat4 vp, inv;
    glm_mat4_mul(camera->projection, camera->view, vp);
    glm_mat4_inv(vp, inv);

    const int w = renderer->width, h = renderer->height;
    const int comps = renderer->components;
    unsigned char *rb = renderer->renderbuffer;
    const mfloat_t gr = renderer->gammaReciprocal;

    for (int y = 0; y < h; y += 1) {
        const mfloat_t ndc_y = ((mfloat_t)y + 0.5f) / (mfloat_t)h * 2 - 1;

        for (int x = 0; x < w; x += 1) {
            const mfloat_t ndc_x = ((mfloat_t)x + 0.5f) / (mfloat_t)w * 2 - 1;

            vec4 a = { ndc_x, ndc_y, 0.25f, 1 }, b = { ndc_x, ndc_y, 0.75f, 1 };
            glm_mat4_mulv(inv, a, a);
            glm_mat4_mulv(inv, b, b);

            vec3 pa, pb;
            for (int k = 0; k < 3; k += 1) {
                pa[k] = a[k] / a[3];
                pb[k] = b[k] / b[3];
            }

            vec3 va, vb;
            glm_vec3_sub(pa, camera->position, va);
            glm_vec3_sub(pb, camera->position, vb);

            // the projection is reversed-z, so order the two points by their
            // actual distance to the eye rather than trusting b - a
            vec3 dir;
            if (glm_vec3_norm2(va) < glm_vec3_norm2(vb)) {
                glm_vec3_sub(pb, pa, dir);
            } else {
                glm_vec3_sub(pa, pb, dir);
            }
            glm_vec3_normalize(dir);

            vec3 c;
            skyColor(dir, c);
            tonemap3(c);

            unsigned char *px = rb + ((size_t)y * w + x) * comps;
            for (int i = 0; i < 3; i += 1) {
                px[i] = (unsigned char)(pow(clamp01(c[i]), gr) * 255.0f + 0.5f);
            }
        }
    }
}

static void writePNG(const char *path, const mfloat_t *accum, int n, mfloat_t gamma_recip) {
    unsigned char *img = (unsigned char *)malloc((size_t)out_w * out_h * 3);
    const mfloat_t inv = 1.0f / (mfloat_t)n;

    for (int i = 0; i < out_w * out_h; i += 1) {
        for (int k = 0; k < 3; k += 1) {
            mfloat_t c = accum[i * 3 + k] * inv;
            c = c < 0 ? 0 : (c > 1 ? 1 : c);
            img[i * 3 + k] = (unsigned char)(pow(c, gamma_recip) * 255.0f + 0.5f);
        }
    }

    const unsigned err = lodepng_encode24_file(path, img, out_w, out_h);
    if (err) {
        fprintf(stderr, "png write failed: %s\n", lodepng_error_text(err));
    }

    free(img);
}

int main(int argc, char *argv[]) {
    for (int i = 1; i < argc; i += 1) {
        if (!strcmp(argv[i], "--preview")) {
            out_w = 640; out_h = 400;
            ss = 1;
            passes = 4;
            shade_rate = 3.2f;
        } else if (!strcmp(argv[i], "--passes") && i + 1 < argc) {
            passes = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--width") && i + 1 < argc) {
            out_w = atoi(argv[++i]);
            out_h = (int)(out_w * 0.625f);
        } else if (!strcmp(argv[i], "-o") && i + 1 < argc) {
            out_path = argv[++i];
        } else {
            fprintf(stderr, "usage: %s [--preview] [--passes N] [--width N] [-o out.png]\n", argv[0]);
            return 1;
        }
    }

    const int rw = out_w * ss, rh = out_h * ss;

    printf("PALL  %dx%d  ss %d (%dx%d)  passes %d  shading rate %.2fpx\n",
        out_w, out_h, ss, rw, rh, passes, shade_rate);

    enum RY_RENDERER_OPTIONS options = RY_ENABLE_RENDER_BUFFER | RY_ENABLE_DEPTH_BUFFER | RY_ENABLE_RASTERIZER_BUFFER;
    struct ryRenderer *renderer = ry_newRenderer(rw, rh, options);

    struct ryCamera *camera = ry_newCamera(CAM_FOV, (mfloat_t)rw / (mfloat_t)rh, 0.10f, 4000.0f);

    buildScene();

    printf("  %d objects (%d cars, %d trees, %d motes), %d fires\n",
        g_item_count, CARS, TREES, g_mote_count, g_glint_count);

    mfloat_t *accum = (mfloat_t *)calloc((size_t)out_w * out_h * 3, sizeof(mfloat_t));
    const int comps = renderer->components;

    const clock_t t_start = clock();

    for (int pass = 0; pass < passes; pass += 1) {
        const mfloat_t ft = ((mfloat_t)pass + halton(pass + 1, 5)) / (mfloat_t)passes;
        const mfloat_t t = ft * SHUTTER;

        const mfloat_t r = sqrt(halton(pass + 1, 2));
        const mfloat_t th = halton(pass + 1, 3) * (mfloat_t)M_PI * 2;

        const mfloat_t jx = halton(pass + 1, 7) - 0.5f;
        const mfloat_t jy = halton(pass + 1, 11) - 0.5f;

        setupCamera(camera, r * cos(th), r * sin(th), jx, jy, rh);
        updateScene(t);

        ry_clrRendererStats(renderer);
        ry_clrRendererDepthBuffer(renderer);
        ry_clrRendererRenderBuffer(renderer);
        ry_clrRendererAlphaBuffer(renderer);

        paintSky(renderer, camera);

        ry_render(renderer, camera, g_scene);

        const unsigned char *rb = renderer->renderbuffer;
        const mfloat_t inv_block = 1.0f / (mfloat_t)(ss * ss);

        for (int y = 0; y < out_h; y += 1) {
            for (int x = 0; x < out_w; x += 1) {
                mfloat_t sr = 0, sg = 0, sb = 0;

                for (int by = 0; by < ss; by += 1) {
                    const unsigned char *row = rb + (size_t)((y * ss + by) * rw + x * ss) * comps;
                    for (int bx = 0; bx < ss; bx += 1) {
                        sr += renderer->srgbToLinear[row[bx * comps + 0]];
                        sg += renderer->srgbToLinear[row[bx * comps + 1]];
                        sb += renderer->srgbToLinear[row[bx * comps + 2]];
                    }
                }

                mfloat_t *a = &accum[((size_t)y * out_w + x) * 3];
                a[0] += sr * inv_block;
                a[1] += sg * inv_block;
                a[2] += sb * inv_block;
            }
        }

        const double elapsed = (double)(clock() - t_start) / CLOCKS_PER_SEC;
        printf("  pass %2d/%d   tri %-9li  %6.1fs   eta %6.1fs\n",
            pass + 1, passes, renderer->stats->tri_count,
            elapsed, elapsed / (pass + 1) * (passes - pass - 1));
        fflush(stdout);

        if (((pass + 1) % 4) == 0 || pass + 1 == passes) {
            writePNG(out_path, accum, pass + 1, renderer->gammaReciprocal);
        }
    }

    writePNG(out_path, accum, passes, renderer->gammaReciprocal);

    printf("wrote %s in %.1fs\n", out_path, (double)(clock() - t_start) / CLOCKS_PER_SEC);

    for (int i = 0; i < g_item_count; i += 1) {
        ry_delGrid(g_items[i].grid);
        ry_delShader(g_items[i].shader);
        free(g_items[i].data);
        ry_delObject(g_items[i].obj);
    }

    free(accum);
    ry_delRenderer(renderer);
    ry_delSceneNode(g_scene);
    ry_delCamera(camera);

    return 0;
}
