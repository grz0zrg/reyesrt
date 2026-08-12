/**
 * SWITCHBACK : an offline render. A back road through the pines.
 *
 * Fifth of the offline samples, and the one that is simply about density. There
 * is no trick shot here and no single hero object: it is a road, a car on it,
 * and several thousand growing things, which is a thing you can only really ask
 * for when nobody is counting the milliseconds.
 *
 * Two ideas carry it.
 *
 * - ONE PLACEMENT FUNCTION, QUERIED TWO WAYS. The trees sit on a hashed grid,
 *   and treeAt() is a pure function of a cell index: where it stands, how big
 *   it is, and whether it is there at all. buildForest() walks the cells near
 *   the camera and grows the geometry from it. Then the SHADER walks the same
 *   cells around whatever point it is lighting and asks how much canopy is over
 *   it -- which is this renderer's stand-in for a shadow, since it has none.
 *   Because both come out of the same function, the dapple on the road cannot
 *   drift away from the trees casting it, and a tree cannot fail to darken the
 *   grass underneath itself.
 *
 * - GEOMETRY WHERE IT PAYS, ALPHA WHERE IT DOES NOT. The trunks, the pine
 *   whorls, the road camber and the car are real displaced surfaces. The grass
 *   is not: it is crossed cards, and the blades are cut out of them by the
 *   shader returning zero alpha between them. At a dice rate under the pixel
 *   that cut is clean, and it buys tens of thousands of blades for a couple of
 *   thousand quads. The pines lose the outer part of their whorls the same way,
 *   which is what stops a conifer reading as a solid green cone.
 *
 * The road is a function of z rather than an arc-length spline, so finding
 * which part of it any point belongs to is a lookup rather than a search: the
 * terrain can ask "how far am I from the tarmac" for free, and flatten itself
 * into a camber, a shoulder and a ditch on the way out.
 *
 * Usage : switchback [--preview] [--passes N] [--width N] [-o out.png]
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
static int passes = 16;
static mfloat_t shade_rate = 1.35f;
static const char *out_path = "switchback.png";

// ---- camera ----
#define CAM_FOV 40.0f
#define APERTURE 0.020f
#define SHUTTER 0.055f

static vec3 cam_pos = { 0.0f, 1.55f, 4.0f };
static vec3 cam_look = { 0.0f, 1.05f, -46.0f };

// ---- sun ----
static vec3 g_sun;
static vec3 g_sun_color = { 1.00f, 0.78f, 0.50f };

#define SUN_ELEV 13.0f
#define SUN_AZIM 38.0f

// ---- the road ----
#define ROAD_HALF 3.10f     // carriageway, each way from the centre line
#define SHOULDER 1.30f      // gravel
#define VERGE 9.0f          // how far the ground stays tame either side
#define CAR_OFFSET -1.35f   // the car's lane, as an offset from the centre line

// ---- the ground fan ----
#define G_NEAR 0.45f
#define G_FAR 900.0f
#define G_SLABS 13
#define G_COLS 6
#define G_HALF 0.72f

// ---- the forest ----
#define TREE_CELL 7.4f      // one candidate tree per cell of this size
#define TREE_RANGE 15       // cells either side of the camera that get built
#define TREE_DEPTH 26       // and this many ahead
#define MAX_TREES 190

#define BUSHES 110
#define CLUMPS 10500         // grass clumps, two crossed cards each
#define HAZE_DIST 220.0f

// ---- road surface detail (experiment) ----
// Set ROAD_BUMP to 0 and ROAD_RATE back to 1.0 to put this back exactly as it
// was. The two have to move together: aggregate is centimetres across, so
// displacing it without dicing finely enough to resolve it just produces noise
// on the normals and nothing on the silhouette.
#define ROAD_BUMP 1
#define ROAD_RATE 0.78f       // the ground dices this much finer than everything else
#define ROAD_WEAR_NEAR 30.0f  // the coarse wear; carries most of the way out
#define ROAD_WEAR_FADE 65.0f
#define ROAD_CHIP_NEAR 4.0f   // aggregate; only ever legible right at your feet
#define ROAD_CHIP_FADE 14.0f

static mfloat_t g_t = 0;
static vec3 g_cam_right = { 1, 0, 0 };
static vec3 g_cam_up = { 0, 1, 0 };
static vec3 g_cam_fwd = { 0, 0, -1 };

// Wet.
//
// This is the answer to why the road relief barely registered dry, and it is
// not a grading problem. A dark matte surface under a low sun is about the
// worst possible way to show a normal: diffuse falls off as the cosine, the
// road is already near grazing, and a few degrees of extra slope on an albedo
// of 0.05 moves the result by almost nothing you can see. Specular does the
// opposite -- a mirror's response to orientation is enormously steep, which is
// exactly why every bump, rut and settled patch appears the moment a road is
// wet. Same geometry, same light, completely different amount of information.
static int g_wet = 0;
#define RAIN 620
#define SPRAY 170
static mfloat_t g_eye_x = 0, g_eye_z = 0;

#define LIGHT_COUNT 2

struct light_src {
    vec3 pos;
    vec3 color;
    mfloat_t power;
    int directional;
};

static struct light_src g_light[LIGHT_COUNT];

enum { KIND_GROUND = 0, KIND_TRUNK, KIND_PINE, KIND_BUSH, KIND_GRASS,
       KIND_CAR, KIND_GLASS, KIND_LAMP, KIND_RAIN, KIND_SPRAY };

struct fx_data {
    void (*eval_geom)(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv);
    void *eval_user_data;
    mat4 model;

    int kind;
    vec3 albedo;
    mfloat_t gloss;
    mfloat_t spec;
    mfloat_t alpha;
    mfloat_t normal_eps;
    mfloat_t normal_eps_v;
    mfloat_t seed;
};

struct fx_object {
    struct ryObject *obj;
    struct ryGrid *grid;
    struct ryShader *shader;
    struct fx_data *data;
    struct rySceneNode *node;
};

#define FX_MAX_OBJECTS 22900

struct fan_conf {
    mfloat_t d0, d1;
    mfloat_t c0, c1;
};

struct pine_conf {
    mfloat_t height, radius;
    mfloat_t tiers, branches;
    mfloat_t lean_x, lean_z;
    mfloat_t open;        // how much of the whorl is cut away
    mfloat_t seed;
};

struct trunk_conf {
    mfloat_t height, r0, r1;
    mfloat_t lean_x, lean_z;
    mfloat_t seed;
};

struct bush_conf {
    mfloat_t radius, squash;
    mfloat_t open;
    mfloat_t seed;
};

struct card_conf {
    mfloat_t w, h;
    mfloat_t blades;
    mfloat_t blade_w;   // as a fraction of one blade's sector
    mfloat_t bend;
    mfloat_t seed;
};

struct body_conf {
    mfloat_t w, h, d;
    mfloat_t e1, e2;
};

static struct fx_object g_items[FX_MAX_OBJECTS];
static int g_item_count = 0;

static struct rySceneNode *g_scene;
static struct rySceneNode *g_car_node;
static struct fan_conf g_fan[G_SLABS * G_COLS];
static int g_fan_count = 0;
static struct pine_conf g_pine[MAX_TREES];
static struct trunk_conf g_trunk[MAX_TREES];
static int g_tree_count = 0;
static struct bush_conf g_bush[BUSHES];
static struct card_conf g_card[CLUMPS * 2];

struct drop {
    struct rySceneNode *node;
    vec3 p0;
    mfloat_t fall, size, bright, phase;
};

static struct rain_conf g_rain_shape;
static struct drop g_drop[RAIN];

struct mist {
    struct rySceneNode *node;
    struct fx_object *obj;
    vec3 off, vel;
    mfloat_t size, bright, phase;
};

static struct mist g_spray[SPRAY];
static int g_card_count = 0;
static struct body_conf g_body[3];

static vec3 g_car_pos;
static vec3 g_car_vel;

// where the tail lamps are this shutter sample, so the wet road can reflect
// them; a car on a wet road that throws no light onto it is the giveaway
static vec3 g_tail_world;

// and where the car itself is, so the road can carry the tracks it left
static vec3 g_car_world;
static mfloat_t g_car_yaw = 0;

// The lamps hang off the scene root, not off the car's node, and are placed in
// world space each pass. Two reasons. billboardEval builds its quad out of the
// camera basis in WORLD axes, so parenting it to something that rotates turns
// the billboard with it and it stops facing the camera; and at 2.02 local they
// sat three centimetres inside a hull half-depth of 2.05, where the depth test
// quite correctly hid them.
#define LAMPS 3
static struct fx_object *g_lamp[LAMPS];
static vec3 g_lamp_local[LAMPS];

// ---- small math ----
static mfloat_t clamp01(mfloat_t x) { return x < 0 ? 0 : (x > 1 ? 1 : x); }
static mfloat_t mixf(mfloat_t a, mfloat_t b, mfloat_t t) { return a + (b - a) * t; }
static mfloat_t fract(mfloat_t x) { return x - floor(x); }

static mfloat_t smooth01(mfloat_t x) {
    x = clamp01(x);
    return x * x * (3.0f - 2.0f * x);
}

static mfloat_t sstep(mfloat_t e0, mfloat_t e1, mfloat_t x) {
    return smooth01((x - e0) / (e1 - e0));
}

// see ORRERY: no clamp before the byte cast, so anything over 1 wraps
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
    mfloat_t s = sin(n * 127.1f + 311.7f) * 43758.5453f;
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

// ---- the road ----
// A function of z, not an arc-length spline. Everything that needs to know
// where the tarmac is can simply evaluate it, with no search and no parameter
// to solve for -- which is what lets the terrain, the tree placement, the grass
// scatter and the car all agree about where the road is.
static mfloat_t roadX(mfloat_t z) {
    const mfloat_t s = -z;

    return 8.5f * sin(s * 0.0185f)
         + 3.4f * sin(s * 0.0460f + 1.3f)
         + 1.1f * sin(s * 0.1050f + 0.4f);
}

static mfloat_t roadY(mfloat_t z) {
    const mfloat_t s = -z;

    return 2.4f * sin(s * 0.0155f + 0.6f) + 1.1f * sin(s * 0.038f - 0.9f) - s * 0.008f;
}

// the hillside the road was cut into
static mfloat_t hillH(mfloat_t x, mfloat_t z) {
    return (fbm2(x * 0.0125f + 3.0f, z * 0.0125f - 5.0f, 4) - 0.5f) * 26.0f
         + (fbm2(x * 0.055f - 9.0f, z * 0.055f + 2.0f, 3) - 0.5f) * 3.2f;
}

// the ground, road and all
static mfloat_t groundH(mfloat_t x, mfloat_t z, mfloat_t *road_out) {
    const mfloat_t rx = roadX(z), ry = roadY(z);
    const mfloat_t d = fabs(x - rx);

    // how much of this point is road
    const mfloat_t on = sstep(ROAD_HALF + 0.12f, ROAD_HALF - 0.28f, d);

    if (road_out) {
        *road_out = on;
    }

    // the carriageway: cambered, with the ruts worn into it
    const mfloat_t t = d / ROAD_HALF;
    // one wheel track. d is already |x - centreline|, so this is both of them;
    // the second copy that used to be here had its sign inverted by a typo,
    // which made the exponent positive, returned inf a few metres off the road
    // and turned every height on the hillside into a NaN.
    mfloat_t road = ry - 0.075f * t * t;
    road -= 0.022f * exp(-((d - 1.55f) * (d - 1.55f)) / 0.10f);
    road += 0.0035f * fbm2(x * 3.2f, z * 3.2f, 2);

#if ROAD_BUMP
    // Two scales, because they can be seen from completely different distances.
    //
    // The first attempt at this was aggregate alone -- chips two to five
    // centimetres across -- and it did nothing, for a reason no amount of
    // amplitude would have fixed: a chip is well under a pixel by twenty
    // metres, so it was faded out over the whole part of the road that is
    // actually sharp and prominent in frame. What reads at thirty or fifty
    // metres is the coarse stuff: settling, ruts, patches, the slow unevenness
    // of a surface that has been repaired a few times. Ten to forty
    // centimetres, and it survives all the way out.
    {
        const mfloat_t ex = x - g_eye_x, ez = z - g_eye_z;
        const mfloat_t ed = sqrt(ex * ex + ez * ez);

        const mfloat_t wear = clamp01(1 - (ed - ROAD_WEAR_NEAR) / ROAD_WEAR_FADE);
        const mfloat_t chip = clamp01(1 - (ed - ROAD_CHIP_NEAR) / ROAD_CHIP_FADE);

        if (wear > 0.001f) {
            road += 0.0145f * wear * (fbm2(x * 2.9f + 40.0f, z * 2.9f, 3) - 0.5f);
            road += 0.0062f * wear * (fbm2(x * 8.5f - 13.0f, z * 8.5f, 3) - 0.5f);
        }

        if (chip > 0.001f) {
            road += 0.0020f * chip * (fbm2(x * 34.0f + 7.0f, z * 34.0f, 2) - 0.5f);
        }
    }
#endif

    // gravel shoulder, then a ditch, then the hill takes over
    const mfloat_t sh = sstep(ROAD_HALF, ROAD_HALF + SHOULDER, d);
    const mfloat_t ditch = -0.42f * exp(-((d - (ROAD_HALF + SHOULDER + 0.9f))
                                        * (d - (ROAD_HALF + SHOULDER + 0.9f))) / 1.5f);

    const mfloat_t wild = sstep(ROAD_HALF + SHOULDER, VERGE, d);
    const mfloat_t hill = hillH(x, z);

    // the verge rolls from the road level out to the hillside
    mfloat_t h = mixf(road, mixf(ry - 0.10f, ry + (hill - hillH(rx, z)), wild), sh);
    h += ditch * (1 - on);

    // and some texture out in the rough
    h += (fbm2(x * 0.55f, z * 0.55f, 3) - 0.5f) * 0.30f * wild;

    return h;
}

// ---- where the trees are ----
// Pure function of a cell. buildForest() grows geometry from it, and the shader
// queries it for canopy cover; neither can disagree with the other.
static int treeAt(int ci, int cj, mfloat_t *tx, mfloat_t *tz, mfloat_t *scale) {
    const mfloat_t j0 = hash2i(ci, cj);
    const mfloat_t j1 = hash2i(ci + 517, cj + 131);
    const mfloat_t j2 = hash2i(ci + 977, cj + 313);

    const mfloat_t x = ((mfloat_t)ci + 0.15f + j0 * 0.70f) * TREE_CELL;
    const mfloat_t z = ((mfloat_t)cj + 0.15f + j1 * 0.70f) * TREE_CELL;

    // nothing grows on the road or the shoulder
    const mfloat_t d = fabs(x - roadX(z));
    if (d < ROAD_HALF + SHOULDER + 1.6f) {
        return 0;
    }

    // and the stand thins out in patches
    const mfloat_t dens = fbm2(x * 0.020f + 11.0f, z * 0.020f - 4.0f, 3);
    if (j2 > 0.30f + dens * 0.85f) {
        return 0;
    }

    *tx = x;
    *tz = z;
    *scale = 0.68f + hash2i(ci + 71, cj + 907) * 0.95f;

    return 1;
}

// how much canopy stands between this point and the sky. The renderer has no
// shadows; this is what replaces them, and because it reads the same placement
// the trees were built from, the dapple lands where the trees actually are.
static mfloat_t canopyCover(mfloat_t x, mfloat_t z, mfloat_t y) {
    const int ci = (int)floor(x / TREE_CELL);
    const int cj = (int)floor(z / TREE_CELL);

    mfloat_t cover = 0;

    for (int j = -1; j <= 1; j += 1) {
        for (int i = -1; i <= 1; i += 1) {
            mfloat_t tx, tz, sc;
            if (!treeAt(ci + i, cj + j, &tx, &tz, &sc)) {
                continue;
            }

            // the crown is offset toward the sun, since that is the direction
            // the light has to come through
            const mfloat_t ox = tx - g_sun[0] * 5.0f * sc;
            const mfloat_t oz = tz - g_sun[2] * 5.0f * sc;

            const mfloat_t dx = x - ox, dz = z - oz;
            const mfloat_t r = 2.6f * sc;

            cover = fmax(cover, smooth01(1 - sqrt(dx * dx + dz * dz) / r));
        }
    }

    // whatever is up in the canopy is less shaded than what is on the floor
    cover *= clamp01(1 - y * 0.045f);

    // broken up, so it reads as light through needles and not as a disc
    cover *= 0.55f + 0.65f * fbm2(x * 0.85f, z * 0.85f, 3);

    return clamp01(cover);
}

// ---- geometry ----
static void fanEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct fan_conf *c = (struct fan_conf *)user_data;

    // d is distance from the EYE, not from the origin, so the fan always
    // reaches all the way back to the camera's feet
    const mfloat_t d = c->d0 + (c->d1 - c->d0) * nv;
    const mfloat_t half = G_HALF * d;
    const mfloat_t x = cam_pos[0] + half * (c->c0 + (c->c1 - c->c0) * nu);
    const mfloat_t z = cam_pos[2] - d;

    p[0] = x;
    p[1] = groundH(x, z, NULL);
    p[2] = z;
    p[3] = 1;
}

// A pine.
//
// The version before this swept a single sine around a smooth cone, which
// means every branch on the tree was the same branch, at the same angle, the
// same length, in perfect rotational lockstep -- and no amount of noise laid
// over the top hides that, because the structure underneath is still a
// trigonometric function of the angle.
//
// This builds the branches instead. u is divided into a whorl's worth of
// sectors, each one is a branch with its own length, its own droop and its own
// thickness hashed from (branch, whorl), and between them the surface falls
// back to a slim core around the trunk. Successive whorls are rotated so the
// branches do not stack into columns. The result is that the silhouette is
// made of individual limbs, which is what the eye is actually reading when it
// decides whether something grew or was evaluated.
static void pineEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct pine_conf *c = (struct pine_conf *)user_data;

    // the whorls, wandering rather than evenly spaced
    const mfloat_t tv = nv * c->tiers + 0.42f * fbm2(nu * 2.6f + c->seed, nv * 2.2f, 2);
    const mfloat_t tier = floor(tv);
    const mfloat_t tp = tv - tier;

    // each whorl turned relative to the one above it
    const mfloat_t bu = nu * c->branches + tier * 0.41f;
    const mfloat_t bi = floor(bu);
    const mfloat_t bf = bu - bi;

    // this branch, on this whorl
    const mfloat_t r1 = hash1(bi * 3.7f + tier * 11.3f + c->seed);
    const mfloat_t r2 = hash1(bi * 5.9f + tier * 7.1f + c->seed * 1.7f);
    const mfloat_t r3 = hash1(bi * 9.1f + tier * 3.3f + c->seed * 2.3f);

    // the cone the whole thing lives in, plus a slow wobble so the silhouette
    // is not a ruled surface either
    const mfloat_t prof = (pow(nv, 0.80f) * 0.93f + 0.07f)
        * (1 + 0.16f * (fbm2(nu * 1.7f + c->seed * 0.5f, nv * 1.3f, 3) - 0.5f) * 2);

    const mfloat_t core = c->radius * prof * 0.26f;
    const mfloat_t full = c->radius * prof * (0.74f + 0.52f * r1);

    // fat in the middle of its sector, gone at the edges
    const mfloat_t across = pow(sin(bf * (mfloat_t)M_PI), 0.40f);
    // grows out of the whorl and falls away under it
    const mfloat_t along = pow(sin(tp * (mfloat_t)M_PI), 1.35f) * (0.58f + 0.42f * r2);

    const mfloat_t reach = across * along;

    mfloat_t r = core + full * reach;

    // needles
    r *= 1 + 0.115f * fbm2(nu * 52.0f + c->seed, nv * 78.0f, 4);

    const mfloat_t a = nu * (mfloat_t)M_PI * 2;

    // the limb droops as it goes out, and the older ones lower down droop more
    const mfloat_t droop = -c->radius * prof * reach * (0.30f + 0.55f * r3) * (0.4f + 0.6f * nv);

    p[0] = sin(a) * r + c->lean_x * nv * nv;
    p[1] = -nv * c->height + droop;
    p[2] = cos(a) * r + c->lean_z * nv * nv;
    p[3] = 1;
}

static void trunkEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct trunk_conf *c = (struct trunk_conf *)user_data;

    const mfloat_t y = -nv * c->height;
    const mfloat_t a = nu * (mfloat_t)M_PI * 2;

    mfloat_t r = mixf(c->r1, c->r0, nv);
    // bark: plates running up the bole
    r *= 1 + 0.085f * fbm2(nu * 15.0f + c->seed, nv * 30.0f, 3);
    // and a flare where it meets the ground
    r *= 1 + 0.55f * pow(nv, 7.0f);

    p[0] = sin(a) * r + c->lean_x * nv * nv;
    p[1] = y;
    p[2] = cos(a) * r + c->lean_z * nv * nv;
    p[3] = 1;
}

static void bushEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct bush_conf *c = (struct bush_conf *)user_data;

    vec4 d;
    ry_spherePoint(d, nu, nv);

    const mfloat_t lump = 1
        + 0.28f * sin(d[0] * 4.6f + c->seed) * sin(d[1] * 4.1f + c->seed * 1.4f) * sin(d[2] * 5.2f)
        + 0.12f * sin(d[0] * 10.3f - c->seed) * sin(d[2] * 9.1f);

    p[0] = d[0] * c->radius * lump;
    p[1] = d[1] * c->radius * lump * c->squash;
    p[2] = d[2] * c->radius * lump;
    p[3] = 1;
}

// a grass card: a plain quad, bowed a little. Everything that makes it look
// like grass happens in the shader.
static void cardEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct card_conf *c = (struct card_conf *)user_data;

    const mfloat_t x = (nu - 0.5f) * c->w;
    const mfloat_t y = nv * c->h;

    p[0] = x;
    p[1] = y;
    p[2] = c->bend * nv * nv * c->h;
    p[3] = 1;
}

// the blade silhouettes, in card space. Shared by the shader and by nothing
// else -- but it is what decides where the card is solid.
static mfloat_t bladeAlpha(struct card_conf *c, mfloat_t u, mfloat_t v) {
    const mfloat_t bu = u * c->blades;
    const mfloat_t bi = floor(bu);
    const mfloat_t t = bu - bi;

    const mfloat_t hh = 0.42f + 0.58f * hash1(bi * 1.7f + c->seed);
    if (v > hh) {
        return 0;
    }

    const mfloat_t vv = v / hh;
    const mfloat_t lean = (hash1(bi * 3.1f + c->seed) - 0.5f) * 1.35f;
    const mfloat_t centre = 0.5f + lean * vv * vv;
    const mfloat_t halfw = c->blade_w * (1 - vv * 0.92f) * (0.55f + 0.45f * hash1(bi * 5.3f + c->seed));

    return smooth01((halfw - fabs(t - centre)) * 60.0f);
}

static void bodyEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct body_conf *c = (struct body_conf *)user_data;

    vec4 s;
    ry_superellipsoidPoint(s, nu, nv, c->e1, c->e2);

    p[0] = s[0] * c->w;
    p[1] = s[1] * c->h;
    p[2] = s[2] * c->d;
    p[3] = 1;
}

static void wheelEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct body_conf *c = (struct body_conf *)user_data;

    // a tyre: a torus flattened into a tread band
    const mfloat_t a = nv * (mfloat_t)M_PI * 2;
    const mfloat_t b = nu * (mfloat_t)M_PI * 2;

    const mfloat_t tube = c->h * (1 + 0.05f * sin(b * 18.0f));
    const mfloat_t m = c->w + cos(a) * tube;

    p[0] = sin(a) * tube * 0.88f + c->d;
    p[1] = sin(b) * m;
    p[2] = cos(b) * m;
    p[3] = 1;
}

// A drop, drawn as a short vertical streak that faces the camera. It is
// deliberately given some length of its own: at this shutter a drop travels
// about half a metre, and twenty accumulation samples of a round dot would
// come out as a dotted line rather than a streak. The geometry closes the gaps
// the sampling leaves.
struct rain_conf {
    mfloat_t len, wid;
};

static void rainEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct rain_conf *c = (struct rain_conf *)user_data;

    vec3 side;
    glm_vec3_cross((vec3){ 0, 1, 0 }, g_cam_fwd, side);
    if (glm_vec3_norm2(side) < 1e-8f) {
        glm_vec3_copy(g_cam_right, side);
    }
    glm_vec3_normalize(side);

    const mfloat_t x = (nu - 0.5f) * 2 * c->wid;
    const mfloat_t y = (nv - 0.5f) * 2 * c->len;

    p[0] = side[0] * x;
    p[1] = y;
    p[2] = side[2] * x;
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

// ---- sky ----
static void skyColor(mfloat_t *dir, mfloat_t *out) {
    const mfloat_t up = dir[1];
    const mfloat_t mu = glm_vec3_dot(dir, g_sun);

    const mfloat_t h = clamp01(up * 1.9f);
    const mfloat_t g = pow(1 - h, 1.6f);

    vec3 zenith = { 0.115f, 0.190f, 0.360f };
    vec3 horizon = { 0.62f, 0.62f, 0.58f };

    const mfloat_t warm = pow(clamp01(mu * 0.5f + 0.5f), 5.0f);
    horizon[0] = mixf(0.50f, 0.95f, warm);
    horizon[1] = mixf(0.55f, 0.72f, warm);
    horizon[2] = mixf(0.62f, 0.50f, warm);

    out[0] = mixf(zenith[0], horizon[0], g);
    out[1] = mixf(zenith[1], horizon[1], g);
    out[2] = mixf(zenith[2], horizon[2], g);

    if (up < 0) {
        const mfloat_t k = clamp01(-up * 5.0f);
        out[0] = mixf(out[0], 0.075f, k);
        out[1] = mixf(out[1], 0.070f, k);
        out[2] = mixf(out[2], 0.055f, k);
        return;
    }

    const mfloat_t glow = pow(clamp01(mu), 300.0f) * 7.0f + pow(clamp01(mu), 14.0f) * 0.55f;
    out[0] += g_sun_color[0] * glow;
    out[1] += g_sun_color[1] * glow;
    out[2] += g_sun_color[2] * glow;

    // The deck. Dry, a thin high cloud that just gives the sky something to be;
    // wet, it has to be the thing the rain is coming out of -- lower, far more
    // of it, and grey rather than white. The sun itself is deliberately left
    // alone, so every surface is still lit exactly as it was.
    if (up > 0.012f) {
        const mfloat_t alt = g_wet ? 1500.0f : 2400.0f;
        const mfloat_t t = alt / up;
        const mfloat_t sc = g_wet ? 0.00085f : 0.00055f;

        const mfloat_t a = fbm2(dir[0] * t * sc + 4.0f, dir[2] * t * sc, 5);

        if (g_wet) {
            const mfloat_t d = clamp01((a - 0.255f) * 2.9f) * sstep(0.012f, 0.085f, up);

            // rain cloud: dark bellied, with the light still coming through
            // where it thins and toward the sun
            const mfloat_t thin = clamp01((0.62f - d) * 1.8f);
            const mfloat_t warm = pow(clamp01(glm_vec3_dot(dir, g_sun) * 0.5f + 0.5f), 4.0f);

            vec3 cc = {
                mixf(0.145f, 0.62f, thin * 0.55f + warm * 0.45f),
                mixf(0.152f, 0.60f, thin * 0.55f + warm * 0.38f),
                mixf(0.175f, 0.62f, thin * 0.55f + warm * 0.28f)
            };

            for (int i = 0; i < 3; i += 1) {
                out[i] = mixf(out[i], cc[i], d * 0.94f);
            }
        } else {
            const mfloat_t d = clamp01((a - 0.48f) * 2.4f) * sstep(0.02f, 0.13f, up);

            for (int i = 0; i < 3; i += 1) {
                out[i] = mixf(out[i], mixf(0.62f, 1.05f, 0.4f), d * 0.75f);
            }
        }
    }
}

// ---- shading ----
// the sky in the mirror direction; a reflection that would go into the ground
// is flattened back to the horizon rather than sampling the dark
static void reflectSky(mfloat_t *dir, mfloat_t *n, mfloat_t *out) {
    vec3 r;
    const mfloat_t d = glm_vec3_dot(dir, n);

    for (int i = 0; i < 3; i += 1) {
        r[i] = dir[i] - 2 * d * n[i];
    }

    if (r[1] < 0.006f) {
        r[1] = 0.006f;
        glm_vec3_normalize(r);
    }

    skyColor(r, out);
}

static void applyHaze(mfloat_t *color, mfloat_t dist, mfloat_t *view_dir) {
    const mfloat_t f = 1 - exp(-dist / HAZE_DIST);

    vec3 sky;
    skyColor(view_dir, sky);

    for (int i = 0; i < 3; i += 1) {
        color[i] = mixf(color[i], sky[i] * 0.90f, f * 0.92f);
    }
}

// sun (attenuated by whatever canopy is overhead), sky, and a green bounce off
// the ground, which is most of what makes a forest floor read as a forest floor
static void shadeSurface(mfloat_t *out, struct fx_data *data, mfloat_t *wp, mfloat_t *n,
    struct ryCamera *camera, mfloat_t wrap) {
    vec3 viewDir;
    glm_vec3_sub(camera->position, wp, viewDir);
    glm_vec3_normalize(viewDir);

    const mfloat_t sky = clamp01(0.5f + 0.5f * n[1]);
    const mfloat_t down = clamp01(0.5f - 0.5f * n[1]);

    vec3 acc = {
        0.105f * sky + 0.038f * down,
        0.130f * sky + 0.052f * down,
        0.190f * sky + 0.036f * down
    };
    vec3 add = { 0, 0, 0 };

    const mfloat_t shade = 1 - 0.88f * canopyCover(wp[0], wp[2], wp[1]);

    for (int i = 0; i < LIGHT_COUNT; i += 1) {
        struct light_src *l = &g_light[i];

        vec3 lightDir;
        glm_vec3_copy(l->pos, lightDir);
        glm_vec3_normalize(lightDir);

        mfloat_t lam = glm_vec3_dot(lightDir, n);
        lam = clamp01((lam + wrap) / (1 + wrap));
        if (lam <= 0) {
            continue;
        }

        const mfloat_t att = l->power * (i == 0 ? shade : 1.0f);

        acc[0] += l->color[0] * lam * att;
        acc[1] += l->color[1] * lam * att;
        acc[2] += l->color[2] * lam * att;

        if (data->spec > 0) {
            vec3 halfDir;
            glm_vec3_add(lightDir, viewDir, halfDir);
            glm_vec3_normalize(halfDir);

            const mfloat_t sp = pow(clamp01(glm_vec3_dot(halfDir, n)), data->gloss) * data->spec * att;
            add[0] += l->color[0] * sp; add[1] += l->color[1] * sp; add[2] += l->color[2] * sp;
        }
    }

    for (int i = 0; i < 3; i += 1) {
        out[i] = out[i] * acc[i] + add[i];
    }
}

static void switchbackShader(mfloat_t *rgba, struct ryShader *shader, struct ryCamera *camera,
    struct ryShaderParams *params) {
    struct fx_data *data = (struct fx_data *)shader->user_data;

    const mfloat_t u = params->uv[0], v = params->uv[1];

    mfloat_t alpha = shader->transparent ? data->alpha : 1;
    vec4 base = { data->albedo[0], data->albedo[1], data->albedo[2], 1 };
    mfloat_t wrap = 0;
    mfloat_t road_spec = -1;

    if (data->kind == KIND_SPRAY) {
        const mfloat_t dx = (u - 0.5f) * 2, dy = (v - 0.5f) * 2;
        const mfloat_t r = clamp01(1 - sqrt(dx * dx + dy * dy));

        // lit by whatever is behind it, and by the lamps it is standing in
        const mfloat_t age = clamp01(data->seed);
        vec3 c = { mixf(0.62f, 0.30f, age), mixf(0.60f, 0.30f, age), mixf(0.64f, 0.34f, age) };
        tonemap3(c);

        alpha *= pow(r, 2.0f) * (1 - age) * (1 - age);
        rgba[0] = c[0] * alpha; rgba[1] = c[1] * alpha; rgba[2] = c[2] * alpha;
        rgba[3] = alpha;
        return;
    }

    if (data->kind == KIND_RAIN) {
        // pale, and softened at both ends so a streak has no hard cut
        const mfloat_t across = 1 - fabs(u - 0.5f) * 2;
        const mfloat_t along = sstep(0.0f, 0.16f, v) * sstep(1.0f, 0.84f, v);

        vec3 c = { 0.70f, 0.78f, 0.95f };
        tonemap3(c);

        alpha *= pow(clamp01(across), 1.6f) * along;
        rgba[0] = c[0] * alpha; rgba[1] = c[1] * alpha; rgba[2] = c[2] * alpha;
        rgba[3] = alpha;
        return;
    }

    if (data->kind == KIND_LAMP) {
        const mfloat_t dx = (u - 0.5f) * 2, dy = (v - 0.5f) * 2;
        const mfloat_t r = clamp01(1 - sqrt(dx * dx + dy * dy));

        vec3 c = { data->albedo[0], data->albedo[1], data->albedo[2] };
        tonemap3(c);

        alpha *= pow(r, 2.0f);
        rgba[0] = c[0] * alpha; rgba[1] = c[1] * alpha; rgba[2] = c[2] * alpha;
        rgba[3] = alpha;
        return;
    }

    // --- the alpha cutouts, before any geometry work is done ---
    if (data->kind == KIND_GRASS) {
        struct card_conf *c = (struct card_conf *)data->eval_user_data;

        const mfloat_t a = bladeAlpha(c, u, v);
        if (a < 0.5f) {
            rgba[0] = rgba[1] = rgba[2] = rgba[3] = 0;
            return;
        }
    } else if (data->kind == KIND_PINE) {
        struct pine_conf *c = (struct pine_conf *)data->eval_user_data;

        // The air between the limbs, cut with the same numbers that placed
        // them: where a branch does not reach, there is nothing there, and you
        // see the trunk and the sky through the gap.
        const mfloat_t tv = v * c->tiers + 0.42f * fbm2(u * 2.6f + c->seed, v * 2.2f, 2);
        const mfloat_t tier = floor(tv);
        const mfloat_t tp = tv - tier;

        const mfloat_t bu = u * c->branches + tier * 0.41f;
        const mfloat_t bf = bu - floor(bu);
        const mfloat_t r2 = hash1(floor(bu) * 5.9f + tier * 7.1f + c->seed * 1.7f);

        const mfloat_t reach = pow(sin(bf * (mfloat_t)M_PI), 0.40f)
                             * pow(sin(tp * (mfloat_t)M_PI), 1.35f) * (0.58f + 0.42f * r2);

        // needles fray the edge of what survives
        const mfloat_t fray = 0.78f + 0.44f * fbm2(u * 44.0f + c->seed, v * 60.0f, 3);
        const mfloat_t keep = reach * fray + (1 - c->open) * 0.55f;

        if (keep < 0.21f) {
            rgba[0] = rgba[1] = rgba[2] = rgba[3] = 0;
            return;
        }
    } else if (data->kind == KIND_BUSH) {
        struct bush_conf *c = (struct bush_conf *)data->eval_user_data;

        const mfloat_t leaf = fbm2(u * 34.0f + c->seed, v * 26.0f, 3);
        if (leaf < c->open) {
            rgba[0] = rgba[1] = rgba[2] = rgba[3] = 0;
            return;
        }
    }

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

    if (data->kind == KIND_GROUND) {
        mfloat_t on;
        groundH(p0[0], p0[2], &on);

        const mfloat_t d = fabs(p0[0] - roadX(p0[2]));
        const mfloat_t sh = sstep(ROAD_HALF, ROAD_HALF + SHOULDER, d);

        // tarmac: worn pale in the wheel tracks, dark and oily between them
        const mfloat_t rut = exp(-((d - 1.55f) * (d - 1.55f)) / 0.55f);
        const mfloat_t grain = 0.72f + 0.56f * fbm2(p0[0] * 5.5f, p0[2] * 5.5f, 4);
        vec3 tar = { 0.052f, 0.050f, 0.052f };

        for (int i = 0; i < 3; i += 1) {
            tar[i] = tar[i] * grain * (1 + 0.55f * rut);
        }

        // the centre line, dashed
        const mfloat_t line = smooth01((0.105f - d) * 30.0f)
                            * smooth01(sin(p0[2] * 0.72f) * 3.0f)
                            * (0.55f + 0.45f * fbm2(p0[2] * 1.4f, 0.0f, 2));   // worn
        for (int i = 0; i < 3; i += 1) {
            tar[i] = mixf(tar[i], (vec3){ 0.235f, 0.205f, 0.125f }[i], line * 0.80f);
        }

        // gravel, then forest floor: needles, moss and dirt
        const mfloat_t litter = fbm2(p0[0] * 1.6f + 7.0f, p0[2] * 1.6f, 4);
        vec3 grav = { 0.180f, 0.152f, 0.112f };
        vec3 floorc = { mixf(0.055f, 0.105f, litter),
                        mixf(0.062f, 0.088f, litter),
                        mixf(0.030f, 0.042f, litter) };

        // a little green where the moss has taken
        const mfloat_t moss = smooth01(fbm2(p0[0] * 0.9f - 4.0f, p0[2] * 0.9f, 3) * 2.4f - 1.05f);
        floorc[0] = mixf(floorc[0], 0.048f, moss);
        floorc[1] = mixf(floorc[1], 0.105f, moss);
        floorc[2] = mixf(floorc[2], 0.038f, moss);

        // gravel from the tarmac edge out past the shoulder, then forest floor
        const mfloat_t gr = 1 - sstep(ROAD_HALF + SHOULDER - 0.2f, ROAD_HALF + SHOULDER + 2.4f, d);
        const mfloat_t gg = 0.72f + 0.56f * fbm2(p0[0] * 9.0f, p0[2] * 9.0f, 3);   // stones

        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(mixf(floorc[i], grav[i] * gg, gr), tar[i], on);
        }

        if (g_wet) {
            // Water sits where the road has settled, and the value that decides
            // where is the same wear function that displaced the surface -- so
            // a puddle cannot land anywhere except in an actual dip.
            // Water does not collect in every 35cm dimple of the wear -- it
            // collects in broad settlement, and the camber sends it to the
            // edges. Keying the pools to the fine wear octave was what made
            // them read as camouflage rather than as standing water.
            // Two separate ramps, because two separate things are happening.
            //
            // SOAK is how wet the ground is, and it does not stop at the kerb --
            // the gravel and the verge are just as drenched, and it only fades
            // well out in the rough. GLOSS is how much of a mirror the surface
            // is, which really does depend on the material: tarmac holds a film,
            // gravel drinks it. Driving both off `on`, which switches over forty
            // centimetres at the tarmac edge, is what put a hard seam down the
            // side of the road and gave the whole thing away.
            const mfloat_t soak = 1 - sstep(ROAD_HALF + SHOULDER - 0.4f, ROAD_HALF + SHOULDER + 3.8f, d);
            const mfloat_t gl = 1 - sstep(ROAD_HALF - 0.15f, ROAD_HALF + SHOULDER + 1.7f, d);

            const mfloat_t settle = fbm2(p0[0] * 0.55f + 12.0f, p0[2] * 0.55f, 3);
            const mfloat_t edge = smooth01((d / ROAD_HALF - 0.42f) * 2.0f);
            mfloat_t pud = smooth01((settle * 0.80f + edge * 0.42f - 0.545f) * 6.0f) * gl;

            // The tracks the car squeezed through the water.
            //
            // Laid out against the ROAD, not against the car. Transforming into
            // the car's current frame -- the obvious thing to write, and what
            // was here -- gives two dead straight lines running off behind it,
            // because that frame only knows which way the car is pointing right
            // now. The car got there by following the curve, so its wheels have
            // sat at a fixed offset from roadX(z) the whole way; reading it that
            // way makes the tracks bend with the road for nothing.
            const mfloat_t lane = p0[0] - roadX(p0[2]);
            const mfloat_t tw = 0.17f;

            const mfloat_t t1 = smooth01((tw - fabs(lane - (CAR_OFFSET + 0.845f))) / tw);
            const mfloat_t t2 = smooth01((tw - fabs(lane - (CAR_OFFSET - 0.845f))) / tw);

            // only behind the car, and closing up as the rain refills them
            const mfloat_t behind = p0[2] - g_car_world[2];
            mfloat_t track = (t1 > t2 ? t1 : t2)
                           * smooth01(behind * 2.5f)
                           * smooth01((30.0f - behind) / 16.0f) * gl;

            // water displaced: no standing pool, far less mirror, and the bare
            // dark tarmac showing through
            pud *= 1 - track * 0.88f;

            // Wet asphalt goes far darker -- but road paint does not, and it is
            // rougher than the tar around it (thermoplastic is loaded with
            // anti-skid grit), so it neither darkens as much nor mirrors as
            // hard. Applying the wet treatment uniformly is what erased the
            // centre line: it was being darkened AND then blended away into the
            // sky reflection along with everything else.
            const mfloat_t paint = clamp01(line);

            // gravel darkens a lot, tarmac more, and both fade out gradually
            const mfloat_t dark = mixf(1.0f, mixf(0.76f, 0.33f, gl), soak);

            for (int i = 0; i < 3; i += 1) {
                base[i] *= mixf(dark, 1.15f, paint) * mixf(1.0f, 0.78f, track);
            }

            // standing water is flat, so a puddle loses the road's relief
            vec3 wn;
            for (int i = 0; i < 3; i += 1) {
                wn[i] = mixf(n[i], (i == 1) ? 1.0f : 0.0f, pud * 0.92f);
            }
            glm_vec3_normalize(wn);

            const mfloat_t ndv = clamp01(glm_vec3_dot(wn, toEye));
            const mfloat_t fres = 0.025f + 0.975f * pow(1 - ndv, 5.0f);

            vec3 refl;
            reflectSky(viewDir, wn, refl);

            const mfloat_t sheet = mixf(0.30f * gl, 1.0f, pud)
                                 * (1 - paint * 0.85f) * (1 - track * 0.78f);
            for (int i = 0; i < 3; i += 1) {
                base[i] = mixf(base[i], refl[i] * 0.92f, fres * sheet);
            }

            // and the sun's own reflection, which is what actually picks the
            // relief out: a mirror answers a change of normal far harder than
            // any matte surface can
            vec3 hv;
            glm_vec3_add(g_light[0].pos, toEye, hv);
            glm_vec3_normalize(hv);

            const mfloat_t glint = pow(clamp01(glm_vec3_dot(hv, wn)), mixf(320.0f, 2600.0f, pud))
                                 * mixf(2.2f, 9.0f, pud) * sheet;

            base[0] += g_light[0].color[0] * glint;
            base[1] += g_light[0].color[1] * glint;
            base[2] += g_light[0].color[2] * glint;

            // and the tail lamps, which on a wet road are half the picture: a
            // long red smear drawn out toward the viewer, plus a soft wash on
            // the tarmac immediately under the car
            vec3 toCar;
            glm_vec3_sub(g_tail_world, wp, toCar);
            const mfloat_t cd2 = glm_vec3_norm2(toCar);
            glm_vec3_normalize(toCar);

            const mfloat_t catt = 5.5f / (cd2 + 1.4f);

            vec3 hc;
            glm_vec3_add(toCar, toEye, hc);
            glm_vec3_normalize(hc);

            const mfloat_t cglint = pow(clamp01(glm_vec3_dot(hc, wn)), mixf(260.0f, 2000.0f, pud))
                                  * catt * 3.4f * sheet;
            const mfloat_t cwash = catt * clamp01(glm_vec3_dot(toCar, wn)) * 0.16f;

            base[0] += 1.00f * (cglint + cwash);
            base[1] += 0.115f * (cglint + cwash);
            base[2] += 0.045f * (cglint + cwash);
        }

        // a low sun on slightly polished tarmac is what makes any of the
        // unevenness visible at all, so the road carries more of it than the verge
        road_spec = mixf(0.03f, 0.34f, on);
        (void)sh;
    } else if (data->kind == KIND_TRUNK) {
        struct trunk_conf *c = (struct trunk_conf *)data->eval_user_data;

        const mfloat_t bark = fbm2(u * 22.0f + c->seed, v * 40.0f, 4);
        const mfloat_t plate = smooth01(bark * 2.2f - 0.75f);

        base[0] = mixf(0.058f, 0.130f, plate);
        base[1] = mixf(0.040f, 0.082f, plate);
        base[2] = mixf(0.030f, 0.052f, plate);
    } else if (data->kind == KIND_PINE) {
        struct pine_conf *c = (struct pine_conf *)data->eval_user_data;

        // needles: darker deep in the tree, bluer at the top, warmer on the tips
        const mfloat_t tv2 = v * c->tiers + 0.42f * fbm2(u * 2.6f + c->seed, v * 2.2f, 2);
        const mfloat_t bf2 = tv2 - floor(tv2);
        const mfloat_t bu2 = u * c->branches + floor(tv2) * 0.41f;
        // pale on the new growth at the end of each limb, dark deep inside
        const mfloat_t tip = smooth01(sin((bu2 - floor(bu2)) * (mfloat_t)M_PI) * sin(bf2 * (mfloat_t)M_PI) * 2.1f - 0.45f);
        const mfloat_t var = fbm2(u * 12.0f + c->seed, v * 20.0f, 3);

        base[0] = mixf(0.028f, 0.088f, tip) * (0.7f + 0.6f * var);
        base[1] = mixf(0.058f, 0.155f, tip) * (0.7f + 0.6f * var);
        base[2] = mixf(0.036f, 0.062f, tip) * (0.7f + 0.6f * var);

        wrap = 0.75f;   // needles are thin; they light from behind

        if (g_wet) {
            base[0] *= 0.72f; base[1] *= 0.74f; base[2] *= 0.72f;
            data->spec = 0.55f;
            data->gloss = 210;
        }
    } else if (data->kind == KIND_BUSH) {
        struct bush_conf *c = (struct bush_conf *)data->eval_user_data;

        const mfloat_t var = fbm2(u * 16.0f + c->seed, v * 13.0f, 3);
        base[0] = mixf(0.055f, 0.135f, var);
        base[1] = mixf(0.105f, 0.215f, var);
        base[2] = mixf(0.038f, 0.062f, var);

        wrap = 0.85f;
    } else if (data->kind == KIND_GRASS) {
        struct card_conf *c = (struct card_conf *)data->eval_user_data;

        const mfloat_t bu = u * c->blades;
        const mfloat_t bi = floor(bu);
        const mfloat_t t = bu - bi;

        const mfloat_t hue = hash1(bi * 7.9f + c->seed);
        const mfloat_t up = v * v;

        base[0] = mixf(0.030f, mixf(0.115f, 0.235f, hue), up);
        base[1] = mixf(0.075f, mixf(0.245f, 0.290f, hue), up);
        base[2] = mixf(0.028f, mixf(0.062f, 0.055f, hue), up);

        // A card is flat, and flat grass reads as cardboard. Roll the normal
        // across each blade so it catches light the way a curved blade does --
        // the geometry stays a quad, the shading does not.
        const mfloat_t across = clamp01(t) * 2 - 1;
        for (int i = 0; i < 3; i += 1) {
            n[i] += tu[i] * across * 0.85f;
        }
        glm_vec3_normalize(n);

        if (glm_vec3_dot(n, toEye) < 0) {
            glm_vec3_negate(n);
        }

        wrap = 0.80f;

        if (g_wet) {
            base[0] *= 0.74f; base[1] *= 0.76f; base[2] *= 0.74f;
            data->spec = 0.45f;
            data->gloss = 190;
        }
    } else if (data->kind == KIND_CAR) {
        const mfloat_t fres = pow(1 - clamp01(glm_vec3_dot(n, toEye)), 4.0f);

        vec3 sky;
        vec3 refl;
        for (int i = 0; i < 3; i += 1) {
            refl[i] = viewDir[i] - 2 * glm_vec3_dot(viewDir, n) * n[i];
        }
        if (refl[1] < 0.02f) {
            refl[1] = 0.02f;
            glm_vec3_normalize(refl);
        }
        skyColor(refl, sky);

        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(base[i], sky[i] * 0.85f, 0.10f + 0.75f * fres);
        }
    } else if (data->kind == KIND_GLASS) {
        vec3 refl;
        for (int i = 0; i < 3; i += 1) {
            refl[i] = viewDir[i] - 2 * glm_vec3_dot(viewDir, n) * n[i];
        }
        if (refl[1] < 0.02f) {
            refl[1] = 0.02f;
            glm_vec3_normalize(refl);
        }

        vec3 sky;
        skyColor(refl, sky);

        const mfloat_t fres = 0.08f + 0.92f * pow(1 - clamp01(glm_vec3_dot(n, toEye)), 4.0f);
        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(0.012f, sky[i] * 0.95f, fres);
        }

        rgba[0] = base[0]; rgba[1] = base[1]; rgba[2] = base[2]; rgba[3] = 1;
        applyHaze(rgba, dist, viewDir);
        tonemap3(rgba);
        rgba[3] = 1;
        return;
    }

    if (road_spec >= 0) {
        const mfloat_t keep = data->spec;
        data->spec = road_spec;
        shadeSurface(base, data, wp, n, camera, wrap);
        data->spec = keep;
    } else {
        shadeSurface(base, data, wp, n, camera, wrap);
    }

    applyHaze(base, dist, viewDir);
    tonemap3(base);

    rgba[0] = base[0] * alpha;
    rgba[1] = base[1] * alpha;
    rgba[2] = base[2] * alpha;
    rgba[3] = alpha;
}

// ---- scene ----
static struct fx_object *addObject(struct rySceneNode *node,
    void (*eval)(void *, mfloat_t *, mfloat_t, mfloat_t), void *eval_ud,
    int kind, enum BlendMode blend, int transparent, mfloat_t alpha,
    mfloat_t rate, mint_t dice, mfloat_t *pos, mfloat_t *scale, mfloat_t *rot) {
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
    it->data->gloss = 40;
    it->data->spec = 0.06f;
    it->data->normal_eps = 0.0008f;
    it->data->normal_eps_v = 0.0008f;
    it->data->seed = hash1((mfloat_t)g_item_count * 3.3f) * 30.0f;
    glm_vec3_copy((vec3){ 0.5f, 0.5f, 0.5f }, it->data->albedo);
    glm_mat4_identity(it->data->model);

    it->shader = ry_newShader(switchbackShader);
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

static void buildGround(void) {
    const mfloat_t grow = pow(G_FAR / G_NEAR, 1.0f / G_SLABS);

    mfloat_t d = G_NEAR;
    for (int i = 0; i < G_SLABS; i += 1) {
        const mfloat_t d1 = d * grow;

        for (int j = 0; j < G_COLS; j += 1) {
            struct fan_conf *c = &g_fan[g_fan_count++];

            c->d0 = d;
            c->d1 = d1;
            c->c0 = (mfloat_t)j * 2 / G_COLS - 1;
            c->c1 = (mfloat_t)(j + 1) * 2 / G_COLS - 1;

            const mint_t dice = i < 6 ? 760 : (i < 10 ? 280 : 110);

            struct fx_object *o = addObject(g_scene, fanEval, c, KIND_GROUND, NORMAL, 0, 1,
                shade_rate * ROAD_RATE, dice, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);

            const mfloat_t ext_v = c->d1 - c->d0;
            const mfloat_t ext_u = (c->c1 - c->c0) * G_HALF * (c->d0 + c->d1) * 0.5f;
            o->data->normal_eps = 0.012f / (ext_u > 0.001f ? ext_u : 0.001f);
            o->data->normal_eps_v = 0.012f / (ext_v > 0.001f ? ext_v : 0.001f);
            o->data->gloss = 90;
        }

        d = d1;
    }
}

static void buildForest(void) {
    const int ci0 = (int)floor((cam_pos[0] - TREE_RANGE * TREE_CELL) / TREE_CELL);
    const int ci1 = (int)floor((cam_pos[0] + TREE_RANGE * TREE_CELL) / TREE_CELL);
    const int cj0 = (int)floor((cam_pos[2] - TREE_DEPTH * TREE_CELL) / TREE_CELL);
    const int cj1 = (int)floor((cam_pos[2] + 2 * TREE_CELL) / TREE_CELL);

    for (int cj = cj1; cj >= cj0 && g_tree_count < MAX_TREES; cj -= 1) {
        for (int ci = ci0; ci <= ci1 && g_tree_count < MAX_TREES; ci += 1) {
            mfloat_t tx, tz, sc;
            if (!treeAt(ci, cj, &tx, &tz, &sc)) {
                continue;
            }

            const mfloat_t gy = groundH(tx, tz, NULL);
            const mfloat_t f = (mfloat_t)g_tree_count;

            struct pine_conf *p = &g_pine[g_tree_count];
            struct trunk_conf *t = &g_trunk[g_tree_count];

            const mfloat_t hgt = 9.5f * sc;

            p->height = hgt * 0.86f;
            p->radius = 1.95f * sc;
            p->tiers = 11 + floor(hash1(f * 3.1f) * 7.0f);
            p->branches = 17 + floor(hash1(f * 5.3f) * 8.0f);
            p->lean_x = (hash1(f * 7.1f) - 0.5f) * 0.9f;
            p->lean_z = (hash1(f * 9.7f) - 0.5f) * 0.9f;
            p->open = 0.38f + hash1(f * 11.3f) * 0.28f;
            p->seed = hash1(f * 13.9f) * 40.0f;

            t->height = hgt * 0.90f;
            t->r0 = 0.055f * sc;
            t->r1 = 0.19f * sc;
            t->lean_x = p->lean_x * 0.35f;
            t->lean_z = p->lean_z * 0.35f;
            t->seed = p->seed;

            addObject(g_scene, trunkEval, t, KIND_TRUNK, NORMAL, 0, 1,
                shade_rate, 200, (vec3){ tx, gy + hgt * 0.90f, tz }, (vec3){ 1, 1, 1 }, NULL);

            struct fx_object *o = addObject(g_scene, pineEval, p, KIND_PINE, NORMAL, 0, 1,
                shade_rate, 420, (vec3){ tx, gy + hgt * 1.02f, tz }, (vec3){ 1, 1, 1 }, NULL);
            o->shader->alpha_test = 0.5f;
            o->data->normal_eps = 0.0016f;
            o->data->normal_eps_v = 0.0016f;

            g_tree_count += 1;
        }
    }
}

static void buildUndergrowth(void) {
    unsigned int seed = 12345u;

    // bushes, in the rough either side
    int placed = 0;
    for (int tries = 0; tries < 30000 && placed < BUSHES; tries += 1) {
        seed = seed * 1103515245u + 12345u;
        const mfloat_t r0 = (mfloat_t)((seed >> 9) & 0xFFFFu) / 65535.0f;
        seed = seed * 1103515245u + 12345u;
        const mfloat_t r1 = (mfloat_t)((seed >> 9) & 0xFFFFu) / 65535.0f;

        const mfloat_t z = -(2.0f + r0 * r0 * 120.0f);
        const mfloat_t x = roadX(z) + (r1 * 2 - 1) * 26.0f;

        const mfloat_t d = fabs(x - roadX(z));
        if (d < ROAD_HALF + SHOULDER + 0.7f) {
            continue;
        }

        struct bush_conf *c = &g_bush[placed];
        const mfloat_t f = (mfloat_t)placed + 40.0f;

        c->radius = 0.45f + hash1(f * 2.3f) * 0.95f;
        c->squash = 0.55f + hash1(f * 4.1f) * 0.35f;
        c->open = 0.30f + hash1(f * 6.7f) * 0.22f;
        c->seed = hash1(f * 8.9f) * 30.0f;

        const mfloat_t gy = groundH(x, z, NULL);

        struct fx_object *o = addObject(g_scene, bushEval, c, KIND_BUSH, NORMAL, 0, 1,
            shade_rate, 220, (vec3){ x, gy + c->radius * c->squash * 0.75f, z },
            (vec3){ 1, 1, 1 }, NULL);
        o->shader->alpha_test = 0.5f;
        o->data->normal_eps = 0.0035f;
        o->data->normal_eps_v = 0.0035f;

        placed += 1;
    }

    // grass, thickest along the verge where the light gets in
    placed = 0;
    for (int tries = 0; tries < 60000 && placed < CLUMPS; tries += 1) {
        seed = seed * 1103515245u + 12345u;
        const mfloat_t r0 = (mfloat_t)((seed >> 9) & 0xFFFFu) / 65535.0f;
        seed = seed * 1103515245u + 12345u;
        const mfloat_t r1 = (mfloat_t)((seed >> 9) & 0xFFFFu) / 65535.0f;
        seed = seed * 1103515245u + 12345u;
        const mfloat_t r2 = (mfloat_t)((seed >> 9) & 0xFFFFu) / 65535.0f;

        const mfloat_t z = -(1.2f + r0 * r0 * 72.0f);
        const mfloat_t side = r1 > 0.5f ? 1.0f : -1.0f;
        seed = seed * 1103515245u + 12345u;
        const mfloat_t r3 = (mfloat_t)((seed >> 9) & 0xFFFFu) / 65535.0f;

        // Two populations, deliberately unequal.
        //
        // The verge band hugs the road, clear of the gravel, and is left alone.
        // Everything else goes into covering the ground behind it, which is the
        // expensive half: a clump only hides a patch about its own width, so
        // filling thirty metres of forest floor either side needs both a lot
        // more of them and each one broader than the trim strip by the tarmac.
        const int verge = (r3 < 0.19f);

        const mfloat_t off = verge
            ? ROAD_HALF + SHOULDER + 0.15f + r2 * r2 * r2 * 6.0f
            : ROAD_HALF + SHOULDER + 0.85f + r2 * 20.0f;

        const mfloat_t x = roadX(z) + side * off;

        // and it comes in cropped at the edge, getting away from itself the
        // further from the wheels it grows
        const mfloat_t lush = 0.55f + 0.45f * smooth01((off - (ROAD_HALF + SHOULDER)) / 5.5f);

        // it does not grow on the tarmac and it thins under the darkest canopy
        if (canopyCover(x, z, 0) > 0.96f) {
            continue;
        }

        const mfloat_t gy = groundH(x, z, NULL);
        const mfloat_t f = (mfloat_t)placed;

        // two cards crossed, so a clump has some volume from any angle
        for (int k = 0; k < 2; k += 1) {
            struct card_conf *c = &g_card[g_card_count++];

            c->w = (0.40f + hash1(f * 2.7f + k) * 0.32f) * (0.62f + 0.38f * lush) * (verge ? 1.0f : 2.05f);
            c->h = (0.30f + hash1(f * 4.3f + k) * 0.40f) * lush * (verge ? 1.0f : 1.08f);
            c->blades = verge ? (4 + floor(hash1(f * 6.1f + k) * 4.0f))
                              : (24 + floor(hash1(f * 6.1f + k) * 16.0f));
            c->blade_w = verge ? 0.34f : 0.105f;
            c->bend = (hash1(f * 8.3f + k) - 0.5f) * 0.5f;
            c->seed = hash1(f * 10.7f + k * 3.3f) * 50.0f;

            const mfloat_t yaw = hash1(f * 12.9f) * 180.0f + (mfloat_t)k * 90.0f;

            struct fx_object *o = addObject(g_scene, cardEval, c, KIND_GRASS, NORMAL, 0, 1,
                shade_rate, 140, (vec3){ x, gy - 0.03f, z }, (vec3){ 1, 1, 1 },
                (vec3){ 0, yaw, 0 });
            o->shader->alpha_test = 0.5f;
            o->data->normal_eps = 0.0025f;
            o->data->normal_eps_v = 0.0025f;
        }

        placed += 1;
    }
}

// A column of rain standing in front of the lens. The drops do not need to be
// anywhere else: at this focal length everything past twenty metres is a
// fraction of a pixel wide and contributes nothing but cost.
static void buildRain(void) {
    if (!g_wet) {
        return;
    }

    g_rain_shape.len = 0.115f;
    g_rain_shape.wid = 0.0045f;

    for (int i = 0; i < RAIN; i += 1) {
        struct drop *d = &g_drop[i];
        const mfloat_t f = (mfloat_t)i;

        const mfloat_t depth = 1.6f + hash1(f * 2.3f) * 17.0f;
        const mfloat_t across = (hash1(f * 4.1f) * 2 - 1) * 0.72f;

        const mfloat_t z = cam_pos[2] - depth;
        const mfloat_t x = cam_pos[0] + across * depth;

        glm_vec3_copy((vec3){ x, groundH(x, z, NULL) + 0.4f, z }, d->p0);

        d->fall = 7.5f + hash1(f * 6.7f) * 4.5f;
        d->size = 0.75f + hash1(f * 8.9f) * 0.85f;
        d->bright = 0.30f + hash1(f * 11.1f) * 0.55f;
        d->phase = hash1(f * 13.3f);

        d->node = ry_newSceneNode();
        ry_addSceneNode(g_scene, d->node);

        struct fx_object *o = addObject(d->node, rainEval, &g_rain_shape,
            KIND_RAIN, ADDITIVE, 1, d->bright,
            0, 6, (vec3){ 0, 0, 0 }, (vec3){ d->size, d->size, d->size }, NULL);
        o->grid->step_u = 1.0f / 3.0f;
        o->grid->step_v = 1.0f / 7.0f;
        o->shader->shading = SMOOTH;
        o->shader->alpha_test = 0.003f;
    }
}

// Thrown off the back wheels. Emitted from where the car WAS rather than where
// it is: at sixteen metres a second and a third of a second of life, the plume
// has to trail nearly five metres behind, and hanging it off the car's own node
// would drag it along instead.
static void buildSpray(void) {
    if (!g_wet) {
        return;
    }

    for (int i = 0; i < SPRAY; i += 1) {
        struct mist *m = &g_spray[i];
        const mfloat_t f = (mfloat_t)i;

        const mfloat_t side = (i & 1) ? 1.0f : -1.0f;
        glm_vec3_copy((vec3){ side * 0.80f, 0.16f, 1.28f }, m->off);

        glm_vec3_copy((vec3){ side * (0.45f + hash1(f * 2.3f) * 0.85f),
                              0.85f + hash1(f * 4.1f) * 1.35f,
                              1.10f + hash1(f * 6.7f) * 1.70f }, m->vel);

        m->size = 0.055f + hash1(f * 8.9f) * 0.145f;
        m->bright = 0.16f + hash1(f * 11.1f) * 0.26f;
        m->phase = hash1(f * 13.3f);

        m->node = ry_newSceneNode();
        ry_addSceneNode(g_scene, m->node);

        m->obj = addObject(m->node, billboardEval, NULL, KIND_SPRAY, ADDITIVE, 1, m->bright,
            0, 8, (vec3){ 0, 0, 0 }, (vec3){ m->size, m->size, m->size }, NULL);
        m->obj->grid->step_u = 1.0f / 5.0f;
        m->obj->grid->step_v = 1.0f / 5.0f;
        m->obj->shader->shading = SMOOTH;
        m->obj->shader->alpha_test = 0.003f;
    }
}

static void buildCar(void) {
    g_car_node = ry_newSceneNode();
    ry_addSceneNode(g_scene, g_car_node);

    // on the road, a way ahead, going away from us
    const mfloat_t z = -27.0f;
    const mfloat_t x = roadX(z) + CAR_OFFSET;
    const mfloat_t y = groundH(x, z, NULL);

    glm_vec3_copy((vec3){ x, y, z }, g_car_pos);

    // heading, from the road's own tangent
    const mfloat_t dz = -0.6f;
    const mfloat_t dx = roadX(z + dz) - roadX(z);
    const mfloat_t tl = sqrt(dx * dx + dz * dz);

    // align the model's nose, which is local -z, with the direction of travel
    g_car_yaw = atan2(-dx, -dz);

    const mfloat_t sp = 16.0f;
    glm_vec3_copy((vec3){ dx / tl * sp, 0, dz / tl * sp }, g_car_vel);

    // hull, cabin, wheels
    g_body[0].w = 0.86f; g_body[0].h = 0.40f; g_body[0].d = 2.05f;
    g_body[0].e1 = 0.55f; g_body[0].e2 = 0.42f;

    g_body[1].w = 0.74f; g_body[1].h = 0.33f; g_body[1].d = 1.05f;
    g_body[1].e1 = 0.65f; g_body[1].e2 = 0.55f;

    g_body[2].w = 0.325f; g_body[2].h = 0.130f; g_body[2].d = 0.0f;

    struct fx_object *hull = addObject(g_car_node, bodyEval, &g_body[0], KIND_CAR, NORMAL, 0, 1,
        shade_rate, 260, (vec3){ 0, 0.70f, 0 }, (vec3){ 1, 1, 1 }, NULL);
    glm_vec3_copy((vec3){ 0.115f, 0.022f, 0.030f }, hull->data->albedo);
    hull->data->gloss = 200;
    hull->data->spec = 1.1f;
    hull->data->normal_eps = 0.004f;
    hull->data->normal_eps_v = 0.004f;

    struct fx_object *cab = addObject(g_car_node, bodyEval, &g_body[1], KIND_GLASS, NORMAL, 0, 1,
        shade_rate, 220, (vec3){ 0, 1.18f, 0.12f }, (vec3){ 1, 1, 1 }, NULL);
    cab->data->normal_eps = 0.004f;
    cab->data->normal_eps_v = 0.004f;

    for (int i = 0; i < 4; i += 1) {
        const mfloat_t sx = (i & 1) ? 1.0f : -1.0f;
        const mfloat_t sz = (i & 2) ? 1.0f : -1.0f;

        struct fx_object *w = addObject(g_car_node, wheelEval, &g_body[2], KIND_CAR, NORMAL, 0, 1,
            shade_rate, 150, (vec3){ sx * 0.845f, 0.455f, sz * 1.34f }, (vec3){ 1, 1, 1 }, NULL);
        glm_vec3_copy((vec3){ 0.018f, 0.017f, 0.018f }, w->data->albedo);
        w->data->gloss = 25;
        w->data->spec = 0.05f;
        w->data->normal_eps = 0.004f;
        w->data->normal_eps_v = 0.004f;
    }

    // tail lamps: two hot ones, and a wide soft one behind them so the car
    // still reads as lit from a long way back
    const mfloat_t lz = 2.16f;
    glm_vec3_copy((vec3){ -0.565f, 0.820f, lz }, g_lamp_local[0]);
    glm_vec3_copy((vec3){  0.565f, 0.820f, lz }, g_lamp_local[1]);
    glm_vec3_copy((vec3){  0.000f, 0.800f, lz + 0.05f }, g_lamp_local[2]);

    const mfloat_t size[LAMPS] = { 0.20f, 0.20f, 0.62f };
    const mfloat_t bright[LAMPS] = { 0.85f, 0.85f, 0.10f };
    // dim: they are lamps on the car, not a light source for the scene
    vec3 col[LAMPS] = { { 1.55f, 0.19f, 0.075f }, { 1.55f, 0.19f, 0.075f }, { 0.42f, 0.05f, 0.02f } };

    for (int i = 0; i < LAMPS; i += 1) {
        struct fx_object *o = addObject(g_scene, billboardEval, NULL, KIND_LAMP, ADDITIVE, 1, bright[i],
            0, 8, (vec3){ 0, 0, 0 }, (vec3){ size[i], size[i], size[i] }, NULL);
        glm_vec3_copy(col[i], o->data->albedo);
        o->grid->step_u = 1.0f / 6.0f;
        o->grid->step_v = 1.0f / 6.0f;
        o->shader->shading = SMOOTH;
        o->shader->alpha_test = 0.003f;

        g_lamp[i] = o;
    }
}

static void buildScene(void) {
    g_scene = ry_newSceneNode();

    buildGround();
    buildForest();
    buildUndergrowth();
    buildRain();
    buildCar();
    buildSpray();
}

static void updateScene(mfloat_t t) {
    g_t = t;

    if (g_wet) {
        for (int i = 0; i < RAIN; i += 1) {
            struct drop *d = &g_drop[i];

            // each drop cycles through a five metre column on its own phase, so
            // the whole field never restarts together
            const mfloat_t h = 5.0f * (1 - fract(d->phase + t * d->fall / 5.0f));

            glm_mat4_identity(d->node->transform);
            glm_translate(d->node->transform, (vec3){ d->p0[0], d->p0[1] + h, d->p0[2] });
        }
    }

    vec3 p;
    glm_vec3_copy(g_car_pos, p);
    for (int k = 0; k < 3; k += 1) {
        p[k] += g_car_vel[k] * t;
    }
    p[1] = groundH(p[0], p[2], NULL);

    glm_vec3_copy(p, g_car_world);

    glm_mat4_identity(g_car_node->transform);
    glm_translate(g_car_node->transform, p);
    glm_rotate_y(g_car_node->transform, g_car_yaw, g_car_node->transform);

    if (g_wet) {
        const mfloat_t cy2 = cos(g_car_yaw), sy2 = sin(g_car_yaw);

        for (int i = 0; i < SPRAY; i += 1) {
            struct mist *m = &g_spray[i];

            const mfloat_t life = fract(m->phase + t * 3.1f) * 0.34f;

            // launch point and throw direction, rotated into the car's heading
            const mfloat_t ox = m->off[0] * cy2 + m->off[2] * sy2;
            const mfloat_t oz = -m->off[0] * sy2 + m->off[2] * cy2;
            const mfloat_t vx = m->vel[0] * cy2 + m->vel[2] * sy2;
            const mfloat_t vz = -m->vel[0] * sy2 + m->vel[2] * cy2;

            // from where the car WAS when this one left the wheel
            vec3 wp2 = {
                p[0] - g_car_vel[0] * life + ox + vx * life,
                p[1] + m->off[1] + m->vel[1] * life - 3.4f * life * life,
                p[2] - g_car_vel[2] * life + oz + vz * life
            };

            glm_mat4_identity(m->node->transform);
            glm_translate(m->node->transform, wp2);

            // and it swells and thins as it hangs
            const mfloat_t age = life / 0.34f;
            const mfloat_t sc = m->size * (1 + age * 2.6f);
            ry_updateObject(m->obj->obj, NULL, (vec3){ sc, sc, sc }, NULL);
            m->obj->data->seed = age;
        }
    }

    // and the lamps, by hand, in world space
    {
        const mfloat_t cy = cos(g_car_yaw), sy = sin(g_car_yaw);

        for (int i = 0; i < LAMPS; i += 1) {
            const mfloat_t lx = g_lamp_local[i][0];
            const mfloat_t ly = g_lamp_local[i][1];
            const mfloat_t lz = g_lamp_local[i][2];

            const vec3 lw = { p[0] + lx * cy + lz * sy, p[1] + ly, p[2] - lx * sy + lz * cy };
            ry_updateObject(g_lamp[i]->obj, (mfloat_t *)lw, NULL, NULL);

            if (i == 2) {
                glm_vec3_copy((mfloat_t *)lw, g_tail_world);
            }
        }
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
    g_eye_x = cam_pos[0];
    g_eye_z = cam_pos[2];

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
            shade_rate = 3.5f;
        } else if (!strcmp(argv[i], "--passes") && i + 1 < argc) {
            passes = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--width") && i + 1 < argc) {
            out_w = atoi(argv[++i]);
            out_h = (int)(out_w * 0.625f);
        } else if (!strcmp(argv[i], "--wet")) {
            g_wet = 1;
        } else if (!strcmp(argv[i], "-o") && i + 1 < argc) {
            out_path = argv[++i];
        } else {
            fprintf(stderr, "usage: %s [--preview] [--passes N] [--width N] [-o out.png]\n", argv[0]);
            return 1;
        }
    }

    const int rw = out_w * ss, rh = out_h * ss;

    {
        const mfloat_t e = SUN_ELEV * (mfloat_t)M_PI / 180.0f;
        const mfloat_t a = SUN_AZIM * (mfloat_t)M_PI / 180.0f;

        g_sun[0] = sin(a) * cos(e);
        g_sun[1] = sin(e);
        g_sun[2] = -cos(a) * cos(e);
        glm_vec3_normalize(g_sun);
    }

    // stand the camera on the road, and aim it down it
    cam_pos[0] = roadX(cam_pos[2]) + 1.1f;
    cam_pos[1] = groundH(cam_pos[0], cam_pos[2], NULL) + 1.55f;
    cam_look[0] = roadX(cam_look[2]);
    cam_look[1] = groundH(cam_look[0], cam_look[2], NULL) + 2.6f;

    g_eye_x = cam_pos[0];
    g_eye_z = cam_pos[2];

    printf("SWITCHBACK  %dx%d  ss %d (%dx%d)  passes %d  shading rate %.2fpx\n",
        out_w, out_h, ss, rw, rh, passes, shade_rate);

    enum RY_RENDERER_OPTIONS options = RY_ENABLE_RENDER_BUFFER | RY_ENABLE_DEPTH_BUFFER | RY_ENABLE_RASTERIZER_BUFFER;
    struct ryRenderer *renderer = ry_newRenderer(rw, rh, options);

    struct ryCamera *camera = ry_newCamera(CAM_FOV, (mfloat_t)rw / (mfloat_t)rh, 0.10f, 4000.0f);

    glm_vec3_copy(g_sun, g_light[0].pos);
    glm_vec3_copy((vec3){ 1.00f, 0.80f, 0.52f }, g_light[0].color);
    g_light[0].power = 3.20f;
    g_light[0].directional = 1;

    // a cool fill from the opposite side, standing in for the open sky
    glm_vec3_copy((vec3){ -0.45f, 0.55f, 0.70f }, g_light[1].pos);
    glm_vec3_copy((vec3){ 0.26f, 0.34f, 0.48f }, g_light[1].color);
    g_light[1].power = 0.45f;
    g_light[1].directional = 1;

    buildScene();

    printf("  %d objects (%d trees, %d grass cards)\n", g_item_count, g_tree_count, g_card_count);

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
