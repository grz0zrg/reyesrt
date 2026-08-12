/**
 * CINDER : an offline render. The morning after, wherever this was.
 *
 * Fourth of the offline samples. A cooled lava plain running out to the
 * horizon, crazed into plates with the heat still showing in the gaps, and the
 * ribs of something enormous and dead standing in the middle distance.
 *
 * The plain is the whole idea, and it comes out of one cellular function.
 * Worley noise gives, for any point, the distance to the nearest feature point
 * and the distance to the second nearest; the gap between those two is small
 * exactly along the boundaries between cells, which is to say it draws the
 * cracks in a dried, broken surface for free. That single number is then asked
 * to do three separate jobs, and because it is one function they cannot
 * disagree with each other:
 *
 *   1. it CARVES the fissures, as real displacement, at a dice rate under the
 *      pixel, so the plates have edges you can see over and the crack has a
 *      floor a long way down;
 *   2. it LIGHTS them, because the same value is the emission in the gap, hot
 *      and pale at the bottom and dulling to red as it climbs the wall;
 *   3. it BOUNCES, standing in for the light that fissure throws back up onto
 *      everything near it -- which is what actually lights this scene, the sun
 *      being most of the way to useless behind the ash.
 *
 * Three octaves of it, at three scales: continental rifts, the plates those
 * break into, and the crazing across each plate. The ground is laid out as the
 * same watertight distance-graded fan TIDELINE uses, because a metre of it at
 * your feet and a metre at the horizon still cannot want the same dice rate.
 *
 * Everything else is in service of that: girder arches walked as rectangular
 * perimeters so their edges stay sharp, monolith slabs as superellipsoids,
 * embers climbing on the thermal off the cracks, ash coming down through it,
 * and a couple of shafts where the sun has found a hole in the overcast --
 * camera facing quads through the A-buffer, since there is no volumetric
 * integrator here and there does not need to be.
 *
 * Usage : cinder [--preview] [--passes N] [--width N] [-o out.png]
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
static int passes = 28;
static mfloat_t shade_rate = 1.30f;
static const char *out_path = "cinder.png";

// ---- camera ----
#define CAM_FOV 36.0f
#define APERTURE 0.011f
#define SHUTTER 0.090f

static vec3 cam_pos = { 0.0f, 2.35f, 0.0f };
static vec3 cam_look = { 3.5f, 0.55f, -55.0f };

// ---- the sun, such as it is ----
static vec3 g_sun;
static vec3 g_sun_color = { 1.00f, 0.40f, 0.17f };

#define SUN_ELEV 19.0f
#define SUN_AZIM -23.0f

// ---- the world ----
#define GROUND_NEAR 5.0f
#define GROUND_FAR 3400.0f
#define GROUND_SLABS 14
#define GROUND_COLS 6
#define GROUND_HALF 0.66f

#define RIBS 11
#define SLABS 16
#define SHAFTS 3
#define EMBERS 60
#define ASHES 44
#define DEMONS 5
#define SPATTER 170

#define HAZE_DIST 2400.0f
#define CLOUD_ALT 2600.0f

static mfloat_t g_t = 0;
static vec3 g_cam_right = { 1, 0, 0 };
static vec3 g_cam_up = { 0, 1, 0 };
static vec3 g_cam_fwd = { 0, 0, -1 };
static mfloat_t g_eye_x = 0, g_eye_z = 0;

#define LIGHT_COUNT 3

struct light_src {
    vec3 pos;
    vec3 color;
    mfloat_t power;
    int directional;
};

static struct light_src g_light[LIGHT_COUNT];

enum { KIND_GROUND = 0, KIND_RIB, KIND_SLAB, KIND_SHAFT, KIND_EMBER, KIND_ASH, KIND_DEMON, KIND_SPATTER };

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

#define FX_MAX_OBJECTS 520

struct fan_conf {
    mfloat_t d0, d1;
    mfloat_t c0, c1;
};

// a girder arch: a rectangular section swept along part of a circle
struct rib_conf {
    vec3 base;
    mfloat_t radius;
    mfloat_t a0, a1;    // the arc that survives
    mfloat_t yaw, tilt;
    mfloat_t w0, w1;    // section half width, root to tip
    mfloat_t h0, h1;    // section half depth
    mfloat_t seed;
};

// a broken monolith
struct slab_conf {
    mfloat_t w, h, d;
    mfloat_t e1, e2;
    mfloat_t seed;
};

// a shaft of light through a break in the overcast
struct shaft_conf {
    vec3 top, bottom;
    mfloat_t r_top, r_bot;
    mfloat_t seed;
};

// the sigil hanging over the ritual ground
struct sigil_conf {
    vec3 pos;
    mfloat_t radius;
};

// one flyer. Body and two wings, the wings flapping in their own eval, so the
// shutter catches a wing mid-beat and blurs the membrane along its arc rather
// than sliding a rigid shape sideways.
struct wing_conf {
    mfloat_t span, chord, sweep;
    mfloat_t amp, flap, phase;
    mfloat_t side;
};

struct body_conf {
    mfloat_t len, rad;
};

struct demon {
    struct rySceneNode *node;
    struct wing_conf wing[2];
    struct body_conf body;
    vec3 p0, vel;
    mfloat_t yaw, roll;
};

struct drifter {
    struct rySceneNode *node;
    vec3 p0;
    vec3 vel;
    mfloat_t size;
    mfloat_t bright;
    mfloat_t phase;
};

static struct fx_object g_items[FX_MAX_OBJECTS];
static int g_item_count = 0;

static struct rySceneNode *g_scene;
static struct fan_conf g_fan[GROUND_SLABS * GROUND_COLS];
static int g_fan_count = 0;
static struct rib_conf g_rib[RIBS];
static struct slab_conf g_slab[SLABS];
static struct shaft_conf g_shaft[SHAFTS];
static struct drifter g_ember[EMBERS];
static struct drifter g_ash[ASHES];
static struct sigil_conf g_sigil;
static struct demon g_demon[DEMONS];
static struct drifter g_spat[SPATTER];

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

// see ORRERY: no clamp before the byte cast, so over 1 wraps rather than clips
#define EXPOSURE 0.80f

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

// ---- the cellular function everything here is built on ----
// F1 is the distance to the nearest feature point and F2 to the next; F2 - F1
// goes to zero exactly on the boundary between two cells, which is a crack.
// `cell` is a stable per-plate random, so each plate can sit at its own height.
static mfloat_t worleyEdge(mfloat_t x, mfloat_t y, mfloat_t *cell) {
    const mfloat_t fx = floor(x), fy = floor(y);
    const int ix = (int)fx, iy = (int)fy;

    mfloat_t f1 = 1e9f, f2 = 1e9f, id = 0;

    for (int j = -1; j <= 1; j += 1) {
        for (int i = -1; i <= 1; i += 1) {
            const int cx = ix + i, cy = iy + j;

            const mfloat_t px = (mfloat_t)cx + hash2i(cx, cy);
            const mfloat_t py = (mfloat_t)cy + hash2i(cx + 7717, cy + 3313);

            const mfloat_t dx = px - x, dy = py - y;
            const mfloat_t d = dx * dx + dy * dy;

            if (d < f1) {
                f2 = f1;
                f1 = d;
                id = hash2i(cx + 1301, cy + 9973);
            } else if (d < f2) {
                f2 = d;
            }
        }
    }

    *cell = id;

    return sqrt(f2) - sqrt(f1);
}

// ---- the sigil ----
#define PENTA_X 5.0f
#define PENTA_Z -74.0f
#define PENTA_R 27.0f

static mfloat_t segDist(mfloat_t px, mfloat_t py, mfloat_t ax, mfloat_t ay, mfloat_t bx, mfloat_t by) {
    const mfloat_t vx = bx - ax, vy = by - ay;
    const mfloat_t wx = px - ax, wy = py - ay;

    const mfloat_t vv = vx * vx + vy * vy;
    mfloat_t t = vv > 1e-9f ? (wx * vx + wy * vy) / vv : 0;
    t = clamp01(t);

    const mfloat_t dx = wx - vx * t, dy = wy - vy * t;

    return sqrt(dx * dx + dy * dy);
}

// distance to the nearest line of a pentagram of radius r about the origin,
// the five points joined to the two opposite each, inside its circle
static mfloat_t pentaDist(mfloat_t px, mfloat_t py, mfloat_t r) {
    mfloat_t best = 1e9f;

    for (int i = 0; i < 5; i += 1) {
        const mfloat_t a0 = (mfloat_t)i * 1.2566371f - 1.5707963f;
        const mfloat_t a1 = (mfloat_t)((i + 2) % 5) * 1.2566371f - 1.5707963f;

        const mfloat_t d = segDist(px, py,
            cos(a0) * r, sin(a0) * r, cos(a1) * r, sin(a1) * r);

        if (d < best) {
            best = d;
        }
    }

    const mfloat_t rc = fabs(sqrt(px * px + py * py) - r);

    return rc < best ? rc : best;
}

// The plain. Returns height, and hands back how much molten is showing.
static mfloat_t crustHeight(mfloat_t x, mfloat_t z, mfloat_t *glow_out) {
    mfloat_t glow = 0;

    // How far this point is from the eye, which is what decides how much of the
    // fine structure is worth asking for.
    //
    // This is the fix for the far field. The crack pattern has a fixed size in
    // metres; past a certain distance several cracks fall inside one
    // micropolygon, the shader samples one arbitrary point out of them, and the
    // plain dissolves into a shimmering corrugated stripe that has nothing to
    // do with the surface. There is no texture here to mipmap, so the octaves
    // are faded out by hand as they pass under the sampling rate and their
    // average is blended in to replace them -- distance keeps its warmth
    // without keeping the noise.
    const mfloat_t ex = x - g_eye_x, ez = z - g_eye_z;
    const mfloat_t eye_d = sqrt(ex * ex + ez * ez);

    const mfloat_t det_plate = clamp01(1 - (eye_d - 55.0f) / 130.0f);
    const mfloat_t det_craze = clamp01(1 - (eye_d - 14.0f) / 26.0f);

    // the lie of the land
    mfloat_t h = (fbm2(x * 0.0026f + 5.0f, z * 0.0026f - 3.0f, 4) - 0.5f) * 13.0f;
    h += (fbm2(x * 0.019f - 11.0f, z * 0.019f + 7.0f, 3) - 0.5f) * 1.9f;

    // Where the ground is still working. Without this every square metre of the
    // plain is cracked to exactly the same degree, which is what made it read
    // as corrugation rather than as terrain.
    const mfloat_t active = 0.30f + 0.70f * smooth01(fbm2(x * 0.0042f + 31.0f, z * 0.0042f - 17.0f, 3) * 2.5f - 0.95f);

    // continental rifts, rare and deep
    mfloat_t c1;
    const mfloat_t e1 = worleyEdge(x * 0.0105f, z * 0.0105f, &c1);
    const mfloat_t rift = smooth01(1 - e1 / 0.055f);
    h += (c1 - 0.5f) * 3.4f;
    h -= rift * rift * 8.0f;
    glow = fmax(glow, rift * rift * (0.30f + 0.70f * active));

    // the plates. Bigger cells than before: fewer, larger slabs read as broken
    // ground, where many small ones read as a pattern.
    mfloat_t c2;
    const mfloat_t e2 = worleyEdge(x * 0.028f, z * 0.028f, &c2);
    const mfloat_t plate = smooth01(1 - e2 / 0.042f);
    h += (c2 - 0.5f) * 1.15f * (0.45f + 0.55f * det_plate);
    h -= plate * plate * 1.30f * det_plate;

    // and a crack is not lit end to end: most of it has skinned over, and the
    // heat only shows where it has not
    const mfloat_t vein = smooth01(fbm2(x * 0.075f + 71.0f, z * 0.075f - 23.0f, 3) * 2.9f - 1.30f);
    glow = fmax(glow, plate * plate * (0.10f + 0.90f * vein) * active * det_plate);

    // the crazing across each plate, first to go with distance
    const mfloat_t craze = smooth01(fbm2(x * 1.05f, z * 1.05f, 2) * 3.6f - 2.35f);
    h -= craze * 0.15f * det_craze;
    glow = fmax(glow, craze * 0.20f * vein * active * det_craze);

    // what the far field keeps once its detail has gone: the average, so the
    // horizon still glows instead of going flat and dead
    glow = fmax(glow, 0.055f * active * (1 - det_plate));

    // clinker
    h += (fbm2(x * 2.2f, z * 2.2f, 2) - 0.5f) * 0.045f * det_craze;

    // the ritual ground: a scorched sigil cut into the plain
    const mfloat_t pd = pentaDist(x - PENTA_X, z - PENTA_Z, PENTA_R);
    const mfloat_t sig = smooth01(1 - pd / 1.90f);
    h -= sig * sig * 1.30f;
    glow = fmax(glow, sig * sig * 1.55f);

    // and the ground has been burnt for some way either side of the strokes
    const mfloat_t scorch = smooth01(1 - pd / 7.0f);
    h -= scorch * scorch * 0.16f;

    *glow_out = glow;

    return h;
}

// ---- the ground fan (see TIDELINE) ----
static void fanEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct fan_conf *c = (struct fan_conf *)user_data;

    const mfloat_t d = c->d0 + (c->d1 - c->d0) * nv;
    const mfloat_t half = GROUND_HALF * d;
    const mfloat_t x = half * (c->c0 + (c->c1 - c->c0) * nu);
    const mfloat_t z = -d;

    mfloat_t glow;

    p[0] = x;
    p[1] = crustHeight(x, z, &glow);
    p[2] = z;
    p[3] = 1;
}

// ---- the arches ----
// Walked as a rectangular perimeter rather than a tube: a girder has corners,
// and at this dice rate the finite difference bevels exactly one micropolygon
// at each of them, which is well under a pixel.
static void ribEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct rib_conf *c = (struct rib_conf *)user_data;

    const mfloat_t a = c->a0 + (c->a1 - c->a0) * nv;

    // the arc, in the rib's own plane
    const mfloat_t ax = cos(a) * c->radius;
    const mfloat_t ay = sin(a) * c->radius;

    // the section, tapering toward the standing end
    const mfloat_t w = mixf(c->w0, c->w1, nv);
    const mfloat_t hh = mixf(c->h0, c->h1, nv);

    const mfloat_t t = nu * 4;
    int side = (int)t;
    side = side < 0 ? 0 : (side > 3 ? 3 : side);
    const mfloat_t f = t - (mfloat_t)side;

    mfloat_t ux, uz;
    switch (side) {
        case 0:  ux = -1 + 2 * f; uz = -1;         break;
        case 1:  ux =  1;         uz = -1 + 2 * f; break;
        case 2:  ux =  1 - 2 * f; uz =  1;         break;
        default: ux = -1;         uz =  1 - 2 * f; break;
    }

    // the web is eaten away in places; the flanges survive
    const mfloat_t eaten = 1 - 0.30f * smooth01(fbm2(nv * 26.0f + c->seed, (mfloat_t)side * 3.1f, 3) * 2.0f - 0.70f)
                             * (1 - fabs(ux));

    // Not a circle. A drawn arch sags where it was loaded and buckles where it
    // failed, and the section is chewed to nothing at the fracture -- a ring of
    // constant radius and constant thickness reads as a croquet hoop.
    const mfloat_t oval = 1 + 0.20f * sin(a * 2.0f + c->seed) + 0.085f * sin(a * 3.7f - c->seed * 2.1f);
    const mfloat_t sag = 1 - 0.13f * sin(a);

    // the ends are breaks, not cuts
    const mfloat_t endu = smooth01(nv * 7.0f) * smooth01((1 - nv) * 7.0f);
    const mfloat_t jag = 1 - 0.55f * (1 - endu) * (0.5f + 0.5f * fbm2(nu * 9.0f + c->seed, nv * 40.0f, 3));

    const mfloat_t rr = c->radius * oval * sag + ux * w * eaten * jag;
    const mfloat_t px = cos(a) * rr;
    const mfloat_t py = sin(a) * rr;
    const mfloat_t pz = uz * hh * jag;

    (void)ax; (void)ay;

    // stand it up, lean it, and turn it
    const mfloat_t cy = cos(c->yaw), sy = sin(c->yaw);
    const mfloat_t ct = cos(c->tilt), st = sin(c->tilt);

    const mfloat_t tx = px;
    const mfloat_t ty = py * ct - pz * st;
    const mfloat_t tz = py * st + pz * ct;

    p[0] = c->base[0] + tx * cy - tz * sy;
    p[1] = c->base[1] + ty;
    p[2] = c->base[2] + tx * sy + tz * cy;
    p[3] = 1;
}

// ---- monoliths ----
static void slabEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct slab_conf *c = (struct slab_conf *)user_data;

    vec4 s;
    ry_superellipsoidPoint(s, nu, nv, c->e1, c->e2);

    // the faces are not flat; they are broken rock
    const mfloat_t br = 1 + 0.085f * (fbm2(s[0] * 3.1f + c->seed, s[1] * 3.1f, 3) - 0.5f);

    p[0] = s[0] * c->w * br;
    p[1] = s[1] * c->h * br;
    p[2] = s[2] * c->d * br;
    p[3] = 1;
}

// ---- light shafts ----
// A quad that turns to face the camera about the shaft's own axis. There is no
// volumetric integrator in this renderer and this does not pretend to be one --
// it is the oldest trick there is, and through the A-buffer, sorted against the
// arches it passes behind, it is enough.
static void shaftEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct shaft_conf *c = (struct shaft_conf *)user_data;

    vec3 axis;
    glm_vec3_sub(c->top, c->bottom, axis);
    glm_vec3_normalize(axis);

    vec3 side;
    glm_vec3_cross(axis, g_cam_fwd, side);
    if (glm_vec3_norm2(side) < 1e-8f) {
        glm_vec3_copy(g_cam_right, side);
    }
    glm_vec3_normalize(side);

    const mfloat_t r = mixf(c->r_bot, c->r_top, nv);
    const mfloat_t o = (nu - 0.5f) * 2 * r;

    for (int i = 0; i < 3; i += 1) {
        p[i] = mixf(c->bottom[i], c->top[i], nv) + side[i] * o;
    }
    p[3] = 1;
}

// ---- flyers ----
static void demonBodyEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct body_conf *c = (struct body_conf *)user_data;

    vec4 s;
    ry_superellipsoidPoint(s, nu, nv, 0.85f, 0.80f);

    // drawn out to a tail behind, heavier at the chest
    const mfloat_t t = (s[2] + 1) * 0.5f;
    const mfloat_t r = 1 - 0.62f * t * t;

    p[0] = s[0] * c->rad * r;
    p[1] = s[1] * c->rad * 0.82f * r;
    p[2] = s[2] * c->len;
    p[3] = 1;
}

static void wingEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct wing_conf *c = (struct wing_conf *)user_data;

    const mfloat_t sp = nu;   // shoulder .. tip
    const mfloat_t ch = nv;   // leading .. trailing

    // the beat, with the tip lagging the shoulder so the wing whips rather
    // than swinging rigid
    const mfloat_t ph = g_t * c->flap * (mfloat_t)M_PI * 2 + c->phase;
    const mfloat_t a = sin(ph - sp * 1.8f) * c->amp;

    const mfloat_t out = sp * c->span;
    const mfloat_t lx = out * cos(a);
    const mfloat_t ly = out * sin(a);
    const mfloat_t lz = sp * sp * c->sweep;

    // the membrane, scalloped between the fingers and sagging in each bay
    const mfloat_t chord = c->chord * (1 - 0.76f * sp * sp);
    const mfloat_t fing = 1 - 0.34f * pow(fabs(sin(sp * (mfloat_t)M_PI * 3.0f)), 0.7f);
    const mfloat_t back = ch * chord * fing;
    const mfloat_t sag = -0.17f * chord * sin(ch * (mfloat_t)M_PI) * (0.35f + 0.65f * sp);

    p[0] = lx * c->side;
    p[1] = ly + sag;
    p[2] = lz + back;
    p[3] = 1;
}

// ---- drifting things ----
static void billboardEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    const mfloat_t x = (nu - 0.5f) * 2;
    const mfloat_t y = (nv - 0.5f) * 2;

    p[0] = g_cam_right[0] * x + g_cam_up[0] * y;
    p[1] = g_cam_right[1] * x + g_cam_up[1] * y;
    p[2] = g_cam_right[2] * x + g_cam_up[2] * y;
    p[3] = 1;
}

// ---- the sky ----
static void skyColor(mfloat_t *dir, mfloat_t *out) {
    const mfloat_t up = dir[1];
    const mfloat_t mu = glm_vec3_dot(dir, g_sun);

    // ash: brown-grey, heavier and dirtier low down
    const mfloat_t h = clamp01(up * 2.3f);
    const mfloat_t g = pow(1 - h, 1.5f);

    vec3 zenith = { 0.050f, 0.043f, 0.048f };
    vec3 horizon = { 0.300f, 0.180f, 0.115f };

    const mfloat_t warm = pow(clamp01(mu * 0.5f + 0.5f), 4.0f);
    horizon[0] = mixf(0.150f, 0.420f, warm);
    horizon[1] = mixf(0.098f, 0.205f, warm);
    horizon[2] = mixf(0.082f, 0.120f, warm);

    out[0] = mixf(zenith[0], horizon[0], g);
    out[1] = mixf(zenith[1], horizon[1], g);
    out[2] = mixf(zenith[2], horizon[2], g);

    if (up < 0) {
        const mfloat_t k = clamp01(-up * 5.0f);
        out[0] = mixf(out[0], 0.028f, k);
        out[1] = mixf(out[1], 0.021f, k);
        out[2] = mixf(out[2], 0.017f, k);
        return;
    }

    // the sun, seen through all of it: a smear rather than a disc
    const mfloat_t glow = pow(clamp01(mu), 140.0f) * 2.30f
                        + pow(clamp01(mu), 16.0f) * 0.55f
                        + pow(clamp01(mu), 4.0f) * 0.16f;
    out[0] += g_sun_color[0] * glow;
    out[1] += g_sun_color[1] * glow;
    out[2] += g_sun_color[2] * glow;

    // the overcast, torn open here and there -- the holes are where the shafts
    // come from, so the two want the same noise
    if (dir[1] > 0.008f) {
        const mfloat_t t = CLOUD_ALT / dir[1];
        const mfloat_t cx = dir[0] * t, cz = dir[2] * t;

        const mfloat_t a = fbm2(cx * 0.00060f + g_t * 0.003f, cz * 0.00060f, 5);
        mfloat_t d = clamp01((a - 0.40f) * 2.6f);
        d *= sstep(0.008f, 0.075f, dir[1]);

        vec3 body = { 0.052f, 0.042f, 0.043f };
        vec3 edge = { 0.62f, 0.33f, 0.19f };
        const mfloat_t rim = clamp01((0.66f - d) * 1.7f) * (0.30f + 0.85f * pow(clamp01(mu * 0.5f + 0.5f), 3.0f));

        for (int i = 0; i < 3; i += 1) {
            const mfloat_t c = mixf(body[i], edge[i], rim);
            out[i] = mixf(out[i], c, d);
        }
    }
}

// ---- shading ----
static void applyHaze(mfloat_t *color, mfloat_t dist, mfloat_t *view_dir) {
    const mfloat_t f = 1 - exp(-dist / HAZE_DIST);

    vec3 sky;
    skyColor(view_dir, sky);

    for (int i = 0; i < 3; i += 1) {
        color[i] = mixf(color[i], sky[i] * 0.95f, f);
    }
}

// The light in this scene: a sun that barely gets through, a dim sky, and the
// ground itself, which is on fire in the gaps.
static void shadeRock(mfloat_t *out, struct fx_data *data, mfloat_t *wp, mfloat_t *n,
    struct ryCamera *camera, mfloat_t bounce) {
    vec3 viewDir;
    glm_vec3_sub(camera->position, wp, viewDir);
    glm_vec3_normalize(viewDir);

    // sky from above, firelight from below; the second is what does the work
    const mfloat_t sky = clamp01(0.5f + 0.5f * n[1]);
    const mfloat_t down = clamp01(0.5f - 0.5f * n[1]);

    vec3 acc = {
        0.048f * sky + 1.05f * down * bounce,
        0.050f * sky + 0.36f * down * bounce,
        0.072f * sky + 0.10f * down * bounce
    };
    vec3 add = { 0, 0, 0 };

    for (int i = 0; i < LIGHT_COUNT; i += 1) {
        struct light_src *l = &g_light[i];

        vec3 lightDir;
        mfloat_t att = l->power;

        if (l->directional) {
            glm_vec3_copy(l->pos, lightDir);
            glm_vec3_normalize(lightDir);
        } else {
            glm_vec3_sub(l->pos, wp, lightDir);
            att /= glm_vec3_norm2(lightDir) + 1.0f;
            glm_vec3_normalize(lightDir);
        }

        const mfloat_t lam = clamp01(glm_vec3_dot(lightDir, n));
        if (lam <= 0) {
            continue;
        }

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

static void cinderShader(mfloat_t *rgba, struct ryShader *shader, struct ryCamera *camera,
    struct ryShaderParams *params) {
    struct fx_data *data = (struct fx_data *)shader->user_data;

    const mfloat_t u = params->uv[0], v = params->uv[1];

    mfloat_t alpha = shader->transparent ? data->alpha : 1;
    vec4 base = { data->albedo[0], data->albedo[1], data->albedo[2], 1 };

    if (data->kind == KIND_SPATTER) {
        const mfloat_t dx = (u - 0.5f) * 2, dy = (v - 0.5f) * 2;
        const mfloat_t r = clamp01(1 - sqrt(dx * dx + dy * dy));

        // a bead of melt: white at the middle, falling away hard
        const mfloat_t core = pow(r, 2.4f);
        const mfloat_t beat = 0.55f + 0.45f * sin(g_t * 5.5f + data->seed);

        vec3 c = { mixf(2.30f, 6.20f, core), mixf(0.42f, 2.60f, core), mixf(0.07f, 0.85f, core * core) };
        tonemap3(c);

        alpha *= (core * 0.85f + 0.15f * r * r) * beat;
        rgba[0] = c[0] * alpha; rgba[1] = c[1] * alpha; rgba[2] = c[2] * alpha;
        rgba[3] = alpha;
        return;
    }

    if (data->kind == KIND_EMBER || data->kind == KIND_ASH) {
        const mfloat_t dx = (u - 0.5f) * 2, dy = (v - 0.5f) * 2;
        const mfloat_t r = clamp01(1 - sqrt(dx * dx + dy * dy));

        if (data->kind == KIND_EMBER) {
            // an ember cools as it climbs, and gutters
            const mfloat_t flick = 0.45f + 0.55f * fabs(sin(g_t * 9.0f + data->seed));
            vec3 c = { 3.10f, 1.05f, 0.26f };
            tonemap3(c);

            alpha *= r * r * flick;
            rgba[0] = c[0] * alpha; rgba[1] = c[1] * alpha; rgba[2] = c[2] * alpha;
        } else {
            vec3 c = { 0.40f, 0.36f, 0.34f };
            tonemap3(c);

            alpha *= r * r * r;
            rgba[0] = c[0] * alpha; rgba[1] = c[1] * alpha; rgba[2] = c[2] * alpha;
        }

        rgba[3] = alpha;
        return;
    }

    if (data->kind == KIND_SHAFT) {
        struct shaft_conf *c = (struct shaft_conf *)data->eval_user_data;

        // soft at the edges, strongest low down where the dust is thickest,
        // and broken up along its length so it does not read as a slab
        const mfloat_t across = 1 - fabs(u - 0.5f) * 2;
        const mfloat_t body = pow(clamp01(across), 2.2f);
        const mfloat_t along = sstep(1.0f, 0.15f, v) * sstep(-0.05f, 0.22f, v);
        const mfloat_t mott = 0.55f + 0.75f * fbm2(u * 3.0f + c->seed, v * 5.0f - g_t * 0.10f, 3);

        alpha *= body * along * mott;

        vec3 c2 = { 1.35f, 0.72f, 0.40f };
        tonemap3(c2);

        rgba[0] = c2[0] * alpha; rgba[1] = c2[1] * alpha; rgba[2] = c2[2] * alpha;
        rgba[3] = alpha;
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

    mfloat_t bounce = 0;
    vec3 emit = { 0, 0, 0 };

    if (data->kind == KIND_GROUND) {
        mfloat_t glow;
        const mfloat_t hh = crustHeight(p0[0], p0[2], &glow);

        (void)hh;

        // the crust: basalt, paler and dustier on the upward faces where the
        // ash has settled, black where it has broken away
        const mfloat_t dust = clamp01(n[1]) * (0.45f + 0.55f * fbm2(p0[0] * 0.35f, p0[2] * 0.35f, 3));
        const mfloat_t soot = 0.55f + 0.60f * fbm2(p0[0] * 1.9f + 20.0f, p0[2] * 1.9f, 3);

        vec3 rock = { 0.0225f, 0.0205f, 0.0215f };
        vec3 ash = { 0.088f, 0.078f, 0.072f };

        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(rock[i], ash[i], dust) * soot;
        }

        // scorching: the rock near a crack has not finished cooling
        const mfloat_t hot = pow(glow, 1.6f);
        base[0] = mixf(base[0], 0.30f, hot * 0.55f);
        base[1] = mixf(base[1], 0.075f, hot * 0.55f);
        base[2] = mixf(base[2], 0.030f, hot * 0.55f);

        // And in the gap itself, the emission.
        //
        // The version before this lit the whole trough evenly, and an evenly
        // lit trough seen from a distance is a smooth bright band -- which is
        // why the fissures read as glowing pipes lying ON the plain rather than
        // molten rock IN it. Real melt is almost entirely skinned over: what
        // you actually see is a dark crust with the heat showing through where
        // it has torn. So the emission gets that crust laid over it, and a much
        // sharper falloff out of the crack, and the bright part becomes a
        // ragged seam instead of a tube.
        const mfloat_t deep = pow(glow, 4.5f);

        const mfloat_t plates = smooth01((fbm2(p0[0] * 0.75f + 13.0f, p0[2] * 0.75f - 7.0f, 3) - 0.46f) * 5.5f);
        const mfloat_t seams = smooth01(fbm2(p0[0] * 3.4f - 5.0f, p0[2] * 3.4f + 9.0f, 2) * 3.4f - 2.05f);
        const mfloat_t torn = clamp01(fmax(plates, seams));

        // the melt moves under the skin
        const mfloat_t churn = 0.55f + 0.75f * fbm2(p0[0] * 0.55f + g_t * 0.30f, p0[2] * 0.55f, 3);
        const mfloat_t open = (0.06f + 0.94f * torn) * churn;

        emit[0] = 15.0f * deep * open;
        emit[1] = 3.60f * deep * open * (0.35f + 0.65f * deep);
        emit[2] = 0.55f * deep * open * deep;

        // a dull red wash on the rock either side, which is the crack's own
        // light landing on its walls
        const mfloat_t wash = pow(glow, 1.8f) * churn;
        emit[0] += 0.62f * wash;
        emit[1] += 0.135f * wash;
        emit[2] += 0.022f * wash;

        bounce = glow;
    } else if (data->kind == KIND_RIB) {
        struct rib_conf *c = (struct rib_conf *)data->eval_user_data;

        // burnt steel: scale, and rust where the scale has flaked
        const mfloat_t scale = fbm2(p0[0] * 1.6f + c->seed, p0[1] * 1.6f, 4);
        vec3 dark = { 0.030f, 0.027f, 0.026f };
        vec3 rust = { 0.105f, 0.048f, 0.024f };

        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(dark[i], rust[i], smooth01(scale * 1.9f - 0.55f));
        }

        // rivets along the flanges
        const mfloat_t rv = fract(v * 190.0f) - 0.5f;
        const mfloat_t ru = fract(u * 4.0f) - 0.5f;
        const mfloat_t riv = smooth01((0.16f - sqrt(rv * rv + ru * ru * 0.5f)) * 9.0f);
        base[0] *= 1 + riv * 0.5f; base[1] *= 1 + riv * 0.45f; base[2] *= 1 + riv * 0.4f;

        // whatever the ground is throwing up at it
        mfloat_t g;
        crustHeight(wp[0], wp[2], &g);
        bounce = g * 0.62f * exp(-clamp01(wp[1]) * 0.055f);
    } else if (data->kind == KIND_DEMON) {
        // near black; what shape it has comes from the fires under it and the
        // sigil in front of it
        base[0] = 0.013f; base[1] = 0.011f; base[2] = 0.012f;

        // the wing membrane is thin enough to pass light: the further from the
        // shoulder the thinner, and the more it burns through
        const mfloat_t thin = clamp01(u) * clamp01(v * 1.4f);
        base[0] += 0.085f * thin; base[1] += 0.018f * thin; base[2] += 0.005f * thin;

        bounce = 0.28f;
    } else if (data->kind == KIND_SLAB) {
        struct slab_conf *c = (struct slab_conf *)data->eval_user_data;

        const mfloat_t grain = fbm2(p0[0] * 2.2f + c->seed, p0[1] * 2.2f, 3);
        const mfloat_t g2 = mixf(0.026f, 0.072f, grain);

        base[0] = g2 * 1.04f; base[1] = g2 * 0.98f; base[2] = g2 * 0.95f;

        mfloat_t g;
        crustHeight(wp[0], wp[2], &g);
        bounce = g * 0.55f;
    }

    shadeRock(base, data, wp, n, camera, bounce);

    base[0] += emit[0]; base[1] += emit[1]; base[2] += emit[2];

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
    mfloat_t rate, mint_t dice, mfloat_t *pos, mfloat_t *scale) {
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
    it->data->gloss = 30;
    it->data->spec = 0.10f;
    it->data->normal_eps = 0.0005f;
    it->data->normal_eps_v = 0.0005f;
    it->data->seed = hash1((mfloat_t)g_item_count * 3.3f) * 30.0f;
    glm_vec3_copy((vec3){ 0.05f, 0.045f, 0.045f }, it->data->albedo);
    glm_mat4_identity(it->data->model);

    it->shader = ry_newShader(cinderShader);
    it->shader->mode = FILL;
    it->shader->side = DOUBLE;
    it->shader->shading = FLAT;
    it->shader->blend = blend;
    it->shader->transparent = transparent;
    it->shader->depth_write = (transparent || blend != NORMAL) ? 0 : 1;
    it->shader->user_data = (void *)it->data;

    it->obj = ry_newObject(pos, scale, (vec3){ 0, 0, 0 });
    it->obj->grid = it->grid;
    it->obj->shader = it->shader;

    ry_addSceneNodeObject(node, it->obj);

    return it;
}

static void buildGround(void) {
    const mfloat_t grow = pow(GROUND_FAR / GROUND_NEAR, 1.0f / GROUND_SLABS);

    mfloat_t d = GROUND_NEAR;
    for (int i = 0; i < GROUND_SLABS; i += 1) {
        const mfloat_t d1 = d * grow;

        for (int j = 0; j < GROUND_COLS; j += 1) {
            struct fan_conf *c = &g_fan[g_fan_count++];

            c->d0 = d;
            c->d1 = d1;
            c->c0 = (mfloat_t)j * 2 / GROUND_COLS - 1;
            c->c1 = (mfloat_t)(j + 1) * 2 / GROUND_COLS - 1;

            const mint_t dice = i < 4 ? 320 : (i < 8 ? 170 : 80);

            struct fx_object *o = addObject(g_scene, fanEval, c, KIND_GROUND, NORMAL, 0, 1,
                shade_rate, dice, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 });

            // hold the finite difference to a fixed distance in metres so
            // neighbouring slabs measure the same crack the same way
            const mfloat_t ext_v = c->d1 - c->d0;
            const mfloat_t ext_u = (c->c1 - c->c0) * GROUND_HALF * (c->d0 + c->d1) * 0.5f;
            o->data->normal_eps = 0.055f / (ext_u > 0.001f ? ext_u : 0.001f);
            o->data->normal_eps_v = 0.055f / (ext_v > 0.001f ? ext_v : 0.001f);
        }

        d = d1;
    }
}

static void buildRuins(void) {
    for (int i = 0; i < RIBS; i += 1) {
        struct rib_conf *c = &g_rib[i];

        const mfloat_t f = (mfloat_t)i;

        // a broken colonnade of arches, marching away to the left of frame
        const mfloat_t depth = 52.0f + f * 26.0f + hash1(f * 3.1f) * 16.0f;
        const mfloat_t across = -0.30f + hash1(f * 5.3f) * 0.42f;

        mfloat_t gl;
        const mfloat_t gy = crustHeight(across * depth, -depth, &gl);

        glm_vec3_copy((vec3){ across * depth, gy - 1.5f, -depth }, c->base);

        c->radius = 8.0f + pow(hash1(f * 7.1f), 1.7f) * 26.0f;

        // most of them have lost a piece
        const mfloat_t lost = hash1(f * 11.3f);
        c->a0 = 0.10f + lost * 0.55f;
        c->a1 = (mfloat_t)M_PI - 0.10f - hash1(f * 13.7f) * (lost > 0.5f ? 1.35f : 0.35f);

        c->yaw = hash1(f * 17.1f) * 1.8f - 0.9f;
        c->tilt = (hash1(f * 19.3f) - 0.5f) * 0.72f;
        c->w0 = 0.62f + hash1(f * 23.1f) * 0.42f;
        c->w1 = c->w0 * 0.55f;
        c->h0 = 0.42f + hash1(f * 29.7f) * 0.28f;
        c->h1 = c->h0 * 0.65f;
        c->seed = hash1(f * 31.3f) * 40.0f;

        struct fx_object *o = addObject(g_scene, ribEval, c, KIND_RIB, NORMAL, 0, 1,
            shade_rate, 600, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 });
        o->data->gloss = 45;
        o->data->spec = 0.16f;
        o->data->normal_eps = 0.00025f;
        o->data->normal_eps_v = 0.00060f;
    }

    for (int i = 0; i < SLABS; i += 1) {
        struct slab_conf *c = &g_slab[i];

        const mfloat_t f = (mfloat_t)i + 100.0f;

        c->w = 0.9f + hash1(f * 2.7f) * 3.4f;
        c->h = 1.6f + hash1(f * 4.9f) * 5.2f;
        c->d = 0.7f + hash1(f * 6.3f) * 2.2f;
        c->e1 = 0.16f + hash1(f * 8.1f) * 0.20f;
        c->e2 = 0.14f + hash1(f * 10.9f) * 0.18f;
        c->seed = hash1(f * 12.7f) * 30.0f;

        const mfloat_t depth = 18.0f + hash1(f * 14.3f) * 320.0f;
        const mfloat_t across = (hash1(f * 16.1f) * 2 - 1) * 0.55f;
        const mfloat_t x = across * depth, z = -depth;

        mfloat_t gl;
        const mfloat_t gy = crustHeight(x, z, &gl);

        struct fx_object *o = addObject(g_scene, slabEval, c, KIND_SLAB, NORMAL, 0, 1,
            shade_rate, 300,
            (vec3){ x, gy + c->h * 0.34f, z }, (vec3){ 1, 1, 1 });

        // leaning, because nothing here is still upright
        ry_updateObject(o->obj, NULL, NULL,
            (vec3){ (hash1(f * 18.7f) - 0.5f) * 34.0f,
                    hash1(f * 20.3f) * 360.0f,
                    (hash1(f * 22.9f) - 0.5f) * 34.0f });

        o->data->normal_eps = 0.010f;
        o->data->normal_eps_v = 0.010f;
    }
}

static void buildAir(void) {
    // shafts, coming down along the sun direction out of holes in the overcast
    for (int i = 0; i < SHAFTS; i += 1) {
        struct shaft_conf *c = &g_shaft[i];

        const mfloat_t f = (mfloat_t)i;
        const mfloat_t depth = 46.0f + f * 78.0f + hash1(f * 3.3f) * 40.0f;
        const mfloat_t across = -0.42f + hash1(f * 5.7f) * 0.75f;

        const mfloat_t x = across * depth, z = -depth;

        mfloat_t gl;
        const mfloat_t gy = crustHeight(x, z, &gl);

        glm_vec3_copy((vec3){ x, gy - 2.0f, z }, c->bottom);

        // up along the sun, so the shaft and the sun agree about where it is
        const mfloat_t h = 170.0f + hash1(f * 7.9f) * 120.0f;
        for (int k = 0; k < 3; k += 1) {
            c->top[k] = c->bottom[k] + g_sun[k] * h;
        }

        c->r_bot = 5.0f + hash1(f * 9.1f) * 5.0f;
        c->r_top = c->r_bot * (2.1f + hash1(f * 11.7f) * 1.4f);
        c->seed = hash1(f * 13.3f) * 25.0f;

        struct fx_object *o = addObject(g_scene, shaftEval, c, KIND_SHAFT, ADDITIVE, 1,
            0.50f + hash1(f * 15.1f) * 0.26f,
            shade_rate * 6, 60, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 });
        o->shader->shading = SMOOTH;
        o->shader->alpha_test = 0.004f;
    }

    // embers off the cracks, and ash coming down through them
    for (int i = 0; i < EMBERS; i += 1) {
        struct drifter *m = &g_ember[i];

        const mfloat_t f = (mfloat_t)i;
        const mfloat_t depth = 6.0f + hash1(f * 2.1f) * 62.0f;
        const mfloat_t across = (hash1(f * 4.3f) * 2 - 1) * 0.60f;

        glm_vec3_copy((vec3){ across * depth, -1.0f + hash1(f * 6.7f) * 16.0f, -depth }, m->p0);
        glm_vec3_copy((vec3){ (hash1(f * 8.9f) - 0.5f) * 1.7f,
                              1.9f + hash1(f * 11.1f) * 3.4f,
                              (hash1(f * 13.3f) - 0.5f) * 1.7f }, m->vel);

        m->size = 0.045f + hash1(f * 15.7f) * 0.115f;
        m->bright = 0.35f + hash1(f * 17.9f) * 0.65f;
        m->phase = hash1(f * 19.1f) * 30.0f;

        m->node = ry_newSceneNode();
        ry_addSceneNode(g_scene, m->node);

        struct fx_object *o = addObject(m->node, billboardEval, NULL,
            KIND_EMBER, ADDITIVE, 1, m->bright,
            0, 8, (vec3){ 0, 0, 0 }, (vec3){ m->size, m->size, m->size });
        o->grid->step_u = 1.0f / 5.0f;
        o->grid->step_v = 1.0f / 5.0f;
        o->shader->shading = SMOOTH;
        o->shader->alpha_test = 0.003f;
        o->data->seed = m->phase;
    }

    for (int i = 0; i < ASHES; i += 1) {
        struct drifter *m = &g_ash[i];

        const mfloat_t f = (mfloat_t)i + 500.0f;
        const mfloat_t depth = 5.0f + hash1(f * 2.3f) * 55.0f;
        const mfloat_t across = (hash1(f * 4.1f) * 2 - 1) * 0.62f;

        glm_vec3_copy((vec3){ across * depth, 0.5f + hash1(f * 6.1f) * 14.0f, -depth }, m->p0);
        glm_vec3_copy((vec3){ 0.55f + hash1(f * 8.3f) * 0.9f,
                              -0.75f - hash1(f * 10.7f) * 0.85f,
                              (hash1(f * 12.9f) - 0.5f) * 0.5f }, m->vel);

        m->size = 0.012f + hash1(f * 14.3f) * 0.030f;
        m->bright = 0.20f + hash1(f * 16.9f) * 0.45f;
        m->phase = 0;

        m->node = ry_newSceneNode();
        ry_addSceneNode(g_scene, m->node);

        struct fx_object *o = addObject(m->node, billboardEval, NULL,
            KIND_ASH, ADDITIVE, 1, m->bright * 0.5f,
            0, 8, (vec3){ 0, 0, 0 }, (vec3){ m->size, m->size, m->size });
        o->grid->step_u = 1.0f / 4.0f;
        o->grid->step_v = 1.0f / 4.0f;
        o->shader->shading = SMOOTH;
        o->shader->alpha_test = 0.003f;
    }
}

static void buildSigil(void) {
    mfloat_t g;
    const mfloat_t gy = crustHeight(PENTA_X, PENTA_Z, &g);

    glm_vec3_copy((vec3){ PENTA_X, gy + 18.5f, PENTA_Z }, g_sigil.pos);
    g_sigil.radius = 14.0f;

    // No sigil hanging in the air. It was a camera-facing quad, which means it
    // had no perspective, no foreshortening and no depth against anything --
    // a crisp flat graphic pasted over a photograph. The figure cut into the
    // ground has all of that for free, because it is actually there.
}

// Spatter, placed by asking the crust where it is actually molten rather than
// by scattering and hoping: a few hundred rejection samples against the same
// glow the displacement uses, so every bead sits in a real fissure and none of
// them float over cold rock.
static void buildSpatter(void) {
    unsigned int seed = 7u;
    int placed = 0;

    for (int tries = 0; tries < 40000 && placed < SPATTER; tries += 1) {
        seed = seed * 1103515245u + 12345u;
        const mfloat_t r0 = (mfloat_t)((seed >> 9) & 0xFFFFu) / 65535.0f;
        seed = seed * 1103515245u + 12345u;
        const mfloat_t r1 = (mfloat_t)((seed >> 9) & 0xFFFFu) / 65535.0f;
        seed = seed * 1103515245u + 12345u;
        const mfloat_t r2 = (mfloat_t)((seed >> 9) & 0xFFFFu) / 65535.0f;

        // in front of the camera, weighted near
        const mfloat_t d = 6.0f + r0 * r0 * 120.0f;
        const mfloat_t x = (r1 * 2 - 1) * 0.62f * d;
        const mfloat_t z = -d;

        mfloat_t g;
        const mfloat_t h = crustHeight(x, z, &g);

        if (g < 0.55f) {
            continue;
        }

        struct drifter *m = &g_spat[placed];
        const mfloat_t f = (mfloat_t)placed + 900.0f;

        glm_vec3_copy((vec3){ x, h + 0.05f + hash1(f * 2.3f) * 0.30f, z }, m->p0);

        // most of it sits and seethes; a fifth of it is thrown
        if (r2 > 0.80f) {
            glm_vec3_copy((vec3){ (hash1(f * 4.1f) - 0.5f) * 2.2f,
                                  2.4f + hash1(f * 6.7f) * 4.5f,
                                  (hash1(f * 8.3f) - 0.5f) * 2.2f }, m->vel);
        } else {
            glm_vec3_copy((vec3){ 0, 0.10f + hash1(f * 6.7f) * 0.30f, 0 }, m->vel);
        }

        m->size = 0.060f + hash1(f * 10.9f) * 0.190f;
        m->bright = 0.45f + hash1(f * 12.7f) * 0.55f;
        m->phase = hash1(f * 14.3f) * 30.0f;

        m->node = ry_newSceneNode();
        ry_addSceneNode(g_scene, m->node);

        struct fx_object *o = addObject(m->node, billboardEval, NULL,
            KIND_SPATTER, ADDITIVE, 1, m->bright,
            0, 8, (vec3){ 0, 0, 0 }, (vec3){ m->size, m->size, m->size });
        o->grid->step_u = 1.0f / 5.0f;
        o->grid->step_v = 1.0f / 5.0f;
        o->shader->shading = SMOOTH;
        o->shader->alpha_test = 0.003f;
        o->data->seed = m->phase;

        placed += 1;
    }
}

static void buildDemons(void) {
    for (int i = 0; i < DEMONS; i += 1) {
        struct demon *d = &g_demon[i];

        const mfloat_t f = (mfloat_t)i + 300.0f;

        // circling the sigil, at its height and a little above
        const mfloat_t a = (mfloat_t)i * 1.31f + 0.4f;
        const mfloat_t r = 12.0f + hash1(f * 2.7f) * 21.0f;

        glm_vec3_copy((vec3){ g_sigil.pos[0] + sin(a) * r,
                              g_sigil.pos[1] - 8.0f + hash1(f * 4.1f) * 17.0f,
                              g_sigil.pos[2] + cos(a) * r * 0.75f }, d->p0);

        const mfloat_t sp = 5.0f + hash1(f * 6.3f) * 7.0f;
        glm_vec3_copy((vec3){ cos(a) * sp, (hash1(f * 8.9f) - 0.5f) * 2.2f, -sin(a) * sp * 0.7f }, d->vel);

        d->yaw = -a + 1.5707963f;
        d->roll = (hash1(f * 11.1f) - 0.5f) * 0.7f;

        const mfloat_t sc = 0.72f + hash1(f * 13.3f) * 0.85f;

        d->body.len = 1.55f * sc;
        d->body.rad = 0.40f * sc;

        for (int w = 0; w < 2; w += 1) {
            d->wing[w].span = 3.35f * sc;
            d->wing[w].chord = 1.85f * sc;
            d->wing[w].sweep = 1.05f * sc;
            d->wing[w].amp = 0.62f + hash1(f * 15.7f) * 0.30f;
            d->wing[w].flap = 1.55f + hash1(f * 17.9f) * 1.30f;
            d->wing[w].phase = hash1(f * 19.1f) * 6.2831853f;
            d->wing[w].side = w ? -1.0f : 1.0f;
        }

        d->node = ry_newSceneNode();
        ry_addSceneNode(g_scene, d->node);

        struct fx_object *b = addObject(d->node, demonBodyEval, &d->body,
            KIND_DEMON, NORMAL, 0, 1, shade_rate, 160, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 });
        b->data->normal_eps = 0.006f;
        b->data->normal_eps_v = 0.006f;

        for (int w = 0; w < 2; w += 1) {
            struct fx_object *o = addObject(d->node, wingEval, &d->wing[w],
                KIND_DEMON, NORMAL, 0, 1, shade_rate, 220, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 });
            o->data->normal_eps = 0.0035f;
            o->data->normal_eps_v = 0.0035f;
        }
    }
}

static void buildScene(void) {
    g_scene = ry_newSceneNode();

    buildGround();
    buildRuins();
    buildAir();
    buildSigil();
    buildSpatter();
    buildDemons();
}

static void updateScene(mfloat_t t) {
    g_t = t;

    for (int i = 0; i < EMBERS; i += 1) {
        struct drifter *m = &g_ember[i];

        vec3 p;
        glm_vec3_copy(m->p0, p);
        for (int k = 0; k < 3; k += 1) {
            p[k] += m->vel[k] * t;
        }

        glm_mat4_identity(m->node->transform);
        glm_translate(m->node->transform, p);
    }

    for (int i = 0; i < ASHES; i += 1) {
        struct drifter *m = &g_ash[i];

        vec3 p;
        glm_vec3_copy(m->p0, p);
        for (int k = 0; k < 3; k += 1) {
            p[k] += m->vel[k] * t;
        }

        glm_mat4_identity(m->node->transform);
        glm_translate(m->node->transform, p);
    }

    for (int i = 0; i < SPATTER; i += 1) {
        struct drifter *m = &g_spat[i];

        if (!m->node) {
            continue;
        }

        vec3 p;
        glm_vec3_copy(m->p0, p);
        for (int k = 0; k < 3; k += 1) {
            p[k] += m->vel[k] * t;
        }
        p[1] -= 4.2f * t * t;   // the thrown ones come back down

        glm_mat4_identity(m->node->transform);
        glm_translate(m->node->transform, p);
    }

    for (int i = 0; i < SPATTER; i += 1) {
        struct drifter *m = &g_spat[i];

        if (!m->node) {
            continue;
        }

        vec3 p;
        glm_vec3_copy(m->p0, p);
        for (int k = 0; k < 3; k += 1) {
            p[k] += m->vel[k] * t;
        }
        p[1] -= 4.2f * t * t;   // the thrown ones come back down

        glm_mat4_identity(m->node->transform);
        glm_translate(m->node->transform, p);
    }

    for (int i = 0; i < DEMONS; i += 1) {
        struct demon *d = &g_demon[i];

        vec3 p;
        glm_vec3_copy(d->p0, p);
        for (int k = 0; k < 3; k += 1) {
            p[k] += d->vel[k] * t;
        }

        glm_mat4_identity(d->node->transform);
        glm_translate(d->node->transform, p);
        glm_rotate_y(d->node->transform, d->yaw, d->node->transform);
        glm_rotate_z(d->node->transform, d->roll, d->node->transform);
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

    // the crust fades its detail by distance from here
    g_eye_x = eye[0];
    g_eye_z = eye[2];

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

// see TIDELINE: a dome cannot be diced from the inside, and the sky is a pure
// function of direction, so one evaluation per pixel is exactly right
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

            // reversed-Z: order by which is really nearer, do not assume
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

    // put the eye and its aim on the actual surface; with metres of relief a
    // hard-coded height buries the camera as often as not
    {
        mfloat_t g;
        cam_pos[1] = crustHeight(cam_pos[0], cam_pos[2], &g) + 2.55f;
        cam_look[1] = crustHeight(cam_look[0], cam_look[2], &g) + 7.00f;
    }

    printf("CINDER  %dx%d  ss %d (%dx%d)  passes %d  shading rate %.2fpx\n",
        out_w, out_h, ss, rw, rh, passes, shade_rate);

    enum RY_RENDERER_OPTIONS options = RY_ENABLE_RENDER_BUFFER | RY_ENABLE_DEPTH_BUFFER | RY_ENABLE_RASTERIZER_BUFFER;
    struct ryRenderer *renderer = ry_newRenderer(rw, rh, options);

    struct ryCamera *camera = ry_newCamera(CAM_FOV, (mfloat_t)rw / (mfloat_t)rh, 0.20f, 20000.0f);

    // what little sun gets through
    glm_vec3_copy(g_sun, g_light[0].pos);
    glm_vec3_copy((vec3){ 1.00f, 0.52f, 0.28f }, g_light[0].color);
    g_light[0].power = 0.62f;
    g_light[0].directional = 1;

    // and a cold, flat skylight from the other side so nothing is solid black
    glm_vec3_copy((vec3){ 0.55f, 0.42f, 0.72f }, g_light[1].pos);
    glm_vec3_copy((vec3){ 0.19f, 0.24f, 0.38f }, g_light[1].color);
    g_light[1].power = 0.62f;
    g_light[1].directional = 1;

    // one fire close enough to the camera to throw a pool on the near plates
    glm_vec3_copy((vec3){ 6.5f, -0.9f, -21.0f }, g_light[2].pos);
    glm_vec3_copy((vec3){ 1.00f, 0.34f, 0.09f }, g_light[2].color);
    g_light[2].power = 46.0f;
    g_light[2].directional = 0;

    g_eye_x = cam_pos[0];
    g_eye_z = cam_pos[2];

    buildScene();

    printf("  %d objects\n", g_item_count);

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

        // the billboards and the shafts read the camera basis, so it has to be
        // built before anything is evaluated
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
