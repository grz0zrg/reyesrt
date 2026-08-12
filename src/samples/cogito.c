/**
 * COGITO : an offline render. A cell, mid-cycle.
 *
 * An articulated arm working over a bench in a machine hall, caught in the
 * middle of a move, lit almost entirely by the arc at its own tool tip.
 *
 * The arm is the point, and specifically the fact that it is a CHAIN. Base,
 * yaw, shoulder, elbow, wrist, tool, each one a scene node parented to the last
 * and each holding its own joint angle. Nothing in the sample computes a
 * velocity for anything. The whole scene graph is re-posed and re-diced at
 * every one of the shutter's sample instants, and the blur that comes out is
 * whatever the geometry actually did in that thirty-five milliseconds: the base
 * is sharp, the shoulder smears a little, and the tool -- two metres of lever
 * away, with four joints' worth of angular rate adding up under it -- draws
 * itself as a streak. That gradient is not authored anywhere. It is what an
 * accumulation of a hierarchy looks like.
 *
 * The light works the same way from the other end. The arc is a real point
 * light sitting on the tool, so it moves with the tool, and because it is
 * re-placed at every shutter sample the pool it throws on the bench smears
 * along the same path as the thing carrying it. An arc is also brutally
 * over-range, which is what gives the hall its falloff: anything more than a
 * couple of metres from the tip is lit by the overheads and the haze alone.
 *
 * Conduit runs in from the top corners and along the back of the hall --
 * ribbed, suckered, not entirely mechanical -- kept at the edges of frame so it
 * frames the cell rather than crossing it.
 *
 * Usage : cogito [--preview] [--passes N] [--width N] [-o out.png]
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
static int passes = 26;
static mfloat_t shade_rate = 1.25f;
static const char *out_path = "cogito.png";

// ---- camera ----
#define CAM_FOV 40.0f
#define APERTURE 0.026f
#define SHUTTER 0.035f

static vec3 cam_pos = { 1.72f, 1.44f, 2.18f };
static vec3 cam_look = { 0.02f, 1.06f, -0.12f };

#define LIGHT_COUNT 4
#define TENTACLES 7
#define SPARKS 90
#define HAZE_DIST 78.0f

static mfloat_t g_t = 0;
static vec3 g_cam_right = { 1, 0, 0 };
static vec3 g_cam_up = { 0, 1, 0 };

struct light_src {
    vec3 pos;
    vec3 color;
    mfloat_t power;
    int directional;
};

static struct light_src g_light[LIGHT_COUNT];

enum { KIND_FLOOR = 0, KIND_CASTING, KIND_DRUM, KIND_BENCH, KIND_WORK,
       KIND_HALL, KIND_TENTACLE, KIND_SPARK, KIND_ARC,
       KIND_STEEL, KIND_GIRDER, KIND_PIPE, KIND_VESSEL, KIND_PANEL, KIND_LAMP };

struct fx_data {
    void (*eval_geom)(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv);
    void *eval_user_data;
    mat4 model;

    int kind;
    vec3 albedo;
    mfloat_t gloss;
    mfloat_t spec;
    mfloat_t metal;
    mfloat_t alpha;
    mfloat_t normal_eps;
    mfloat_t normal_eps_v;
    mfloat_t seed;
    vec3 emit;
    mfloat_t k0, k1;         // kind-specific knobs
};

struct fx_object {
    struct ryObject *obj;
    struct ryGrid *grid;
    struct ryShader *shader;
    struct fx_data *data;
    struct rySceneNode *node;
};

#define FX_MAX_OBJECTS 460

// a machined casting: a rounded rectangular section swept along its length
struct seg_conf {
    mfloat_t len;
    mfloat_t w0, w1, d0, d1;
    mfloat_t ribs;
    mfloat_t seed;
};

// a rotary joint housing
struct drum_conf {
    mfloat_t r, h;
    mfloat_t bolts;
};

// a plain box, for benches, plinths and the hall
struct box_conf {
    mfloat_t w, h, d;
    mfloat_t e1, e2;
};

// a rolled steel section: I, channel or hollow, swept along a run
struct sect_conf {
    vec3 a, b;
    mfloat_t w, h;
    int kind;                // 0 I-beam, 1 box section, 2 pipe
};

// a lattice girder. The web is cut out of a solid slab by the alpha test rather
// than modelled member by member, which is how one object becomes a truss.
struct truss_conf {
    vec3 a, b;
    mfloat_t h, thick;
    mfloat_t bays;
};

// a pressure vessel: barrel and dished ends off one radius profile
struct vessel_conf {
    mfloat_t len, rad;
    mfloat_t seed;
};

struct tentacle_conf {
    vec3 base;
    vec3 dir, side, up;
    mfloat_t len;
    mfloat_t rad0, rad1;
    mfloat_t curl, amp;
    mfloat_t ribs, suckers;
    mfloat_t phase, writhe;
    mfloat_t seed;
};

struct spark {
    struct rySceneNode *node;
    struct fx_object *obj;
    vec3 vel;
    mfloat_t size, bright, phase;
};

static struct fx_object g_items[FX_MAX_OBJECTS];
static int g_item_count = 0;

static struct rySceneNode *g_scene;

// the chain
static struct rySceneNode *n_yaw, *n_shoulder, *n_elbow, *n_wrist, *n_arc;

static struct seg_conf g_upper, g_fore, g_tool;
static struct drum_conf g_base_drum, g_sh_drum, g_el_drum, g_wr_drum;
#define SECTS 84
#define TRUSSES 10
#define VESSELS 6

static struct box_conf g_bench, g_bench_leg, g_work, g_plinth, g_hall[5];
static struct sect_conf g_sect[SECTS];
static int g_sect_count = 0;
static struct truss_conf g_truss[TRUSSES];
static int g_truss_count = 0;
static struct vessel_conf g_vessel[VESSELS];
static int g_vessel_count = 0;
static struct tentacle_conf g_tent[TENTACLES];
static struct spark g_spark[SPARKS];

static vec3 g_tip;          // the tool tip, in world, this shutter sample
static mfloat_t g_arc = 1;  // how hard the arc is burning

#define UPPER_LEN 1.05f
#define FORE_LEN 0.92f
#define TOOL_LEN 0.30f
#define ARM_X -0.86f
#define ARM_Z -0.28f

// ---- small math ----
static mfloat_t clamp01(mfloat_t x) { return x < 0 ? 0 : (x > 1 ? 1 : x); }
static mfloat_t mixf(mfloat_t a, mfloat_t b, mfloat_t t) { return a + (b - a) * t; }
static mfloat_t fract(mfloat_t x) { return x - floor(x); }

static mfloat_t smooth01(mfloat_t x) {
    x = clamp01(x);
    return x * x * (3.0f - 2.0f * x);
}

// see ORRERY: the rasterizer casts to byte with no clamp, so over 1 wraps.
// With an arc in frame this is not optional.
#define EXPOSURE 0.70f

static void tonemap3(mfloat_t *c) {
    for (int i = 0; i < 3; i += 1) {
        const mfloat_t x = c[i] < 0 ? 0 : c[i] * EXPOSURE;
        c[i] = x / (1 + x);
    }
}

static mfloat_t hash1(mfloat_t n) {
    mfloat_t s = sin(n * 127.1f + 311.7f) * 43758.5453f;
    return s - floor(s);
}

static mfloat_t sstep(mfloat_t e0, mfloat_t e1, mfloat_t x) {
    return smooth01((x - e0) / (e1 - e0));
}

static mfloat_t hash2i(int x, int y) {
    unsigned int h = (unsigned int)x * 374761393u + (unsigned int)y * 668265263u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= h >> 16;

    return (mfloat_t)(h & 0xFFFFFFu) / (mfloat_t)0xFFFFFFu;
}

static mfloat_t hash3(mfloat_t x, mfloat_t y, mfloat_t z) {
    mfloat_t s = sin(x * 127.1f + y * 311.7f + z * 74.7f) * 43758.5453f;
    return s - floor(s);
}

static mfloat_t vnoise3(mfloat_t x, mfloat_t y, mfloat_t z) {
    const mfloat_t fx = floor(x), fy = floor(y), fz = floor(z);
    const mfloat_t tx = smooth01(x - fx), ty = smooth01(y - fy), tz = smooth01(z - fz);

    mfloat_t c[8];
    for (int k = 0; k < 8; k += 1) {
        c[k] = hash3(fx + (k & 1), fy + ((k >> 1) & 1), fz + ((k >> 2) & 1));
    }

    const mfloat_t x00 = mixf(c[0], c[1], tx), x10 = mixf(c[2], c[3], tx);
    const mfloat_t x01 = mixf(c[4], c[5], tx), x11 = mixf(c[6], c[7], tx);

    return mixf(mixf(x00, x10, ty), mixf(x01, x11, ty), tz);
}

static mfloat_t fbm3(mfloat_t x, mfloat_t y, mfloat_t z, int octaves) {
    mfloat_t sum = 0, amp = 0.5f, norm = 0;

    for (int i = 0; i < octaves; i += 1) {
        sum += vnoise3(x, y, z) * amp;
        norm += amp;
        amp *= 0.5f;
        x *= 2.02f; y *= 2.03f; z *= 1.99f;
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

// ---- geometry ----
// A casting: rectangular in section with the corners knocked off, tapering,
// with cast ribs down the flanks. Walked as a perimeter so the corners stay
// corners -- swept as a tube it would read as plumbing, not as a machine.
static void segEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct seg_conf *c = (struct seg_conf *)user_data;

    const mfloat_t w = mixf(c->w0, c->w1, nv);
    const mfloat_t d = mixf(c->d0, c->d1, nv);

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

    // knock the corners off
    const mfloat_t corner = 1 - 0.16f * smooth01((fabs(ux) + fabs(uz) - 1.55f) * 6.0f);

    // cast ribs across the length, with the web scalloped away between them
    const mfloat_t rib = 1 + 0.055f * smooth01(cos(nv * (mfloat_t)M_PI * 2 * c->ribs) * 3.0f);
    const mfloat_t scal = 1 - 0.075f * (1 - fabs(ux)) * smooth01(sin(nv * (mfloat_t)M_PI * 2 * c->ribs) * 2.0f);

    // and both ends swell into their bearing bosses
    const mfloat_t boss = 1 + 0.22f * (smooth01((0.09f - nv) * 14.0f) + smooth01((nv - 0.91f) * 14.0f));

    p[0] = ux * w * corner * rib * scal * boss;
    p[1] = nv * c->len;
    p[2] = uz * d * corner * rib * scal * boss;
    p[3] = 1;
}

// a joint housing: a drum on its side, bolt circle on each face
static void drumEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct drum_conf *c = (struct drum_conf *)user_data;

    const mfloat_t a = nu * (mfloat_t)M_PI * 2;
    mfloat_t r, x;

    if (nv < 0.30f) {
        const mfloat_t k = nv / 0.30f;
        r = c->r * k;
        x = -c->h;

        const mfloat_t band = 1 - smooth01(fabs(k - 0.72f) / 0.10f);
        const mfloat_t ba = 0.5f + 0.5f * cos(a * c->bolts);
        x += 0.030f * band * smooth01((ba - 0.70f) * 5.0f);
    } else if (nv < 0.70f) {
        const mfloat_t k = (nv - 0.30f) / 0.40f;
        r = c->r;
        x = -c->h + 2 * c->h * k;

        r -= 0.055f * c->r * smooth01(1 - fabs(k - 0.5f) / 0.10f);
        r *= 1 + 0.010f * sin(a * 90.0f);
    } else {
        const mfloat_t k = 1 - (nv - 0.70f) / 0.30f;
        r = c->r * k;
        x = c->h;

        const mfloat_t band = 1 - smooth01(fabs(k - 0.72f) / 0.10f);
        const mfloat_t ba = 0.5f + 0.5f * cos(a * c->bolts);
        x -= 0.030f * band * smooth01((ba - 0.70f) * 5.0f);
    }

    p[0] = x;
    p[1] = sin(a) * r;
    p[2] = cos(a) * r;
    p[3] = 1;
}

static void boxEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct box_conf *c = (struct box_conf *)user_data;

    vec4 s;
    ry_superellipsoidPoint(s, nu, nv, c->e1, c->e2);

    p[0] = s[0] * c->w;
    p[1] = s[1] * c->h;
    p[2] = s[2] * c->d;
    p[3] = 1;
}

static void floorEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    p[0] = (nu * 2 - 1) * 14.0f;
    p[1] = 0;
    p[2] = (nv * 2 - 1) * 14.0f;
    p[3] = 1;
}

// ---- conduit ----
static void tentaclePath(struct tentacle_conf *c, mfloat_t v, mfloat_t *pos) {
    const mfloat_t s = v * c->len;
    const mfloat_t a = c->curl * v * (mfloat_t)M_PI * 2 + c->phase + g_t * c->writhe;
    const mfloat_t amp = c->amp * v * v;

    const mfloat_t w = 0.42f * c->amp * sin(v * 3.4f + c->seed + g_t * c->writhe * 0.55f);
    const mfloat_t w2 = 0.28f * c->amp * cos(v * 5.1f - c->seed * 1.7f + g_t * c->writhe * 0.8f);

    for (int i = 0; i < 3; i += 1) {
        pos[i] = c->base[i] + c->dir[i] * s
               + c->side[i] * (cos(a) * amp + w)
               + c->up[i] * (sin(a) * amp + w2);
    }
}

static void tentacleEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct tentacle_conf *c = (struct tentacle_conf *)user_data;

    vec3 pos, p1;
    tentaclePath(c, nv, pos);
    tentaclePath(c, nv + 0.0035f, p1);

    vec3 tang;
    glm_vec3_sub(p1, pos, tang);
    glm_vec3_normalize(tang);

    vec3 ref = { 0.31f, 0.90f, 0.30f };
    if (fabs(glm_vec3_dot(tang, ref)) > 0.94f) {
        glm_vec3_copy((vec3){ 0.92f, 0.10f, 0.38f }, ref);
    }

    vec3 sv, nv2;
    glm_vec3_cross(ref, tang, sv);
    glm_vec3_normalize(sv);
    glm_vec3_cross(tang, sv, nv2);

    const mfloat_t a = nu * (mfloat_t)M_PI * 2;
    const mfloat_t ca = cos(a), sa = sin(a);

    mfloat_t r = mixf(c->rad0, c->rad1, nv) * (1 - 0.32f * nv * nv * nv * nv);
    r *= 1 + 0.070f * sin(nv * c->ribs) + 0.022f * sin(nv * c->ribs * 2.7f);

    const mfloat_t ventral = clamp01(-ca);
    const mfloat_t su = fract((nu * 5.0f) + 0.5f) - 0.5f;
    const mfloat_t sw = fract(nv * c->suckers) - 0.5f;
    const mfloat_t dd = sqrt(su * su + sw * sw * 1.7f);

    r -= 0.24f * r * ventral * smooth01((0.26f - dd) * 8.0f);

    p[0] = pos[0] + (ca * sv[0] + sa * nv2[0]) * r;
    p[1] = pos[1] + (ca * sv[1] + sa * nv2[1]) * r;
    p[2] = pos[2] + (ca * sv[2] + sa * nv2[2]) * r;
    p[3] = 1;
}

// A rolled section swept along a run. u walks the profile, v the length. One
// function covers the columns, the rails, the handrails and the pipe runs --
// the difference between a stanchion and a duct is two numbers and a flag.
static void sectEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct sect_conf *c = (struct sect_conf *)user_data;

    vec3 axis;
    glm_vec3_sub(c->b, c->a, axis);
    glm_vec3_normalize(axis);

    vec3 side, up;
    glm_vec3_cross(axis, (vec3){ 0, 1, 0 }, side);
    if (glm_vec3_norm2(side) < 1e-8f) {
        glm_vec3_cross(axis, (vec3){ 1, 0, 0 }, side);
    }
    glm_vec3_normalize(side);
    glm_vec3_cross(side, axis, up);

    mfloat_t px, py;

    if (c->kind == 2) {
        const mfloat_t a = nu * (mfloat_t)M_PI * 2;
        px = cos(a) * c->w;
        py = sin(a) * c->w;
    } else if (c->kind == 1) {
        // a square hollow section, corners eased
        const mfloat_t a = nu * (mfloat_t)M_PI * 2;
        const mfloat_t ca = cos(a), sa = sin(a);
        const mfloat_t r = 1.0f / pow(pow(fabs(ca), 6.0f) + pow(fabs(sa), 6.0f), 1.0f / 6.0f);
        px = ca * r * c->w;
        py = sa * r * c->h;
    } else {
        // an I: two flanges and the web between them, walked as one outline
        const mfloat_t t = nu * 8;
        const int seg = (int)t;
        const mfloat_t f = t - (mfloat_t)seg;
        const mfloat_t wf = c->w, hf = c->h, tw = c->w * 0.22f;

        switch (seg & 7) {
            case 0: px = -wf + 2 * wf * f;      py = -hf;                     break;
            case 1: px = wf;                    py = -hf + hf * 0.30f * f;    break;
            case 2: px = wf - (wf - tw) * f;    py = -hf * 0.70f;             break;
            case 3: px = tw;                    py = -hf * 0.70f + hf * 1.40f * f; break;
            case 4: px = tw + (wf - tw) * f;    py = hf * 0.70f;              break;
            case 5: px = wf;                    py = hf * 0.70f + hf * 0.30f * f; break;
            case 6: px = wf - 2 * wf * f;       py = hf;                      break;
            default: {
                // back down the far side, mirrored
                const mfloat_t g = 1 - f;
                px = -wf; py = -hf + 2 * hf * g;
            } break;
        }
    }

    vec3 pos;
    for (int i = 0; i < 3; i += 1) {
        pos[i] = c->a[i] + (c->b[i] - c->a[i]) * nv + side[i] * px + up[i] * py;
    }

    p[0] = pos[0]; p[1] = pos[1]; p[2] = pos[2];
    p[3] = 1;
}

// The lattice girder. Geometrically it is a slab; the truss is cut into it in
// the shader, which is the cheapest honest way to get a roof full of steelwork
// -- forty members per girder, ten girders, and it costs ten objects.
static void trussEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct truss_conf *c = (struct truss_conf *)user_data;

    vec3 axis;
    glm_vec3_sub(c->b, c->a, axis);
    glm_vec3_normalize(axis);

    vec3 side;
    glm_vec3_cross(axis, (vec3){ 0, 1, 0 }, side);
    if (glm_vec3_norm2(side) < 1e-8f) {
        glm_vec3_cross(axis, (vec3){ 1, 0, 0 }, side);
    }
    glm_vec3_normalize(side);

    // v runs the length, u wraps the rectangular section
    mfloat_t across, upn;
    if (nu < 0.25f)      { across = -1;                    upn = nu * 4;              }
    else if (nu < 0.50f) { across = -1 + (nu - 0.25f) * 8; upn = 1;                   }
    else if (nu < 0.75f) { across = 1;                     upn = 1 - (nu - 0.5f) * 4; }
    else                 { across = 1 - (nu - 0.75f) * 8;  upn = 0;                   }

    across = across < -1 ? -1 : (across > 1 ? 1 : across);

    vec3 pos;
    for (int i = 0; i < 3; i += 1) {
        pos[i] = c->a[i] + (c->b[i] - c->a[i]) * nv + side[i] * across * c->thick;
    }

    p[0] = pos[0];
    p[1] = pos[1] + upn * c->h;
    p[2] = pos[2];
    p[3] = 1;
}

// a vessel: barrel with dished ends, out of one profile
static void vesselEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct vessel_conf *c = (struct vessel_conf *)user_data;

    const mfloat_t t = nv;
    mfloat_t r, y;

    if (t < 0.14f) {
        const mfloat_t s = t / 0.14f;
        r = c->rad * sin(s * (mfloat_t)M_PI * 0.5f);
        y = c->rad * 0.42f * (1 - cos(s * (mfloat_t)M_PI * 0.5f));
    } else if (t < 0.86f) {
        r = c->rad;
        y = c->rad * 0.42f + (t - 0.14f) / 0.72f * c->len;
    } else {
        const mfloat_t s = (t - 0.86f) / 0.14f;
        r = c->rad * cos(s * (mfloat_t)M_PI * 0.5f);
        y = c->rad * 0.42f + c->len + c->rad * 0.42f * sin(s * (mfloat_t)M_PI * 0.5f);
    }

    const mfloat_t a = nu * (mfloat_t)M_PI * 2;

    // the strakes and the ring stiffeners
    r *= 1 + 0.010f * sin(y * 9.0f + c->seed);

    p[0] = cos(a) * r;
    p[1] = y;
    p[2] = sin(a) * r;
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

// ---- shading ----
static void shadeSurface(mfloat_t *out, struct fx_data *data, mfloat_t *wp, mfloat_t *n,
    struct ryCamera *camera) {
    vec3 viewDir;
    glm_vec3_sub(camera->position, wp, viewDir);
    glm_vec3_normalize(viewDir);

    // Ambient with a direction to it. A single grey ambient term is most of why
    // an interior comes out looking like undercoat: everything unlit converges
    // on the same neutral. Cold off the roof, warm off the floor, and the two
    // never meet in the middle.
    const mfloat_t sky = clamp01(0.5f + 0.5f * n[1]);
    const mfloat_t gnd = 1 - sky;
    vec3 acc = {
        0.013f * sky + 0.030f * gnd,
        0.016f * sky + 0.021f * gnd,
        0.029f * sky + 0.012f * gnd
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
            att /= glm_vec3_norm2(lightDir) + 0.06f;
            glm_vec3_normalize(lightDir);
        }

        const mfloat_t lam = clamp01(glm_vec3_dot(lightDir, n));
        if (lam <= 0) {
            continue;
        }

        const mfloat_t df = lam * att * (1 - data->metal * 0.72f);
        acc[0] += l->color[0] * df; acc[1] += l->color[1] * df; acc[2] += l->color[2] * df;

        if (data->spec > 0) {
            vec3 halfDir;
            glm_vec3_add(lightDir, viewDir, halfDir);
            glm_vec3_normalize(halfDir);

            const mfloat_t sp = pow(clamp01(glm_vec3_dot(halfDir, n)), data->gloss) * data->spec * att;
            add[0] += l->color[0] * sp * mixf(1, data->albedo[0], data->metal);
            add[1] += l->color[1] * sp * mixf(1, data->albedo[1], data->metal);
            add[2] += l->color[2] * sp * mixf(1, data->albedo[2], data->metal);
        }
    }

    const mfloat_t ndv = clamp01(glm_vec3_dot(n, viewDir));
    const mfloat_t fres = pow(1 - ndv, 5.0f) * 0.16f;

    for (int i = 0; i < 3; i += 1) {
        out[i] = out[i] * acc[i] + add[i] + mixf(data->albedo[i], 0.42f, 0.5f) * fres;
    }
}

static void applyHaze(mfloat_t *color, mfloat_t dist) {
    const mfloat_t f = 1 - exp(-dist / HAZE_DIST);
    const vec3 air = { 0.070f, 0.062f, 0.062f };

    for (int i = 0; i < 3; i += 1) {
        color[i] = mixf(color[i], air[i], f * 0.95f);
    }
}

static void cogitoShader(mfloat_t *rgba, struct ryShader *shader, struct ryCamera *camera,
    struct ryShaderParams *params) {
    struct fx_data *data = (struct fx_data *)shader->user_data;

    const mfloat_t u = params->uv[0], v = params->uv[1];

    mfloat_t alpha = shader->transparent ? data->alpha : 1;
    vec4 base = { data->albedo[0], data->albedo[1], data->albedo[2], 1 };

    if (data->kind == KIND_ARC || data->kind == KIND_SPARK) {
        const mfloat_t dx = (u - 0.5f) * 2, dy = (v - 0.5f) * 2;
        const mfloat_t r = clamp01(1 - sqrt(dx * dx + dy * dy));

        if (data->kind == KIND_ARC) {
            const mfloat_t core = pow(r, 2.6f);
            vec3 c = { mixf(1.10f, 7.00f, core), mixf(1.55f, 7.40f, core), mixf(2.60f, 7.60f, core) };
            tonemap3(c);

            alpha *= (core * 0.9f + 0.1f * r * r) * g_arc;
            rgba[0] = c[0] * alpha; rgba[1] = c[1] * alpha; rgba[2] = c[2] * alpha;
        } else {
            // a spark cools as it flies; data->seed carries how far through its
            // life this one is at this shutter sample
            const mfloat_t age = clamp01(data->seed);
            vec3 c = { 4.20f, mixf(2.60f, 1.10f, age), mixf(1.30f, 0.18f, age) };
            tonemap3(c);

            alpha *= pow(r, 2.0f) * (1 - age * 0.65f);
            rgba[0] = c[0] * alpha; rgba[1] = c[1] * alpha; rgba[2] = c[2] * alpha;
        }

        rgba[3] = alpha;
        return;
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

    if (data->kind == KIND_FLOOR) {
        // plate, seamed and bolted, worn where the traffic goes
        const mfloat_t px = p0[0], pz = p0[2];
        const mfloat_t gx = fabs(fract(px / 2.4f) - 0.5f);
        const mfloat_t gz = fabs(fract(pz / 2.4f) - 0.5f);
        const mfloat_t seam = smooth01((0.475f - (gx < gz ? gx : gz)) * 90.0f);

        const mfloat_t grime = fbm3(px * 0.55f, 0.0f, pz * 0.55f, 4);
        const mfloat_t wear = smooth01(1 - sqrt(px * px + pz * pz) / 5.5f);

        const vec3 c = { mixf(0.052f, 0.098f, grime), mixf(0.046f, 0.082f, grime), mixf(0.040f, 0.066f, grime) };
        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(c[i], c[i] * 0.35f, seam) * (1 + 0.55f * wear);
        }
    } else if (data->kind == KIND_CASTING) {
        struct seg_conf *c = (struct seg_conf *)data->eval_user_data;

        // machine paint, chipped back to metal along the edges
        const mfloat_t chip = smooth01(fbm3(p0[0] * 22.0f + c->seed, p0[1] * 22.0f, p0[2] * 22.0f, 3) * 2.6f - 1.55f);
        const mfloat_t grime = fbm3(p0[0] * 5.0f, p0[1] * 5.0f, p0[2] * 5.0f, 3);

        const vec3 metal = { 0.155f, 0.150f, 0.145f };
        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(base[i] * (0.72f + 0.46f * grime), metal[i], chip);
        }
    } else if (data->kind == KIND_DRUM) {
        const mfloat_t turn = 0.80f + 0.34f * fbm3(p0[0] * 60.0f, p0[1] * 8.0f, p0[2] * 60.0f, 2);
        base[0] *= turn; base[1] *= turn; base[2] *= turn;
    } else if (data->kind == KIND_BENCH) {
        // ground-in swarf, scorch marks, and the bright scratches a bench picks
        // up from everything that has ever been dragged across it
        const mfloat_t scuff = fbm3(p0[0] * 9.0f, p0[1] * 9.0f, p0[2] * 9.0f, 4);
        const mfloat_t burn = smooth01(fbm3(p0[0] * 2.4f + 11.0f, 0.0f, p0[2] * 2.4f, 3) * 2.6f - 1.35f);
        const mfloat_t scratch = smooth01(fbm3(p0[0] * 70.0f, p0[1] * 3.0f, p0[2] * 5.0f, 2) * 3.2f - 2.0f);

        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(base[i] * (0.55f + 0.85f * scuff), 0.014f, burn);
            base[i] += scratch * 0.075f;
        }
    } else if (data->kind == KIND_WORK) {
        // the part: bright metal, and glowing where the arc has been sitting
        const mfloat_t heat = clamp01(1 - glm_vec3_distance(wp, g_tip) / 0.135f);
        const mfloat_t grain = 0.72f + 0.5f * fbm3(p0[0] * 34.0f, p0[1] * 34.0f, p0[2] * 34.0f, 3);

        base[0] = 0.185f * grain; base[1] = 0.190f * grain; base[2] = 0.200f * grain;

        shadeSurface(base, data, wp, n, camera);

        const mfloat_t h = pow(heat, 2.2f) * g_arc;
        base[0] += 4.60f * h;
        base[1] += 1.15f * h * h;
        base[2] += 0.20f * h * h * h;

        applyHaze(base, dist);
        tonemap3(base);

        rgba[0] = base[0] * alpha; rgba[1] = base[1] * alpha;
        rgba[2] = base[2] * alpha; rgba[3] = alpha;
        return;
    } else if (data->kind == KIND_HALL) {
        const mfloat_t grime = fbm3(p0[0] * 1.6f, p0[1] * 1.6f, p0[2] * 1.6f, 3);
        for (int i = 0; i < 3; i += 1) {
            base[i] = base[i] * (0.55f + 0.75f * grime);
        }
    } else if (data->kind == KIND_GIRDER) {
        struct truss_conf *c = (struct truss_conf *)data->eval_user_data;

        // THE TRUSS.
        //
        // The object is a slab; the lattice is cut out of it here. Keep the top
        // and bottom chords, keep a vertical at every panel point, keep the
        // diagonal running between them, and discard everything else. Forty
        // members a girder for the price of one surface, and the alpha test
        // does not care that the shape it is cutting happens to be structural.
        const mfloat_t t = fract(v * c->bays);
        const mfloat_t y = fract((p0[1] - data->k1) / c->h);

        const mfloat_t chord = sstep(0.13f, 0.05f, y) + sstep(0.87f, 0.95f, y);
        const mfloat_t post = sstep(0.10f, 0.04f, fabs(t - 0.5f)) + sstep(0.10f, 0.04f, t);

        // the diagonal, which alternates direction panel to panel
        const int bay = (int)(v * c->bays);
        const mfloat_t rise = (bay & 1) ? y : (1 - y);
        const mfloat_t diag = sstep(0.115f, 0.055f, fabs(fract(t * 2.0f) - rise) * 0.5f);

        const mfloat_t keep = clamp01(chord + post + diag);

        if (keep < 0.5f) {
            rgba[0] = rgba[1] = rgba[2] = rgba[3] = 0;
            return;
        }

        const mfloat_t rust = fbm3(p0[0] * 2.4f + data->seed, p0[1] * 2.4f, p0[2] * 2.4f, 3);

        base[0] = 0.088f * (0.72f + 0.55f * rust);
        base[1] = 0.092f * (0.72f + 0.55f * rust);
        base[2] = 0.104f * (0.72f + 0.55f * rust);
    } else if (data->kind == KIND_STEEL || data->kind == KIND_PIPE) {
        // painted steel: the works grey, chipped back to primer on the edges
        const mfloat_t wear = fbm3(p0[0] * 5.0f + data->seed, p0[1] * 5.0f, p0[2] * 5.0f, 4);
        const mfloat_t chip = smooth01((wear - 0.66f) * 6.0f);

        vec3 paint = { 0.105f, 0.118f, 0.126f };
        if (data->kind == KIND_PIPE) {
            // pipe runs are coded, which is what makes a plant room legible
            const mfloat_t code = data->k0;
            paint[0] = mixf(0.135f, 0.055f, code);
            paint[1] = mixf(0.098f, 0.115f, code);
            paint[2] = mixf(0.062f, 0.135f, code);
        }

        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(paint[i] * (0.78f + 0.48f * wear), 0.078f, chip * 0.6f);
        }

        // and the flanges, every so often along a run
        if (data->kind == KIND_PIPE) {
            const mfloat_t fl = fract(v * data->k1);
            const mfloat_t ring = sstep(0.030f, 0.010f, fabs(fl - 0.5f));
            for (int i = 0; i < 3; i += 1) {
                base[i] = mixf(base[i], 0.145f, ring);
            }
        }
    } else if (data->kind == KIND_VESSEL) {
        const mfloat_t wear = fbm3(u * 9.0f + data->seed, p0[1] * 3.0f, 0.0f, 4);
        const mfloat_t streak = fbm3(u * 22.0f + data->seed, p0[1] * 0.35f, 0.0f, 2);

        base[0] = 0.148f * (0.74f + 0.46f * wear) * (0.85f + 0.30f * streak);
        base[1] = 0.152f * (0.74f + 0.46f * wear) * (0.85f + 0.30f * streak);
        base[2] = 0.156f * (0.74f + 0.46f * wear) * (0.85f + 0.30f * streak);

        // a band of hazard stripes round the base of each one
        const mfloat_t band = sstep(0.055f, 0.070f, v) * sstep(0.125f, 0.110f, v);
        const mfloat_t bar = fract(u * 26.0f) < 0.5f ? 1.0f : 0.0f;

        base[0] = mixf(base[0], bar ? 0.230f : 0.045f, band);
        base[1] = mixf(base[1], bar ? 0.175f : 0.045f, band);
        base[2] = mixf(base[2], bar ? 0.030f : 0.045f, band);
    } else if (data->kind == KIND_PANEL) {
        // an HMI down the hall: a grid of readouts, mostly one colour
        const mfloat_t gx = fract(u * 6.0f), gy = fract(v * 9.0f);
        const mfloat_t cell = sstep(0.10f, 0.18f, gx) * sstep(0.90f, 0.82f, gx)
                            * sstep(0.16f, 0.28f, gy) * sstep(0.84f, 0.72f, gy);

        const mfloat_t on = hash2i((int)(u * 6.0f), (int)(v * 9.0f) + (int)(data->seed * 7.0f));
        const mfloat_t k = cell * (on < 0.72f ? 1.0f : 0.12f) * (0.55f + 0.45f * on);

        vec3 c = { data->emit[0] * k, data->emit[1] * k, data->emit[2] * k };
        tonemap3(c);

        rgba[0] = c[0]; rgba[1] = c[1]; rgba[2] = c[2]; rgba[3] = 1;
        return;
    } else if (data->kind == KIND_LAMP) {
        const mfloat_t across = 1 - fabs(u - 0.5f) * 2;
        const mfloat_t along = sstep(0.0f, 0.08f, v) * sstep(1.0f, 0.92f, v);

        vec3 c = { data->emit[0], data->emit[1], data->emit[2] };
        tonemap3(c);

        alpha = data->alpha * pow(clamp01(across), 1.7f) * along;
        rgba[0] = c[0] * alpha; rgba[1] = c[1] * alpha;
        rgba[2] = c[2] * alpha; rgba[3] = alpha;
        return;
    } else if (data->kind == KIND_TENTACLE) {
        struct tentacle_conf *c = (struct tentacle_conf *)data->eval_user_data;

        const mfloat_t a = u * (mfloat_t)M_PI * 2;
        const mfloat_t ventral = clamp01(-cos(a));
        const mfloat_t mott = fbm3(p0[0] * 2.6f + c->seed, p0[1] * 2.6f, p0[2] * 2.6f, 3);

        const vec3 hide = { 0.048f, 0.041f, 0.046f };
        const vec3 pale = { 0.105f, 0.092f, 0.084f };

        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(hide[i], pale[i], mott * 0.75f + ventral * 0.45f);
        }

        const mfloat_t rib = 0.86f + 0.26f * sin(v * c->ribs);
        base[0] *= rib; base[1] *= rib; base[2] *= rib;

        shadeSurface(base, data, wp, n, camera);

        // wet sheen at the grazing angles
        const mfloat_t g = pow(1 - clamp01(glm_vec3_dot(n, toEye)), 3.4f);
        base[0] += g * 0.12f; base[1] += g * 0.16f; base[2] += g * 0.22f;

        applyHaze(base, dist);
        tonemap3(base);

        rgba[0] = base[0] * alpha; rgba[1] = base[1] * alpha;
        rgba[2] = base[2] * alpha; rgba[3] = alpha;
        return;
    }

    shadeSurface(base, data, wp, n, camera);
    applyHaze(base, dist);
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
    it->data->gloss = 90;
    it->data->spec = 0.35f;
    it->data->metal = 0.30f;
    it->data->normal_eps = 0.0012f;
    it->data->normal_eps_v = 0.0012f;
    it->data->seed = hash1((mfloat_t)g_item_count * 3.3f) * 30.0f;
    glm_vec3_copy((vec3){ 1, 1, 1 }, it->data->emit);
    glm_vec3_copy((vec3){ 0.35f, 0.35f, 0.36f }, it->data->albedo);
    glm_mat4_identity(it->data->model);

    it->shader = ry_newShader(cogitoShader);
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

static void buildArm(void) {
    // Base -> yaw -> shoulder -> elbow -> wrist -> tool, each parented to the
    // one before it. A joint angle up the chain moves everything under it, and
    // the blur that falls out of the accumulation is cumulative down the arm.
    struct rySceneNode *base = ry_newSceneNode();
    ry_addSceneNode(g_scene, base);

    glm_mat4_identity(base->transform);
    glm_translate(base->transform, (vec3){ ARM_X, 0, ARM_Z });

    g_plinth.w = 0.42f; g_plinth.h = 0.16f; g_plinth.d = 0.42f;
    g_plinth.e1 = 0.20f; g_plinth.e2 = 0.22f;

    struct fx_object *pl = addObject(base, boxEval, &g_plinth, KIND_CASTING, NORMAL, 0, 1,
        shade_rate, 200, (vec3){ 0, 0.16f, 0 }, (vec3){ 1, 1, 1 }, NULL);
    glm_vec3_copy((vec3){ 0.115f, 0.118f, 0.125f }, pl->data->albedo);
    pl->data->normal_eps = 0.006f;
    pl->data->normal_eps_v = 0.006f;

    n_yaw = ry_newSceneNode();
    ry_addSceneNode(base, n_yaw);

    g_base_drum.r = 0.235f; g_base_drum.h = 0.155f; g_base_drum.bolts = 12;

    struct fx_object *bd = addObject(n_yaw, drumEval, &g_base_drum, KIND_DRUM, NORMAL, 0, 1,
        shade_rate, 240, (vec3){ 0, 0.40f, 0 }, (vec3){ 1, 1, 1 }, (vec3){ 0, 0, 90.0f });
    glm_vec3_copy((vec3){ 0.145f, 0.148f, 0.152f }, bd->data->albedo);
    bd->data->metal = 0.85f;
    bd->data->gloss = 150;

    n_shoulder = ry_newSceneNode();
    ry_addSceneNode(n_yaw, n_shoulder);

    g_sh_drum.r = 0.175f; g_sh_drum.h = 0.135f; g_sh_drum.bolts = 10;
    struct fx_object *sd = addObject(n_shoulder, drumEval, &g_sh_drum, KIND_DRUM, NORMAL, 0, 1,
        shade_rate, 220, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
    glm_vec3_copy((vec3){ 0.145f, 0.148f, 0.152f }, sd->data->albedo);
    sd->data->metal = 0.85f;
    sd->data->gloss = 150;

    g_upper.len = UPPER_LEN;
    g_upper.w0 = 0.118f; g_upper.w1 = 0.088f;
    g_upper.d0 = 0.095f; g_upper.d1 = 0.072f;
    g_upper.ribs = 5;
    g_upper.seed = 3.1f;

    struct fx_object *ua = addObject(n_shoulder, segEval, &g_upper, KIND_CASTING, NORMAL, 0, 1,
        shade_rate, 300, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
    glm_vec3_copy((vec3){ 0.290f, 0.150f, 0.022f }, ua->data->albedo);   // machine orange
    ua->data->normal_eps = 0.0009f;
    ua->data->normal_eps_v = 0.0016f;

    n_elbow = ry_newSceneNode();
    ry_addSceneNode(n_shoulder, n_elbow);

    g_el_drum.r = 0.135f; g_el_drum.h = 0.115f; g_el_drum.bolts = 8;
    struct fx_object *ed = addObject(n_elbow, drumEval, &g_el_drum, KIND_DRUM, NORMAL, 0, 1,
        shade_rate, 200, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
    glm_vec3_copy((vec3){ 0.145f, 0.148f, 0.152f }, ed->data->albedo);
    ed->data->metal = 0.85f;
    ed->data->gloss = 150;

    g_fore.len = FORE_LEN;
    g_fore.w0 = 0.086f; g_fore.w1 = 0.058f;
    g_fore.d0 = 0.072f; g_fore.d1 = 0.048f;
    g_fore.ribs = 6;
    g_fore.seed = 7.7f;

    struct fx_object *fa = addObject(n_elbow, segEval, &g_fore, KIND_CASTING, NORMAL, 0, 1,
        shade_rate, 280, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
    glm_vec3_copy((vec3){ 0.290f, 0.150f, 0.022f }, fa->data->albedo);
    fa->data->normal_eps = 0.0009f;
    fa->data->normal_eps_v = 0.0016f;

    n_wrist = ry_newSceneNode();
    ry_addSceneNode(n_elbow, n_wrist);

    g_wr_drum.r = 0.078f; g_wr_drum.h = 0.070f; g_wr_drum.bolts = 6;
    struct fx_object *wd = addObject(n_wrist, drumEval, &g_wr_drum, KIND_DRUM, NORMAL, 0, 1,
        shade_rate, 170, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
    glm_vec3_copy((vec3){ 0.145f, 0.148f, 0.152f }, wd->data->albedo);
    wd->data->metal = 0.85f;

    g_tool.len = TOOL_LEN;
    g_tool.w0 = 0.048f; g_tool.w1 = 0.016f;
    g_tool.d0 = 0.044f; g_tool.d1 = 0.014f;
    g_tool.ribs = 3;
    g_tool.seed = 13.3f;

    struct fx_object *tl = addObject(n_wrist, segEval, &g_tool, KIND_CASTING, NORMAL, 0, 1,
        shade_rate, 180, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
    glm_vec3_copy((vec3){ 0.085f, 0.086f, 0.092f }, tl->data->albedo);
    tl->data->metal = 0.70f;
    tl->data->normal_eps = 0.0012f;
    tl->data->normal_eps_v = 0.0020f;

    // the arc rides the tool tip
    n_arc = ry_newSceneNode();
    ry_addSceneNode(n_wrist, n_arc);

    struct fx_object *arc = addObject(n_arc, billboardEval, NULL, KIND_ARC, ADDITIVE, 1, 1.0f,
        0, 8, (vec3){ 0, 0, 0 }, (vec3){ 0.11f, 0.11f, 0.11f }, NULL);
    arc->grid->step_u = 1.0f / 6.0f;
    arc->grid->step_v = 1.0f / 6.0f;
    arc->shader->shading = SMOOTH;
    arc->shader->alpha_test = 0.004f;
}

static void buildCell(void) {
    struct fx_object *fl = addObject(g_scene, floorEval, NULL, KIND_FLOOR, NORMAL, 0, 1,
        shade_rate, 420, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
    fl->data->metal = 0.25f;
    fl->data->spec = 0.28f;
    fl->data->gloss = 60;
    fl->data->normal_eps = 0.0008f;
    fl->data->normal_eps_v = 0.0008f;

    g_bench.w = 0.95f; g_bench.h = 0.045f; g_bench.d = 0.62f;
    g_bench.e1 = 0.12f; g_bench.e2 = 0.14f;

    struct fx_object *bt = addObject(g_scene, boxEval, &g_bench, KIND_BENCH, NORMAL, 0, 1,
        shade_rate, 280, (vec3){ 0.62f, 0.92f, 0.10f }, (vec3){ 1, 1, 1 }, NULL);
    glm_vec3_copy((vec3){ 0.062f, 0.055f, 0.048f }, bt->data->albedo);
    bt->data->metal = 0.55f;
    bt->data->gloss = 70;
    bt->data->normal_eps = 0.004f;
    bt->data->normal_eps_v = 0.004f;

    g_bench_leg.w = 0.055f; g_bench_leg.h = 0.46f; g_bench_leg.d = 0.055f;
    g_bench_leg.e1 = 0.18f; g_bench_leg.e2 = 0.18f;

    for (int i = 0; i < 4; i += 1) {
        const mfloat_t sx = (i & 1) ? 1.0f : -1.0f;
        const mfloat_t sz = (i & 2) ? 1.0f : -1.0f;

        struct fx_object *lg = addObject(g_scene, boxEval, &g_bench_leg, KIND_BENCH, NORMAL, 0, 1,
            shade_rate, 140,
            (vec3){ 0.62f + sx * 0.82f, 0.46f, 0.10f + sz * 0.50f }, (vec3){ 1, 1, 1 }, NULL);
        glm_vec3_copy((vec3){ 0.098f, 0.084f, 0.070f }, lg->data->albedo);
        lg->data->normal_eps = 0.008f;
        lg->data->normal_eps_v = 0.008f;
    }

    g_work.w = 0.185f; g_work.h = 0.095f; g_work.d = 0.145f;
    g_work.e1 = 0.30f; g_work.e2 = 0.28f;

    struct fx_object *wk = addObject(g_scene, boxEval, &g_work, KIND_WORK, NORMAL, 0, 1,
        shade_rate, 260, (vec3){ 0.50f, 1.06f, 0.06f }, (vec3){ 1, 1, 1 }, (vec3){ 0, 18.0f, 0 });
    wk->data->metal = 0.80f;
    wk->data->gloss = 130;
    wk->data->normal_eps = 0.005f;
    wk->data->normal_eps_v = 0.005f;

    // the hall: a few masses receding, and a back wall, mostly lost in haze
    const mfloat_t hx[5] = { -4.2f, 3.9f, -2.6f, 5.2f, 0.0f };
    const mfloat_t hz[5] = { -5.5f, -6.8f, -9.5f, -11.0f, -15.5f };
    const mfloat_t hw[5] = { 1.10f, 0.95f, 1.35f, 1.15f, 13.0f };
    const mfloat_t hh[5] = { 1.35f, 1.05f, 1.75f, 1.45f, 4.20f };
    const mfloat_t hd[5] = { 0.70f, 0.80f, 0.95f, 0.75f, 0.40f };

    // only the gable wall survives from the old backdrop; the rest of the hall
    // is built properly in buildHall
    (void)hx; (void)hz; (void)hw; (void)hh; (void)hd;

    g_hall[4].w = 13.0f; g_hall[4].h = 4.20f; g_hall[4].d = 0.40f;
    g_hall[4].e1 = 0.16f; g_hall[4].e2 = 0.16f;

    struct fx_object *o = addObject(g_scene, boxEval, &g_hall[4], KIND_HALL, NORMAL, 0, 1,
        shade_rate * 1.6f, 120, (vec3){ 0.0f, 4.20f, -25.5f }, (vec3){ 1, 1, 1 }, NULL);
    glm_vec3_copy((vec3){ 0.082f, 0.096f, 0.128f }, o->data->albedo);
    o->data->spec = 0.10f;
    o->data->normal_eps = 0.010f;
    o->data->normal_eps_v = 0.010f;
}

// ============================================================================
// The hall.
//
// This used to be five boxes receding into the haze, which is a backdrop rather
// than a place. A factory is legible because of its structure: you read the bay
// spacing off the stanchions, the span off the roof trusses, and the scale of
// everything else off the crane. So it is built the way one is built -- a
// portal frame every four and a half metres, trusses across, a crane on rails,
// services hung off the steel, and plant standing against the gable.
//
// Almost none of it is expensive. The trusses are slabs with the lattice cut
// out of them by the alpha test; the stanchions, rails, handrails and pipe runs
// are all one swept-section function with different numbers.
// ============================================================================
static struct sect_conf *addSect(mfloat_t ax, mfloat_t ay, mfloat_t az,
    mfloat_t bx, mfloat_t by, mfloat_t bz, mfloat_t w, mfloat_t h, int skind,
    int kind, mfloat_t code, mfloat_t flanges, mint_t dice) {
    struct sect_conf *c = &g_sect[g_sect_count++];

    glm_vec3_copy((vec3){ ax, ay, az }, c->a);
    glm_vec3_copy((vec3){ bx, by, bz }, c->b);
    c->w = w; c->h = h; c->kind = skind;

    struct fx_object *o = addObject(g_scene, sectEval, c, kind, NORMAL, 0, 1,
        shade_rate * 1.3f, dice, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
    o->data->spec = 0.16f;
    o->data->metal = 0.55f;
    o->data->gloss = 60;
    o->data->k0 = code;
    o->data->k1 = flanges;
    o->data->normal_eps = 0.004f;
    o->data->normal_eps_v = 0.004f;

    return c;
}

static void buildHall(void) {
    // The lens is a 40 degree looking slightly DOWN at a bench, so it sees a
    // band about four metres tall at the far end of the hall and under three
    // near to. A hall built to real proportions puts all of its best work --
    // trusses, crane, service runs -- above the top of frame, where it does the
    // picture no good at all. So the bay is built low and narrow: what matters
    // is that the structure reads, and it can only read if it is in shot.
    const mfloat_t bay = 4.6f;          // stanchion spacing
    const mfloat_t half = 6.6f;         // half the span
    const mfloat_t eaves = 3.50f;       // underside of the trusses
    const int bays = 5;

    for (int i = 0; i < bays; i += 1) {
        const mfloat_t z = -4.6f - (mfloat_t)i * bay;

        // the stanchions, one either side
        for (int k = 0; k < 2; k += 1) {
            const mfloat_t x = (k ? 1 : -1) * half;

            addSect(x, 0, z, x, eaves, z, 0.20f, 0.26f, 0, KIND_STEEL, 0, 0, 90);

            // the crane rail bracket, and a haunch at the eaves
            addSect(x, 2.55f, z, x - (k ? 1 : -1) * 0.9f, 2.55f, z,
                0.10f, 0.12f, 0, KIND_STEEL, 0, 0, 40);
        }

        // the truss across, and the roof pitch above it
        struct truss_conf *t = &g_truss[g_truss_count++];

        glm_vec3_copy((vec3){ -half, eaves, z }, t->a);
        glm_vec3_copy((vec3){ half, eaves, z }, t->b);
        t->h = 1.15f;
        t->thick = 0.09f;
        t->bays = 14.0f;

        struct fx_object *o = addObject(g_scene, trussEval, t, KIND_GIRDER, NORMAL, 0, 1,
            shade_rate, 420, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
        o->shader->alpha_test = 0.02f;
        o->data->k1 = eaves;
        o->data->spec = 0.14f;
        o->data->metal = 0.5f;
        o->data->normal_eps = 0.003f;
        o->data->normal_eps_v = 0.003f;
    }

    // the crane rails, and the purlins over the trusses
    for (int k = 0; k < 2; k += 1) {
        const mfloat_t x = (k ? 1 : -1) * (half - 0.9f);
        addSect(x, 2.55f, -3.0f, x, 2.55f, -28.0f, 0.09f, 0.10f, 0, KIND_STEEL, 0, 0, 200);
    }

    for (int i = 0; i < 9; i += 1) {
        const mfloat_t x = -half + 0.4f + (mfloat_t)i * (2 * (half - 0.4f) / 8.0f);
        addSect(x, eaves + 0.95f, -3.0f, x, eaves + 0.95f, -28.0f,
            0.055f, 0.075f, 1, KIND_STEEL, 0, 0, 160);
    }

    // ---- the crane ----
    // Everything else in the hall is measured off this: you know how big a
    // building is when you can see what it can lift.
    const mfloat_t cz = -11.5f;

    addSect(-half + 0.9f, 2.86f, cz, half - 0.9f, 2.86f, cz, 0.34f, 0.42f, 1,
        KIND_STEEL, 0, 0, 220);
    addSect(-half + 0.9f, 2.86f, cz + 1.1f, half - 0.9f, 2.86f, cz + 1.1f, 0.34f, 0.42f, 1,
        KIND_STEEL, 0, 0, 220);

    for (int k = 0; k < 2; k += 1) {
        const mfloat_t x = (k ? 1 : -1) * (half - 0.9f);
        addSect(x, 2.62f, cz - 0.5f, x, 2.62f, cz + 1.6f, 0.16f, 0.22f, 1,
            KIND_STEEL, 0, 0, 60);
    }

    // the crab, and the block hanging off it
    g_hall[0].w = 0.62f; g_hall[0].h = 0.34f; g_hall[0].d = 0.80f;
    g_hall[0].e1 = 0.14f; g_hall[0].e2 = 0.14f;

    struct fx_object *crab = addObject(g_scene, boxEval, &g_hall[0], KIND_STEEL, NORMAL, 0, 1,
        shade_rate, 140, (vec3){ -1.8f, 3.28f, cz + 0.55f }, (vec3){ 1, 1, 1 }, NULL);
    crab->data->spec = 0.18f;
    crab->data->metal = 0.6f;

    addSect(-1.95f, 3.02f, cz + 0.55f, -1.95f, 1.50f, cz + 0.55f, 0.022f, 0.022f, 2,
        KIND_STEEL, 0, 0, 60);
    addSect(-1.65f, 3.02f, cz + 0.55f, -1.65f, 1.50f, cz + 0.55f, 0.022f, 0.022f, 2,
        KIND_STEEL, 0, 0, 60);

    g_hall[1].w = 0.30f; g_hall[1].h = 0.26f; g_hall[1].d = 0.22f;
    g_hall[1].e1 = 0.30f; g_hall[1].e2 = 0.30f;

    struct fx_object *hook = addObject(g_scene, boxEval, &g_hall[1], KIND_STEEL, NORMAL, 0, 1,
        shade_rate, 110, (vec3){ -1.80f, 1.32f, cz + 0.55f }, (vec3){ 1, 1, 1 }, NULL);
    glm_vec3_copy((vec3){ 0.170f, 0.115f, 0.030f }, hook->data->albedo);

    // ---- services ----
    // hung off the steel, colour coded, running the length of the hall
    const mfloat_t pipes[6][4] = {
        { -half + 0.55f, 3.18f, 0.115f, 0.00f },
        { -half + 0.55f, 2.94f, 0.085f, 0.35f },
        { -half + 0.55f, 2.72f, 0.062f, 0.75f },
        {  half - 0.55f, 3.18f, 0.135f, 0.15f },
        {  half - 0.55f, 2.88f, 0.075f, 0.90f },
        {  half - 0.90f, 1.92f, 0.190f, 0.55f },
    };

    for (int i = 0; i < 6; i += 1) {
        addSect(pipes[i][0], pipes[i][1], -2.5f, pipes[i][0], pipes[i][1], -28.0f,
            pipes[i][2], pipes[i][2], 2, KIND_PIPE, pipes[i][3], 5.0f, 200);
    }

    // extract ducting, dropping down to a hood over the cell
    addSect(3.4f, eaves + 0.4f, -6.2f, 3.4f, 2.05f, -6.2f, 0.30f, 0.30f, 2,
        KIND_PIPE, 0.25f, 3.0f, 90);
    addSect(3.4f, 2.05f, -6.2f, 1.15f, 2.05f, -3.4f, 0.30f, 0.30f, 2,
        KIND_PIPE, 0.25f, 3.0f, 90);

    // ---- the mezzanine down one side ----
    g_hall[2].w = 1.55f; g_hall[2].h = 0.055f; g_hall[2].d = 9.5f;
    g_hall[2].e1 = 0.08f; g_hall[2].e2 = 0.08f;

    struct fx_object *mz = addObject(g_scene, boxEval, &g_hall[2], KIND_STEEL, NORMAL, 0, 1,
        shade_rate, 160, (vec3){ -half + 1.55f, 1.86f, -13.0f }, (vec3){ 1, 1, 1 }, NULL);
    mz->data->spec = 0.12f;

    for (int k = 0; k < 2; k += 1) {
        const mfloat_t y = 1.92f + (mfloat_t)k * 0.52f;
        addSect(-half + 3.05f, y, -3.5f, -half + 3.05f, y, -22.5f,
            0.028f, 0.028f, 2, KIND_STEEL, 0, 0, 140);
    }

    for (int i = 0; i < 8; i += 1) {
        const mfloat_t z = -4.2f + (mfloat_t)i * -2.4f;
        addSect(-half + 3.05f, 1.86f, z, -half + 3.05f, 2.50f, z,
            0.024f, 0.024f, 2, KIND_STEEL, 0, 0, 40);
    }

    // ---- plant against the gable ----
    for (int i = 0; i < VESSELS; i += 1) {
        struct vessel_conf *c = &g_vessel[g_vessel_count++];
        const mfloat_t f = (mfloat_t)i * 2.7f + 1.0f;

        c->rad = 0.42f + hash1(f * 1.7f) * 0.38f;
        c->len = 1.4f + hash1(f * 3.1f) * 2.2f;
        c->seed = hash1(f * 5.3f) * 20.0f;

        const mfloat_t x = -6.4f + (mfloat_t)i * 2.55f + (hash1(f * 7.1f) - 0.5f) * 0.6f;
        const mfloat_t z = -21.0f - hash1(f * 9.7f) * 3.4f;

        struct fx_object *o = addObject(g_scene, vesselEval, c, KIND_VESSEL, NORMAL, 0, 1,
            shade_rate * 1.4f, 180, (vec3){ x, 0, z }, (vec3){ 1, 1, 1 }, NULL);
        o->data->spec = 0.15f;
        o->data->metal = 0.6f;
        o->data->normal_eps = 0.004f;
        o->data->normal_eps_v = 0.004f;

        // and the pipe running away from the top of each
        addSect(x, c->len + c->rad, z, x, eaves - 0.4f, z,
            0.055f, 0.055f, 2, KIND_PIPE, hash1(f * 11.3f), 4.0f, 60);
    }

    // ---- other cells down the hall, with their consoles lit ----
    for (int i = 0; i < 4; i += 1) {
        const mfloat_t f = (mfloat_t)i * 3.3f + 2.0f;
        const mfloat_t x = (i & 1) ? (2.6f + hash1(f) * 2.2f) : (-3.4f - hash1(f) * 2.4f);
        const mfloat_t z = -8.5f - (mfloat_t)i * 3.6f;

        struct box_conf *b = &g_hall[3];
        b->w = 0.95f; b->h = 0.80f; b->d = 0.72f;
        b->e1 = 0.18f; b->e2 = 0.18f;

        struct fx_object *o = addObject(g_scene, boxEval, b, KIND_HALL, NORMAL, 0, 1,
            shade_rate * 1.5f, 110, (vec3){ x, 0.80f, z }, (vec3){ 1, 1, 1 }, NULL);
        glm_vec3_copy((vec3){ 0.088f, 0.100f, 0.126f }, o->data->albedo);

        // the console: a grid of readouts, which is what carries the depth
        vec3 hue;
        if (i & 1) {
            glm_vec3_copy((vec3){ 0.55f, 2.30f, 2.60f }, hue);
        } else {
            glm_vec3_copy((vec3){ 2.40f, 1.55f, 0.50f }, hue);
        }

        struct fx_object *pn = addObject(g_scene, panelEval, NULL, KIND_PANEL, NORMAL, 0, 1,
            shade_rate, 60, (vec3){ x + (i & 1 ? -0.55f : 0.55f), 1.28f, z + 0.42f },
            (vec3){ 0.30f, 0.22f, 1 }, (vec3){ 0, (i & 1) ? 34.0f : -34.0f, 0 });
        glm_vec3_copy(hue, pn->data->emit);
        pn->data->seed = hash1(f * 13.9f) * 20.0f;
    }

    // ---- and the roof lights ----
    // an additive bar under every truss, which is what puts air in the hall
    for (int i = 0; i < bays * 2; i += 1) {
        const mfloat_t z = -3.4f - (mfloat_t)i * (bay * 0.5f);

        for (int k = 0; k < 3; k += 1) {
            const mfloat_t x = ((mfloat_t)k - 1.0f) * 3.5f;

            struct fx_object *o = addObject(g_scene, panelEval, NULL, KIND_LAMP,
                ADDITIVE, 1, 0.95f, shade_rate, 40,
                (vec3){ x, eaves - 0.24f, z }, (vec3){ 0.13f, 1.05f, 1 },
                (vec3){ 90.0f, 0, 0 });
            glm_vec3_copy((vec3){ 3.10f, 3.25f, 3.70f }, o->data->emit);
            o->shader->alpha_test = 0.004f;

            // and the reflector housing over it, so it is a fitting and not a
            // bar of light hanging in the air
            struct box_conf *b = &g_hall[3];
            (void)b;
        }
    }

    // the pools they throw on the floor, which is what puts the far end of the
    // hall at a distance rather than merely in the dark
    for (int i = 0; i < bays * 2; i += 1) {
        const mfloat_t z = -3.4f - (mfloat_t)i * (bay * 0.5f);

        struct fx_object *o = addObject(g_scene, panelEval, NULL, KIND_LAMP,
            ADDITIVE, 1, 0.075f, shade_rate, 30,
            (vec3){ 0, 0.03f, z }, (vec3){ 4.0f, 1.1f, 1 }, (vec3){ 90.0f, 0, 0 });
        glm_vec3_copy((vec3){ 0.66f, 0.70f, 0.86f }, o->data->emit);
        o->shader->alpha_test = 0.004f;
    }
}

static void buildTentacles(void) {
    vec3 fwd, right, up;
    glm_vec3_sub(cam_look, cam_pos, fwd);
    glm_vec3_normalize(fwd);
    glm_vec3_cross(fwd, (vec3){ 0, 1, 0 }, right);
    glm_vec3_normalize(right);
    glm_vec3_cross(right, fwd, up);

    for (int i = 0; i < TENTACLES; i += 1) {
        struct tentacle_conf *c = &g_tent[i];
        const mfloat_t f = (mfloat_t)i;

        if (i < 3) {
            // down out of the roof at the top corners of frame
            const mfloat_t side = (i == 1) ? -1.0f : 1.0f;
            const mfloat_t d = 2.1f + hash1(f * 2.3f) * 1.4f;

            for (int k = 0; k < 3; k += 1) {
                c->base[k] = cam_pos[k] + fwd[k] * d
                           + right[k] * side * (1.35f + hash1(f * 3.7f) * 0.55f)
                           + up[k] * (1.25f + hash1(f * 5.1f) * 0.55f);
            }

            glm_vec3_copy((vec3){ -side * 0.30f, -0.88f, -0.28f }, c->dir);
            c->len = 2.0f + hash1(f * 9.1f) * 1.1f;
            c->rad0 = 0.075f + hash1(f * 11.3f) * 0.045f;
            c->rad1 = 0.022f;
            c->amp = 0.30f + hash1(f * 13.1f) * 0.22f;
        } else {
            // and up the back of the hall, well behind the cell
            const mfloat_t a = f * 1.7f + 0.5f;
            const mfloat_t r = 5.5f + hash1(f * 2.9f) * 3.5f;

            glm_vec3_copy((vec3){ sin(a) * r * 0.8f, 0.15f, -fabs(cos(a)) * r - 3.0f }, c->base);
            glm_vec3_copy((vec3){ (hash1(f * 7.1f) - 0.5f) * 0.5f, 0.94f, -0.18f }, c->dir);

            c->len = 3.0f + hash1(f * 6.7f) * 1.8f;
            c->rad0 = 0.105f + hash1(f * 8.9f) * 0.075f;
            c->rad1 = 0.026f;
            c->amp = 0.60f + hash1(f * 10.7f) * 0.45f;
        }

        glm_vec3_normalize(c->dir);

        vec3 ref = { 0.27f, 0.93f, 0.25f };
        if (fabs(glm_vec3_dot(c->dir, ref)) > 0.93f) {
            glm_vec3_copy((vec3){ 0.93f, 0.12f, 0.34f }, ref);
        }
        glm_vec3_cross(ref, c->dir, c->side);
        glm_vec3_normalize(c->side);
        glm_vec3_cross(c->dir, c->side, c->up);

        c->curl = 0.45f + hash1(f * 15.7f) * 0.95f;
        c->ribs = 46.0f + hash1(f * 17.3f) * 34.0f;
        c->suckers = 24.0f + hash1(f * 19.1f) * 14.0f;
        c->phase = hash1(f * 21.7f) * (mfloat_t)M_PI * 2;
        c->writhe = 0.22f + hash1(f * 23.3f) * 0.40f;
        c->seed = hash1(f * 27.1f) * 24.0f;

        struct fx_object *o = addObject(g_scene, tentacleEval, c, KIND_TENTACLE, NORMAL, 0, 1,
            shade_rate, i < 3 ? 640 : 380, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
        o->data->gloss = 130;
        o->data->spec = 0.28f;
        o->data->metal = 0.10f;
        o->data->normal_eps = 0.0016f;
        o->data->normal_eps_v = 0.00035f;
    }
}

static void buildSparks(void) {
    for (int i = 0; i < SPARKS; i += 1) {
        struct spark *s = &g_spark[i];
        const mfloat_t f = (mfloat_t)i;

        const mfloat_t a = hash1(f * 2.1f) * (mfloat_t)M_PI * 2;
        const mfloat_t e = 0.25f + hash1(f * 4.3f) * 1.15f;
        const mfloat_t sp = 1.4f + hash1(f * 6.7f) * 3.6f;

        glm_vec3_copy((vec3){ cos(a) * cos(e) * sp, sin(e) * sp, sin(a) * cos(e) * sp }, s->vel);

        s->size = 0.0055f + hash1(f * 8.9f) * 0.011f;
        s->bright = 0.45f + hash1(f * 11.1f) * 0.55f;
        s->phase = hash1(f * 13.3f);

        s->node = ry_newSceneNode();
        ry_addSceneNode(g_scene, s->node);

        s->obj = addObject(s->node, billboardEval, NULL, KIND_SPARK, ADDITIVE, 1, s->bright,
            0, 8, (vec3){ 0, 0, 0 }, (vec3){ s->size, s->size, s->size }, NULL);
        s->obj->grid->step_u = 1.0f / 4.0f;
        s->obj->grid->step_v = 1.0f / 4.0f;
        s->obj->shader->shading = SMOOTH;
        s->obj->shader->alpha_test = 0.003f;
    }
}

static void buildScene(void) {
    g_scene = ry_newSceneNode();

    buildCell();
    buildHall();
    buildArm();
    buildTentacles();
    buildSparks();
}

static void updateScene(mfloat_t t) {
    g_t = t;

    // The pose is solved, not dialled in.
    //
    // Hand-picked joint angles put the tool wherever the sum of them happened
    // to land -- in the first version, two and a half metres straight up, with
    // the bench a metre below it. Animating the TARGET and solving back to the
    // angles means the tool is on the work by construction, and the joint rates
    // that the shutter integrates are whatever reaching for a moving point
    // actually demands. Which is also why the blur down the arm looks right:
    // it is the real distribution of angular rate through the chain.
    const mfloat_t tx = 0.50f + 0.085f * sin(t * 2.10f);
    const mfloat_t ty = 1.135f;
    const mfloat_t tz = 0.06f + 0.070f * sin(t * 1.55f + 1.1f);

    // where the wrist has to be for the tool to stand on the work, pointing down
    const mfloat_t wx = tx - ARM_X;
    const mfloat_t wz = tz - ARM_Z;
    const mfloat_t yaw = atan2(wx, wz);

    const mfloat_t rr = sqrt(wx * wx + wz * wz);
    const mfloat_t hy = (ty + TOOL_LEN) - 0.40f;

    mfloat_t d = sqrt(rr * rr + hy * hy);
    const mfloat_t reach = (UPPER_LEN + FORE_LEN) * 0.985f;
    if (d > reach) {
        d = reach;
    }

    const mfloat_t phi = atan2(rr, hy);
    const mfloat_t ca = clamp01((UPPER_LEN * UPPER_LEN + d * d - FORE_LEN * FORE_LEN)
                              / (2 * UPPER_LEN * d) * 0.5f + 0.5f) * 2 - 1;
    const mfloat_t cb = clamp01((UPPER_LEN * UPPER_LEN + FORE_LEN * FORE_LEN - d * d)
                              / (2 * UPPER_LEN * FORE_LEN) * 0.5f + 0.5f) * 2 - 1;

    // the minus branch is the one that carries the elbow ABOVE the work; the
    // plus branch folds the upper arm down through the bench to get there
    const mfloat_t sh = phi - acos(ca);
    const mfloat_t el = (mfloat_t)M_PI - acos(cb);
    const mfloat_t wr = (mfloat_t)M_PI - sh - el;  // and the tool hangs vertical

    glm_mat4_identity(n_yaw->transform);
    glm_rotate_y(n_yaw->transform, yaw, n_yaw->transform);

    glm_mat4_identity(n_shoulder->transform);
    glm_translate(n_shoulder->transform, (vec3){ 0, 0.40f, 0 });
    glm_rotate_x(n_shoulder->transform, sh, n_shoulder->transform);

    glm_mat4_identity(n_elbow->transform);
    glm_translate(n_elbow->transform, (vec3){ 0, UPPER_LEN, 0 });
    glm_rotate_x(n_elbow->transform, el, n_elbow->transform);

    glm_mat4_identity(n_wrist->transform);
    glm_translate(n_wrist->transform, (vec3){ 0, FORE_LEN, 0 });
    glm_rotate_x(n_wrist->transform, wr, n_wrist->transform);

    glm_mat4_identity(n_arc->transform);
    glm_translate(n_arc->transform, (vec3){ 0, TOOL_LEN + 0.02f, 0 });

    ry_updSceneNode(g_scene);

    // the tool tip in world, read straight off the chain that put it there
    g_tip[0] = n_arc->world[3][0];
    g_tip[1] = n_arc->world[3][1];
    g_tip[2] = n_arc->world[3][2];

    // an arc is not steady
    g_arc = 0.55f + 0.45f * fabs(sin(t * 47.0f + sin(t * 13.0f) * 2.0f));

    // sparks thrown off the tip, at the instant this sample stands for
    for (int i = 0; i < SPARKS; i += 1) {
        struct spark *s = &g_spark[i];

        const mfloat_t life = fract(s->phase + t * 2.6f) * 0.38f;

        vec3 p;
        for (int k = 0; k < 3; k += 1) {
            p[k] = g_tip[k] + s->vel[k] * life;
        }
        p[1] -= 4.9f * life * life;

        glm_mat4_identity(s->node->transform);
        glm_translate(s->node->transform, p);

        s->obj->data->seed = life / 0.38f;
    }

    ry_updSceneNode(g_scene);

    for (int i = 0; i < g_item_count; i += 1) {
        struct fx_object *it = &g_items[i];
        glm_mat4_mul(it->node->world, it->obj->model, it->data->model);
    }

    // the arc is a real light and it rides the tool, so the pool it throws
    // smears along the same path the tool took
    glm_vec3_copy(g_tip, g_light[0].pos);
    g_light[0].power = 3.40f * g_arc;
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
static void paintBackdrop(struct ryRenderer *renderer, struct ryCamera *camera) {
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

            // the far end of the hall, and the lit haze standing in it
            const mfloat_t k = clamp01(dir[1] * 1.4f + 0.42f);
            vec3 c = { mixf(0.086f, 0.022f, k), mixf(0.072f, 0.026f, k), mixf(0.064f, 0.042f, k) };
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

    printf("COGITO  %dx%d  ss %d (%dx%d)  passes %d  shading rate %.2fpx\n",
        out_w, out_h, ss, rw, rh, passes, shade_rate);

    enum RY_RENDERER_OPTIONS options = RY_ENABLE_RENDER_BUFFER | RY_ENABLE_DEPTH_BUFFER | RY_ENABLE_RASTERIZER_BUFFER;
    struct ryRenderer *renderer = ry_newRenderer(rw, rh, options);

    struct ryCamera *camera = ry_newCamera(CAM_FOV, (mfloat_t)rw / (mfloat_t)rh, 0.05f, 400.0f);

    // the arc: a real point light, re-placed on the tool at every shutter sample
    glm_vec3_copy((vec3){ 0, 1.1f, 0 }, g_light[0].pos);
    glm_vec3_copy((vec3){ 0.66f, 0.80f, 1.00f }, g_light[0].color);
    g_light[0].power = 3.40f;
    g_light[0].directional = 0;

    // two overheads on the gantry
    glm_vec3_copy((vec3){ -1.9f, 3.4f, 1.5f }, g_light[1].pos);
    glm_vec3_copy((vec3){ 1.00f, 0.72f, 0.40f }, g_light[1].color);   // tungsten overhead
    g_light[1].power = 8.50f;
    g_light[1].directional = 0;

    glm_vec3_copy((vec3){ 2.4f, 3.2f, -2.2f }, g_light[2].pos);
    glm_vec3_copy((vec3){ 1.00f, 0.66f, 0.34f }, g_light[2].color);   // and the far one, warmer still
    g_light[2].power = 5.80f;
    g_light[2].directional = 0;

    // and a cold fill so the shadowed sides are not solid black
    glm_vec3_copy((vec3){ 0.55f, 0.40f, 0.73f }, g_light[3].pos);
    glm_vec3_copy((vec3){ 0.14f, 0.26f, 0.58f }, g_light[3].color);   // cold fill, deliberately far from the others
    g_light[3].power = 0.80f;
    g_light[3].directional = 1;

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

        // the billboards read the camera basis, so it has to exist first
        setupCamera(camera, r * cos(th), r * sin(th), jx, jy, rh);
        updateScene(t);

        ry_clrRendererStats(renderer);
        ry_clrRendererDepthBuffer(renderer);
        ry_clrRendererRenderBuffer(renderer);
        ry_clrRendererAlphaBuffer(renderer);

        paintBackdrop(renderer, camera);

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
