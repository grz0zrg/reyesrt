/**
 * ORRERY : an offline render. No window, no frame budget, no compromises.
 *
 * Every other sample in this repo is a renderer running against a clock, and
 * everything in them is shaped by that: dice rates tuned until the frame fits,
 * normals approximated analytically to dodge an eval, detail pulled back to
 * whatever survives at thirty pixels a micropolygon. This one is the opposite
 * experiment. It opens no window, links no GLFW, and writes a PNG. What it buys
 * with that is the three things a REYES pipeline was built to do and a realtime
 * loop can never afford:
 *
 * - DISPLACEMENT BELOW THE PIXEL. Everything here is turned, milled or engraved
 *   into the surface as real geometry, not faked in the shader: the lathe marks
 *   on the plinth, the degree scale cut into its rim, the graduation notches
 *   and knurling on the armillary rings, the craters. The dice rate is set
 *   under one supersampled pixel, so the micropolygons ARE the detail, and
 *   every normal in the frame is a finite difference of the real displaced
 *   surface rather than of the smooth one underneath it.
 *
 * - MOTION BLUR, the honest kind. The image is an accumulation of PASSES
 *   renders at stratified instants across the shutter, and the scene is rebuilt
 *   and re-diced at each one. Nothing is smeared after the fact: the inner
 *   planet is genuinely somewhere else in each sample, and its arm is re-diced
 *   in the new position, so the blur carries the engraving with it.
 *
 * - DEPTH OF FIELD, also the honest kind. Each pass puts the eye somewhere else
 *   on a lens disc of radius APERTURE while the focal point stays nailed down,
 *   which is a thin lens integrated by brute force. Out of focus highlights
 *   come out as real bokeh discs because that is literally what is happening.
 *
 * The same accumulation, jittered by a fraction of a pixel each pass, is also
 * the antialiasing, on top of an SS-times supersampled buffer that is box
 * filtered down at the end. Sample positions are Halton rather than random, so
 * the estimate converges smoothly instead of settling through noise.
 *
 * The subject is a brass orrery: a turned plinth, three engraved armillary
 * rings on their own axes, three planets on arms at three orbital rates, and a
 * sun at the centre which is also the only real light in the scene -- so the
 * rings are lit from inside, which is what puts the highlight on the concave
 * face and lets the outer face fall away into the dark.
 *
 * Usage : orrery [--preview] [--passes N] [--width N] [-o out.png]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#include "lodepng/lodepng.h"

#include "ry.h"

// ---- quality ----
// the defaults are the "shining" settings; --preview drops all four
static int out_w = 1280;        // final image
static int out_h = 800;
static int ss = 2;              // supersample factor, box filtered at the end
static int passes = 32;         // shutter / lens / subpixel samples
static mfloat_t shade_rate = 1.15f; // micropolygon target, in render pixels
static mint_t max_dice = 2400;
static const char *out_path = "orrery.png";

// ---- camera ----
#define CAM_FOV 34.0f           // a long lens; flattering, and it opens the DOF
#define APERTURE 0.075f         // lens disc radius, world units
#define SHUTTER 0.085f          // about 1/18s

static vec3 cam_pos = { 2.95f, 1.86f, 3.72f };
static vec3 cam_look = { 0.0f, 0.02f, 0.0f };

// ---- the light rig ----
// The sun at the centre is the key and it is a real point light at the origin,
// so everything is lit from the middle of the mechanism outward.
#define LIGHT_COUNT 3

struct light_src {
    vec3 pos;
    vec3 color;
    mfloat_t power;
    int directional;   // then pos is the direction the light travels FROM
};

static struct light_src g_light[LIGHT_COUNT];

// scene clock; set to the shutter instant at the top of every pass
static mfloat_t g_t = 0;

enum { KIND_BACKDROP = 0, KIND_PLINTH, KIND_RING, KIND_ARM, KIND_HUB, KIND_SUN, KIND_CORONA, KIND_PLANET };

struct fx_data {
    void (*eval_geom)(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv);
    void *eval_user_data;
    mat4 model;

    int kind;
    vec3 albedo;
    mfloat_t gloss;
    mfloat_t spec;
    mfloat_t metal;      // 1 tints the specular by the albedo and kills the diffuse
    mfloat_t alpha;
    mfloat_t normal_eps; // finite difference step, in uv
    mfloat_t seed;
};

struct fx_object {
    struct ryObject *obj;
    struct ryGrid *grid;
    struct ryShader *shader;
    struct fx_data *data;
    struct rySceneNode *node;
};

#define FX_MAX_OBJECTS 32

// one armillary ring
struct ring_conf {
    mfloat_t radius, tube;
    mfloat_t ticks;      // graduation marks around the circumference
    mfloat_t tick_depth;
    mfloat_t knurl;
    mfloat_t tilt_x, tilt_z;
    mfloat_t spin;       // rad/s
    mfloat_t phase;
};

// the arm carrying a planet out from the hub
struct arm_conf {
    mfloat_t r0, r1;     // hub end / planet end, along +x
    mfloat_t t0, t1;     // and the tube radius at each
};

struct planet_conf {
    mfloat_t radius;
    int type;            // 0 banded, 1 cratered, 2 turned metal
    mfloat_t seed;
    mfloat_t relief;
};

struct orbit {
    struct rySceneNode *node;
    struct rySceneNode *spin_node;
    struct arm_conf arm;
    struct planet_conf planet;
    mfloat_t radius;
    mfloat_t rate;       // rad/s
    mfloat_t phase;
    mfloat_t tilt_x, tilt_z;
    mfloat_t axis_rate;
};

#define RING_COUNT 3
#define ORBIT_COUNT 3

static struct fx_object g_items[FX_MAX_OBJECTS];
static int g_item_count = 0;

static struct rySceneNode *g_scene;
static struct rySceneNode *g_ring_node[RING_COUNT];
static struct ring_conf g_ring[RING_COUNT];
static struct orbit g_orbit[ORBIT_COUNT];

// ---- small math ----
static mfloat_t clamp01(mfloat_t x) { return x < 0 ? 0 : (x > 1 ? 1 : x); }
static mfloat_t mixf(mfloat_t a, mfloat_t b, mfloat_t t) { return a + (b - a) * t; }

static mfloat_t smooth01(mfloat_t x) {
    x = clamp01(x);
    return x * x * (3.0f - 2.0f * x);
}

// Exposure and a Reinhard shoulder, applied at the end of every shader path.
//
// This is not a stylistic flourish, it is required: the rasterizer writes
// (unsigned char)(pow(c, 1/gamma) * 255) with no clamp on the way, so a channel
// that comes back over 1.0 does not clip white, it wraps. A specular highlight
// at 1.4 lands at 37 and the frame breaks out in magenta and green confetti.
// A sun, a metal specular and three lights all want to exceed 1, so rolling the
// highlights off rather than clipping them is both the fix and the right answer.
#define EXPOSURE 1.55f

static void tonemap3(mfloat_t *c) {
    for (int i = 0; i < 3; i += 1) {
        const mfloat_t x = c[i] < 0 ? 0 : c[i] * EXPOSURE;
        c[i] = x / (1 + x);
    }
}

// smoothstep between two edges
static mfloat_t sstep(mfloat_t e0, mfloat_t e1, mfloat_t x) {
    return smooth01((x - e0) / (e1 - e0));
}

static mfloat_t hash1(mfloat_t n) {
    mfloat_t s = sin(n * 127.1f + 311.7f) * 43758.5453f;
    return s - floor(s);
}

static mfloat_t hash3(mfloat_t x, mfloat_t y, mfloat_t z) {
    mfloat_t s = sin(x * 127.1f + y * 311.7f + z * 74.7f) * 43758.5453f;
    return s - floor(s);
}

// 3D value noise on a direction, so it is seamless over a sphere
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

// radical inverse; Halton drives the shutter, the lens and the subpixel offset,
// because 32 stratified samples of a 5D integral converge far more evenly than
// 32 random ones and there is no noise floor to grind down
static mfloat_t halton(int i, int base) {
    mfloat_t f = 1, r = 0;

    while (i > 0) {
        f /= (mfloat_t)base;
        r += f * (mfloat_t)(i % base);
        i /= base;
    }

    return r;
}

// ---- the plinth ----
// A surface of revolution, which is what a lathe makes. nv walks the profile
// from the centre of the top face, out across it, over the rim and down the
// side; nu sweeps it around. The turning marks and the engraved degree scale
// are displacement on that profile, not texture: at this dice rate a groove is
// several micropolygons wide and it shades itself.
#define PLINTH_R 1.45f
#define PLINTH_H 0.30f

static mfloat_t groove(mfloat_t r, mfloat_t at, mfloat_t width, mfloat_t depth) {
    const mfloat_t d = fabs(r - at) / width;

    return d < 1 ? -depth * (1 - d) * (1 - d) : 0;
}

static void plinthProfile(mfloat_t s, mfloat_t nu, mfloat_t *r_out, mfloat_t *y_out) {
    const mfloat_t rim_r = 0.055f; // the rounded lip between face and side

    if (s < 0.52f) {
        // the top face
        const mfloat_t k = s / 0.52f;
        const mfloat_t r = PLINTH_R * k;

        mfloat_t y = 0;

        // turning marks: what a tool leaves crossing the face
        y += 0.0011f * sin(r * 300.0f);
        y += 0.0026f * sin(r * 83.0f + 0.7f);

        // engraved concentric circles
        y += groove(r, PLINTH_R * 0.34f, 0.016f, 0.011f);
        y += groove(r, PLINTH_R * 0.62f, 0.011f, 0.008f);
        y += groove(r, PLINTH_R * 0.955f, 0.013f, 0.010f);

        // and the degree scale between the outer two, every 5 degrees, with a
        // longer mark every 30
        const mfloat_t band = sstep(0.62f, 0.66f, r / PLINTH_R) * sstep(0.965f, 0.93f, r / PLINTH_R);
        const mfloat_t fine = smooth01((0.5f + 0.5f * cos(nu * (mfloat_t)M_PI * 2 * 72.0f) - 0.86f) * 12.0f);
        const mfloat_t major = smooth01((0.5f + 0.5f * cos(nu * (mfloat_t)M_PI * 2 * 12.0f) - 0.93f) * 16.0f);
        const mfloat_t reach = sstep(0.66f, 0.72f, r / PLINTH_R);

        y -= 0.009f * band * fine * (1 - reach * 0.55f);
        y -= 0.013f * band * major;

        *r_out = r;
        *y_out = y;
    } else if (s < 0.60f) {
        // the rounded rim, a quarter round rolling over the corner
        const mfloat_t th = (s - 0.52f) / 0.08f * (mfloat_t)M_PI * 0.5f;

        *r_out = PLINTH_R + rim_r * sin(th);
        *y_out = -rim_r * (1 - cos(th));
    } else {
        // the side wall, slightly tapered, with finer turning marks
        const mfloat_t k = (s - 0.60f) / 0.40f;
        const mfloat_t y = -rim_r - PLINTH_H * k;

        mfloat_t r = PLINTH_R + rim_r - 0.10f * k * k;
        r += 0.0016f * sin(y * 190.0f);
        // a bead a third of the way down
        r += 0.012f * exp(-((k - 0.34f) * (k - 0.34f)) / 0.0022f);

        *r_out = r;
        *y_out = y;
    }
}

static void plinthEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    mfloat_t r, y;
    plinthProfile(nv, nu, &r, &y);

    const mfloat_t a = nu * (mfloat_t)M_PI * 2;

    p[0] = sin(a) * r;
    p[1] = y;
    p[2] = cos(a) * r;
    p[3] = 1;
}

// ---- the armillary rings ----
// A torus whose tube radius is modulated: notches cut across the outer face at
// the graduations, and a fine knurl milled over the flanks.
static void ringEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct ring_conf *c = (struct ring_conf *)user_data;

    const mfloat_t ua = nu * (mfloat_t)M_PI * 2;
    const mfloat_t va = nv * (mfloat_t)M_PI * 2;
    const mfloat_t cv = cos(va), sv = sin(va);

    mfloat_t tube = c->tube;

    // graduations, cut only where the tube faces outward
    const mfloat_t outer = clamp01(cv);
    const mfloat_t tk = 0.5f + 0.5f * cos(nu * (mfloat_t)M_PI * 2 * c->ticks);
    tube -= c->tick_depth * c->tube * smooth01((tk - 0.86f) * 14.0f) * outer;

    // every twelfth one runs deeper and all the way across
    const mfloat_t tk12 = 0.5f + 0.5f * cos(nu * (mfloat_t)M_PI * 2 * (c->ticks / 12.0f));
    tube -= c->tick_depth * 1.8f * c->tube * smooth01((tk12 - 0.975f) * 55.0f);

    // knurling on the flanks
    tube += c->knurl * c->tube * sin(ua * c->ticks * 0.5f + va * 6.0f) * (1 - outer * 0.7f);

    const mfloat_t m = c->radius + cv * tube;

    p[0] = sin(ua) * m;
    p[1] = sv * tube;
    p[2] = cos(ua) * m;
    p[3] = 1;
}

// ---- arms and hub ----
static void armEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct arm_conf *c = (struct arm_conf *)user_data;

    const mfloat_t x = c->r0 + (c->r1 - c->r0) * nv;
    const mfloat_t a = nu * (mfloat_t)M_PI * 2;

    mfloat_t rad = c->t0 + (c->t1 - c->t0) * nv;

    // a turned collar near the hub end and a bead at the tip
    rad += 0.55f * rad * exp(-((nv - 0.06f) * (nv - 0.06f)) / 0.00045f);
    rad += 0.85f * rad * exp(-((nv - 0.97f) * (nv - 0.97f)) / 0.00035f);
    // faint lathe marks along its length
    rad += 0.035f * rad * sin(nv * 420.0f);

    p[0] = x;
    p[1] = sin(a) * rad;
    p[2] = cos(a) * rad;
    p[3] = 1;
}

// The central shaft, standing the sun off the plinth: one more turned profile,
// with a flared foot, two collars and a swelling under the sun. Its y values are
// absolute, so the object sits at the origin unscaled.
#define SHAFT_TOP -0.09f
#define SHAFT_BOT -0.92f

static void shaftProfile(mfloat_t s, mfloat_t *r_out, mfloat_t *y_out) {
    mfloat_t r = 0.042f;

    r += 0.085f * exp(-(s * s) / 0.0055f);                             // flared foot
    r += 0.032f * exp(-((s - 0.30f) * (s - 0.30f)) / 0.00085f);        // collar
    r += 0.026f * exp(-((s - 0.63f) * (s - 0.63f)) / 0.00065f);        // collar
    r += 0.050f * exp(-((s - 1.02f) * (s - 1.02f)) / 0.0042f);         // under the sun
    r += 0.0011f * sin(s * 520.0f);                                    // lathe marks

    *r_out = r;
    *y_out = SHAFT_BOT + (SHAFT_TOP - SHAFT_BOT) * s;
}

static void shaftEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    mfloat_t r, y;
    shaftProfile(nv, &r, &y);

    const mfloat_t a = nu * (mfloat_t)M_PI * 2;

    p[0] = sin(a) * r;
    p[1] = y;
    p[2] = cos(a) * r;
    p[3] = 1;
}

// ---- the sun ----
// Granulation: convection cells, displaced. It is the light source, so none of
// this shades in the usual sense, but the relief still reads because the
// emission is modulated by the same field that moves the surface.
static mfloat_t granules(mfloat_t *d, mfloat_t t) {
    return fbm3(d[0] * 7.5f + t * 0.05f, d[1] * 7.5f, d[2] * 7.5f + t * 0.04f, 4);
}

static void sunEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct fx_data *data = (struct fx_data *)user_data;

    vec4 d;
    ry_spherePoint(d, nu, nv);

    const mfloat_t r = 1 + 0.055f * (granules(d, g_t) - 0.5f);
    (void)data;

    p[0] = d[0] * r;
    p[1] = d[1] * r;
    p[2] = d[2] * r;
    p[3] = 1;
}

static void coronaEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    ry_spherePoint(p, nu, nv);
}

// ---- planets ----
// Craters are measured in 1 - dot rather than in angle: it is monotonic in the
// same direction and saves an acos per crater per finite difference, which at
// three evals a vertex over a few hundred thousand vertices is not nothing even
// when there is no frame to hit.
static mfloat_t craterField(mfloat_t *d, mfloat_t seed) {
    mfloat_t h = 0;

    for (int i = 0; i < 16; i += 1) {
        const mfloat_t a = hash1(seed + i * 3.7f) * (mfloat_t)M_PI * 2;
        const mfloat_t z = hash1(seed + i * 5.1f + 1.3f) * 2 - 1;
        const mfloat_t s = sqrt(1 - z * z);

        const mfloat_t dot = d[0] * (s * cos(a)) + d[1] * z + d[2] * (s * sin(a));
        const mfloat_t dist = 1 - dot;

        const mfloat_t rad = 0.015f + hash1(seed + i * 7.9f + 4.1f) * 0.075f;
        if (dist >= rad) {
            continue;
        }

        const mfloat_t u = dist / rad;
        // a bowl, with the rim thrown up around it
        const mfloat_t bowl = -(1 - u * u);
        const mfloat_t rim = 0.85f * exp(-((u - 0.86f) * (u - 0.86f)) / 0.016f);

        h += (bowl + rim) * (0.5f + 0.5f * hash1(seed + i * 11.3f));
    }

    return h;
}

static void planetEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct planet_conf *c = (struct planet_conf *)user_data;

    vec4 d;
    ry_spherePoint(d, nu, nv);

    mfloat_t r = 1;

    if (c->type == 0) {
        // banded: shallow relief where the belts shear past each other
        const mfloat_t warp = fbm3(d[0] * 2.4f + c->seed, d[1] * 5.0f, d[2] * 2.4f, 3);
        r += c->relief * (sin(d[1] * 13.0f + warp * 4.5f) * 0.5f) * 0.5f;
    } else if (c->type == 1) {
        // cratered, over a base of rough terrain
        r += c->relief * (fbm3(d[0] * 4.5f + c->seed, d[1] * 4.5f, d[2] * 4.5f, 4) - 0.5f) * 0.9f;
        r += c->relief * craterField(d, c->seed) * 1.35f;
    } else {
        // turned metal: latitude grooves, like the hub
        r += 0.030f * sin(d[1] * 46.0f);
        r += groove(d[1], 0.0f, 0.10f, 0.055f);
    }

    p[0] = d[0] * r * c->radius;
    p[1] = d[1] * r * c->radius;
    p[2] = d[2] * r * c->radius;
    p[3] = 1;
}

static void backdropEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    ry_spherePoint(p, nu, nv);
}

// ---- shading ----
// Metal, mostly. A metal has no diffuse worth the name and tints its specular
// by its own colour, which is the whole reason brass looks like brass; the
// grazing angle term is what keeps the rim of a turned surface from going flat.
static void shadeSurface(mfloat_t *out, struct fx_data *data, mfloat_t *wp, mfloat_t *n,
    struct ryCamera *camera) {
    vec3 viewDir;
    glm_vec3_sub(camera->position, wp, viewDir);
    glm_vec3_normalize(viewDir);

    const mfloat_t ndv = clamp01(glm_vec3_dot(n, viewDir));

    // ambient: a cool hemisphere off the backdrop, warm from the plinth below
    const mfloat_t sky = 0.5f + 0.5f * n[1];
    vec3 acc = { mixf(0.030f, 0.052f, sky), mixf(0.024f, 0.058f, sky), mixf(0.018f, 0.070f, sky) };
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
            att /= glm_vec3_norm2(lightDir) + 0.25f;
            glm_vec3_normalize(lightDir);
        }

        const mfloat_t lam = clamp01(glm_vec3_dot(lightDir, n));
        if (lam <= 0) {
            continue;
        }

        vec3 halfDir;
        glm_vec3_add(lightDir, viewDir, halfDir);
        glm_vec3_normalize(halfDir);

        const mfloat_t sp = pow(clamp01(glm_vec3_dot(halfDir, n)), data->gloss) * data->spec * att;

        // diffuse survives only on the dielectric part
        const mfloat_t df = lam * att * (1 - data->metal);
        acc[0] += l->color[0] * df; acc[1] += l->color[1] * df; acc[2] += l->color[2] * df;

        // and the specular is tinted by the albedo on the metal part
        add[0] += l->color[0] * sp * mixf(1, data->albedo[0], data->metal);
        add[1] += l->color[1] * sp * mixf(1, data->albedo[1], data->metal);
        add[2] += l->color[2] * sp * mixf(1, data->albedo[2], data->metal);
    }

    // Grazing angle lift, tinted toward a cold studio environment rather than
    // toward the albedo. A metal's rim is mostly what is around it, and with a
    // warm key, a brass subject and a warm backdrop, this is the only cool thing
    // in the frame -- without it the whole render is a single hue.
    const mfloat_t fres = pow(1 - ndv, 5.5f) * 0.17f;
    const vec3 env = { 0.30f, 0.44f, 0.68f };

    out[0] = out[0] * acc[0] + add[0] + mixf(data->albedo[0], env[0], 0.42f) * fres;
    out[1] = out[1] * acc[1] + add[1] + mixf(data->albedo[1], env[1], 0.42f) * fres;
    out[2] = out[2] * acc[2] + add[2] + mixf(data->albedo[2], env[2], 0.42f) * fres;
}

static void orreryShader(mfloat_t *rgba, struct ryShader *shader, struct ryCamera *camera,
    struct ryShaderParams *params) {
    struct fx_data *data = (struct fx_data *)shader->user_data;

    const mfloat_t u = params->uv[0], v = params->uv[1];

    mfloat_t alpha = shader->transparent ? data->alpha : 1;
    vec4 base = { data->albedo[0], data->albedo[1], data->albedo[2], 1 };

    if (data->kind == KIND_BACKDROP) {
        // a soft studio falloff, warmer low where the plinth would bounce
        const mfloat_t h = clamp01(v * 2 - 1);
        const mfloat_t k = smooth01(0.5f + h * 0.9f);

        base[0] = mixf(0.048f, 0.0030f, k);
        base[1] = mixf(0.036f, 0.0038f, k);
        base[2] = mixf(0.026f, 0.0075f, k);

        tonemap3(base);
        rgba[0] = base[0]; rgba[1] = base[1]; rgba[2] = base[2]; rgba[3] = 1;
        return;
    }

    if (data->kind == KIND_SUN) {
        vec4 d;
        ry_spherePoint(d, u, v);

        const mfloat_t g = granules(d, g_t);

        // limb darkening, and the cell walls running cooler than the cell floors
        vec3 toView;
        glm_vec3_sub(camera->position, (vec3){ d[0], d[1], d[2] }, toView);
        glm_vec3_normalize(toView);
        const mfloat_t limb = clamp01(glm_vec3_dot(d, toView));

        const mfloat_t e = (0.30f + 0.70f * g) * (0.42f + 0.58f * pow(limb, 0.62f));

        // deliberately way over 1; the shoulder is what turns that into a hot
        // core that reads as emitting rather than as a flat orange disc
        vec3 sun = { 3.30f * e, 1.55f * e * (0.78f + 0.22f * g), 0.42f * e * (0.45f + 0.55f * g) };
        tonemap3(sun);

        rgba[0] = sun[0]; rgba[1] = sun[1]; rgba[2] = sun[2];
        rgba[3] = 1;
        return;
    }

    if (data->kind == KIND_CORONA) {
        vec4 d;
        ry_spherePoint(d, u, v);

        vec4 wp4;
        vec3 nn = { d[0], d[1], d[2] };
        glm_mat4_mulv(data->model, (vec4){ d[0], d[1], d[2], 1 }, wp4);
        glm_mat4_mulv3(data->model, nn, 0, nn);
        glm_vec3_normalize(nn);

        vec3 toView;
        glm_vec3_sub(camera->position, wp4, toView);
        glm_vec3_normalize(toView);

        // a shell that is only there at its own limb
        const mfloat_t rim = 1 - clamp01(fabs(glm_vec3_dot(nn, toView)));

        alpha *= pow(rim, 3.2f);

        vec3 glow = { 2.40f, 1.05f, 0.30f };
        tonemap3(glow);

        rgba[0] = glow[0] * alpha;
        rgba[1] = glow[1] * alpha;
        rgba[2] = glow[2] * alpha;
        rgba[3] = alpha;
        return;
    }

    // ---- everything else is a displaced solid ----
    // the normal is a finite difference of the REAL surface, displacement and
    // all; this is the whole reason the engraving reads
    const mfloat_t eps = data->normal_eps;

    vec4 p0, pu, pv;
    data->eval_geom(data->eval_user_data, p0, u, v);
    data->eval_geom(data->eval_user_data, pu, u + eps, v);
    data->eval_geom(data->eval_user_data, pv, u, v + eps);

    vec4 wp;
    glm_mat4_mulv(data->model, p0, wp);

    vec3 tu, tv, n = { 0, 1, 0 };
    glm_vec3_sub(pu, p0, tu);
    glm_vec3_sub(pv, p0, tv);

    if (glm_vec3_norm2(tu) > 1e-20f && glm_vec3_norm2(tv) > 1e-20f) {
        glm_vec3_normalize(tu);
        glm_vec3_normalize(tv);
        glm_vec3_cross(tu, tv, n);

        if (glm_vec3_norm2(n) > 1e-8f) {
            glm_mat4_mulv3(data->model, n, 0, n);
            glm_vec3_normalize(n);

            vec3 toView;
            glm_vec3_sub(camera->position, wp, toView);
            if (glm_vec3_dot(n, toView) < 0) {
                glm_vec3_negate(n);
            }
        } else {
            glm_vec3_copy((vec3){ 0, 1, 0 }, n);
        }
    }

    if (data->kind == KIND_PLANET) {
        struct planet_conf *c = (struct planet_conf *)data->eval_user_data;

        vec4 d;
        ry_spherePoint(d, u, v);

        if (c->type == 0) {
            const mfloat_t warp = fbm3(d[0] * 2.4f + c->seed, d[1] * 5.0f, d[2] * 2.4f, 3);
            const mfloat_t band = 0.5f + 0.5f * sin(d[1] * 13.0f + warp * 4.5f);
            const mfloat_t storm = fbm3(d[0] * 6.0f - c->seed, d[1] * 9.0f, d[2] * 6.0f, 3);

            base[0] = mixf(0.44f, 0.72f, band) * (0.80f + 0.30f * storm);
            base[1] = mixf(0.28f, 0.58f, band) * (0.80f + 0.30f * storm);
            base[2] = mixf(0.16f, 0.40f, band) * (0.85f + 0.20f * storm);
        } else if (c->type == 1) {
            const mfloat_t rock = fbm3(d[0] * 4.5f + c->seed, d[1] * 4.5f, d[2] * 4.5f, 4);
            const mfloat_t g = mixf(0.16f, 0.34f, rock);

            base[0] = g * 1.05f; base[1] = g * 0.97f; base[2] = g * 0.88f;
        }
    } else if (data->kind == KIND_PLINTH) {
        // the engraved lines hold a little tarnish
        mfloat_t r, y;
        plinthProfile(v, u, &r, &y);

        const mfloat_t patina = fbm3(p0[0] * 2.2f, p0[1] * 9.0f, p0[2] * 2.2f, 3);
        const mfloat_t k = 0.72f + 0.42f * patina;

        base[0] *= k; base[1] *= k * 0.98f; base[2] *= k * 0.92f;
    } else if (data->kind == KIND_RING || data->kind == KIND_ARM || data->kind == KIND_HUB) {
        // brass is never uniform; a slow mottle keeps the highlight alive
        const mfloat_t patina = fbm3(p0[0] * 3.1f + data->seed, p0[1] * 3.1f, p0[2] * 3.1f, 3);
        const mfloat_t k = 0.76f + 0.40f * patina;

        base[0] *= k; base[1] *= k * 0.97f; base[2] *= k * 0.90f;
    }

    shadeSurface(base, data, wp, n, camera);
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
    mfloat_t *pos, mfloat_t *scale) {
    struct fx_object *it = &g_items[g_item_count++];

    it->node = node;

    it->grid = ry_newGrid(1.0f / 16.0f, 1.0f / 16.0f, RY_GRID_DYNAMIC);
    it->grid->eval_geom = eval;
    it->grid->user_data = eval_ud;
    it->grid->shading_rate = shade_rate;
    it->grid->max_dice = max_dice;

    it->data = (struct fx_data *)calloc(1, sizeof(struct fx_data));
    it->data->eval_geom = eval;
    it->data->eval_user_data = eval_ud;
    it->data->kind = kind;
    it->data->alpha = alpha;
    it->data->gloss = 90;
    it->data->spec = 1;
    it->data->metal = 0.84f;
    it->data->normal_eps = 0.00035f;
    it->data->seed = hash1((mfloat_t)g_item_count * 3.3f) * 30.0f;
    glm_vec3_copy((vec3){ 0.62f, 0.44f, 0.17f }, it->data->albedo); // brass
    glm_mat4_identity(it->data->model);

    it->shader = ry_newShader(orreryShader);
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

static void buildScene(void) {
    g_scene = ry_newSceneNode();

    // the backdrop, seen from inside
    struct fx_object *back = addObject(g_scene, backdropEval, NULL,
        KIND_BACKDROP, NORMAL, 0, 1,
        (vec3){ 0, 0, 0 }, (vec3){ 40, 40, 40 });
    back->grid->shading_rate = shade_rate * 14; // it is a gradient, nothing more
    back->grid->max_dice = 96;

    // the plinth
    struct fx_object *plinth = addObject(g_scene, plinthEval, NULL,
        KIND_PLINTH, NORMAL, 0, 1,
        (vec3){ 0, -0.92f, 0 }, (vec3){ 1, 1, 1 });
    plinth->data->gloss = 55;
    plinth->data->spec = 0.85f;
    glm_vec3_copy((vec3){ 0.50f, 0.36f, 0.16f }, plinth->data->albedo);
    // the degree scale is the finest thing in the scene; the difference step
    // has to stay well inside one tick or the normals average it away
    plinth->data->normal_eps = 0.00012f;

    // three armillary rings, each on its own node so it can turn on its own axis
    const mfloat_t rr[RING_COUNT] = { 1.34f, 1.06f, 0.78f };
    const mfloat_t rt[RING_COUNT] = { 0.052f, 0.044f, 0.038f };
    const mfloat_t tx[RING_COUNT] = { 0.00f, 1.20f, 0.42f };
    const mfloat_t tz[RING_COUNT] = { 0.00f, 0.25f, 1.35f };
    const mfloat_t sp[RING_COUNT] = { 0.42f, -0.30f, 0.22f };

    for (int i = 0; i < RING_COUNT; i += 1) {
        struct ring_conf *c = &g_ring[i];

        c->radius = rr[i];
        c->tube = rt[i];
        c->ticks = 84 - i * 18;
        c->tick_depth = 0.15f;
        c->knurl = 0.022f;
        c->tilt_x = tx[i];
        c->tilt_z = tz[i];
        c->spin = sp[i];
        c->phase = (mfloat_t)i * 1.1f;

        g_ring_node[i] = ry_newSceneNode();
        ry_addSceneNode(g_scene, g_ring_node[i]);

        struct fx_object *ring = addObject(g_ring_node[i], ringEval, c,
            KIND_RING, NORMAL, 0, 1,
            (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 });
        ring->data->gloss = 140;
        ring->data->spec = 1.25f;
        glm_vec3_copy((vec3){ 0.68f, 0.48f, 0.19f }, ring->data->albedo);
    }

    // the shaft the sun stands on
    struct fx_object *shaft = addObject(g_scene, shaftEval, NULL,
        KIND_HUB, NORMAL, 0, 1,
        (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 });
    shaft->data->gloss = 110;

    // three orbits: an arm and a planet under a node that turns
    const mfloat_t orad[ORBIT_COUNT] = { 0.62f, 0.98f, 1.42f };
    const mfloat_t orate[ORBIT_COUNT] = { 2.05f, 0.78f, 0.34f };
    const mfloat_t opr[ORBIT_COUNT] = { 0.105f, 0.150f, 0.125f };
    const int otype[ORBIT_COUNT] = { 2, 1, 0 };

    for (int i = 0; i < ORBIT_COUNT; i += 1) {
        struct orbit *o = &g_orbit[i];

        o->radius = orad[i];
        o->rate = orate[i];
        o->phase = (mfloat_t)i * 2.1f;
        o->tilt_x = 0.10f + (mfloat_t)i * 0.06f;
        o->tilt_z = -0.05f + (mfloat_t)i * 0.09f;
        o->axis_rate = 0.9f + (mfloat_t)i * 0.5f;

        o->arm.r0 = 0.16f;
        o->arm.r1 = o->radius;
        o->arm.t0 = 0.026f;
        o->arm.t1 = 0.014f;

        o->planet.radius = opr[i];
        o->planet.type = otype[i];
        o->planet.seed = 3.0f + (mfloat_t)i * 9.0f;
        o->planet.relief = i == 1 ? 0.075f : 0.035f;

        o->node = ry_newSceneNode();
        ry_addSceneNode(g_scene, o->node);

        struct fx_object *arm = addObject(o->node, armEval, &o->arm,
            KIND_ARM, NORMAL, 0, 1,
            (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 });
        arm->data->gloss = 120;

        // the planet spins on its own axis under the orbit node
        o->spin_node = ry_newSceneNode();
        ry_addSceneNode(o->node, o->spin_node);

        struct fx_object *planet = addObject(o->spin_node, planetEval, &o->planet,
            KIND_PLANET, NORMAL, 0, 1,
            (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 });

        if (o->planet.type == 2) {
            planet->data->gloss = 160;
            glm_vec3_copy((vec3){ 0.72f, 0.55f, 0.26f }, planet->data->albedo);
        } else {
            // the rock and the gas giant are not metal
            planet->data->metal = 0;
            planet->data->gloss = 22;
            planet->data->spec = 0.16f;
            glm_vec3_copy((vec3){ 0.5f, 0.42f, 0.34f }, planet->data->albedo);
        }
    }

    // the sun, and its corona
    struct fx_object *sun = addObject(g_scene, sunEval, NULL,
        KIND_SUN, NORMAL, 0, 1,
        (vec3){ 0, 0, 0 }, (vec3){ 0.150f, 0.150f, 0.150f });
    sun->data->eval_user_data = sun->data;
    sun->grid->user_data = sun->data;

    struct fx_object *corona = addObject(g_scene, coronaEval, NULL,
        KIND_CORONA, ADDITIVE, 1, 0.40f,
        (vec3){ 0, 0, 0 }, (vec3){ 0.235f, 0.235f, 0.235f });
    corona->grid->shading_rate = shade_rate * 5;
    corona->grid->max_dice = 220;
    corona->shader->alpha_test = 0.004f;
}

// rebuilt at every shutter instant, which is what makes the blur real
static void updateScene(mfloat_t t) {
    g_t = t;

    for (int i = 0; i < RING_COUNT; i += 1) {
        struct ring_conf *c = &g_ring[i];
        struct rySceneNode *n = g_ring_node[i];

        glm_mat4_identity(n->transform);
        glm_rotate_x(n->transform, c->tilt_x, n->transform);
        glm_rotate_z(n->transform, c->tilt_z, n->transform);
        glm_rotate_y(n->transform, c->phase + c->spin * t, n->transform);
    }

    for (int i = 0; i < ORBIT_COUNT; i += 1) {
        struct orbit *o = &g_orbit[i];

        glm_mat4_identity(o->node->transform);
        glm_rotate_x(o->node->transform, o->tilt_x, o->node->transform);
        glm_rotate_z(o->node->transform, o->tilt_z, o->node->transform);
        glm_rotate_y(o->node->transform, o->phase + o->rate * t, o->node->transform);

        glm_mat4_identity(o->spin_node->transform);
        glm_translate(o->spin_node->transform, (vec3){ o->radius, 0, 0 });
        glm_rotate_y(o->spin_node->transform, o->axis_rate * t, o->spin_node->transform);
        glm_rotate_z(o->spin_node->transform, 0.32f, o->spin_node->transform);
    }

    ry_updSceneNode(g_scene);

    for (int i = 0; i < g_item_count; i += 1) {
        struct fx_object *it = &g_items[i];
        glm_mat4_mul(it->node->world, it->obj->model, it->data->model);
    }
}

// ---- the camera, as a thin lens ----
// The eye moves on a disc of radius APERTURE while the focal point stays put,
// which is depth of field integrated the brute force way. jx / jy shift the aim
// by a fraction of a pixel on top of that, which is the antialiasing.
static void setupCamera(struct ryCamera *cam, mfloat_t lx, mfloat_t ly, mfloat_t jx, mfloat_t jy,
    int render_w, int render_h) {
    vec3 fwd;
    glm_vec3_sub(cam_look, cam_pos, fwd);
    const mfloat_t focal = sqrt(glm_vec3_norm2(fwd));
    glm_vec3_normalize(fwd);

    vec3 right, up;
    glm_vec3_cross(fwd, (vec3){ 0, 1, 0 }, right);
    glm_vec3_normalize(right);
    glm_vec3_cross(right, fwd, up);
    glm_vec3_normalize(up);

    vec3 focus;
    glm_vec3_scale(fwd, focal, focus);
    glm_vec3_add(cam_pos, focus, focus);

    vec3 eye;
    glm_vec3_copy(cam_pos, eye);
    for (int i = 0; i < 3; i += 1) {
        eye[i] += right[i] * lx * APERTURE + up[i] * ly * APERTURE;
    }

    // a shift of one pixel at the focal plane
    const mfloat_t tanv = tan(CAM_FOV * 0.5f * (mfloat_t)M_PI / 180.0f);
    const mfloat_t py = 2 * tanv * focal / (mfloat_t)render_h;
    const mfloat_t px = py; // square pixels

    vec3 target;
    glm_vec3_copy(focus, target);
    for (int i = 0; i < 3; i += 1) {
        target[i] += right[i] * jx * px + up[i] * jy * py;
    }

    // ry_updCameraLookAt only writes cam->view -- it does not store either of
    // these, and every shader that asks where the eye is reads cam->position.
    // Leave them and the whole scene shades as though viewed from the origin:
    // fresnel, specular and haze all quietly wrong, and worse at the grazing
    // angles that matter most. The realtime samples set it before they call.
    glm_vec3_copy(eye, cam->position);
    glm_vec3_copy(target, cam->target);

    ry_updCameraLookAt(cam, eye, target, (vec3){ 0, 1, 0 });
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
            max_dice = 600;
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

    printf("ORRERY  %dx%d  ss %d (%dx%d)  passes %d  shading rate %.2fpx\n",
        out_w, out_h, ss, rw, rh, passes, shade_rate);

    enum RY_RENDERER_OPTIONS options = RY_ENABLE_RENDER_BUFFER | RY_ENABLE_DEPTH_BUFFER | RY_ENABLE_RASTERIZER_BUFFER;
    struct ryRenderer *renderer = ry_newRenderer(rw, rh, options);

    struct ryCamera *camera = ry_newCamera(CAM_FOV, (mfloat_t)rw / (mfloat_t)rh, 0.05f, 200.0f);

    // the sun is the key, and it really is at the centre of the mechanism
    glm_vec3_copy((vec3){ 0, 0, 0 }, g_light[0].pos);
    glm_vec3_copy((vec3){ 1.0f, 0.72f, 0.36f }, g_light[0].color);
    g_light[0].power = 2.05f;
    g_light[0].directional = 0;

    // a cool rim from behind left, to peel the rings off the backdrop
    glm_vec3_copy((vec3){ -0.75f, 0.42f, -0.62f }, g_light[1].pos);
    glm_vec3_copy((vec3){ 0.42f, 0.56f, 0.85f }, g_light[1].color);
    g_light[1].power = 1.05f;
    g_light[1].directional = 1;

    // and a weak warm fill from camera left, so the near side is not solid black
    glm_vec3_copy((vec3){ 0.68f, 0.30f, 0.66f }, g_light[2].pos);
    glm_vec3_copy((vec3){ 0.72f, 0.54f, 0.34f }, g_light[2].color);
    g_light[2].power = 0.62f;
    g_light[2].directional = 1;

    buildScene();

    mfloat_t *accum = (mfloat_t *)calloc((size_t)out_w * out_h * 3, sizeof(mfloat_t));
    const int comps = renderer->components;

    const clock_t t_start = clock();

    for (int pass = 0; pass < passes; pass += 1) {
        // stratified in time, Halton on the lens and the subpixel offset
        const mfloat_t ft = ((mfloat_t)pass + halton(pass + 1, 5)) / (mfloat_t)passes;
        const mfloat_t t = ft * SHUTTER;

        // concentric disc from two Halton dimensions
        const mfloat_t r = sqrt(halton(pass + 1, 2));
        const mfloat_t th = halton(pass + 1, 3) * (mfloat_t)M_PI * 2;
        const mfloat_t lx = r * cos(th), ly = r * sin(th);

        const mfloat_t jx = halton(pass + 1, 7) - 0.5f;
        const mfloat_t jy = halton(pass + 1, 11) - 0.5f;

        updateScene(t);
        setupCamera(camera, lx, ly, jx, jy, rw, rh);

        ry_clrRendererStats(renderer);
        ry_clrRendererDepthBuffer(renderer);
        ry_clrRendererRenderBuffer(renderer);
        ry_clrRendererAlphaBuffer(renderer);

        ry_render(renderer, camera, g_scene);

        // linearize and box filter down into the accumulator. The renderbuffer
        // is display encoded by the rasterizer, and averaging display values
        // would be averaging the wrong quantity -- srgbToLinear is the exact
        // inverse of what it wrote, so this round trips cleanly.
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

        // written as it converges, so a long render can be watched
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
