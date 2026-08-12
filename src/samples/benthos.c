/**
 * BENTHOS : an offline render of a hydrothermal vent field, 2600 metres down.
 *
 * The abyssal plain is the largest habitat on the planet and almost all of it
 * is empty. Then you come over a rise and there is a vent field: a few hundred
 * square metres of chimneys venting water at 350 degrees, and around them the
 * densest animal community anywhere on Earth, all of it living off chemistry
 * rather than sunlight. Nothing here has ever seen the sun. The only light in
 * this frame is the one the camera brought with it.
 *
 * That single fact drives everything:
 *
 *   - THE LAMP IS AT THE EYE. There is no key light, no fill, no sky. A lamp
 *     at the eye falls off as one over distance squared, so the picture has a
 *     hard limit -- four metres is bright, ten is dim, twenty-five is a blue
 *     suggestion and past that is nothing. Depth in this frame is not drawn by
 *     perspective, it is drawn by that falloff.
 *
 *   - THE WATER IS NOT CLEAR. Seawater eats red about six times faster than
 *     blue, so absorption is per-channel and everything more than a few metres
 *     off has already lost its warmth. The chimneys are rust-coloured up close
 *     and slate-blue at fifteen metres, and that is not a colour grade, it is
 *     three numbers in a Beer-Lambert term.
 *
 *   - AND THE WATER SCATTERS BACK. A lamp beside the eye lights the water
 *     between you and everything else, which is why every ROV frame ever shot
 *     has that veil in it. It is integrated along the ray from a table built
 *     at startup rather than marched per pixel.
 *
 * The parts:
 *
 *   - the FLOOR is pillow basalt with a network of fissures cut into it. The
 *     cracks are a thresholded ridged field, and the same function that cuts
 *     them is asked where to put the bubble streams and the vents, so the
 *     bubbles come out of the cracks rather than near them.
 *   - the FUMAROLES are dripstone chimneys, each with a plume above it built as
 *     five nested transparent tubes. Nested shells are how you make smoke out
 *     of surfaces, and they only work because the A-buffer will sort them --
 *     five shells seen from an angle is ten fragments deep before anything else
 *     in the frame is counted.
 *   - the BUBBLE STREAMS come up out of the fissures in chains, wobbling, and
 *     they are moving during the shutter, so they blur for free.
 *   - the LIFE is tube worms, mussels, anemones, crabs and sea lilies, all of
 *     it packed round the vents the way it actually is -- the community is
 *     built on the chemistry, so the density is a function of how close the
 *     nearest vent is and nothing else.
 *   - out past the lamp there is SOMETHING ELSE. Its body is a shape you are
 *     not sure you saw, its arms come forward into the light with two rows of
 *     photophores down each of them, and its eyes are two red points. Red,
 *     because red is the one colour that does not carry down here -- which is
 *     why the few animals that use it can hunt by a light nothing else can see.
 *   - and the PLANKTON. Every mote is a camera-facing quad drawn at its own
 *     CIRCLE OF CONFUSION, so a mote half a metre from the lens is a soft disc
 *     and one at eight metres is a point. There are only a dozen or so near
 *     enough to be discs, on purpose: a frame full of soft circles is a frame
 *     with nothing in it.
 *
 * Usage : benthos [--preview] [--passes N] [--width N] [-o out.png]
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
static int out_h = 960;
static int ss = 2;
static int passes = 40;
static mfloat_t shade_rate = 1.30f;
static const char *out_path = "benthos.png";

// ---- camera ----
// Wide and close. A vent field is a cramped place and the lamp does not reach
// far enough to justify a long lens.
#define CAM_FOV 52.0f
#define APERTURE 0.030f
// Short. The bubbles are the fastest thing in the frame and they are also the
// smallest: over a long shutter a one-centimetre bubble smears across ten
// centimetres of column and every pass paints it somewhere else, so what
// accumulates is a faint vertical wash rather than a bubble. A twentieth of a
// second moves one about a radius, which is a bubble with a little motion in it.
#define SHUTTER 0.055f

#define CAM_HEIGHT 1.80f
#define FOCUS_DIST 3.40f

static vec3 cam_pos = { 0, 0, 8.0f };
static vec3 cam_look = { 0, 0, -3.0f };

// ---- the lamp ----
// One light, on the camera, pointing where the camera points.
#define LAMP_POWER 44.0f
#define LAMP_CONE 2.30f
#define LAMP_R 1.000f
#define LAMP_G 0.965f
#define LAMP_B 0.900f

// ---- the water ----
// Extinction per metre, per channel. Red goes first; this is most of why the
// abyss looks the way it does.
#define SIG_R 0.235f
#define SIG_G 0.088f
#define SIG_B 0.052f

// how much of what the lamp puts into the water comes back at the eye
#define SCATTER 0.0038f

#define G_NEAR 0.55f
#define G_FAR 130.0f
#define G_SLABS 15
#define G_COLS 7
#define G_HALF 1.05f

#define VENTS 9
#define PLUME_SHELLS 5

#define BUBBLES 1500
#define WORMS 430
#define MUSSELS 950
#define ANEMONES 150
#define CRABS 34
#define CRINOIDS 30
#define MOTES 320

// the circle of confusion is computed from the real aperture, but only about
// half of it: the accumulated lens jitter puts the other half on for us, and a
// disc convolved with a disc is a much prettier bokeh than either alone
#define BOKEH_K 0.42f

static mfloat_t g_t = 0;
static vec3 g_cam_right = { 1, 0, 0 };
static vec3 g_cam_up = { 0, 1, 0 };
static vec3 g_cam_fwd = { 0, 0, -1 };
static vec3 g_eye = { 0, 0, 0 };
static mfloat_t g_focus = FOCUS_DIST;

enum { KIND_FLOOR = 0, KIND_CHIMNEY, KIND_PLUME, KIND_SHIMMER, KIND_BUBBLE,
       KIND_TUBE, KIND_GILL, KIND_MUSSEL, KIND_STALK, KIND_CROWN,
       KIND_CRAB, KIND_LEG, KIND_LILY, KIND_LILY_ARM,
       KIND_MANTLE, KIND_ARM, KIND_EYE, KIND_MOTE };

struct fx_data {
    void (*eval_geom)(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv);
    void *eval_user_data;
    mat4 model;

    int kind;
    vec3 albedo;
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
};

#define FX_MAX_OBJECTS 11000

struct fan_conf {
    mfloat_t d0, d1, c0, c1;
};

struct vent_conf {
    vec3 base;
    mfloat_t h, rad, lean, seed;
};

struct plume_conf {
    struct vent_conf *vent;
    mfloat_t shell;          // 0 at the core, 1 at the outside
    mfloat_t seed;
};

struct bubble_conf {
    vec3 base;
    mfloat_t rad, rise, sway, col, seed;
};

struct worm_conf {
    vec3 base;
    mfloat_t h, rad, lean, seed;
};

struct mussel_conf {
    mfloat_t rad, gape, seed;
};

struct anem_conf {
    mfloat_t h, rad, seed;
    int arms;
    vec3 tint;
};

struct crab_conf {
    mfloat_t rad, seed;
};

struct crinoid_conf {
    mfloat_t h, seed;
    int arms;
};

struct mote_conf {
    vec3 p;
    mfloat_t size, bright, sway, drift, seed;
    mfloat_t warm;
};

// ---- whatever that is, out past the lamp ----
struct beast_conf {
    vec3 pos;
    mfloat_t scale, yaw, seed;
};

struct arm_conf {
    struct beast_conf *b;
    mfloat_t a0, len, thick, curl, phase, seed;
};

static struct fx_object g_items[FX_MAX_OBJECTS];
static int g_item_count = 0;
static int g_transparent_count = 0;

static struct rySceneNode *g_scene;

static struct fan_conf g_fan[G_SLABS * G_COLS];
static int g_fan_count = 0;

static struct vent_conf g_vent[VENTS];
static int g_vent_count = 0;

static struct plume_conf g_plume[VENTS * PLUME_SHELLS];
static int g_plume_count = 0;

static struct bubble_conf g_bubble[BUBBLES];
static int g_bubble_count = 0;

static struct worm_conf g_worm[WORMS];
static int g_worm_count = 0;

static struct mussel_conf g_mussel[MUSSELS];
static int g_mussel_count = 0;

static struct anem_conf g_anem[ANEMONES];
static int g_anem_count = 0;

static struct crab_conf g_crab[CRABS];
static int g_crab_count = 0;

static struct crinoid_conf g_crinoid[CRINOIDS];
static int g_crinoid_count = 0;

static struct mote_conf g_mote[MOTES];
static int g_mote_count = 0;

#define BEAST_ARMS 8
static struct beast_conf g_beast;
static struct arm_conf g_arm[BEAST_ARMS];
static int g_arm_count = 0;

// ---- small math ----
static mfloat_t clamp01(mfloat_t x) { return x < 0 ? 0 : (x > 1 ? 1 : x); }
static mfloat_t mixf(mfloat_t a, mfloat_t b, mfloat_t t) { return a + (b - a) * t; }

static mfloat_t smooth01(mfloat_t x) {
    x = clamp01(x);
    return x * x * (3.0f - 2.0f * x);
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

static mfloat_t ridge2(mfloat_t x, mfloat_t y, int octaves) {
    mfloat_t sum = 0, amp = 0.5f, norm = 0, w = 1;

    for (int i = 0; i < octaves; i += 1) {
        mfloat_t n = 1 - fabs(vnoise2(x, y) * 2 - 1);
        n = n * n;

        sum += n * amp * clamp01(w);
        norm += amp;
        w = n * 2.2f;

        amp *= 0.52f;
        x *= 2.07f; y *= 2.03f;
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

// see ORRERY: the direct rasterizer path casts to unsigned char with no clamp,
// so every shader here has to land inside [0,1] on its own
#define EXPOSURE 1.00f

static void tonemap3(mfloat_t *c) {
    for (int i = 0; i < 3; i += 1) {
        const mfloat_t x = c[i] < 0 ? 0 : c[i] * EXPOSURE;
        c[i] = x / (1 + x);
    }
}

// ============================================================================
// THE WATER
// ============================================================================
//
// Two effects and they pull opposite ways. Absorption takes light OUT of the
// ray on its way to the eye, per channel and exponentially; backscatter puts
// light IN, all along the ray, because the lamp is lighting the water itself.
// Near the eye the second one wins, which is why the bottom of every ROV frame
// is a bright grey veil and not black.
//
// The scatter integral has a one-over-t-squared in it from the lamp falloff and
// an exponential from the round trip, and it is wanted at every shaded point of
// every micropolygon. It only depends on distance, so it is integrated once at
// startup into a table.
#define SCAT_N 512
#define SCAT_MAX 90.0f

static vec3 g_scat[SCAT_N];

static void buildScatter(void) {
    const vec3 sig = { SIG_R, SIG_G, SIG_B };
    const vec3 lamp = { LAMP_R, LAMP_G, LAMP_B };

    vec3 acc = { 0, 0, 0 };

    const int sub = 24;
    const mfloat_t dt = (SCAT_MAX / (mfloat_t)(SCAT_N - 1)) / (mfloat_t)sub;

    glm_vec3_copy(acc, g_scat[0]);

    for (int i = 1; i < SCAT_N; i += 1) {
        const mfloat_t t0 = (mfloat_t)(i - 1) * (SCAT_MAX / (mfloat_t)(SCAT_N - 1));

        for (int s = 0; s < sub; s += 1) {
            const mfloat_t t = t0 + ((mfloat_t)s + 0.5f) * dt;

            for (int k = 0; k < 3; k += 1) {
                // out from the lamp and back to the eye is two trips through
                // the same water, hence the factor of two in the exponent
                acc[k] += SCATTER * lamp[k] * exp(-2.0f * sig[k] * t)
                        / (t * t + 0.30f) * dt;
            }
        }

        glm_vec3_copy(acc, g_scat[i]);
    }
}

static void scatterAt(mfloat_t dist, mfloat_t *out) {
    const mfloat_t u = clamp01(dist / SCAT_MAX) * (SCAT_N - 1);
    const int i = (int)u;
    const int j = i + 1 < SCAT_N ? i + 1 : SCAT_N - 1;
    const mfloat_t f = u - (mfloat_t)i;

    for (int k = 0; k < 3; k += 1) {
        out[k] = mixf(g_scat[i][k], g_scat[j][k], f);
    }
}

// how hard the lamp is pointing at a given direction
static mfloat_t lampCone(const mfloat_t *dir) {
    const mfloat_t c = clamp01(glm_vec3_dot((mfloat_t *)dir, g_cam_fwd));
    return 0.055f + 0.945f * pow(c, LAMP_CONE);
}

// what the lamp delivers to a point, before any surface term
static void lampAt(const mfloat_t *wp, mfloat_t *out, mfloat_t *dist_out,
    mfloat_t *dir_out) {
    vec3 v;
    glm_vec3_sub((mfloat_t *)wp, g_eye, v);

    const mfloat_t d = sqrt(glm_vec3_norm2(v));
    const mfloat_t inv = d > 1e-5f ? 1.0f / d : 0;

    vec3 dir = { v[0] * inv, v[1] * inv, v[2] * inv };

    const mfloat_t fall = LAMP_POWER / (d * d + 0.30f) * lampCone(dir);

    out[0] = LAMP_R * fall * exp(-SIG_R * d);
    out[1] = LAMP_G * fall * exp(-SIG_G * d);
    out[2] = LAMP_B * fall * exp(-SIG_B * d);

    if (dist_out) {
        *dist_out = d;
    }
    if (dir_out) {
        glm_vec3_copy(dir, dir_out);
    }
}

// the ray home: absorb what is on the surface, then add what the water in
// front of it is giving back
static void applyWater(mfloat_t *color, mfloat_t dist, const mfloat_t *dir) {
    color[0] *= exp(-SIG_R * dist);
    color[1] *= exp(-SIG_G * dist);
    color[2] *= exp(-SIG_B * dist);

    vec3 s;
    scatterAt(dist, s);

    const mfloat_t cone = lampCone(dir);

    for (int i = 0; i < 3; i += 1) {
        color[i] += s[i] * cone;
    }
}

// ============================================================================
// THE FLOOR
// ============================================================================
//
// Pillow basalt: lava extruded under enough pressure that it never explodes,
// so it comes out as a heap of overlapping bulges with sediment settled into
// the gaps. And then it cracks.
static mfloat_t fissure(mfloat_t x, mfloat_t z) {
    // A thresholded ridged field. The ridges of ridged noise are LINES, which
    // is exactly what a crack network is -- so the same function that cuts the
    // cracks can be asked where they are, and buildBubbles() and buildVents()
    // both do, instead of scattering their own and hoping.
    // The frequency here is not cosmetic. At one crack every twelve metres the
    // whole near field can fall between two of them -- and it did: every bubble
    // stream in the scene ended up past eight metres, which is exactly where a
    // one-over-d-squared lamp has stopped being able to light a one-centimetre
    // bubble. A network on a two-metre scale puts cracks under the camera.
    const mfloat_t n = ridge2(x * 0.42f + 4.0f, z * 0.42f, 4);
    return smooth01((n - 0.70f) * 7.0f);
}

static mfloat_t ventNear(mfloat_t x, mfloat_t z) {
    mfloat_t best = 1e9f;

    for (int i = 0; i < g_vent_count; i += 1) {
        const mfloat_t dx = x - g_vent[i].base[0], dz = z - g_vent[i].base[2];
        const mfloat_t d = sqrt(dx * dx + dz * dz);

        if (d < best) {
            best = d;
        }
    }

    return best;
}

static mfloat_t floorHeight(mfloat_t x, mfloat_t z) {
    // the broad shape of the terrace
    mfloat_t h = (fbm2(x * 0.030f + 3.0f, z * 0.030f, 4) - 0.5f) * 3.4f;

    // pillows. Raising a bumpy field to a power under one flattens the tops and
    // steepens the sides, which is the difference between lava pillows and a
    // duvet.
    const mfloat_t p = fbm2(x * 0.62f, z * 0.62f + 7.0f, 3);
    h += pow(clamp01(p), 0.55f) * 0.42f;

    h += (fbm2(x * 2.10f, z * 2.10f + 2.0f, 3) - 0.5f) * 0.085f;

    // the fissures, and a lip of chilled lava standing either side of them
    const mfloat_t fis = fissure(x, z);
    h += 0.075f * smooth01((fis - 0.05f) * 4.0f) * (1 - fis);
    h -= 0.55f * fis * fis;

    // and the mounds the vents have built themselves
    for (int i = 0; i < g_vent_count; i += 1) {
        const mfloat_t dx = x - g_vent[i].base[0], dz = z - g_vent[i].base[2];
        const mfloat_t d = sqrt(dx * dx + dz * dz);
        const mfloat_t r = g_vent[i].rad * 7.5f;

        h += g_vent[i].h * 0.22f * pow(clamp01(1 - d / r), 2.2f);
    }

    return h;
}

static void fanEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct fan_conf *c = (struct fan_conf *)user_data;

    const mfloat_t d = c->d0 + (c->d1 - c->d0) * nv;
    const mfloat_t t = c->c0 + (c->c1 - c->c0) * nu;
    const mfloat_t half = G_HALF * d;

    const mfloat_t x = g_eye[0] + g_cam_fwd[0] * d + g_cam_right[0] * half * t;
    const mfloat_t z = g_eye[2] + g_cam_fwd[2] * d + g_cam_right[2] * half * t;

    p[0] = x;
    p[1] = floorHeight(x, z);
    p[2] = z;
    p[3] = 1;
}

// ============================================================================
// THE FUMAROLES
// ============================================================================
//
// A black smoker builds itself: the vent water is saturated with metal
// sulphides, they come out of solution the instant they hit two-degree
// seawater, and they build a chimney out of their own precipitate. So the shape
// is dripstone, not rock -- lumpy, re-entrant, running with ledges, and usually
// several spires off one mound.
static void chimneyEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct vent_conf *c = (struct vent_conf *)user_data;

    const mfloat_t a = nu * 6.283185f;
    const mfloat_t h = nv;

    // sampled on the circle, not the angle, so the surface meets itself at
    // nu = 1 rather than showing a joint down one side
    const mfloat_t lump = ridge2(cos(a) * 2.0f + c->seed, sin(a) * 2.0f + h * 3.4f, 4);
    const mfloat_t drip = fbm2(cos(a) * 4.5f + c->seed * 2.0f, sin(a) * 4.5f + h * 9.0f, 3);

    // several spires off the one mound: the height each bearing tops out at is
    // its own, so the silhouette is broken and not a cone with grooves in it
    const mfloat_t spire = ridge2(cos(a) * 1.35f + c->seed * 1.7f, sin(a) * 1.35f, 3);
    const mfloat_t top = 0.46f + 0.54f * pow(clamp01(spire), 1.15f);

    const mfloat_t prof = pow(clamp01(1 - h / top), 0.40f);

    mfloat_t r = c->rad * prof * (0.46f + 0.88f * lump);

    // the ledges. Sulphide accretes in shelves, and the shelves are what stops
    // a chimney reading as a termite mound.
    r *= 1 + 0.16f * smooth01(sin(h * 26.0f + c->seed) * 2.0f) * (0.4f + 0.6f * drip);
    r *= 1 + 0.10f * (drip - 0.5f);

    const mfloat_t lean = c->lean * h * h;

    p[0] = cos(a) * r + lean;
    p[1] = h * c->h;
    p[2] = sin(a) * r + lean * 0.6f;
    p[3] = 1;
}

// ---- the plume ----
// Smoke made of surfaces: seven tubes inside one another, each bigger and
// fainter than the last. It is the oldest trick there is for volume without a
// volume renderer, and it lives or dies on the compositor -- seven nested
// transparent shells seen from an angle means every pixel has up to fourteen
// fragments to put in order. That is the A-buffer's entire job.
static void plumeEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct plume_conf *c = (struct plume_conf *)user_data;
    struct vent_conf *v = c->vent;

    const mfloat_t a = nu * 6.283185f;
    const mfloat_t h = nv;

    // the column widens as it rises and slows, and it wanders as it goes
    const mfloat_t rise = h * v->h * 2.1f;

    const mfloat_t turb = fbm2(h * 3.2f + c->seed, g_t * 0.55f + c->seed * 2.0f, 3);
    const mfloat_t turb2 = fbm2(h * 3.2f + c->seed * 3.0f, g_t * 0.55f - c->seed, 3);

    const mfloat_t wander = h * h * v->h * 1.6f;

    const mfloat_t cx = v->lean + (turb - 0.5f) * wander;
    const mfloat_t cz = v->lean * 0.6f + (turb2 - 0.5f) * wander;

    // the radius of THIS shell: the core is tight, the outside is the ragged
    // edge of the plume
    const mfloat_t spread = v->rad * (0.55f + 1.45f * pow(h, 0.80f));
    const mfloat_t r = spread * (0.30f + 0.70f * c->shell)
                     * (1 + 0.30f * (fbm2(cos(a) * 2.4f + c->seed, sin(a) * 2.4f + h * 4.0f, 3) - 0.5f));

    p[0] = cx + cos(a) * r;
    p[1] = v->h + rise;
    p[2] = cz + sin(a) * r;
    p[3] = 1;
}

// the shimmer right at the mouth, where the water is 350 degrees and has not
// mixed yet: no smoke, just a hot lens
static void shimmerEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct vent_conf *c = (struct vent_conf *)user_data;

    const mfloat_t a = nu * 6.283185f;
    const mfloat_t h = nv;

    const mfloat_t wob = 1 + 0.22f * sin(h * 9.0f + g_t * 6.0f + c->seed)
                           + 0.14f * sin(h * 17.0f - g_t * 4.0f + c->seed * 2);

    const mfloat_t r = c->rad * (0.30f + 0.45f * h) * wob;

    p[0] = c->lean + cos(a) * r;
    p[1] = c->h + h * c->h * 0.55f;
    p[2] = c->lean * 0.6f + sin(a) * r;
    p[3] = 1;
}

// ---- the bubbles ----
static void bubbleEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct bubble_conf *c = (struct bubble_conf *)user_data;

    vec4 s;
    ry_spherePoint(s, nu, nv);

    // A bubble this size is not a sphere and not a cap either -- it is a
    // wobbling ellipsoid, and the wobble is out of phase with the rise, which
    // is what makes a stream of them read as gas and not as beads.
    const mfloat_t ph = g_t * 5.5f + c->seed;
    const mfloat_t sq = 1 + 0.20f * sin(ph);

    const mfloat_t y = c->base[1] + fmod(g_t * c->rise + c->seed, c->col);
    const mfloat_t t = (y - c->base[1]) / c->col;

    p[0] = c->base[0] + s[0] * c->rad / sq + sin(ph * 0.7f) * c->sway * t;
    p[1] = y + s[1] * c->rad * sq;
    p[2] = c->base[2] + s[2] * c->rad / sq + cos(ph * 0.83f) * c->sway * t;
    p[3] = 1;
}

// ============================================================================
// THE LIFE
// ============================================================================
//
// Everything here eats hydrogen sulphide, one way or another, so everything
// here lives within a few metres of a vent. The placement functions all ask
// ventNear() and nothing else; the community lays itself out.

// Riftia: a chitin tube, cream-white, ringed with growth, with a blood-red
// plume out of the top. The tube is not straight -- it grew toward the water.
static void tubeEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct worm_conf *c = (struct worm_conf *)user_data;

    const mfloat_t a = nu * 6.283185f;
    const mfloat_t t = nv;

    const mfloat_t ring = 1 + 0.055f * sin(t * 46.0f + c->seed)
                            + 0.028f * sin(t * 113.0f - c->seed * 2);

    const mfloat_t r = c->rad * (1 - t * 0.30f) * ring;

    const mfloat_t bend = c->lean * t * t;

    p[0] = cos(a) * r + cos(c->seed) * bend;
    p[1] = t * c->h;
    p[2] = sin(a) * r + sin(c->seed) * bend;
    p[3] = 1;
}

static void gillEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct worm_conf *c = (struct worm_conf *)user_data;

    const mfloat_t a = nu * 6.283185f;
    const mfloat_t t = nv;

    // the plume: a soft cone of fronds, opening as it goes, closing at the tip
    const mfloat_t frond = 0.70f + 0.30f * fabs(sin(a * 7.0f + c->seed));

    const mfloat_t prof = sin(clamp01(t) * (mfloat_t)M_PI * 0.92f + 0.08f);
    const mfloat_t r = c->rad * 2.70f * prof * frond;

    const mfloat_t bend = c->lean;
    const mfloat_t sway = sin(g_t * 1.6f + c->seed) * c->rad * 1.1f;

    p[0] = cos(a) * r + cos(c->seed) * bend + sway;
    p[1] = c->h + t * c->rad * 5.8f;
    p[2] = sin(a) * r + sin(c->seed) * bend;
    p[3] = 1;
}

// a bivalve: two valves, gaping a little, ribbed
static void musselEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct mussel_conf *c = (struct mussel_conf *)user_data;

    // nu runs round one valve and back down the other, so the two halves and
    // the gape between them are one closed surface
    const mfloat_t g = nu * 2.0f;
    const int half = (int)g;
    const mfloat_t w = (g - (mfloat_t)half) * 2 - 1;

    const mfloat_t t = nv;

    // the outline: a teardrop, wide at the lip and drawn to a point at the hinge
    const mfloat_t len = t;
    const mfloat_t wide = sin(clamp01(t) * (mfloat_t)M_PI * 0.86f + 0.14f) * 0.62f;

    const mfloat_t rib = 1 + 0.055f * sin(w * 9.0f + t * 3.0f);

    const mfloat_t side = (half ? -1.0f : 1.0f);
    const mfloat_t bulge = sqrt(clamp01(1 - w * w)) * (0.30f + c->gape * t);

    p[0] = w * wide * c->rad * rib;
    p[1] = side * bulge * c->rad;
    p[2] = (len - 0.42f) * c->rad * 2.1f;
    p[3] = 1;
}

// ---- radial fans, and the sheet between the spokes ----
//
// A crown of tentacles, a fan of crinoid arms and a set of crab legs are all
// the same construction: nu walks the arms, nv runs out along one. And all
// three come back wrong the obvious way, because the dicer joins the last
// column of arm k to the first column of arm k+1 whatever the eval thinks it
// is doing. Those joins are quads spanning the entire gap between two adjacent
// spokes, so a ring of thin tentacles composites into a solid disc and an
// anemone renders as a mushroom.
//
// Tapering the arm to nothing at each end does not fix it: the join sits at
// full RADIUS however thin the arm has become. What works is what the grass in
// PTREYES does -- build a flat card, put the arm's real outline in the ALPHA,
// and let the joins land outside that outline and be tested away.
static void stalkEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct anem_conf *c = (struct anem_conf *)user_data;

    const mfloat_t a = nu * 6.283185f;
    const mfloat_t t = nv;

    const mfloat_t r = c->rad * (1.35f - 0.55f * t) * (1 + 0.09f * sin(a * 6.0f + t * 4.0f + c->seed));

    p[0] = cos(a) * r;
    p[1] = t * c->h;
    p[2] = sin(a) * r;
    p[3] = 1;
}

static void crownEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct anem_conf *c = (struct anem_conf *)user_data;

    const mfloat_t g = nu * (mfloat_t)c->arms;
    const int arm = (int)g;
    const mfloat_t w = (g - (mfloat_t)arm) * 2 - 1;

    const mfloat_t a = c->seed + (mfloat_t)arm * (6.283185f / c->arms);
    const mfloat_t t = nv;

    // out, and DOWN: tentacles that only reach outward all end at the same
    // height and the crown closes over into a cap
    const mfloat_t reach = t * c->rad * 3.0f;
    const mfloat_t droop = t * t * c->rad * 1.85f
                         + sin(g_t * 1.1f + a * 2.0f) * c->rad * 0.18f * t;

    const mfloat_t wid = c->rad * 0.17f;

    p[0] = cos(a) * reach - sin(a) * w * wid;
    p[1] = c->h + reach * 0.34f - droop;
    p[2] = sin(a) * reach + cos(a) * w * wid;
    p[3] = 1;
}

// a vent crab: flat carapace, and eight legs out of a separate surface
static void crabEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct crab_conf *c = (struct crab_conf *)user_data;

    vec4 s;
    ry_spherePoint(s, nu, nv);

    p[0] = s[0] * c->rad * 1.25f;
    p[1] = s[1] * c->rad * 0.46f + c->rad * 0.40f;
    p[2] = s[2] * c->rad * 1.05f * (1 + 0.18f * s[0] * s[0]);
    p[3] = 1;
}

static void legEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct crab_conf *c = (struct crab_conf *)user_data;

    const int LEGS = 8;

    const mfloat_t g = nu * (mfloat_t)LEGS;
    const int leg = (int)g;
    const mfloat_t w = (g - (mfloat_t)leg) * 2 - 1;

    // legs alternate side and fan fore and aft
    const mfloat_t side = (leg & 1) ? -1.0f : 1.0f;
    const mfloat_t rank = (mfloat_t)(leg >> 1) / 3.0f - 0.5f;

    const mfloat_t a = side * (0.55f + 0.55f * fabs(rank)) + (rank > 0 ? 0.35f : -0.35f);

    const mfloat_t t = nv;
    const mfloat_t wid = c->rad * 0.075f;

    // out, then down: the knee is the bend in the height, nothing else
    const mfloat_t reach = t * c->rad * 2.3f;
    const mfloat_t knee = sin(clamp01(t) * (mfloat_t)M_PI) * c->rad * 0.62f;

    p[0] = side * cos(a) * reach * 1.15f;
    p[1] = c->rad * 0.42f + knee - t * t * c->rad * 0.55f + w * wid;
    p[2] = rank * c->rad * 1.5f + sin(a) * reach * 0.55f;
    p[3] = 1;
}

// a sea lily: a long stalk and a fan of arms, held up into whatever current
// there is
static void lilyStalkEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct crinoid_conf *c = (struct crinoid_conf *)user_data;

    const mfloat_t a = nu * 6.283185f;
    const mfloat_t t = nv;

    const mfloat_t r = c->h * 0.015f * (1 - t * 0.35f)
                     * (1 + 0.20f * sin(t * 60.0f + c->seed));

    const mfloat_t bend = t * t * c->h * 0.20f;
    const mfloat_t sway = sin(g_t * 0.9f + c->seed) * t * t * c->h * 0.045f;

    p[0] = cos(a) * r + cos(c->seed) * bend + sway;
    p[1] = t * c->h;
    p[2] = sin(a) * r + sin(c->seed) * bend;
    p[3] = 1;
}

static void lilyArmEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct crinoid_conf *c = (struct crinoid_conf *)user_data;

    const mfloat_t g = nu * (mfloat_t)c->arms;
    const int arm = (int)g;
    const mfloat_t w = (g - (mfloat_t)arm) * 2 - 1;

    const mfloat_t a = c->seed * 2.0f + (mfloat_t)arm * (6.283185f / c->arms);
    const mfloat_t t = nv;

    // The arms CURL UP. Lifting them on a sine peaks and then flattens, so
    // every arm tops out at the same height and the basket closes into a plate.
    // A squared lift accelerates the whole way, which is the open filter fan a
    // crinoid actually holds into the current.
    const mfloat_t reach = t * c->h * 0.26f;
    const mfloat_t lift = t * t * c->h * 0.28f;

    const mfloat_t wid = c->h * 0.0085f;

    const mfloat_t bend = c->h * 0.20f;
    const mfloat_t sway = sin(g_t * 0.9f + c->seed) * c->h * 0.045f;

    p[0] = cos(c->seed) * bend + sway + cos(a) * reach - sin(a) * w * wid;
    p[1] = c->h + lift;
    p[2] = sin(c->seed) * bend + sin(a) * reach + cos(a) * w * wid;
    p[3] = 1;
}

// ============================================================================
// AND SOMETHING OUT PAST THE LAMP
// ============================================================================
//
// There is a limit to how far the light reaches and the interesting thing to
// put at that limit is something that does not need it.
//
// The mantle is nearly invisible on purpose: at fourteen metres the lamp
// delivers about a two-hundredth of what it puts on the near worms, so a body
// with a dark albedo is a shape you are not sure you saw. What IS visible is
// the part it makes itself. The EYES are two points of bioluminescence, and
// they are blue-green for the same reason every biological light in the deep
// ocean is blue-green: it is the only part of the spectrum that survives the
// trip. Make them yellow and they go out at nine metres, and the sample would
// have proved it with SIG_R rather than asserted it.
//
// The arms come forward out of that dark and INTO the lamp, which is the whole
// point of the composition -- the near end of a tentacle is lit and detailed
// and the far end of it is gone.
static void mantleEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct beast_conf *c = (struct beast_conf *)user_data;

    vec4 s;
    ry_spherePoint(s, nu, nv);

    // a mantle: drawn out to a point behind, blunt and heavy at the head
    const mfloat_t t = clamp01(s[2] * 0.5f + 0.5f);
    const mfloat_t taper = 0.30f + 0.70f * pow(1 - t, 0.55f);

    const mfloat_t breathe = 1 + 0.045f * sin(g_t * 1.4f + c->seed);

    p[0] = s[0] * c->scale * 0.62f * taper * breathe;
    p[1] = s[1] * c->scale * 0.55f * taper * breathe + c->scale * 0.30f;
    p[2] = s[2] * c->scale * 1.45f;
    p[3] = 1;
}

static void eyeEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    (void)user_data;
    ry_spherePoint(p, nu, nv);
}

static void armEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct arm_conf *c = (struct arm_conf *)user_data;

    const mfloat_t ang = nu * 6.283185f;
    const mfloat_t t = nv;

    const mfloat_t reach = c->len * pow(t, 0.88f);

    // the waver, which grows along the arm because the tip is thinner and has
    // less to hold it
    const mfloat_t lat = sin(t * 3.4f + c->phase + g_t * 0.55f) * c->curl * t * t;
    const mfloat_t vert = sin(t * 2.3f + c->phase * 1.7f + g_t * 0.42f) * c->curl * 0.85f * t * t;

    const mfloat_t ca = cos(c->a0), sa = sin(c->a0);

    vec3 axis = {
        ca * reach - sa * lat,
        // Arcs UP over the middle of its reach and comes down again. Arms that
        // run out level get lost in the worm canopy at exactly the distance
        // they are best lit; arching them puts the whole length against the
        // dark water instead.
        c->b->scale * 0.10f + vert
            + sin(t * (mfloat_t)M_PI) * c->b->scale * 0.34f
            - t * t * c->b->scale * 0.34f,
        sa * reach + ca * lat
    };

    // tapering to nothing, with the sucker rows as a ripple in the radius
    const mfloat_t r = c->thick * pow(clamp01(1 - t), 0.62f)
                     * (1 + 0.13f * sin(t * 44.0f + c->seed));

    // the cross-section is taken perpendicular to the arm's bearing, which is
    // near enough to perpendicular to the arm: it runs outward far faster than
    // it wanders
    p[0] = axis[0] - sa * cos(ang) * r;
    p[1] = axis[1] + sin(ang) * r;
    p[2] = axis[2] + ca * cos(ang) * r;
    p[3] = 1;
}

// ============================================================================
// THE PLANKTON                                            (and the A-buffer)
// ============================================================================
//
// This is the part worth reading. Accumulating jittered lens samples gives
// correct depth of field for everything in the frame, but it needs a LOT of
// samples before a big blur circle stops looking like a scatter of copies --
// forty passes spread over a hundred-pixel disc is forty dots, not a disc.
//
// So a mote does not rely on it. Each one is a quad turned to face the camera
// and sized to its OWN circle of confusion: the disc a point at distance d
// makes through an aperture of radius R focused at f is
//
//     r = R * |d - f| / f
//
// measured at the mote itself, which is a quad this eval can just build. Draw
// that, and forty passes are plenty -- the accumulated jitter only has to
// soften an edge that is already the right size.
//
// They are transparent, they are additive, and there are a couple of thousand
// of them at every distance from twenty-five centimetres to forty metres, so
// the near field is a deep stack of overlapping discs that has to be sorted
// per pixel and composited in order. Which is the whole point.
static void moteCenter(struct mote_conf *c, mfloat_t *out) {
    const mfloat_t ph = g_t * 0.9f + c->seed;

    out[0] = c->p[0] + sin(ph * 1.7f) * c->sway;
    out[1] = c->p[1] - g_t * c->drift + sin(ph * 1.1f) * c->sway * 0.7f;
    out[2] = c->p[2] + cos(ph * 1.3f) * c->sway;
}

static mfloat_t moteRadius(struct mote_conf *c, const mfloat_t *q) {
    vec3 v;
    glm_vec3_sub((mfloat_t *)q, g_eye, v);

    const mfloat_t d = sqrt(glm_vec3_norm2(v));

    return c->size + BOKEH_K * APERTURE * fabs(d - g_focus) / g_focus;
}

static void moteEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct mote_conf *c = (struct mote_conf *)user_data;

    vec3 q;
    moteCenter(c, q);

    const mfloat_t r = moteRadius(c, q);

    const mfloat_t a = (nu * 2 - 1) * r, b = (nv * 2 - 1) * r;

    for (int i = 0; i < 3; i += 1) {
        p[i] = q[i] + g_cam_right[i] * a + g_cam_up[i] * b;
    }
    p[3] = 1;
}

// ============================================================================
// shading
// ============================================================================
static void benthosShader(mfloat_t *rgba, struct ryShader *shader, struct ryCamera *camera,
    struct ryShaderParams *params) {
    struct fx_data *data = (struct fx_data *)shader->user_data;

    const mfloat_t u = params->uv[0], v = params->uv[1];

    mfloat_t alpha = shader->transparent ? data->alpha : 1;
    vec4 base = { data->albedo[0], data->albedo[1], data->albedo[2], 1 };

    // ---- the motes take a short cut ----
    // They have no normal worth computing and no surface response; they are a
    // disc of light and a falloff. Doing them first keeps three eval calls and
    // a cross product off the most numerous object in the scene.
    if (data->kind == KIND_MOTE) {
        struct mote_conf *c = (struct mote_conf *)data->eval_user_data;

        const mfloat_t ax = u * 2 - 1, ay = v * 2 - 1;
        const mfloat_t rr = sqrt(ax * ax + ay * ay);

        if (rr > 1) {
            rgba[0] = rgba[1] = rgba[2] = rgba[3] = 0;
            return;
        }

        vec3 q;
        moteCenter(c, q);

        const mfloat_t r = moteRadius(c, q);

        // A real bokeh disc is not a blob: it is nearly flat across the middle
        // with a bright ring at the edge, because the lens is a hole and not a
        // gaussian. That ring is most of why out-of-focus points read as
        // BOKEH and not as a soft-focus filter.
        const mfloat_t edge = smooth01((rr - 0.62f) / 0.32f);
        const mfloat_t cut = 1 - smooth01((rr - 0.86f) / 0.15f);

        mfloat_t prof = cut * (0.74f + 0.62f * edge * (1 - smooth01((rr - 0.95f) / 0.05f)));

        // spreading a fixed amount of light over a bigger disc makes it
        // fainter, which is what stops the near ones burning out
        // A point spread over a disc is fainter by the ratio of the areas.
        // Applied literally that is one over r squared and the near motes
        // vanish; applied not at all they are a wall of white. This exponent is
        // the compromise, and it is the single knob that decides whether the
        // frame reads as plankton or as lens flare.
        const mfloat_t spread = clamp01(pow(c->size / r, 1.55f));
        prof *= 0.10f + 0.90f * spread;

        vec3 lamp;
        mfloat_t dist;
        vec3 dir;
        lampAt(q, lamp, &dist, dir);

        // most of it is snow catching the lamp; a few are alive and making
        // their own light, which the lamp cannot explain
        for (int i = 0; i < 3; i += 1) {
            base[i] = lamp[i] * c->bright;
        }

        base[0] += c->warm * 0.26f;
        base[1] += c->warm * 0.72f;
        base[2] += c->warm * 0.95f;

        for (int i = 0; i < 3; i += 1) {
            base[i] *= exp(-(i == 0 ? SIG_R : i == 1 ? SIG_G : SIG_B) * dist);
        }

        tonemap3(base);

        const mfloat_t a = clamp01(prof * data->alpha);

        rgba[0] = base[0] * a;
        rgba[1] = base[1] * a;
        rgba[2] = base[2] * a;
        rgba[3] = a;
        return;
    }

    // ---- the cutouts ----
    // Tentacles, crinoid arms and crab legs are flat cards whose real outline
    // lives here. Doing it before the geometry is evaluated is not tidiness:
    // most of the area of these cards is the sheet between two adjacent arms,
    // and none of that area should cost three eval calls and a cross product.
    if (data->kind == KIND_CROWN || data->kind == KIND_LILY_ARM || data->kind == KIND_LEG) {
        const mfloat_t g = u * data->k0;
        const mfloat_t w = fabs((g - floor(g)) * 2 - 1);

        // a spoke drawn to a point, and the joins sit at w = 1 where nothing
        // survives
        const mfloat_t taper = data->kind == KIND_LEG
            ? pow(clamp01(1.02f - v), 0.30f)
            : pow(clamp01(1.02f - v), 0.55f);

        if (w > taper) {
            rgba[0] = rgba[1] = rgba[2] = rgba[3] = 0;
            return;
        }
    }

    // ---- geometry and normal ----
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

    vec3 lamp, viewDir;
    mfloat_t dist;
    lampAt(wp, lamp, &dist, viewDir);

    vec3 toEye;
    glm_vec3_negate_to(viewDir, toEye);

    if (glm_vec3_dot(n, toEye) < 0) {
        glm_vec3_negate(n);
    }

    vec3 spec = { 0, 0, 0 };
    mfloat_t translucent = 0;
    mfloat_t gloss = 0;

    if (data->kind == KIND_FLOOR) {
        const mfloat_t fis = fissure(p0[0], p0[2]);
        const mfloat_t near = ventNear(p0[0], p0[2]);

        // fresh basalt is nearly black and slightly blue; it is one of the
        // darkest natural surfaces there is
        const mfloat_t grain = fbm2(p0[0] * 5.5f, p0[2] * 5.5f + 3.0f, 4);

        base[0] = 0.048f * (0.42f + 1.20f * grain);
        base[1] = 0.050f * (0.42f + 1.20f * grain);
        base[2] = 0.058f * (0.42f + 1.20f * grain);

        // sediment settles in the flats and nowhere else, so it follows the
        // normal rather than being scattered about
        const mfloat_t flat = pow(clamp01(n[1]), 3.0f);
        const mfloat_t silt = flat * smooth01((fbm2(p0[0] * 0.9f + 11.0f, p0[2] * 0.9f, 3) - 0.42f) * 3.4f);

        base[0] = mixf(base[0], 0.118f, silt * 0.80f);
        base[1] = mixf(base[1], 0.106f, silt * 0.80f);
        base[2] = mixf(base[2], 0.092f, silt * 0.80f);

        // ---- the mat ----
        // The white round the vents is a bacterial mat, and it is white because
        // it is elemental sulphur. It grows where the chemistry is, which is
        // to say near a vent and along the cracks, so it is painted by the same
        // two functions that shape the ground.
        const mfloat_t chem = clamp01(1 - near / 9.0f);
        const mfloat_t patch = fbm2(p0[0] * 1.7f + 21.0f, p0[2] * 1.7f, 4);
        const mfloat_t mat = smooth01((chem * 1.15f + fis * 0.55f + patch * 0.55f - 0.86f) * 3.6f);

        base[0] = mixf(base[0], 0.480f, mat);
        base[1] = mixf(base[1], 0.452f, mat);
        base[2] = mixf(base[2], 0.386f, mat);

        // and iron oxide staining downstream of it
        const mfloat_t rust = smooth01((chem * 0.9f + patch * 0.8f - 0.78f) * 4.0f) * (1 - mat);
        base[0] = mixf(base[0], 0.330f, rust * 0.75f);
        base[1] = mixf(base[1], 0.148f, rust * 0.75f);
        base[2] = mixf(base[2], 0.052f, rust * 0.75f);

        // down in the crack it is hot, and hot is the one thing down here that
        // makes its own light
        const mfloat_t glow = fis * fis * clamp01(1 - near / 14.0f);
        spec[0] += glow * 0.230f;
        spec[1] += glow * 0.062f;
        spec[2] += glow * 0.012f;
    } else if (data->kind == KIND_CHIMNEY) {
        const mfloat_t soot = fbm2(p0[0] * 7.0f + data->seed, p0[1] * 7.0f, 4);
        const mfloat_t band = fbm2(p0[1] * 2.2f + data->seed, (p0[0] + p0[2]) * 1.1f, 3);

        vec3 dark = { 0.085f, 0.066f, 0.058f };
        vec3 ochre = { 0.340f, 0.165f, 0.062f };

        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(dark[i], ochre[i], smooth01((band - 0.44f) * 2.4f));
            base[i] *= 0.62f + 0.72f * soot;
        }

        // anhydrite and pyrite: the surface glitters where it is fresh
        gloss = 0.35f * smooth01((soot - 0.58f) * 5.0f);

        // and the mat creeps up the base of it
        const mfloat_t skirt = smooth01((0.20f - p0[1] / (data->k0 > 0.01f ? data->k0 : 1)) * 4.0f);
        const mfloat_t crust = smooth01((fbm2(p0[0] * 3.0f + 5.0f, p0[1] * 3.0f, 3) - 0.50f) * 4.0f);

        base[0] = mixf(base[0], 0.520f, skirt * crust * 0.7f);
        base[1] = mixf(base[1], 0.495f, skirt * crust * 0.7f);
        base[2] = mixf(base[2], 0.430f, skirt * crust * 0.7f);
    } else if (data->kind == KIND_PLUME) {
        struct plume_conf *c = (struct plume_conf *)data->eval_user_data;

        const mfloat_t up = clamp01(v);

        // Smoke is not lit, it is TRANSMITTING -- the lamp is behind the eye,
        // so what comes back off a plume is mostly forward scatter through its
        // near face plus whatever the lamp puts on it. Treating it as a diffuse
        // surface makes it look like a rock.
        const mfloat_t dens = smooth01(up / 0.09f)
                            * (1 - smooth01((up - 0.18f) / 0.95f))
                            * (1 - c->shell * 0.55f);

        vec3 smoke = { 0.072f, 0.050f, 0.043f };

        for (int i = 0; i < 3; i += 1) {
            base[i] = smoke[i] * (0.35f + 0.65f * dens);
        }

        // hot and mineral-bright at the throat, cooling as it climbs
        const mfloat_t hot = pow(1 - clamp01(up * 3.2f), 2.0f);
        base[0] += hot * 0.120f;
        base[1] += hot * 0.038f;
        base[2] += hot * 0.012f;

        alpha = data->alpha * dens * (0.35f + 0.65f * fbm2(u * 5.0f + data->seed, up * 4.0f - g_t * 0.7f, 3));

        for (int i = 0; i < 3; i += 1) {
            base[i] = base[i] * (0.30f + 0.70f * clamp01(lamp[i] * 0.55f));
        }

        applyWater(base, dist, viewDir);
        tonemap3(base);

        alpha = clamp01(alpha);

        rgba[0] = base[0] * alpha; rgba[1] = base[1] * alpha;
        rgba[2] = base[2] * alpha; rgba[3] = alpha;
        return;
    } else if (data->kind == KIND_SHIMMER) {
        // Water at 350 degrees has a different refractive index from water at
        // two, so the mouth of a vent has a visible LENS over it before there
        // is any smoke at all. There is no refraction here to bend anything
        // through, so what is drawn is the thing refraction does to the eye: a
        // thin, warm, turbulent brightening that breaks up whatever is behind.
        const mfloat_t up = clamp01(v);
        const mfloat_t churn = fbm2(u * 7.0f + data->seed, up * 6.0f - g_t * 2.6f, 3);

        // fades in off the mouth and out again before the top, so neither end
        // of the tube shows as a rim -- an open cylinder read as a length of
        // pale pipe standing over the vent
        const mfloat_t ends = smooth01(up / 0.12f) * (1 - smooth01((up - 0.30f) / 0.70f));

        const mfloat_t a = clamp01(ends * (0.35f + 0.90f * churn) * data->alpha);

        base[0] = 0.230f; base[1] = 0.150f; base[2] = 0.115f;

        applyWater(base, dist, viewDir);
        tonemap3(base);

        rgba[0] = base[0] * a; rgba[1] = base[1] * a;
        rgba[2] = base[2] * a; rgba[3] = a;
        return;
    } else if (data->kind == KIND_BUBBLE) {
        // A bubble is a mirror with a hole in it, and physically nearly all of
        // what it does is at the RIM, where the angle is grazing and the
        // reflection goes to one. Shaded that way it is correct and it is also
        // invisible: these are eight millimetres across at two metres, so the
        // ring is well under a pixel wide and averages away to nothing.
        //
        // What a small bubble actually looks like in a lamp is a bright dot,
        // because the whole sphere is throwing light back one way or another --
        // reflected off the front, refracted through, bounced off the far wall.
        // So the Fresnel term keeps a floor under it and the lamp's own image
        // gets a wide lobe, and a bubble reads at four pixels instead of
        // needing forty.
        const mfloat_t ndv = clamp01(glm_vec3_dot(n, toEye));
        const mfloat_t fres = 0.26f + 0.74f * pow(1 - ndv, 2.5f);

        base[0] = base[1] = base[2] = 0;

        for (int i = 0; i < 3; i += 1) {
            spec[i] += lamp[i] * fres * 0.55f;
        }

        // the lamp itself, seen in the bubble
        const mfloat_t pip = pow(ndv, 22.0f);
        for (int i = 0; i < 3; i += 1) {
            spec[i] += lamp[i] * pip * 0.85f;
        }

        alpha = clamp01(data->alpha * (0.46f + 0.54f * fres));

        for (int i = 0; i < 3; i += 1) {
            base[i] = spec[i];
        }

        applyWater(base, dist, viewDir);
        tonemap3(base);

        rgba[0] = base[0] * alpha; rgba[1] = base[1] * alpha;
        rgba[2] = base[2] * alpha; rgba[3] = alpha;
        return;
    } else if (data->kind == KIND_TUBE) {
        const mfloat_t ring = fbm2(v * 60.0f + data->seed, u * 3.0f, 3);

        const mfloat_t pale = 0.62f + 0.55f * hash1(data->seed * 3.7f);

        base[0] = 0.430f * (0.66f + 0.52f * ring) * pale;
        base[1] = 0.392f * (0.66f + 0.52f * ring) * pale;
        base[2] = 0.330f * (0.66f + 0.52f * ring) * pale;

        // the older tubes are fouled at the base
        const mfloat_t foul = smooth01((0.30f - v) * 3.4f)
                            * smooth01((fbm2(u * 6.0f + data->seed, v * 8.0f, 3) - 0.44f) * 3.0f);
        base[0] = mixf(base[0], 0.120f, foul * 0.75f);
        base[1] = mixf(base[1], 0.098f, foul * 0.75f);
        base[2] = mixf(base[2], 0.072f, foul * 0.75f);

        gloss = 0.22f;
    } else if (data->kind == KIND_GILL) {
        // Haemoglobin, and a great deal of it -- this is the reddest thing in
        // the ocean and the reason is that it has to carry sulphide as well as
        // oxygen. It is also thin, so it glows through.
        const mfloat_t tip = clamp01(v);

        base[0] = mixf(0.230f, 0.400f, tip);
        base[1] = mixf(0.018f, 0.038f, tip);
        base[2] = mixf(0.020f, 0.036f, tip);

        translucent = 0.45f;
        gloss = 0.18f;
    } else if (data->kind == KIND_MUSSEL) {
        struct mussel_conf *c = (struct mussel_conf *)data->eval_user_data;

        const mfloat_t rib = fbm2(v * 22.0f + c->seed, u * 4.0f, 3);

        base[0] = 0.062f * (0.60f + 0.85f * rib);
        base[1] = 0.056f * (0.60f + 0.85f * rib);
        base[2] = 0.050f * (0.60f + 0.85f * rib);

        // worn to nacre along the growth edge
        const mfloat_t worn = smooth01((v - 0.72f) * 4.0f);
        base[0] = mixf(base[0], 0.270f, worn * 0.6f);
        base[1] = mixf(base[1], 0.262f, worn * 0.6f);
        base[2] = mixf(base[2], 0.240f, worn * 0.6f);

        gloss = 0.40f;
    } else if (data->kind == KIND_STALK) {
        struct anem_conf *c = (struct anem_conf *)data->eval_user_data;

        for (int i = 0; i < 3; i += 1) {
            base[i] = c->tint[i] * 0.42f;
        }
        translucent = 0.45f;
    } else if (data->kind == KIND_CROWN) {
        struct anem_conf *c = (struct anem_conf *)data->eval_user_data;

        const mfloat_t tip = clamp01(v);

        for (int i = 0; i < 3; i += 1) {
            base[i] = c->tint[i] * (0.55f + 0.85f * tip);
        }
        translucent = 0.90f;
    } else if (data->kind == KIND_EYE) {
        // Not lit -- LIT FROM INSIDE, and RED, which is the interesting choice.
        //
        // Almost every biological light in the deep ocean is blue-green, and it
        // is blue-green because that is the only window seawater leaves open:
        // by ten metres SIG_R has taken red down to about one part in a hundred
        // while blue is still at a fifth. Red does not travel down here -- and
        // a handful of predators use exactly that, carrying a red lamp that
        // nothing else in the ocean can see and hunting by it.
        //
        // So a red eye has to be close and it has to be fierce. The emission is
        // two hundred times the green to come back red at all after the round
        // trip, and what survives is two small hot points rather than a pair of
        // lanterns. The physics is doing the work here: move the animal out to
        // twenty metres and it simply goes out.
        const mfloat_t rr = clamp01(glm_vec3_dot(n, toEye));

        // a hard little disc with a hotter pupil, not a shaded ball
        const mfloat_t core = pow(rr, 0.45f);
        const mfloat_t pupil = pow(rr, 6.0f);

        base[0] = base[1] = base[2] = 0;

        spec[0] = core * 130.0f + pupil * 340.0f;
        spec[1] = core * 0.480f + pupil * 1.400f;
        spec[2] = core * 0.130f + pupil * 0.370f;

        for (int i = 0; i < 3; i += 1) {
            base[i] = spec[i];
        }

        applyWater(base, dist, viewDir);
        tonemap3(base);

        rgba[0] = base[0]; rgba[1] = base[1];
        rgba[2] = base[2]; rgba[3] = 1;
        return;
    } else if (data->kind == KIND_MANTLE || data->kind == KIND_ARM) {
        const mfloat_t skin = fbm2(u * 8.0f + data->seed, v * 8.0f, 4);

        base[0] = 0.210f * (0.55f + 0.85f * skin);
        base[1] = 0.072f * (0.55f + 0.85f * skin);
        base[2] = 0.085f * (0.55f + 0.85f * skin);

        // photophores: two rows of them down every arm, which is what makes the
        // parts of it that the lamp never reaches still readable
        const mfloat_t row = pow(fabs(cos(u * 6.283185f)), 24.0f);
        const mfloat_t bead = pow(clamp01(sin(v * 120.0f + data->seed) * 0.5f + 0.5f), 26.0f);

        const mfloat_t lit = row * bead * (data->kind == KIND_ARM ? 1.0f : 0.35f);

        spec[0] += lit * 0.10f;
        spec[1] += lit * 0.62f;
        spec[2] += lit * 0.55f;

        gloss = 0.28f;
    } else if (data->kind == KIND_CRAB || data->kind == KIND_LEG) {
        const mfloat_t sh = fbm2(u * 9.0f + data->seed, v * 9.0f, 3);

        // The vent crabs are blind and unpigmented -- there is nothing down
        // here to see them, so there is nothing to hide from.
        base[0] = 0.560f * (0.70f + 0.50f * sh);
        base[1] = 0.505f * (0.70f + 0.50f * sh);
        base[2] = 0.450f * (0.70f + 0.50f * sh);

        gloss = 0.30f;
    } else {
        // the sea lilies: bone-coloured and thin enough to light through
        base[0] = 0.470f; base[1] = 0.435f; base[2] = 0.395f;
        translucent = 0.55f;
        gloss = 0.15f;
    }

    // ---- the light ----
    const mfloat_t nl = clamp01(glm_vec3_dot(n, toEye));

    for (int i = 0; i < 3; i += 1) {
        base[i] = base[i] * lamp[i] * (0.045f + 0.955f * nl);
    }

    // what comes through a thin thing, which is warmer than what bounces off it
    if (translucent > 0) {
        const mfloat_t through = pow(1 - nl, 2.0f) * translucent;

        base[0] += data->albedo[0] * 0 + lamp[0] * through * 0.42f;
        base[1] += lamp[1] * through * 0.30f;
        base[2] += lamp[2] * through * 0.26f;
    }

    if (gloss > 0) {
        // the lamp is at the eye, so the half vector is the normal's own axis
        // and the highlight is wherever the surface faces us squarely
        const mfloat_t sp = pow(nl, 34.0f) * gloss;

        for (int i = 0; i < 3; i += 1) {
            base[i] += lamp[i] * sp;
        }
    }

    for (int i = 0; i < 3; i += 1) {
        base[i] += spec[i];
    }

    applyWater(base, dist, viewDir);
    tonemap3(base);

    rgba[0] = base[0] * alpha;
    rgba[1] = base[1] * alpha;
    rgba[2] = base[2] * alpha;
    rgba[3] = alpha;
}

// ============================================================================
// scene
// ============================================================================
static struct fx_object *addObject(
    void (*eval)(void *, mfloat_t *, mfloat_t, mfloat_t), void *eval_ud,
    int kind, enum BlendMode blend, int transparent, mfloat_t alpha,
    mfloat_t rate, mint_t dice, mfloat_t *pos, mfloat_t *scale, mfloat_t *rot) {
    if (g_item_count >= FX_MAX_OBJECTS) {
        fprintf(stderr, "benthos: out of object slots (%d)\n", FX_MAX_OBJECTS);
        exit(1);
    }

    struct fx_object *it = &g_items[g_item_count++];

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
    it->data->normal_eps = 0.0012f;
    it->data->normal_eps_v = 0.0012f;
    it->data->seed = hash1((mfloat_t)g_item_count * 3.3f) * 30.0f;
    glm_vec3_copy((vec3){ 0.25f, 0.25f, 0.24f }, it->data->albedo);
    glm_mat4_identity(it->data->model);

    it->shader = ry_newShader(benthosShader);
    it->shader->mode = FILL;
    it->shader->side = DOUBLE;
    it->shader->shading = FLAT;
    it->shader->blend = blend;
    it->shader->transparent = transparent;
    it->shader->depth_write = (transparent || blend != NORMAL) ? 0 : 1;
    it->shader->user_data = (void *)it->data;

    if (transparent || blend != NORMAL) {
        g_transparent_count += 1;
    }

    it->obj = ry_newObject(pos, scale, rot ? rot : (vec3){ 0, 0, 0 });
    it->obj->grid = it->grid;
    it->obj->shader = it->shader;

    ry_addSceneNodeObject(g_scene, it->obj);

    return it;
}

static void buildFloor(void) {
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

            const mint_t dice = i < 6 ? 560 : (i < 10 ? 320 : 150);

            struct fx_object *o = addObject(fanEval, c, KIND_FLOOR, NORMAL, 0, 1,
                shade_rate, dice, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);

            // a fixed metric step, not a fixed uv step: the slabs are graded,
            // so one uv step is a different number of metres in each of them
            const mfloat_t ext_v = c->d1 - c->d0;
            const mfloat_t ext_u = (c->c1 - c->c0) * G_HALF * (c->d0 + c->d1) * 0.5f;

            o->data->normal_eps = 0.022f / (ext_u > 0.001f ? ext_u : 0.001f);
            o->data->normal_eps_v = 0.022f / (ext_v > 0.001f ? ext_v : 0.001f);
        }

        d = d1;
    }
}

// the vents have to exist before the floor is asked for its height, since the
// mounds are part of the height field and the life is placed off it
static void placeVents(void) {
    for (int i = 0; i < VENTS; i += 1) {
        const mfloat_t f = (mfloat_t)i * 2.31f + 3.0f;

        // The first one is the hero and it is placed, not scattered: a vent
        // field with every chimney at fifteen metres is a field of dark smudges,
        // because the lamp has already given up by then.
        const mfloat_t ahead = i == 0 ? 3.45f
                             : (7.5f + (mfloat_t)i * 3.3f + hash1(f * 1.7f) * 3.0f);
        const mfloat_t side = i == 0 ? -1.40f
                             : (hash1(f * 3.1f) * 2 - 1) * (2.5f + ahead * 0.42f);

        struct vent_conf *c = &g_vent[g_vent_count++];

        glm_vec3_copy((vec3){ cam_pos[0] + side, 0, cam_pos[2] - ahead }, c->base);

        c->h = i == 0 ? 2.35f : (1.35f + hash1(f * 5.3f) * 1.90f);
        c->rad = i == 0 ? 0.38f : (0.24f + hash1(f * 7.1f) * 0.30f);
        c->lean = (hash1(f * 9.7f) - 0.5f) * 0.55f;
        c->seed = hash1(f * 11.3f) * 24.0f;
    }
}

static void buildVents(void) {
    for (int i = 0; i < g_vent_count; i += 1) {
        struct vent_conf *c = &g_vent[i];

        c->base[1] = floorHeight(c->base[0], c->base[2]) - c->h * 0.06f;

        struct fx_object *o = addObject(chimneyEval, c, KIND_CHIMNEY, NORMAL, 0, 1,
            shade_rate, 420, c->base, (vec3){ 1, 1, 1 },
            (vec3){ 0, hash1(c->seed) * 360.0f, 0 });
        o->grid->step_u = 1.0f / 40.0f;
        o->grid->step_v = 1.0f / 46.0f;
        o->data->seed = c->seed;
        o->data->k0 = c->h;
        o->data->normal_eps = 0.0020f;
        o->data->normal_eps_v = 0.0020f;

        // the hot lens over the mouth
        struct fx_object *sh = addObject(shimmerEval, c, KIND_SHIMMER, ADDITIVE, 1, 0.16f,
            shade_rate * 1.6f, 120, c->base, (vec3){ 1, 1, 1 }, NULL);
        sh->shader->alpha_test = 0.004f;
        sh->data->seed = c->seed;

        // and the plume: shells from the outside in, so the list the compositor
        // gets is already close to sorted
        for (int s = PLUME_SHELLS - 1; s >= 0; s -= 1) {
            struct plume_conf *pc = &g_plume[g_plume_count++];

            pc->vent = c;
            pc->shell = (mfloat_t)s / (mfloat_t)(PLUME_SHELLS - 1);
            pc->seed = c->seed + (mfloat_t)s * 1.7f;

            // Alpha per shell has to be divided by the number of shells, not
            // chosen for one: five nested surfaces seen edge-on are ten layers
            // deep, and at any alpha that looks right on its own they composite
            // to solid.
            struct fx_object *p = addObject(plumeEval, pc, KIND_PLUME, NORMAL, 1,
                0.115f, shade_rate * 1.8f, 200, c->base, (vec3){ 1, 1, 1 }, NULL);
            p->grid->step_u = 1.0f / 26.0f;
            p->grid->step_v = 1.0f / 30.0f;
            p->shader->alpha_test = 0.004f;
            p->data->seed = pc->seed;
        }
    }
}

// ---- the bubble streams ----
static void buildBubbles(void) {
    // A stream, not a scattering. Every bubble gets its own object, but they
    // are issued in runs from ONE point on a crack with their phases spread
    // evenly up the column -- so what rises is a chain of gas leaving a vent,
    // which is what a fissure does, rather than a fog of beads over the floor.
    for (int i = 0; i < BUBBLES * 30 && g_bubble_count < BUBBLES; i += 1) {
        const mfloat_t f = (mfloat_t)i * 1.371f + 5.0f;

        const mfloat_t ahead = 1.2f + pow(hash1(f * 1.7f), 2.4f) * 12.0f;
        const mfloat_t side = (hash1(f * 3.1f) * 2 - 1) * (1.4f + ahead * 0.66f);

        const mfloat_t x = cam_pos[0] + side;
        const mfloat_t z = cam_pos[2] - ahead;

        // out of the CRACKS. Asking the same function that cut them is the
        // whole reason the streams line up along them instead of dusting the
        // floor at random.
        // A lower bar than the one the FLOOR uses. Gas comes out of hairline
        // cracks as well as the ones wide enough to be worth cutting into the
        // height field, and holding the streams to the visible trenches puts
        // them all in the middle distance where the lamp cannot reach them.
        if (fissure(x, z) < 0.13f) {
            continue;
        }

        const mfloat_t gy = floorHeight(x, z) + 0.015f;

        const mfloat_t col = 0.65f + hash1(f * 5.3f) * 1.75f;
        const mfloat_t rise = 0.38f + hash1(f * 7.1f) * 0.48f;
        const mfloat_t sway = 0.014f + hash1(f * 9.7f) * 0.038f;

        const int run = 7 + (int)(hash1(f * 11.3f) * 15);

        for (int k = 0; k < run && g_bubble_count < BUBBLES; k += 1) {
            struct bubble_conf *c = &g_bubble[g_bubble_count++];

            glm_vec3_copy((vec3){ x, gy, z }, c->base);

            // small, and smaller the faster they are going
            c->rad = 0.0105f + pow(hash1(f * 13.9f + (mfloat_t)k), 2.1f) * 0.0285f;
            c->rise = rise;
            c->sway = sway;
            c->col = col;

            // evenly up the column, with a nudge so the chain is not a ruler
            c->seed = ((mfloat_t)k / (mfloat_t)run + hash1(f + (mfloat_t)k * 3.7f) * 0.09f)
                    * col;

            struct fx_object *o = addObject(bubbleEval, c, KIND_BUBBLE, NORMAL, 1, 1.0f,
                shade_rate, 60, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
            o->grid->step_u = 1.0f / 12.0f;
            o->grid->step_v = 1.0f / 8.0f;
            o->shader->alpha_test = 0.004f;
            o->data->normal_eps = 0.005f;
            o->data->normal_eps_v = 0.005f;
        }
    }
}

// ---- the community ----
static void buildWorms(void) {
    int placed = 0;

    for (int i = 0; i < WORMS * 16 && placed < WORMS; i += 1) {
        const mfloat_t f = (mfloat_t)i * 2.11f + 9.0f;

        const mfloat_t ahead = 1.9f + pow(hash1(f * 1.7f), 1.5f) * 23.0f;
        const mfloat_t side = (hash1(f * 3.1f) * 2 - 1) * (1.8f + ahead * 0.70f);

        const mfloat_t x = cam_pos[0] + side;
        const mfloat_t z = cam_pos[2] - ahead;

        // Riftia lives where the vent water and the seawater mix and nowhere
        // else -- a metre too far and there is no sulphide, a metre too close
        // and it cooks.
        const mfloat_t near = ventNear(x, z);
        if (near > 4.2f || near < 0.55f) {
            continue;
        }

        // Patchy. Thinning purely on distance to the vent gives an even lawn
        // of worms, and a Riftia colony is nothing like even -- it grows in
        // bushes with bare basalt between them.
        const mfloat_t bush = fbm2(x * 1.5f + 41.0f, z * 1.5f, 3);

        if (hash1(f * 13.1f) > clamp01(1.25f - near / 4.4f)
                              * clamp01((bush - 0.36f) * 3.2f)) {
            continue;
        }

        struct worm_conf *c = &g_worm[g_worm_count++];

        glm_vec3_copy((vec3){ x, floorHeight(x, z) - 0.02f, z }, c->base);

        // tallest right by the vent and stunted at the edge of the colony,
        // because that is where the chemistry runs out
        const mfloat_t vigour = clamp01(1.25f - near / 4.2f);

        c->h = (0.16f + pow(hash1(f * 5.3f), 1.4f) * 0.95f) * (0.45f + 0.75f * vigour);
        c->rad = 0.016f + hash1(f * 7.1f) * 0.014f;
        c->lean = (hash1(f * 9.7f) - 0.5f) * c->h * 0.30f;
        c->seed = hash1(f * 11.3f) * 6.283f;

        struct fx_object *tb = addObject(tubeEval, c, KIND_TUBE, NORMAL, 0, 1,
            shade_rate, 120, c->base, (vec3){ 1, 1, 1 }, NULL);
        tb->grid->step_u = 1.0f / 12.0f;
        tb->grid->step_v = 1.0f / 20.0f;
        tb->data->seed = c->seed;
        tb->data->normal_eps = 0.0035f;
        tb->data->normal_eps_v = 0.0035f;

        struct fx_object *gl = addObject(gillEval, c, KIND_GILL, NORMAL, 0, 1,
            shade_rate, 110, c->base, (vec3){ 1, 1, 1 }, NULL);
        gl->grid->step_u = 1.0f / 24.0f;
        gl->grid->step_v = 1.0f / 10.0f;
        gl->data->seed = c->seed;
        gl->data->normal_eps = 0.0035f;
        gl->data->normal_eps_v = 0.0035f;

        placed += 1;
    }
}

static void buildMussels(void) {
    int placed = 0;

    for (int i = 0; i < MUSSELS * 14 && placed < MUSSELS; i += 1) {
        const mfloat_t f = (mfloat_t)i * 1.77f + 13.0f;

        const mfloat_t ahead = 1.0f + pow(hash1(f * 1.7f), 1.4f) * 26.0f;
        const mfloat_t side = (hash1(f * 3.1f) * 2 - 1) * (2.0f + ahead * 0.72f);

        const mfloat_t x = cam_pos[0] + side;
        const mfloat_t z = cam_pos[2] - ahead;

        const mfloat_t near = ventNear(x, z);
        if (near > 7.5f || near < 1.1f) {
            continue;
        }

        // the beds are beds: clumped, not scattered
        const mfloat_t clump = fbm2(x * 1.1f + 31.0f, z * 1.1f, 3);
        if (hash1(f * 13.1f) > clamp01((clump - 0.34f) * 2.6f) * clamp01(1.4f - near / 7.5f)) {
            continue;
        }

        struct mussel_conf *c = &g_mussel[g_mussel_count++];

        c->rad = 0.028f + hash1(f * 5.3f) * 0.026f;
        c->gape = 0.10f + hash1(f * 7.1f) * 0.22f;
        c->seed = hash1(f * 9.7f) * 20.0f;

        const mfloat_t gy = floorHeight(x, z) + c->rad * 0.18f;

        struct fx_object *o = addObject(musselEval, c, KIND_MUSSEL, NORMAL, 0, 1,
            shade_rate, 90, (vec3){ x, gy, z }, (vec3){ 1, 1, 1 },
            (vec3){ (hash1(f * 15.1f) - 0.5f) * 46.0f,
                    hash1(f * 17.3f) * 360.0f,
                    (hash1(f * 19.1f) - 0.5f) * 46.0f });
        o->grid->step_u = 1.0f / 14.0f;
        o->grid->step_v = 1.0f / 10.0f;
        o->data->normal_eps = 0.004f;
        o->data->normal_eps_v = 0.004f;

        placed += 1;
    }
}

static void buildAnemones(void) {
    static const mfloat_t tints[4][3] = {
        { 0.680f, 0.400f, 0.185f },
        { 0.560f, 0.520f, 0.430f },
        { 0.720f, 0.230f, 0.240f },
        { 0.480f, 0.470f, 0.560f },
    };

    int placed = 0;

    for (int i = 0; i < ANEMONES * 16 && placed < ANEMONES; i += 1) {
        const mfloat_t f = (mfloat_t)i * 2.53f + 17.0f;

        const mfloat_t ahead = 1.2f + pow(hash1(f * 1.7f), 1.3f) * 24.0f;
        const mfloat_t side = (hash1(f * 3.1f) * 2 - 1) * (2.0f + ahead * 0.74f);

        const mfloat_t x = cam_pos[0] + side;
        const mfloat_t z = cam_pos[2] - ahead;

        const mfloat_t near = ventNear(x, z);
        if (near < 2.2f || near > 15.0f) {
            continue;
        }

        struct anem_conf *c = &g_anem[g_anem_count++];

        c->h = 0.070f + hash1(f * 5.3f) * 0.130f;
        c->rad = 0.032f + hash1(f * 7.1f) * 0.036f;
        c->seed = hash1(f * 9.7f) * 6.283f;
        c->arms = 11 + (int)(hash1(f * 11.3f) * 8);

        const int hue = (int)(hash1(f * 13.9f) * 4);
        glm_vec3_copy((mfloat_t *)tints[hue < 0 ? 0 : (hue > 3 ? 3 : hue)], c->tint);

        const mfloat_t gy = floorHeight(x, z) - 0.01f;

        struct fx_object *st = addObject(stalkEval, c, KIND_STALK, NORMAL, 0, 1,
            shade_rate, 90, (vec3){ x, gy, z }, (vec3){ 1, 1, 1 }, NULL);
        st->grid->step_u = 1.0f / 14.0f;
        st->grid->step_v = 1.0f / 8.0f;
        st->data->normal_eps = 0.004f;
        st->data->normal_eps_v = 0.004f;

        struct fx_object *cr = addObject(crownEval, c, KIND_CROWN, NORMAL, 0, 1,
            shade_rate, 130, (vec3){ x, gy, z }, (vec3){ 1, 1, 1 }, NULL);
        cr->grid->step_u = 1.0f / (mfloat_t)(c->arms * 4);
        cr->grid->step_v = 1.0f / 8.0f;
        cr->shader->alpha_test = 0.02f;
        cr->data->k0 = (mfloat_t)c->arms;
        cr->data->normal_eps = 0.003f;
        cr->data->normal_eps_v = 0.003f;

        placed += 1;
    }
}

static void buildCrabs(void) {
    int placed = 0;

    for (int i = 0; i < CRABS * 30 && placed < CRABS; i += 1) {
        const mfloat_t f = (mfloat_t)i * 3.17f + 23.0f;

        const mfloat_t ahead = 1.6f + pow(hash1(f * 1.7f), 1.2f) * 16.0f;
        const mfloat_t side = (hash1(f * 3.1f) * 2 - 1) * (1.8f + ahead * 0.68f);

        const mfloat_t x = cam_pos[0] + side;
        const mfloat_t z = cam_pos[2] - ahead;

        const mfloat_t near = ventNear(x, z);
        if (near < 1.0f || near > 6.5f) {
            continue;
        }

        struct crab_conf *c = &g_crab[g_crab_count++];

        c->rad = 0.038f + hash1(f * 5.3f) * 0.034f;
        c->seed = hash1(f * 7.1f) * 20.0f;

        const mfloat_t gy = floorHeight(x, z);
        const mfloat_t yaw = hash1(f * 9.7f) * 360.0f;

        struct fx_object *bd = addObject(crabEval, c, KIND_CRAB, NORMAL, 0, 1,
            shade_rate, 110, (vec3){ x, gy, z }, (vec3){ 1, 1, 1 },
            (vec3){ 0, yaw, 0 });
        bd->data->seed = c->seed;
        bd->data->normal_eps = 0.004f;
        bd->data->normal_eps_v = 0.004f;

        struct fx_object *lg = addObject(legEval, c, KIND_LEG, NORMAL, 0, 1,
            shade_rate, 120, (vec3){ x, gy, z }, (vec3){ 1, 1, 1 },
            (vec3){ 0, yaw, 0 });
        lg->grid->step_u = 1.0f / 32.0f;
        lg->grid->step_v = 1.0f / 8.0f;
        lg->shader->alpha_test = 0.02f;
        lg->data->k0 = 8.0f;
        lg->data->seed = c->seed;
        lg->data->normal_eps = 0.003f;
        lg->data->normal_eps_v = 0.003f;

        placed += 1;
    }
}

static void buildCrinoids(void) {
    int placed = 0;

    for (int i = 0; i < CRINOIDS * 26 && placed < CRINOIDS; i += 1) {
        const mfloat_t f = (mfloat_t)i * 1.93f + 29.0f;

        const mfloat_t ahead = 2.0f + pow(hash1(f * 1.7f), 1.2f) * 24.0f;
        const mfloat_t side = (hash1(f * 3.1f) * 2 - 1) * (2.2f + ahead * 0.74f);

        const mfloat_t x = cam_pos[0] + side;
        const mfloat_t z = cam_pos[2] - ahead;

        const mfloat_t near = ventNear(x, z);
        if (near < 3.0f) {
            continue;
        }

        struct crinoid_conf *c = &g_crinoid[g_crinoid_count++];

        c->h = 0.42f + hash1(f * 5.3f) * 0.62f;
        c->seed = hash1(f * 7.1f) * 6.283f;
        c->arms = 9 + (int)(hash1(f * 9.7f) * 8);

        const mfloat_t gy = floorHeight(x, z) - 0.02f;

        struct fx_object *st = addObject(lilyStalkEval, c, KIND_LILY, NORMAL, 0, 1,
            shade_rate, 130, (vec3){ x, gy, z }, (vec3){ 1, 1, 1 }, NULL);
        st->grid->step_u = 1.0f / 8.0f;
        st->grid->step_v = 1.0f / 24.0f;
        st->data->normal_eps = 0.004f;
        st->data->normal_eps_v = 0.004f;

        struct fx_object *ar = addObject(lilyArmEval, c, KIND_LILY_ARM, NORMAL, 0, 1,
            shade_rate, 130, (vec3){ x, gy, z }, (vec3){ 1, 1, 1 }, NULL);
        ar->grid->step_u = 1.0f / (mfloat_t)(c->arms * 4);
        ar->grid->step_v = 1.0f / 8.0f;
        ar->shader->alpha_test = 0.02f;
        ar->data->k0 = (mfloat_t)c->arms;
        ar->data->normal_eps = 0.003f;
        ar->data->normal_eps_v = 0.003f;

        placed += 1;
    }
}

// ---- whatever that is ----
static void buildBeast(void) {
    struct beast_conf *b = &g_beast;

    // Far enough out that the lamp barely reaches it, near enough that the arms
    // can come forward into the light. Off to the right, so the vent field
    // keeps the centre.
    const mfloat_t ahead = 13.6f;

    glm_vec3_copy((vec3){ cam_pos[0] + 3.9f, 0, cam_pos[2] - ahead }, b->pos);
    b->pos[1] = floorHeight(b->pos[0], b->pos[2]) + 1.15f;

    b->scale = 1.95f;
    b->yaw = -122.0f;
    b->seed = 4.7f;

    struct fx_object *m = addObject(mantleEval, b, KIND_MANTLE, NORMAL, 0, 1,
        shade_rate, 260, b->pos, (vec3){ 1, 1, 1 }, (vec3){ 0, b->yaw, 0 });
    m->data->seed = b->seed;
    m->data->normal_eps = 0.003f;
    m->data->normal_eps_v = 0.003f;

    // The eyes are the only part of it that is certain, so they are placed off
    // the line to the CAMERA rather than off the mantle's own axis. Hanging
    // them on the body's yaw puts one of them behind the head at almost any
    // angle, and a thing in the dark with one eye is a different animal.
    vec3 toCam = { cam_pos[0] - b->pos[0], 0, cam_pos[2] - b->pos[2] };
    glm_vec3_normalize(toCam);

    vec3 across = { -toCam[2], 0, toCam[0] };

    for (int e = 0; e < 2; e += 1) {
        const mfloat_t side = e ? -1.0f : 1.0f;

        vec3 ep = {
            b->pos[0] + toCam[0] * b->scale * 1.60f + across[0] * side * b->scale * 0.46f,
            b->pos[1] + b->scale * 0.62f,
            b->pos[2] + toCam[2] * b->scale * 1.60f + across[2] * side * b->scale * 0.46f
        };

        struct fx_object *o = addObject(eyeEval, NULL, KIND_EYE, NORMAL, 0, 1,
            shade_rate, 90, ep,
            (vec3){ b->scale * 0.026f, b->scale * 0.026f, b->scale * 0.026f }, NULL);
        o->data->normal_eps = 0.004f;
        o->data->normal_eps_v = 0.004f;
    }

    // ---- and the arms ----
    // Fanned about the bearing to the CAMERA, not about the body's own axis.
    // An arm reaching some other way is a shape crossing the background; an arm
    // reaching down this bearing comes at the eye, so it enters near the middle
    // distance, gets bigger and better lit the whole way, and leaves at the
    // edge of frame. The longest of them finish inside two metres of the lens,
    // which puts them out of focus as well.
    const mfloat_t a_cam = atan2(cam_pos[2] - b->pos[2], cam_pos[0] - b->pos[0]);

    for (int i = 0; i < BEAST_ARMS; i += 1) {
        const mfloat_t f = (mfloat_t)i * 2.71f + 61.0f;

        struct arm_conf *c = &g_arm[g_arm_count++];

        c->b = b;

        const mfloat_t spread = ((mfloat_t)i / (BEAST_ARMS - 1) - 0.5f) * 2.30f;
        c->a0 = a_cam + spread + (hash1(f * 1.7f) - 0.5f) * 0.26f;

        // the ones aimed most nearly at the eye are the ones sent furthest
        const mfloat_t forward = clamp01(1 - fabs(spread) / 1.15f);

        c->len = 6.0f + forward * forward * 10.5f + hash1(f * 3.1f) * 2.6f;
        c->thick = b->scale * (0.072f + hash1(f * 5.3f) * 0.052f);
        c->curl = 0.70f + hash1(f * 7.1f) * 1.60f;
        c->phase = hash1(f * 9.7f) * 6.283f;
        c->seed = hash1(f * 11.3f) * 22.0f;

        struct fx_object *o = addObject(armEval, c, KIND_ARM, NORMAL, 0, 1,
            shade_rate, 300, b->pos, (vec3){ 1, 1, 1 }, NULL);
        o->grid->step_u = 1.0f / 14.0f;
        o->grid->step_v = 1.0f / 60.0f;
        o->data->seed = c->seed;
        o->data->normal_eps = 0.0025f;
        o->data->normal_eps_v = 0.0025f;
    }
}

// ---- the plankton ----
static void buildMotes(void) {
    for (int i = 0; i < MOTES; i += 1) {
        const mfloat_t f = (mfloat_t)i * 1.51f + 31.0f;

        struct mote_conf *c = &g_mote[g_mote_count++];

        // Distributed by distance rather than through the volume, and weighted
        // AWAY from the lens. The temptation with a bokeh trick is to fill the
        // frame with it, and a frame full of soft discs is a frame with nothing
        // in it -- the discs stop being an effect of depth and become the
        // subject. An exponent under one puts a dozen or so inside two metres
        // and leaves the rest as the fine snow they should be.
        const mfloat_t u = hash1(f * 1.7f);
        const mfloat_t ahead = 0.45f + pow(u, 0.80f) * 38.0f;

        const mfloat_t sx = (hash1(f * 3.1f) * 2 - 1);
        const mfloat_t sy = (hash1(f * 5.3f) * 2 - 1);

        // a cone about the view, so they stay in frame at every distance
        const mfloat_t half = 0.30f + ahead * 0.78f;

        vec3 p;
        for (int k = 0; k < 3; k += 1) {
            p[k] = g_eye[k] + g_cam_fwd[k] * ahead
                 + g_cam_right[k] * sx * half
                 + g_cam_up[k] * sy * half;
        }

        glm_vec3_copy(p, c->p);

        c->size = 0.0018f + pow(hash1(f * 7.1f), 2.2f) * 0.0060f;
        c->bright = 0.045f + pow(hash1(f * 9.7f), 1.8f) * 0.160f;
        c->sway = 0.006f + hash1(f * 11.3f) * 0.020f;
        c->drift = 0.010f + hash1(f * 13.9f) * 0.030f;
        c->seed = hash1(f * 17.3f) * 6.283f;

        // one in forty is alive and lit from inside; those are the ones that
        // come out as blue-green discs the lamp cannot account for
        c->warm = hash1(f * 19.7f) > 0.975f
                ? (0.020f + hash1(f * 23.1f) * 0.075f) : 0;

        struct fx_object *o = addObject(moteEval, c, KIND_MOTE, ADDITIVE, 1, 1.0f,
            shade_rate * 2.4f, 24, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);

        // A bokeh disc has no detail in it: four cells across is enough to
        // carry a radial profile, and these are the most numerous object in
        // the scene by an order of magnitude.
        o->grid->step_u = 1.0f / 8.0f;
        o->grid->step_v = 1.0f / 8.0f;
        o->shader->alpha_test = 0.002f;
    }
}

static void buildScene(void) {
    g_scene = ry_newSceneNode();

    buildFloor();
    buildVents();
    buildWorms();
    buildMussels();
    buildAnemones();
    buildCrabs();
    buildCrinoids();
    buildBeast();
    buildBubbles();
    buildMotes();      // last: the transparent haze goes over everything
}

static void updateScene(mfloat_t t) {
    g_t = t;

    ry_updSceneNode(g_scene);

    for (int i = 0; i < g_item_count; i += 1) {
        glm_mat4_mul(g_scene->world, g_items[i].obj->model, g_items[i].data->model);
    }
}

static void setupCamera(struct ryCamera *cam, mfloat_t lx, mfloat_t ly, mfloat_t jx, mfloat_t jy,
    int render_h) {
    vec3 fwd;
    glm_vec3_sub(cam_look, cam_pos, fwd);
    glm_vec3_normalize(fwd);

    const mfloat_t focal = g_focus;

    vec3 right, up;
    glm_vec3_cross(fwd, (vec3){ 0, 1, 0 }, right);
    glm_vec3_normalize(right);
    glm_vec3_cross(right, fwd, up);
    glm_vec3_normalize(up);

    glm_vec3_copy(right, g_cam_right);
    glm_vec3_copy(up, g_cam_up);

    // the fan is anchored to the eye and must not move with the lens
    vec3 flat = { fwd[0], 0, fwd[2] };
    glm_vec3_normalize(flat);
    glm_vec3_copy(flat, g_cam_fwd);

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

// see TIDELINE for why the backdrop is painted rather than diced onto a dome
static void paintWater(struct ryRenderer *renderer, struct ryCamera *camera) {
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

            // Nothing is out there. What fills the frame where no geometry
            // reaches is the whole column of water the lamp is lighting, all
            // the way out, and that is the only reason the background is not
            // solid black.
            vec3 c = { 0, 0, 0 };
            applyWater(c, SCAT_MAX, dir);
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
            out_w = 640; out_h = 480;
            ss = 1;
            passes = 6;
            shade_rate = 3.0f;
        } else if (!strcmp(argv[i], "--passes") && i + 1 < argc) {
            passes = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--width") && i + 1 < argc) {
            out_w = atoi(argv[++i]);
            out_h = (int)(out_w * 0.75f);
        } else if (!strcmp(argv[i], "-o") && i + 1 < argc) {
            out_path = argv[++i];
        } else {
            fprintf(stderr, "usage: %s [--preview] [--passes N] [--width N] [-o out.png]\n", argv[0]);
            return 1;
        }
    }

    const int rw = out_w * ss, rh = out_h * ss;

    printf("BENTHOS  %dx%d  ss %d (%dx%d)  passes %d  shading rate %.2fpx\n",
        out_w, out_h, ss, rw, rh, passes, shade_rate);

    buildScatter();

    // stand on the floor, looking slightly down at the nearest cluster
    placeVents();

    cam_pos[1] = floorHeight(cam_pos[0], cam_pos[2]) + CAM_HEIGHT;
    cam_look[0] = cam_pos[0] + 0.55f;
    cam_look[1] = cam_pos[1] - 0.55f;

    glm_vec3_copy(cam_pos, g_eye);

    enum RY_RENDERER_OPTIONS options = RY_ENABLE_RENDER_BUFFER | RY_ENABLE_DEPTH_BUFFER | RY_ENABLE_RASTERIZER_BUFFER;
    struct ryRenderer *renderer = ry_newRenderer(rw, rh, options);

    struct ryCamera *camera = ry_newCamera(CAM_FOV, (mfloat_t)rw / (mfloat_t)rh, 0.04f, 400.0f);

    setupCamera(camera, 0, 0, 0, 0, rh);
    buildScene();

    printf("  %d objects (%d transparent): %d vents, %d worms, %d mussels, %d anemones,\n"
           "  %d crabs, %d sea lilies, %d bubbles, %d motes\n",
        g_item_count, g_transparent_count, g_vent_count, g_worm_count,
        g_mussel_count, g_anem_count, g_crab_count, g_crinoid_count,
        g_bubble_count, g_mote_count);
    printf("  focus %.2fm, aperture %.3fm -- a mote at 0.30m draws a disc %.3fm across\n",
        g_focus, APERTURE, 2 * BOKEH_K * APERTURE * fabs(0.30f - g_focus) / g_focus);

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

        paintWater(renderer, camera);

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
