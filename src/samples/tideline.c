/**
 * TIDELINE : an offline render. A city bay at the last of the light.
 *
 * The second of the offline samples, and where ORRERY was a still life on a
 * black studio sweep this one is a landscape, which asks the renderer for a
 * completely different set of things. There is no object here you could put on
 * a table: a sea running out four kilometres to the horizon, a sky that has to
 * be a light source rather than a backdrop, towers across the water, and the
 * whole thing held together by one low sun.
 *
 * The sea is the reason the scene exists. It is real displaced geometry, seven
 * Gerstner trains summed -- Gerstner rather than a sum of sines because it
 * moves the surface sideways as well as up, which is what pinches the crests
 * and rounds the troughs and stops water reading as a bedsheet. Diced under the
 * pixel, that buys the one effect you cannot fake:
 *
 *   THE SUN PATH IS NOT A TEXTURE. Nobody draws the glitter. Each micropolygon
 *   on the water takes its normal from a finite difference of the wave function
 *   that displaced it, and the ones that happen to tilt into the sun return a
 *   specular. The road of broken light from the horizon to the shore is
 *   thousands of independent sub-pixel highlights, wide and soft at the horizon
 *   where the slopes are compressed, breaking into separate sparks close in.
 *   It is the same reason it happens on real water, and it falls out of dicing
 *   small enough and shading every micropolygon.
 *
 * The sky is one function, skyColor(direction) -- gradient, sun, mie glow and a
 * cloud deck raymarched one step onto a plane at altitude. That function is
 * called three ways: once by the dome, again by the water for its reflection at
 * the mirror direction (a fresnel reflection of a real sky, with no ray tracer
 * anywhere), and a third time by the haze, so a distant tower fades into
 * exactly the sky that is behind it. One model, so nothing can disagree.
 *
 * The sea is laid out as a fan of trapezoid patches, geometric in distance, so
 * every patch lands about the same size on screen: a metre of water at your
 * feet and a metre at the horizon cannot want the same dice rate, and a single
 * plane would have to serve both. Because the patches share their boundaries
 * exactly and the displacement is a pure function of world position, the fan is
 * watertight.
 *
 * Towers are extruded rectangles with setbacks, their windows lit from a hash
 * so the skyline has some life in it, their glass reflecting the same sky. The
 * flying traffic is what the accumulation is really for: the cars are re-placed
 * and re-diced at every one of the shutter's sample instants, so they draw
 * themselves as genuine streaks with their running lights smeared along the
 * path, rather than as sprites with a gradient stuck behind them.
 *
 * Usage : tideline [--preview] [--passes N] [--width N] [-o out.png]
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
static mfloat_t shade_rate = 1.25f;
static const char *out_path = "tideline.png";

// ---- camera ----
// A long-ish lens: it compresses the towers against the sky the way a real
// photograph of a bay across water does, and it keeps the sun big.
#define CAM_FOV 32.0f
#define APERTURE 0.0085f      // metres; enough to soften the sand at your feet
#define SHUTTER 0.085f

static vec3 cam_pos = { 0.0f, 3.10f, 0.0f };
static vec3 cam_look = { 0.0f, 0.90f, -70.0f };

// ---- the sun ----
// Low, and off to the right of the axis so the glitter road runs diagonally
// into frame instead of splitting it down the middle.
static vec3 g_sun;                            // direction TO the sun
static vec3 g_sun_color = { 1.00f, 0.52f, 0.22f };

#define SUN_ELEV 4.6f                          // degrees above the horizon
#define SUN_AZIM 14.0f                         // degrees right of the view axis

// ---- the world ----
#define SHORE_D 22.0f          // where the sand meets mean sea level
#define BEACH_SLOPE 0.045f
#define SEA_NEAR 16.0f          // the fan starts just inside the sand
#define SEA_FAR 4200.0f
#define SEA_SLABS 14
#define SEA_COLS 6
#define SEA_HALF 0.62f         // fan half width as a fraction of distance
#define SAND_SLABS 3
#define SAND_COLS 4

#define CLOUD_ALT 1900.0f
#define HAZE_DIST 4600.0f

#define WAVE_TRAINS 10
#define TOWER_COUNT 96
#define CAR_COUNT 11

static mfloat_t g_t = 0;

// The sky as a dome light, sampled three ways and cached: at sunset almost all
// the light landing on a horizontal surface arrives from the bright band around
// the horizon, so taking the zenith alone (which is nearly night) leaves the
// beach black. Cached because it depends only on the clock and the sun, and a
// per vertex skyColor call is not cheap.
static vec3 g_sky_amb;

enum { KIND_SKY = 0, KIND_SEA, KIND_SAND, KIND_TOWER, KIND_CAR, KIND_CARGLOW };

struct fx_data {
    void (*eval_geom)(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv);
    void *eval_user_data;
    mat4 model;

    int kind;
    vec3 albedo;
    mfloat_t gloss;
    mfloat_t spec;
    mfloat_t alpha;
    mfloat_t normal_eps;   // in u
    mfloat_t normal_eps_v; // and in v, which is not the same thing on a fan
    mfloat_t seed;
};

struct fx_object {
    struct ryObject *obj;
    struct ryGrid *grid;
    struct ryShader *shader;
    struct fx_data *data;
    struct rySceneNode *node;
};

#define FX_MAX_OBJECTS 320

// one trapezoid of sea or sand. Because the half width is proportional to the
// distance, slab i's far edge and slab i+1's near edge are the same points, so
// the fan has no cracks in it.
struct fan_conf {
    mfloat_t d0, d1;    // distance from the camera, along the view axis
    mfloat_t c0, c1;    // the column's span across the fan, in [-1, 1]
    int is_sand;
};

struct wave {
    mfloat_t dx, dz;    // unit direction
    mfloat_t len;
    mfloat_t amp;
    mfloat_t steep;
    mfloat_t speed;
};

// how badly the sea has been at this one
struct tower_damage {
    mfloat_t shear;          // height fraction the top is broken off at, or 1
    mfloat_t rake;           // how far off level that break runs
    mfloat_t bite_at, bite;  // a chunk out of one face
    mfloat_t dead;           // the fraction of the windows that are dark
    mfloat_t lean;           // degrees off plumb
};

struct tower_conf {
    mfloat_t w, d, h;
    int steps;          // setbacks
    mfloat_t wins_u;    // windows per side
    mfloat_t floors;
    mfloat_t seed;
    mfloat_t lit;
    struct tower_damage dmg;
};

struct car_conf {
    mfloat_t len, wid, hgt;
};

struct car {
    struct rySceneNode *node;
    struct car_conf hull;
    vec3 p0;
    vec3 vel;
    mfloat_t yaw;
    mfloat_t glow;
};

static struct fx_object g_items[FX_MAX_OBJECTS];
static int g_item_count = 0;

static struct rySceneNode *g_scene;
static struct wave g_wave[WAVE_TRAINS];
static struct fan_conf g_fan[SEA_SLABS * SEA_COLS + SAND_SLABS * SAND_COLS];
static int g_fan_count = 0;
static struct tower_conf g_tower[TOWER_COUNT];
static struct car g_car[CAR_COUNT];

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

// see ORRERY: the rasterizer casts to unsigned char with no clamp, so anything
// over 1 wraps rather than clips. With a sun in frame that is not optional.
#define EXPOSURE 0.68f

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

// ---- the sky ----
// One function of direction, and the only description of the light in the
// scene. The dome draws it, the water reflects it and the haze fades into it,
// so a tower on the horizon dissolves into exactly the sky standing behind it.
static mfloat_t cloudDeck(mfloat_t *dir, mfloat_t *shade_out) {
    *shade_out = 0;

    if (dir[1] < 0.006f) {
        return 0;
    }

    // one step of a raymarch: where this direction pierces the cloud plane
    const mfloat_t t = CLOUD_ALT / dir[1];
    const mfloat_t x = dir[0] * t, z = dir[2] * t;

    // the deck itself, plus a second thinner layer sliding over it
    const mfloat_t a = fbm2(x * 0.00042f + g_t * 0.004f, z * 0.00042f, 5);
    const mfloat_t b = fbm2(x * 0.00120f - 40.0f, z * 0.00120f + 17.0f, 4);

    mfloat_t d = clamp01((a - 0.51f) * 2.9f) * (0.55f + 0.65f * b);

    // the deck thins out toward the horizon rather than ending in a hard edge
    d *= sstep(0.006f, 0.055f, dir[1]);

    // how lit the cloud is: the sun is under them, so the undersides catch it
    // where they are thin and the cores stay heavy and blue
    *shade_out = clamp01((0.62f - d) * 1.5f);

    return clamp01(d);
}

// A range on the far side of the bay, forty kilometres out. It is painted into
// the sky rather than built, and that is the right call rather than a shortcut:
// at that distance the haze has taken about ninety-five per cent of it, so what
// survives is a silhouette and a hint of snow. Geometry would cost a great deal
// to deliver a shape three shades off the sky it sits in -- and it would have
// to be diced against a horizon it is already at.
//
// The ridge is a function of bearing alone: several octaves of sines with
// prime-ish ratios, which never repeats over the arc that is visible.
static mfloat_t ridgeHeight(mfloat_t az) {
    // Ridged rather than summed: a plain sum of sines gives a wobble, and a
    // wobble on the horizon reads as a bank of haze. Taking 1 - |sin| and
    // squaring it puts a sharp summit wherever the wave turns over, which is
    // what a skyline is made of.
    mfloat_t r = 0, amp = 0.54f, f = 1.0f;

    for (int i = 0; i < 5; i += 1) {
        const mfloat_t n = 1 - fabs(sin(az * f * 2.30f + (mfloat_t)i * 1.93f));
        r += n * n * amp;
        amp *= 0.53f;
        f *= 2.11f;
    }

    return clamp01(r * 1.05f);
}

static void skyColor(mfloat_t *dir, mfloat_t *out) {
    const mfloat_t up = dir[1];
    const mfloat_t mu = glm_vec3_dot(dir, g_sun);

    // the gradient: hot on the horizon under the sun, cooling upward
    const mfloat_t h = clamp01(up * 3.10f);

    vec3 zenith = { 0.055f, 0.085f, 0.190f };
    vec3 horizon = { 0.62f, 0.36f, 0.22f };

    // and the horizon itself is warmer the closer you look to the sun
    const mfloat_t warm = pow(clamp01(mu * 0.5f + 0.5f), 5.0f);
    horizon[0] = mixf(0.30f, 1.05f, warm);
    horizon[1] = mixf(0.24f, 0.46f, warm);
    horizon[2] = mixf(0.30f, 0.20f, warm);

    const mfloat_t g = pow(1 - h, 1.7f);

    out[0] = mixf(zenith[0], horizon[0], g);
    out[1] = mixf(zenith[1], horizon[1], g);
    out[2] = mixf(zenith[2], horizon[2], g);

    // mie forward scatter around the sun
    const mfloat_t glow = pow(clamp01(mu), 420.0f) * 6.40f + pow(clamp01(mu), 18.0f) * 0.85f
                       + pow(clamp01(mu), 5.0f) * 0.20f;
    out[0] += g_sun_color[0] * glow;
    out[1] += g_sun_color[1] * glow;
    out[2] += g_sun_color[2] * glow;

    // below the horizon there is no sky, only the dark side of the water
    if (up < 0) {
        const mfloat_t k = clamp01(-up * 6.0f);
        out[0] = mixf(out[0], 0.020f, k);
        out[1] = mixf(out[1], 0.028f, k);
        out[2] = mixf(out[2], 0.040f, k);
        return;
    }

    // ---- the far range ----
    // it only exists in the strip just above the horizon, and only away from
    // the sun, where the haze is not already blowing everything out
    if (up < 0.085f) {
        const mfloat_t az = atan2(dir[0], -dir[2]);

        // the range runs round the back of the bay, left of the sun
        const mfloat_t arc = smooth01((az + 1.35f) * 2.2f) * smooth01((0.62f - az) * 2.6f);

        // Two ranges, one behind the other. A single silhouette on a horizon
        // has no depth in it; two, with the far one higher and fainter, is
        // enough to say the coast goes back a long way.
        for (int layer = 0; layer < 2 && arc > 0.001f; layer += 1) {
            const mfloat_t seed = layer ? 4.10f : 0.0f;
            const mfloat_t scale = layer ? 0.062f : 0.041f;
            const mfloat_t wash = layer ? 0.62f : 1.00f;   // the far one is hazier

            const mfloat_t ridge = (0.22f + 0.78f * ridgeHeight(az * 2.6f + seed))
                                 * scale * arc;

            // how far below the skyline of the range this ray is looking
            const mfloat_t below = (ridge - up) / 0.0035f;
            const mfloat_t face = smooth01(below);

            if (face > 0.001f) {
                // Barely there: this is what forty kilometres of sea air does.
                // The rock is only a shade cooler and darker than the sky it is
                // standing in, and the snow on the tops is the only part with
                // any real contrast left in it.
                const mfloat_t up_face = clamp01((ridge - up) / (ridge > 1e-4f ? ridge : 1e-4f));
                const mfloat_t snow = smooth01((ridge - 0.030f) / 0.014f)
                                    * smooth01((0.34f - up_face) * 4.0f);

                vec3 rock = { out[0] * 0.470f + 0.008f,
                              out[1] * 0.505f + 0.011f,
                              out[2] * 0.640f + 0.024f };

                // snow on the tops, which is the only part with contrast left
                for (int i = 0; i < 3; i += 1) {
                    rock[i] = mixf(rock[i], out[i] * 1.22f + 0.045f, snow * 0.80f);
                    rock[i] = mixf(out[i], rock[i], wash);
                    out[i] = mixf(out[i], rock[i], face * 0.95f);
                }
            }
        }
    }

    // clouds over the top
    mfloat_t lit;
    const mfloat_t d = cloudDeck(dir, &lit);

    if (d > 0) {
        // heavy blue-grey core, hot rim where the deck thins and the sun burns
        // through it, and the whole thing warmer nearer the sun
        vec3 body = { 0.075f, 0.078f, 0.110f };
        vec3 edge = { 1.35f, 0.62f, 0.30f };

        const mfloat_t rim = pow(lit, 2.0f) * (0.35f + 0.90f * pow(clamp01(mu * 0.5f + 0.5f), 4.0f));

        vec3 c;
        c[0] = mixf(body[0], edge[0], rim);
        c[1] = mixf(body[1], edge[1], rim);
        c[2] = mixf(body[2], edge[2], rim);

        out[0] = mixf(out[0], c[0], d);
        out[1] = mixf(out[1], c[1], d);
        out[2] = mixf(out[2], c[2], d);
    }

    // the disc, last, so the cloud can pass in front of it
    const mfloat_t disc = sstep(0.99988f, 0.99997f, mu) * (1 - d * 0.55f);
    out[0] += 26.0f * disc;
    out[1] += 13.5f * disc;
    out[2] += 5.4f * disc;
}

// ---- the sea ----
// Gerstner: the crest pinches because the surface is pulled sideways toward it,
// not just lifted. That lateral term is the whole difference between water and
// a rippled sheet, and it costs one extra cosine per train.
static void seaPoint(mfloat_t x, mfloat_t z, mfloat_t *out) {
    mfloat_t px = x, py = 0, pz = z;

    for (int i = 0; i < WAVE_TRAINS; i += 1) {
        const struct wave *w = &g_wave[i];

        const mfloat_t k = (mfloat_t)M_PI * 2 / w->len;
        const mfloat_t f = k * (w->dx * x + w->dz * z) + g_t * w->speed;
        const mfloat_t c = cos(f), s = sin(f);

        px += w->steep * w->amp * w->dx * c;
        pz += w->steep * w->amp * w->dz * c;
        py += w->amp * s;
    }

    out[0] = px;
    out[1] = py;
    out[2] = pz;
}

static mfloat_t sandHeight(mfloat_t x, mfloat_t d) {
    // a shallow beach rising toward the camera, with ripples left by the tide
    mfloat_t h = (SHORE_D - d) * BEACH_SLOPE;

    h += 0.042f * sin(d * 5.4f + 0.4f + 1.6f * fbm2(x * 0.10f, 0.0f, 2)) * sstep(SHORE_D + 2.0f, SHORE_D - 9.0f, d);
    h += 0.016f * sin(x * 3.1f + d * 1.2f);
    h += 0.055f * (fbm2(x * 0.22f, d * 0.22f, 3) - 0.5f);

    // The beach in close. At five metres a pixel is about a centimetre across,
    // so there is room for four more octaves before any of it goes sub-pixel --
    // and a beach without them is a painted floor. Retired with distance by
    // hand, since there is no texture here to mipmap.
    const mfloat_t near = 1 - smooth01((d - 9.0f) / 16.0f);
    const mfloat_t very = 1 - smooth01((d - 5.0f) / 9.0f);

    // Low dunes blown up the beach, which give the smaller stuff something to
    // sit on -- relief at one scale alone reads as noise however fine it is.
    h += 0.115f * (fbm2(x * 0.42f + 31.0f, d * 0.34f, 3) - 0.5f) * near;

    // wind ripples, running across the slope, finer than the tide ripples
    h += 0.030f * sin(d * 27.0f + 2.2f * fbm2(x * 0.55f + 3.0f, d * 0.2f, 2)) * near;
    h += 0.013f * sin(d * 61.0f + 3.0f * fbm2(x * 1.20f + 9.0f, d * 0.3f, 2)) * very;

    // the general lumpiness of dry sand, and then the grain of it
    h += 0.050f * (fbm2(x * 1.30f + 21.0f, d * 1.30f, 4) - 0.5f) * near;
    h += 0.017f * (fbm2(x * 5.20f, d * 5.20f + 7.0f, 3) - 0.5f) * very;

    // scuffs and footprints: shallow dishes pressed into it here and there
    const mfloat_t dent = fbm2(x * 2.4f + 41.0f, d * 2.4f, 2);
    h -= 0.042f * smooth01((dent - 0.58f) * 6.0f) * very;

    // and a scatter of shell and pebble, which is what actually catches the sun
    const mfloat_t grit = fbm2(x * 11.0f, d * 11.0f + 13.0f, 2);
    h += 0.0075f * smooth01((grit - 0.66f) * 9.0f) * very;

    // A long swell in the sand across the beach. At this slope a third of a
    // metre of relief walks the waterline about eight metres in or out, which
    // is what stops the sea meeting the land along a ruled line -- and one
    // octave of it is not enough, because one octave gives a slow curve and
    // what a shoreline has is a ragged edge at every scale at once.
    h += 0.30f * (fbm2(x * 0.095f + 11.0f, 3.0f, 3) - 0.5f);
    h += 0.115f * (fbm2(x * 0.34f + 5.0f, 2.0f, 3) - 0.5f);
    h += 0.042f * (fbm2(x * 1.05f + 17.0f, 7.0f, 2) - 0.5f);

    return h;
}

// a fan patch: (nu, nv) across the column and along the distance
static void fanPoint(struct fan_conf *c, mfloat_t nu, mfloat_t nv, mfloat_t *x_out, mfloat_t *d_out) {
    const mfloat_t d = c->d0 + (c->d1 - c->d0) * nv;
    const mfloat_t half = SEA_HALF * d;

    *d_out = d;
    *x_out = half * (c->c0 + (c->c1 - c->c0) * nu);
}

static void fanEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct fan_conf *c = (struct fan_conf *)user_data;

    mfloat_t x, d;
    fanPoint(c, nu, nv, &x, &d);

    // the camera looks down -z, so distance along the axis is -z
    const mfloat_t z = -d;

    if (c->is_sand) {
        p[0] = x;
        p[1] = sandHeight(x, d);
        p[2] = z;
    } else {
        vec3 s;
        seaPoint(x, z, s);
        p[0] = s[0];
        p[1] = s[1];
        p[2] = s[2];
    }

    p[3] = 1;
}

// ---- towers ----
static mfloat_t towerWidth(struct tower_conf *c, mfloat_t v) {
    mfloat_t s = 1;

    for (int i = 0; i < c->steps; i += 1) {
        const mfloat_t at = (mfloat_t)(i + 1) / (mfloat_t)(c->steps + 1);
        s -= 0.12f * smooth01((v - at) * 55.0f);
    }

    return s;
}

// u walks the perimeter of a rectangle, v walks up. Sharp corners are correct
// here; the finite difference normal bevels exactly one micropolygon at each,
// which at this dice rate is well under a pixel.
static void towerEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct tower_conf *c = (struct tower_conf *)user_data;

    mfloat_t s = towerWidth(c, nv);

    const mfloat_t t = nu * 4;
    int side = (int)t;
    side = side < 0 ? 0 : (side > 3 ? 3 : side);
    const mfloat_t f = t - (mfloat_t)side;

    mfloat_t ux, uz;
    switch (side) {
        case 0:  ux = -1 + 2 * f; uz = -1;           break;
        case 1:  ux =  1;         uz = -1 + 2 * f;   break;
        case 2:  ux =  1 - 2 * f; uz =  1;           break;
        default: ux = -1;         uz =  1 - 2 * f;   break;
    }

    // ---- what the water did to it ----
    // Restrained on purpose: a skyline of obvious ruins is a different picture.
    // What is wanted is the doubt -- a top that does not finish square, a bite
    // out of one flank -- read at two kilometres through haze, where the eye
    // takes it as wear rather than as catastrophe.
    const struct tower_damage *dm = &c->dmg;
    mfloat_t y = nv * c->h;

    if (dm->shear < 0.999f) {
        // the break runs at an angle across the plan, so the top is a torn
        // edge rather than a lid taken off
        const mfloat_t across = ux * cos(dm->rake) + uz * sin(dm->rake);
        const mfloat_t lip = dm->shear + across * 0.055f
                           + (fbm2(nu * 9.0f + c->seed, 0.0f, 3) - 0.5f) * 0.045f;

        if (nv > lip) {
            // above the break there is nothing; collapse it onto the edge so
            // the surface closes instead of leaving a hole in the silhouette
            y = lip * c->h;
            s *= 1 - 0.55f * clamp01((nv - lip) * 40.0f);
        }
    }

    // and a bite out of one face, where a slab has come away
    if (dm->bite > 0.001f) {
        const mfloat_t band = exp(-pow((nv - dm->bite_at) / 0.085f, 2.0f));
        const mfloat_t face = clamp01(ux) * clamp01(1 - fabs(uz));
        s *= 1 - dm->bite * band * face;
    }

    p[0] = ux * c->w * s;
    p[1] = y;
    p[2] = uz * c->d * s;
    p[3] = 1;
}

// ---- flying cars ----
static void carEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct car_conf *c = (struct car_conf *)user_data;

    vec4 s;
    ry_superellipsoidPoint(s, nu, nv, 0.34f, 0.58f);

    // A flattened lozenge is a flying saucer, and that is what these were. What
    // makes a thing read as a vehicle at thirty pixels is not detail, it is the
    // silhouette having a FRONT: a nose that comes to a point, a canopy set
    // forward of centre, and something heavy hung at the back.
    const mfloat_t along = s[2];

    mfloat_t w = c->wid, h = c->hgt;

    // the nose draws in over the front third, the tail is cut off square-ish
    w *= 1 - 0.74f * pow(clamp01((along - 0.18f) / 0.82f), 1.35f);
    h *= 1 - 0.64f * pow(clamp01((along - 0.18f) / 0.82f), 1.35f);
    w *= 1 - 0.24f * clamp01((-along - 0.62f) / 0.38f);

    // the canopy, a bubble on top and forward of the middle
    const mfloat_t canopy = exp(-pow((along - 0.24f) / 0.34f, 2.0f)) * clamp01(s[1]);
    h *= 1 + 0.62f * canopy;

    // and the drive pods, slung either side at the back
    const mfloat_t pod = exp(-pow((along + 0.42f) / 0.26f, 2.0f))
                       * pow(fabs(s[0]), 2.2f) * (1 - clamp01(s[1]) * 0.5f);
    w *= 1 + 0.55f * pod;
    h *= 1 + 0.22f * pod;

    p[0] = s[0] * w;
    p[1] = s[1] * h;
    p[2] = along * c->len;
    p[3] = 1;
}

static void glowEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    ry_spherePoint(p, nu, nv);
}

// ---- shading ----
// Everything wet or glazed in this scene is the same idea: a fresnel blend
// between a dark body colour and the sky in the mirror direction.
static void reflectSky(mfloat_t *dir, mfloat_t *n, mfloat_t *out) {
    vec3 r;
    const mfloat_t d = glm_vec3_dot(dir, n);

    for (int i = 0; i < 3; i += 1) {
        r[i] = dir[i] - 2 * d * n[i];
    }

    // A reflection that comes out pointing downward is on the back of a wave
    // looking across at more water, and what it sees there is dark. Clamping it
    // up to the horizon instead -- which is the obvious thing to write -- hands
    // every one of those faces the brightest band in the sky, and the sea comes
    // out a uniform pale sheet with no wave in it anywhere. The contrast
    // between a face that catches the sky and a face that does not IS the water.
    if (r[1] < 0) {
        const mfloat_t k = clamp01(-r[1] * 7.0f);

        vec3 up = { r[0], -r[1], r[2] };
        glm_vec3_normalize(up);
        skyColor(up, out);

        const vec3 deep = { 0.0090f, 0.0180f, 0.0235f };
        for (int i = 0; i < 3; i += 1) {
            out[i] = mixf(out[i], deep[i], k);
        }

        return;
    }

    skyColor(r, out);
}

// exponential haze toward whatever sky lies behind the surface
static void applyHaze(mfloat_t *color, mfloat_t dist, mfloat_t *view_dir) {
    const mfloat_t f = 1 - exp(-dist / HAZE_DIST);

    vec3 sky;
    skyColor(view_dir, sky);

    for (int i = 0; i < 3; i += 1) {
        color[i] = mixf(color[i], sky[i] * 0.92f, f);
    }
}

static void tidelineShader(mfloat_t *rgba, struct ryShader *shader, struct ryCamera *camera,
    struct ryShaderParams *params) {
    struct fx_data *data = (struct fx_data *)shader->user_data;

    const mfloat_t u = params->uv[0], v = params->uv[1];

    mfloat_t alpha = shader->transparent ? data->alpha : 1;
    vec4 base = { data->albedo[0], data->albedo[1], data->albedo[2], 1 };

    if (data->kind == KIND_SKY) {
        vec4 d;
        ry_spherePoint(d, u, v);

        vec3 dir = { d[0], d[1], d[2] };
        glm_vec3_normalize(dir);

        vec3 sky;
        skyColor(dir, sky);
        tonemap3(sky);

        rgba[0] = sky[0]; rgba[1] = sky[1]; rgba[2] = sky[2]; rgba[3] = 1;
        return;
    }

    if (data->kind == KIND_CARGLOW) {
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

        alpha *= pow(1 - clamp01(fabs(glm_vec3_dot(nn, toView))), 2.2f);

        // the lamp colour comes off the object now, so the tail light, its
        // halo and the two navigation lights can differ
        vec3 glow = { data->albedo[0], data->albedo[1], data->albedo[2] };
        tonemap3(glow);

        rgba[0] = glow[0] * alpha;
        rgba[1] = glow[1] * alpha;
        rgba[2] = glow[2] * alpha;
        rgba[3] = alpha;
        return;
    }

    // ---- displaced solids: the normal comes off the real surface ----
    const mfloat_t eps = data->normal_eps;

    vec4 p0, pu, pv;
    data->eval_geom(data->eval_user_data, p0, u, v);
    data->eval_geom(data->eval_user_data, pu, u + eps, v);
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

    // face the normal at the eye; the sea and the towers are both closed enough
    // that this is always the side being looked at
    if (glm_vec3_dot(n, toEye) < 0) {
        glm_vec3_negate(n);
    }

    if (data->kind == KIND_SEA) {
        // fresnel: at a metre and a half above the water almost everything is
        // grazing, which is exactly why a sea reads as sky and not as water
        const mfloat_t ndv = clamp01(glm_vec3_dot(n, toEye));
        const mfloat_t fres = 0.02f + 0.98f * pow(1 - ndv, 5.0f);

        vec3 refl;
        reflectSky(viewDir, n, refl);

        // the body of the water: dark, and greener where the sun gets under it
        vec3 body = { 0.0075f, 0.0225f, 0.0290f };

        // THE SUN PATH. Nothing here draws it -- this is an ordinary specular,
        // and the road of light exists because the wave normals that happen to
        // point at the sun are scattered over the surface at every scale.
        vec3 halfDir;
        glm_vec3_add(g_sun, toEye, halfDir);
        glm_vec3_normalize(halfDir);
        const mfloat_t spec = pow(clamp01(glm_vec3_dot(halfDir, n)), 900.0f) * 46.0f;

        // foam: the crests, where the surface has been pulled steep, plus a
        // breaking line where the sand comes up under the swell
        const mfloat_t crest = clamp01((p0[1] - 0.42f) * 1.5f);
        const mfloat_t d_cam = -p0[2];
        const mfloat_t surf = sstep(26.0f, 9.0f, d_cam) * clamp01((p0[1] + 0.18f) * 2.2f);
        mfloat_t foam = clamp01(crest * 1.35f + surf * 0.85f);
        foam *= smooth01(fbm2(p0[0] * 1.35f, p0[2] * 1.35f + g_t * 0.4f, 5) * 2.3f - 0.78f);

        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(body[i], refl[i] * 0.78f, fres) + g_sun_color[i] * spec;
        }

        // foam is rough and bright; it takes the sky flat instead of mirroring
        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(base[i], g_sky_amb[i] * 1.15f + 0.10f, foam);
        }
    } else if (data->kind == KIND_SAND) {
        const mfloat_t d_cam = -p0[2];

        // Wet sand near the water: darker, and it starts to mirror. The band
        // has to be wide and its edge has to wander, or the sea meets the beach
        // along a ruled line -- which is the single most artificial thing a
        // shore can do. The wander is the same field that shapes the sand, so
        // the wet edge follows the relief instead of cutting across it.
        const mfloat_t edge = 0.30f * (fbm2(p0[0] * 0.095f + 11.0f, 3.0f, 3) - 0.5f)
                            + 0.115f * (fbm2(p0[0] * 0.34f + 5.0f, 2.0f, 3) - 0.5f);
        const mfloat_t shift = edge / BEACH_SLOPE;

        const mfloat_t wet = sstep(SHORE_D - 15.0f + shift, SHORE_D + 1.2f + shift, d_cam);

        // a saturated film right at the edge, which is nearly a mirror
        const mfloat_t film = sstep(SHORE_D - 4.5f + shift, SHORE_D - 0.2f + shift, d_cam);

        vec3 dry = { 0.230f, 0.168f, 0.112f };
        vec3 damp = { 0.048f, 0.038f, 0.030f };

        const mfloat_t grain = 0.70f + 0.62f * fbm2(p0[0] * 4.5f, p0[2] * 4.5f, 4);

        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(dry[i], damp[i], wet) * grain;
        }

        // The beach is seen at about four degrees off flat, so a centimetre of
        // relief is a fraction of a pixel tall however finely it is diced. What
        // survives the foreshortening is colour, so the same fields that shape
        // the sand are read a second time as tone: damp in the hollows, dry and
        // pale on the crests, and a scatter of shell that actually catches the
        // sun rather than merely being modelled.
        const mfloat_t hollow = fbm2(p0[0] * 1.30f + 21.0f, -p0[2] * 1.30f, 4);
        const mfloat_t crest = smooth01((hollow - 0.54f) * 4.0f);
        const mfloat_t dip = smooth01((0.44f - hollow) * 4.0f);

        for (int i = 0; i < 3; i += 1) {
            base[i] *= mixf(1.0f, 1.26f, crest);
            base[i] *= mixf(1.0f, 0.72f, dip * (0.35f + 0.65f * wet));
        }

        // Shell, and not much of it. The shader runs once per micropolygon, so
        // anything this fine is being quantised to the dice lattice -- at any
        // strength worth noticing it stops reading as shell and starts reading
        // as confetti. Rare, warm, and barely there is the whole of it.
        const mfloat_t shell = fbm2(p0[0] * 11.0f, -p0[2] * 11.0f + 13.0f, 2);
        const mfloat_t fleck = smooth01((shell - 0.760f) * 9.0f);

        base[0] = mixf(base[0], 0.340f, fleck * 0.16f * (1 - wet));
        base[1] = mixf(base[1], 0.300f, fleck * 0.16f * (1 - wet));
        base[2] = mixf(base[2], 0.245f, fleck * 0.16f * (1 - wet));

        // and the tide line: a band of darker, coarser stuff with the weed in it
        const mfloat_t wrack = sstep(SHORE_D - 6.4f, SHORE_D - 5.0f, d_cam)
                             * sstep(SHORE_D - 3.4f, SHORE_D - 4.6f, d_cam)
                             * smooth01((fbm2(p0[0] * 2.2f + 5.0f, d_cam * 3.0f, 3) - 0.48f) * 5.0f);

        base[0] = mixf(base[0], 0.052f, wrack * 0.75f);
        base[1] = mixf(base[1], 0.044f, wrack * 0.75f);
        base[2] = mixf(base[2], 0.030f, wrack * 0.75f);

        // a lambert off the sun and a sky term, then the wet sheen on top
        const mfloat_t lam = clamp01(glm_vec3_dot(g_sun, n));

        for (int i = 0; i < 3; i += 1) {
            base[i] = base[i] * (g_sky_amb[i] * 2.10f + g_sun_color[i] * lam * 1.30f);
        }

        // the swash: a lace of foam left where the last wave reached
        // The swash: the lace of foam the last wave left, carried further up
        // the beach than the water itself reaches and torn along its edge, so
        // the sea does not stop at a line.
        const mfloat_t swash = sstep(SHORE_D - 7.0f + shift, SHORE_D - 0.2f + shift, d_cam)
            * smooth01(fbm2(p0[0] * 0.85f, d_cam * 2.2f + g_t * 0.6f, 4) * 2.6f - 1.02f);

        if (wet > 0) {
            const mfloat_t ndv = clamp01(glm_vec3_dot(n, toEye));
            const mfloat_t fres = (0.02f + 0.98f * pow(1 - ndv, 5.0f));

            vec3 refl;
            reflectSky(viewDir, n, refl);

            // the film at the edge is a mirror; the damp sand behind it is not
            const mfloat_t mirror = fres * (0.34f * wet + 0.62f * film);

            for (int i = 0; i < 3; i += 1) {
                base[i] = mixf(base[i], refl[i], clamp01(mirror));
            }
        }

        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(base[i], g_sky_amb[i] * 1.7f + 0.20f, swash);
        }
    } else if (data->kind == KIND_TOWER) {
        struct tower_conf *c = (struct tower_conf *)data->eval_user_data;

        // the window grid, in facade coordinates
        const mfloat_t wu = u * 4 * c->wins_u;
        const mfloat_t wv = v * c->floors;

        const mfloat_t cu = fract(wu), cv = fract(wv);
        const int iu = (int)wu, iv = (int)wv;

        const mfloat_t pane = sstep(0.10f, 0.20f, cu) * sstep(0.90f, 0.80f, cu)
                            * sstep(0.14f, 0.26f, cv) * sstep(0.86f, 0.74f, cv);

        // concrete between the panes
        vec3 wall = { 0.052f, 0.048f, 0.050f };
        const mfloat_t lam = clamp01(glm_vec3_dot(g_sun, n));

        for (int i = 0; i < 3; i += 1) {
            base[i] = wall[i] * (g_sky_amb[i] * 1.60f + g_sun_color[i] * lam * 1.60f);
        }

        // the glass mirrors the sky, which is what makes a skyline at sunset
        const mfloat_t ndv = clamp01(glm_vec3_dot(n, toEye));
        const mfloat_t fres = 0.06f + 0.94f * pow(1 - ndv, 4.0f);

        vec3 refl;
        reflectSky(viewDir, n, refl);

        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(base[i], refl[i] * 0.85f, pane * fres);
        }

        // Water stain and blown glass. The tide mark runs across the lower
        // floors of everything, and the panes above it that went in the storm
        // are simply dark holes -- which is most of what says "ruin" at this
        // distance, because a missing window reads long after a missing wall.
        const mfloat_t tide = sstep(0.115f, 0.070f, v)
                            + sstep(0.055f, 0.020f, v) * 0.6f;
        const mfloat_t silt = 0.55f + 0.45f * fbm2(u * 14.0f + c->seed, v * 3.0f, 3);

        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(base[i], base[i] * 0.42f, clamp01(tide) * silt * 0.85f);
        }

        const mfloat_t gone = hash2i(iu * 3 + (int)(c->seed * 17.0f),
                                     iv + (int)(c->seed * 53.0f));
        const mfloat_t blown = c->dmg.dead * (0.55f + 0.9f * clamp01(1 - v * 1.6f));

        if (gone < blown) {
            for (int i = 0; i < 3; i += 1) {
                base[i] = mixf(base[i], 0.016f, pane * 0.9f);
            }
        }

        // and some of them are switched on
        const mfloat_t roll = hash2i(iu + (int)(c->seed * 91.0f), iv * 7 + (int)(c->seed * 13.0f));
        if (roll < c->lit && gone >= blown) {
            const mfloat_t warm = 0.55f + 0.45f * hash1(roll * 51.0f + c->seed);
            const mfloat_t e = pane * (0.45f + 0.55f * warm);

            base[0] += 1.15f * e;
            base[1] += 0.72f * e * warm;
            base[2] += 0.34f * e * warm;
        }
    } else if (data->kind == KIND_CAR) {
        const mfloat_t lam = clamp01(glm_vec3_dot(g_sun, n));
        const mfloat_t ndv = clamp01(glm_vec3_dot(n, toEye));
        const mfloat_t fres = 0.05f + 0.95f * pow(1 - ndv, 4.5f);

        vec3 refl;
        reflectSky(viewDir, n, refl);

        for (int i = 0; i < 3; i += 1) {
            base[i] = data->albedo[i] * (g_sky_amb[i] * 1.5f + g_sun_color[i] * lam * 1.3f);
            base[i] = mixf(base[i], refl[i] * 0.8f, fres * 0.7f);
        }

        // a strip light down the flank
        const mfloat_t strip = sstep(0.46f, 0.49f, v) * sstep(0.56f, 0.53f, v);
        base[0] += 1.30f * strip;
        base[1] += 0.55f * strip;
        base[2] += 0.28f * strip;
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
    it->data->gloss = 90;
    it->data->spec = 1;
    it->data->normal_eps = 0.0006f;
    it->data->normal_eps_v = 0.0006f;
    it->data->seed = hash1((mfloat_t)g_item_count * 3.3f) * 30.0f;
    glm_vec3_copy((vec3){ 0.5f, 0.5f, 0.5f }, it->data->albedo);
    glm_mat4_identity(it->data->model);

    it->shader = ry_newShader(tidelineShader);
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

static void buildWaves(void) {
    // a rough spectrum: one long swell running in, and shorter trains crossing
    // it at angles so the surface never repeats visibly
    const mfloat_t len[WAVE_TRAINS]  = { 62.0f, 38.0f, 23.0f, 14.5f, 8.6f, 5.1f, 2.9f, 1.65f, 0.95f, 0.55f };
    const mfloat_t amp[WAVE_TRAINS]  = { 0.80f, 0.52f, 0.32f, 0.185f, 0.105f, 0.054f, 0.026f, 0.0135f, 0.0068f, 0.0034f };
    const mfloat_t ang[WAVE_TRAINS]  = { 0.06f, -0.34f, 0.52f, -0.78f, 1.05f, -1.35f, 0.90f, -0.55f, 1.30f, -1.05f };
    const mfloat_t stp[WAVE_TRAINS]  = { 0.95f, 0.92f, 0.86f, 0.78f, 0.66f, 0.54f, 0.42f, 0.34f, 0.26f, 0.20f };

    for (int i = 0; i < WAVE_TRAINS; i += 1) {
        struct wave *w = &g_wave[i];

        // mostly running toward the shore, that is, toward +z
        w->dx = sin(ang[i]);
        w->dz = cos(ang[i]);
        w->len = len[i];
        w->amp = amp[i];
        w->steep = stp[i];
        // deep water dispersion, so the long swell outruns the chop
        w->speed = sqrt(9.81f * (mfloat_t)M_PI * 2 / len[i]);
    }
}

static void buildFan(void) {
    // the sea, geometric in distance so every patch is about the same on screen
    const mfloat_t grow = pow(SEA_FAR / SEA_NEAR, 1.0f / SEA_SLABS);

    mfloat_t d = SEA_NEAR;
    for (int i = 0; i < SEA_SLABS; i += 1) {
        const mfloat_t d1 = d * grow;

        for (int j = 0; j < SEA_COLS; j += 1) {
            struct fan_conf *c = &g_fan[g_fan_count++];

            c->d0 = d;
            c->d1 = d1;
            c->c0 = (mfloat_t)j * 2 / SEA_COLS - 1;
            c->c1 = (mfloat_t)(j + 1) * 2 / SEA_COLS - 1;
            c->is_sand = 0;

            // the near water needs the finest dice in the frame; the far slabs
            // are a few pixels tall and must not be allowed to ask for more
            const mint_t dice = i < 4 ? 340 : (i < 8 ? 190 : 90);

            struct fx_object *o = addObject(g_scene, fanEval, c, KIND_SEA, NORMAL, 0, 1,
                shade_rate, dice, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 });

            // hold the finite difference to a fixed distance in metres, so
            // neighbouring slabs measure the same surface the same way
            const mfloat_t ext_v = c->d1 - c->d0;
            const mfloat_t ext_u = (c->c1 - c->c0) * SEA_HALF * (c->d0 + c->d1) * 0.5f;
            o->data->normal_eps = 0.035f / (ext_u > 0.001f ? ext_u : 0.001f);
            o->data->normal_eps_v = 0.035f / (ext_v > 0.001f ? ext_v : 0.001f);
        }

        d = d1;
    }

    // and the sand, in front of it and overlapping: where the beach rises above
    // the swell the sand wins on depth, which puts the waterline exactly where
    // the two surfaces cross instead of at a seam somebody had to place
    const mfloat_t sand_near = 5.0f, sand_far = SHORE_D + 4.0f;
    const mfloat_t sgrow = pow(sand_far / sand_near, 1.0f / SAND_SLABS);

    mfloat_t sd = sand_near;
    for (int i = 0; i < SAND_SLABS; i += 1) {
        const mfloat_t d1 = sd * sgrow;

        for (int j = 0; j < SAND_COLS; j += 1) {
            struct fan_conf *c = &g_fan[g_fan_count++];

            c->d0 = sd;
            c->d1 = d1;
            c->c0 = (mfloat_t)j * 2 / SAND_COLS - 1;
            c->c1 = (mfloat_t)(j + 1) * 2 / SAND_COLS - 1;
            c->is_sand = 1;

            struct fx_object *o = addObject(g_scene, fanEval, c, KIND_SAND, NORMAL, 0, 1,
                shade_rate * 1.6f, 150, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 });

            const mfloat_t ext_v = c->d1 - c->d0;
            const mfloat_t ext_u = (c->c1 - c->c0) * SEA_HALF * (c->d0 + c->d1) * 0.5f;
            o->data->normal_eps = 0.030f / (ext_u > 0.001f ? ext_u : 0.001f);
            o->data->normal_eps_v = 0.030f / (ext_v > 0.001f ? ext_v : 0.001f);
        }

        sd = d1;
    }
}

static void buildCity(void) {
    // A city is not a handful of towers dropped at random depths; it is blocks
    // on streets, and it has a downtown. Both of those are structural, and
    // neither survives being faked with a hash per tower -- what you get is a
    // scatter, which is what this was.
    //
    // So: a real grid, rotated a little off the view axis so the streets run
    // away from the eye rather than across it; heights falling off from a core;
    // blocks left empty for the parks and the yards; and a waterfront line the
    // whole thing stops at, because a city on a bay has a front.
    const mfloat_t core_x = -560.0f, core_z = -2050.0f;    // downtown
    const mfloat_t block = 108.0f;                          // block plus street
    const mfloat_t grid_a = 0.34f;                          // the street bearing

    const mfloat_t ca = cos(grid_a), sa = sin(grid_a);

    int placed = 0;

    for (int gi = -9; gi <= 9 && placed < TOWER_COUNT; gi += 1) {
        for (int gj = -8; gj <= 8 && placed < TOWER_COUNT; gj += 1) {
            const mfloat_t f = (mfloat_t)(gi * 37 + gj * 11 + 300);

            // the block, in city coordinates, then rotated into the world
            const mfloat_t bu = (mfloat_t)gi * block;
            const mfloat_t bv = (mfloat_t)gj * block;

            const mfloat_t x = core_x + bu * ca - bv * sa;
            const mfloat_t z = core_z + bu * sa + bv * ca;

            // the waterfront: nothing stands nearer the camera than this
            if (z > -1080.0f) {
                continue;
            }

            // how far downtown this block is
            const mfloat_t dr = sqrt(bu * bu + bv * bv) / 620.0f;

            // a third of the blocks are yards, parks or simply not built on
            const mfloat_t roll = hash1(f * 1.7f);
            if (roll < 0.14f + 0.34f * clamp01(dr - 0.35f)) {
                continue;
            }

            struct tower_conf *c = &g_tower[placed];

            // the plan fills its block, minus the street
            c->w = block * (0.20f + hash1(f * 3.1f) * 0.16f);
            c->d = block * (0.20f + hash1(f * 5.3f) * 0.16f);

            // Height is the thing that says "city": a core that falls away.
            // Doing it as one falloff and one random factor is enough, as long
            // as the falloff is steep enough to be read as intent.
            const mfloat_t core = exp(-dr * dr * 1.30f);
            const mfloat_t luck = pow(hash1(f * 7.1f), 2.1f);

            c->h = 34.0f + core * 210.0f * (0.35f + 0.65f * luck)
                 + luck * 60.0f;

            c->steps = 1 + (int)(hash1(f * 11.3f) * 3);
            c->wins_u = 4 + (mfloat_t)(int)(hash1(f * 13.9f) * 5);
            c->floors = floor(c->h / 3.6f);
            c->seed = hash1(f * 17.3f) * 40.0f;
            c->lit = 0.16f + hash1(f * 19.1f) * 0.30f;

            // What the sea did. Restrained deliberately: about a third of them
            // have lost their tops, and only the outskirts are badly hit --
            // downtown is taller and stood. Break everything and it reads as a
            // catastrophe rather than as a city that has had a bad night.
            const mfloat_t exposure = clamp01(dr * 0.85f + 0.15f);
            const mfloat_t roll2 = hash1(f * 31.1f);

            c->dmg.shear = (roll2 < 0.30f * exposure + 0.10f)
                ? (0.55f + hash1(f * 37.7f) * 0.40f) : 1.0f;
            c->dmg.rake = hash1(f * 41.3f) * 6.283f;

            c->dmg.bite = (hash1(f * 43.9f) < 0.24f)
                ? (0.16f + hash1(f * 47.1f) * 0.22f) : 0.0f;
            c->dmg.bite_at = 0.18f + hash1(f * 53.3f) * 0.55f;

            c->dmg.dead = 0.10f + exposure * 0.42f * hash1(f * 59.7f);
            c->dmg.lean = (hash1(f * 61.1f) < 0.18f)
                ? (hash1(f * 67.3f) - 0.5f) * 3.4f : 0.0f;

            // nudged off the block centre, because nothing is ever quite square
            const mfloat_t jx = (hash1(f * 23.7f) - 0.5f) * block * 0.14f;
            const mfloat_t jz = (hash1(f * 29.3f) - 0.5f) * block * 0.14f;

            struct fx_object *t = addObject(g_scene, towerEval, c,
                KIND_TOWER, NORMAL, 0, 1,
                shade_rate, 420,
                (vec3){ x + jx, 0, z + jz }, (vec3){ 1, 1, 1 });

            // a few of them are off plumb, which the eye picks up on a skyline
            // long before it can see what else is wrong
            if (c->dmg.lean != 0.0f) {
                glm_vec3_copy((vec3){ c->dmg.lean, 0, c->dmg.lean * 0.6f },
                    t->obj->rotation);
                ry_updateObject(t->obj, t->obj->position, t->obj->scale, t->obj->rotation);
            }

            // the facade detail is the finest thing in frame after the water
            t->data->normal_eps = 0.00025f;

            placed += 1;
        }
    }
}

static void buildCars(void) {
    for (int i = 0; i < CAR_COUNT; i += 1) {
        struct car *c = &g_car[i];

        const mfloat_t f = (mfloat_t)i;

        const mfloat_t depth = 220.0f + hash1(f * 2.3f) * 1500.0f;
        const mfloat_t across = (hash1(f * 4.7f) * 2 - 1) * 0.55f;

        // Lanes, not a scatter. Traffic reads as traffic because it is
        // organised; four corridors at fixed heights say "this is regulated
        // airspace" in a way that any amount of random altitude cannot.
        const int lane = (int)(hash1(f * 6.1f) * 4);
        const mfloat_t alt = 34.0f + (mfloat_t)lane * 44.0f
                           + (hash1(f * 6.7f) - 0.5f) * 7.0f;

        glm_vec3_copy((vec3){ across * depth, alt, -depth }, c->p0);

        // crossing the frame, mostly lateral so the streak is legible
        const mfloat_t dirn = hash1(f * 8.9f) > 0.5f ? 1.0f : -1.0f;
        const mfloat_t speed = 42.0f + hash1(f * 10.7f) * 85.0f;
        glm_vec3_copy((vec3){ dirn * speed, (hash1(f * 12.1f) - 0.5f) * 5.0f, dirn * speed * 0.30f }, c->vel);

        c->yaw = dirn > 0 ? -1.35f : 1.35f;
        c->hull.len = 3.4f + hash1(f * 14.3f) * 3.8f;
        c->hull.wid = 0.98f + hash1(f * 16.1f) * 0.62f;
        c->hull.hgt = 0.60f + hash1(f * 18.7f) * 0.34f;
        c->glow = c->hull.len * 0.30f;

        c->node = ry_newSceneNode();
        ry_addSceneNode(g_scene, c->node);

        struct fx_object *hull = addObject(c->node, carEval, &c->hull,
            KIND_CAR, NORMAL, 0, 1,
            shade_rate, 120, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 });
        glm_vec3_copy((vec3){ 0.16f, 0.17f, 0.20f }, hull->data->albedo);

        // The lights. A single big halo behind the hull was reading as the
        // craft rather than as its lamp; what says "vehicle" is a small hot
        // tail light with a soft halo round it, and a red and a green out on
        // the beam ends -- the same convention every real aircraft uses, and
        // the eye knows it without being told.
        struct fx_object *glow = addObject(c->node, glowEval, NULL,
            KIND_CARGLOW, ADDITIVE, 1, 1.30f,
            shade_rate * 3, 40,
            (vec3){ 0, 0, -c->hull.len * 0.98f },
            (vec3){ c->glow, c->glow * 0.72f, c->glow });
        glow->shader->alpha_test = 0.004f;
        glm_vec3_copy((vec3){ 3.60f, 1.20f, 0.62f }, glow->data->albedo);

        struct fx_object *halo = addObject(c->node, glowEval, NULL,
            KIND_CARGLOW, ADDITIVE, 1, 0.24f,
            shade_rate * 3, 30,
            (vec3){ 0, 0, -c->hull.len * 0.98f },
            (vec3){ c->glow * 3.2f, c->glow * 2.2f, c->glow * 3.2f });
        halo->shader->alpha_test = 0.004f;
        glm_vec3_copy((vec3){ 2.10f, 0.86f, 0.48f }, halo->data->albedo);

        for (int k = 0; k < 2; k += 1) {
            const mfloat_t nx = (k ? 1 : -1) * c->hull.wid * 1.42f;

            struct fx_object *nav = addObject(c->node, glowEval, NULL,
                KIND_CARGLOW, ADDITIVE, 1, 0.95f,
                shade_rate * 3, 26,
                (vec3){ nx, 0, -c->hull.len * 0.34f },
                (vec3){ c->glow * 0.40f, c->glow * 0.40f, c->glow * 0.40f });
            nav->shader->alpha_test = 0.004f;
            glm_vec3_copy(k ? (vec3){ 0.30f, 1.55f, 0.42f }
                            : (vec3){ 1.70f, 0.22f, 0.16f }, nav->data->albedo);
        }
    }
}

static void buildScene(void) {
    g_scene = ry_newSceneNode();

    buildWaves();

    buildFan();
    buildCity();
    buildCars();
}

static void computeSkyAmbient(void) {
    vec3 up = { 0, 1, 0 }, toward, away;

    glm_vec3_copy((vec3){ g_sun[0], 0.34f, g_sun[2] }, toward);
    glm_vec3_normalize(toward);
    glm_vec3_copy((vec3){ -g_sun[0], 0.34f, -g_sun[2] }, away);
    glm_vec3_normalize(away);

    vec3 a, b, c;
    skyColor(up, a);
    skyColor(toward, b);
    skyColor(away, c);

    for (int i = 0; i < 3; i += 1) {
        g_sky_amb[i] = a[i] * 0.30f + b[i] * 0.48f + c[i] * 0.22f;
    }
}

static void updateScene(mfloat_t t) {
    g_t = t;

    computeSkyAmbient();

    for (int i = 0; i < CAR_COUNT; i += 1) {
        struct car *c = &g_car[i];

        vec3 p;
        glm_vec3_copy(c->p0, p);
        for (int k = 0; k < 3; k += 1) {
            p[k] += c->vel[k] * t;
        }

        glm_mat4_identity(c->node->transform);
        glm_translate(c->node->transform, p);
        glm_rotate_y(c->node->transform, c->yaw, c->node->transform);
    }

    ry_updSceneNode(g_scene);

    for (int i = 0; i < g_item_count; i += 1) {
        struct fx_object *it = &g_items[i];
        glm_mat4_mul(it->node->world, it->obj->model, it->data->model);
    }
}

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

    const mfloat_t tanv = tan(CAM_FOV * 0.5f * (mfloat_t)M_PI / 180.0f);
    const mfloat_t py = 2 * tanv * focal / (mfloat_t)render_h;

    vec3 target;
    glm_vec3_copy(focus, target);
    for (int i = 0; i < 3; i += 1) {
        target[i] += right[i] * jx * py + up[i] * jy * py;
    }

    (void)render_w;

    // ry_updCameraLookAt only writes cam->view -- it does not store either of
    // these, and every shader that asks where the eye is reads cam->position.
    // Leave them and the whole scene shades as though viewed from the origin:
    // fresnel, specular and haze all quietly wrong, and worse at the grazing
    // angles that matter most. The realtime samples set it before they call.
    glm_vec3_copy(eye, cam->position);
    glm_vec3_copy(target, cam->target);

    ry_updCameraLookAt(cam, eye, target, (vec3){ 0, 1, 0 });
}

// The sky is painted straight into the render buffer instead of being a dome.
//
// A dome does not work here. Adaptive dicing gives up the instant one of its
// probe points lands behind the camera, which from inside a sphere is always,
// so the grid silently keeps its default rate. Force the rate by hand and you
// hit the second problem: at this focal length the visible sky is about two
// percent of the dome's parameter space, so a dome diced finely enough for
// clouds spends fifty times that budget on geometry behind your head.
//
// Painting is better on every axis. The sky is a pure function of direction, so
// evaluating it once per pixel is exactly the right sampling -- no dicing, no
// facets, no aliasing on the cloud edges, and it costs no triangles at all. The
// depth buffer is left untouched, so everything drawn afterward covers it.
//
// The ray is unprojected through the real inverse view-projection rather than
// rebuilt from the fov. That way it cannot disagree with wherever the pipeline
// actually puts a pixel, whatever its handedness and whichever end of the depth
// range is near.
static void paintSky(struct ryRenderer *renderer, struct ryCamera *camera) {
    mat4 vp, inv;
    glm_mat4_mul(camera->projection, camera->view, vp);
    glm_mat4_inv(vp, inv);

    const int w = renderer->width, h = renderer->height;
    const int comps = renderer->components;
    unsigned char *rb = renderer->renderbuffer;
    const mfloat_t gr = renderer->gammaReciprocal;

    for (int y = 0; y < h; y += 1) {
        // exactly the rasterizer's own mapping, row = (ndc_y + 1) / 2 * height
        const mfloat_t ndc_y = ((mfloat_t)y + 0.5f) / (mfloat_t)h * 2 - 1;

        for (int x = 0; x < w; x += 1) {
            const mfloat_t ndc_x = ((mfloat_t)x + 0.5f) / (mfloat_t)w * 2 - 1;

            vec4 a = { ndc_x, ndc_y, 0.25f, 1 }, b = { ndc_x, ndc_y, 0.75f, 1 };
            glm_mat4_mulv(inv, a, a);
            glm_mat4_mulv(inv, b, b);

            // Order the two unprojected points by which is actually nearer the
            // eye rather than assuming the depth range runs near-to-far: this
            // projection is reversed-Z, so it does not, and b - a comes out
            // pointing backwards. Negating that to "fix" it flips x and y along
            // with z, which silently mirrors the entire sky in both axes -- the
            // sun ends up on the wrong side of frame while the water, which
            // never asked the projection anything, keeps its glitter path on
            // the right. Two suns, or in practice none.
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
            for (int k = 0; k < 3; k += 1) {
                px[k] = (unsigned char)(pow(clamp01(c[k]), gr) * 255.0f + 0.5f);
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

    // the sun direction, from its elevation and its bearing off the view axis
    {
        const mfloat_t e = SUN_ELEV * (mfloat_t)M_PI / 180.0f;
        const mfloat_t a = SUN_AZIM * (mfloat_t)M_PI / 180.0f;

        g_sun[0] = sin(a) * cos(e);
        g_sun[1] = sin(e);
        g_sun[2] = -cos(a) * cos(e);
        glm_vec3_normalize(g_sun);
    }

    printf("TIDELINE  %dx%d  ss %d (%dx%d)  passes %d  shading rate %.2fpx\n",
        out_w, out_h, ss, rw, rh, passes, shade_rate);

    enum RY_RENDERER_OPTIONS options = RY_ENABLE_RENDER_BUFFER | RY_ENABLE_DEPTH_BUFFER | RY_ENABLE_RASTERIZER_BUFFER;
    struct ryRenderer *renderer = ry_newRenderer(rw, rh, options);

    struct ryCamera *camera = ry_newCamera(CAM_FOV, (mfloat_t)rw / (mfloat_t)rh, 0.30f, 30000.0f);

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

        updateScene(t);
        setupCamera(camera, r * cos(th), r * sin(th), jx, jy, rw, rh);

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
