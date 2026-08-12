/**
 * NOCTURNE : an offline render. A river embankment, at street level, at night.
 *
 * You are standing on the pavement of a quai. The river is over the parapet to
 * your left, the traffic is beside you, the shopfronts are on your right, a
 * bridge crosses the frame ahead and the far bank burns away behind it. There
 * are people on both pavements.
 *
 * Where the other offline samples were about geometry, this one is about the
 * A-buffer, and about light with no light source in it. Almost everything that
 * makes a street look like a street after dark is emissive, transparent and
 * overlapping -- signs, windows, headlamps, the haze they all sit in -- and all
 * of it has to composite in depth order against solids that are themselves
 * nearly black.
 *
 * The thing worth watching is the ground, and the water.
 *
 * There is no ray tracer here and no reflection pass, so neither surface can
 * see the city. What they can do is treat every sign in the city as a light:
 * the sample keeps an array of the brightest sources -- blade signs, shopfront
 * glass, lamp globes, every car -- and the wet-asphalt and water shaders run a
 * very tight specular against each one, on the finite-difference normal of the
 * relief they are standing on. A mirror-sharp highlight from a small bright
 * source IS its reflection; there is nothing else the reflection of a point
 * light can be. So the right behaviour falls out for free: neon smears down the
 * road towards you, stretches as its sign climbs the facade, pools where the
 * camber holds water and breaks up where it does not. It is the trick TIDELINE
 * used for the sun path, pointed at four dozen coloured sources instead of one.
 *
 * The same array is then read a second time as diffuse, and that is what
 * actually lights the scene: a figure walking past a magenta sign is lit
 * magenta down one side, and there is no other lamp anywhere doing it.
 *
 * Everything else follows from being at night, in a city, at eye level:
 *
 *  - the windows are shading, not geometry -- a grid in facade coordinates and
 *    a hash saying which are burning -- which buys tens of thousands of lit
 *    windows for no objects at all, and the same trick writes the signs;
 *  - the buildings are built the way buildings are: a stepped mass, cornice
 *    bands, balconies with rails, an awning, glazed shopfronts, a blade sign
 *    hung out over the pavement, tanks and vents on the roof;
 *  - people and cars are re-posed at every shutter sample, so they smear rather
 *    than stutter and the headlamps draw themselves as streaks;
 *  - the aperture is wide, because at street level it has to be: the far neon
 *    goes to discs and the near parapet goes soft.
 *
 * Usage : nocturne [--preview] [--passes N] [--width N] [-o out.png]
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
static const char *out_path = "nocturne.png";

// ---- camera ----
#define CAM_FOV 46.0f
#define APERTURE 0.075f
#define SHUTTER 0.085f

static vec3 cam_pos = { -7.8f, 1.68f, 14.0f };
static vec3 cam_look = { -2.2f, 4.90f, -46.0f };

// ---- the street, in metres, across ----
//   x < RIVER_X       the water, well below the pavement
//   RIVER_X..QUAI_X   the quai wall and the coping stone on top of it
//   QUAI_X..KERB_L    the river pavement, where the camera is standing
//   KERB_L..KERB_R    the roadway
//   KERB_R..FRONT_X   the shop pavement, which is the busy one
//   FRONT_X onwards   the buildings
#define RIVER_X (-10.6f)
#define QUAI_X (-9.1f)
#define KERB_L (-6.3f)
#define KERB_R 6.3f
#define FRONT_X 9.7f

#define WATER_Y (-3.6f)
#define FAR_BANK_Y 0.55f
#define WALK_Y 0.155f
#define PARAPET_Y 1.06f

#define BRIDGE_Z (-86.0f)
#define BRIDGE_Y 12.6f

#define TRAIN_Z (BRIDGE_Z + 2.8f)
#define TRAIN_Y (BRIDGE_Y + 1.75f)
#define TRAIN_PITCH 22.3f

#define BLOCKS 13
#define FARTOWERS 30
#define FARBLOCKS 58
#define PEOPLE 96
#define BROLLIES 62
#define CARS 5
#define BCARS 3
#define LAMPS 9
#define GLINTS 128

#define WAVES 5
#define HAZE_DIST 620.0f
#define RAIN 1500

// the distance past which the finest octave of paving relief is retired; there
// is no texture here to mipmap, so the octaves have to be dropped by hand
#define GRAIN_FADE 34.0f

static mfloat_t g_t = 0;
static vec3 g_cam_right = { 1, 0, 0 };
static vec3 g_cam_up = { 0, 1, 0 };
static vec3 g_cam_fwd = { 0, 0, -1 };
static vec3 g_eye = { 0, 0, 0 };

enum { KIND_WATER = 0, KIND_PAVE, KIND_STONE, KIND_FACADE, KIND_TOWER,
       KIND_TRIM, KIND_SHOP, KIND_SIGN, KIND_GLOW, KIND_PERSON, KIND_CAR,
       KIND_BROLLY, KIND_RAIN, KIND_TRAIN, KIND_GLASS, KIND_BOAT, KIND_WAKE,
       KIND_MOON, KIND_LANTERN, KIND_PLANE };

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
    mfloat_t k0, k1;         // kind-specific knobs
};

struct fx_object {
    struct ryObject *obj;
    struct ryGrid *grid;
    struct ryShader *shader;
    struct fx_data *data;
    struct rySceneNode *node;
};

#define FX_MAX_OBJECTS 3400

struct wave {
    mfloat_t dx, dz, len, amp, steep, speed;
};

// one flat patch of ground: water, roadway or pavement
struct patch_conf {
    mfloat_t x0, x1, z0, z1;
    mfloat_t y;
    int kind;                // 0 water, 1 road, 2 pavement
};

struct box_conf {
    mfloat_t w, h, d;
    mfloat_t e1, e2;
};

// a building mass: rectangular in plan, stepped in section
struct mass_conf {
    mfloat_t w, d, h;
    mfloat_t set_at[2], set_by[2];
    int sets;
    mfloat_t bay, ground;
    mfloat_t lit, warm, seed;
    mfloat_t relief;         // how much surface detail this one is worth
};

struct tube_conf {
    vec3 a, b;
    mfloat_t rad, sag;
};

struct figure_conf {
    mfloat_t h;              // total height
    mfloat_t girth;          // build
    mfloat_t bulk;           // coat, bag, whatever they are carrying
    mfloat_t seed;
};

// the underside of the body, with the wheels below it
#define CAR_RIDE 0.30f
#define CAR_WHEEL 0.32f

struct car_conf {
    mfloat_t len, wid, hgt;
    mfloat_t cabin;
};

struct brolly_conf {
    mfloat_t rad, rise, sag;
};

struct carriage_conf {
    mfloat_t len, wid, hgt;
    mfloat_t seed;
    int cab;                 // -1 leading, +1 trailing, 0 an ordinary coach
};

struct boat_conf {
    mfloat_t len, beam, draft;
};

// a lamp standard, and the lantern on top of it. Both are lathes: one radius
// profile each, walked as a surface of revolution, which gets the whole thing
// -- plinth, fluted shaft, collar, glazed lantern, roof and finial -- out of
// two objects rather than a stack of boxes.
struct post_conf {
    mfloat_t h, scale;
};

struct fuse_conf {
    mfloat_t len, rad;
};

struct wing_conf {
    mfloat_t span, root, tip, sweep, dihedral, thick;
};

struct lantern_conf {
    mfloat_t h, scale;
};

// A drop, drawn as a short vertical streak that faces the camera. It is given
// some length of its own on purpose: at this shutter a drop falls about half a
// metre, and a couple of dozen accumulation samples of a round dot would come
// out as a dotted line. The geometry closes the gaps the sampling leaves.
struct rain_conf {
    mfloat_t len, wid;
};

struct drop {
    struct rySceneNode *node;
    vec3 p0;
    mfloat_t fall, size, bright, phase;
};

// a light that the wet ground and the water are allowed to see
struct glint {
    vec3 pos;
    vec3 color;
    mfloat_t power;
};

struct mover {
    struct rySceneNode *node;
    vec3 p0;
    mfloat_t speed, dir;
    mfloat_t phase;
    int glint;               // index into g_glint, or -1
};

static struct fx_object g_items[FX_MAX_OBJECTS];
static int g_item_count = 0;

static struct rySceneNode *g_scene;
static struct wave g_wave[WAVES];

static struct patch_conf g_patch[520];
static int g_patch_count = 0;

static struct mass_conf g_mass[BLOCKS + FARTOWERS + FARBLOCKS];
static int g_mass_count = 0;

static struct box_conf g_box[420];
static int g_box_count = 0;

static struct tube_conf g_tube[360];
static int g_tube_count = 0;

static struct figure_conf g_figure[PEOPLE];
static struct figure_conf g_pax[64];
static int g_pax_count = 0;
static struct car_conf g_carbody[CARS];

static struct glint g_glint[GLINTS];
static int g_glint_count = 0;

static struct mover g_person[PEOPLE];
static struct mover g_car[CARS];
static struct mover g_bcar[BCARS];

static struct brolly_conf g_brolly[BROLLIES];
static int g_brolly_count = 0;

static struct post_conf g_post[48];
static struct lantern_conf g_lant[48];
static int g_lamp_count = 0;

static struct fuse_conf g_fuse;
static struct wing_conf g_wing, g_tailplane, g_fin;
static struct rySceneNode *g_plane;
static vec3 g_plane_p0;
static mfloat_t g_plane_v = 0;

static struct rain_conf g_rain_shape;
static struct drop g_drop[RAIN];

static struct boat_conf g_boat_hull;
static struct rySceneNode *g_boat;
static vec3 g_boat_p0;
static mfloat_t g_boat_v = 0;
static int g_boat_glint = -1;

#define CARRIAGES 7
static struct carriage_conf g_carriage[CARRIAGES];
static struct rySceneNode *g_train;
static mfloat_t g_train_x0 = 0, g_train_v = 0;
static int g_train_glint[CARRIAGES];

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

// see ORRERY: rasterizer.c casts to unsigned char with no clamp, so anything
// over 1.0 wraps to a colour it has no business being. A night street is
// nothing but over-range sources, so this earns its keep.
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

// The overcast is breaking up over the far bank. Through the rift: some stars,
// and the moon with the halo a moon gets when it is shining through the torn
// edge of a rain cloud. The direction is a unit vector, and the water reads it
// directly rather than through the glint array, because it is a direction and
// not a place.
#define MOON_X (-0.1150f)
#define MOON_Y 0.3350f
#define MOON_Z (-0.9350f)

// a tangent frame at the moon, so the disc has a left and a right and can
// therefore have a phase; near the moon a direction is M + a*U + b*V
#define MOON_UX (-0.9926f)
#define MOON_UY 0.0000f
#define MOON_UZ 0.1221f
#define MOON_VX 0.0409f
#define MOON_VY 0.9421f
#define MOON_VZ 0.3325f

#define MOON_R 0.0082f

// where its own light comes from. Built perpendicular to the line of sight,
// then tilted around it and tipped a few degrees past half -- see GLADE: at
// dead half the terminator is a straight line, and a straight line reads as a
// shape someone cut out rather than as a sphere.
static vec3 g_moon_sun = { 1, 0, 0 };

static mfloat_t moonDot(mfloat_t *dir) {
    return dir[0] * MOON_X + dir[1] * MOON_Y + dir[2] * MOON_Z;
}

// stars on a grid in azimuth and elevation, one candidate per cell, with the
// three by three neighbourhood searched so none is ever clipped by a cell edge
static mfloat_t starField(mfloat_t *dir) {
    if (dir[1] < 0.04f) {
        return 0;
    }

    const mfloat_t el = asin(clamp01(dir[1]));
    const mfloat_t az = atan2(dir[2], dir[0]);

    const mfloat_t sc = 92.0f;
    const mfloat_t gx = az * sc * cos(el), gy = el * sc;

    const int ix = (int)floor(gx), iy = (int)floor(gy);
    mfloat_t best = 0;

    for (int j = -1; j <= 1; j += 1) {
        for (int i = -1; i <= 1; i += 1) {
            const mfloat_t h = hash2i(ix + i, iy + j);
            if (h > 0.16f) {
                continue;
            }

            const mfloat_t px = (mfloat_t)(ix + i) + hash1(h * 311.0f + 1.0f);
            const mfloat_t py = (mfloat_t)(iy + j) + hash1(h * 577.0f + 2.0f);
            const mfloat_t dx = gx - px, dy = gy - py;

            const mfloat_t mag = 0.20f + 0.80f * pow(hash1(h * 839.0f + 3.0f), 2.2f);
            const mfloat_t k = exp(-(dx * dx + dy * dy) / 0.0060f) * mag;

            if (k > best) {
                best = k;
            }
        }
    }

    return best;
}

// the palette every sign and shopfront in the city is drawn from
static void neonColor(mfloat_t k, mfloat_t *out) {
    static const mfloat_t pal[8][3] = {
        { 5.20f, 0.62f, 2.10f },   // magenta
        { 0.44f, 2.90f, 5.00f },   // cyan
        { 5.40f, 0.44f, 0.24f },   // red
        { 0.60f, 4.60f, 1.15f },   // green
        { 5.00f, 2.55f, 0.60f },   // amber
        { 1.35f, 1.70f, 5.20f },   // blue
        { 4.70f, 3.90f, 2.70f },   // warm white
        { 5.10f, 1.35f, 0.42f },   // orange
    };

    int i = (int)(k * 8);
    i = i < 0 ? 0 : (i > 7 ? 7 : i);

    out[0] = pal[i][0];
    out[1] = pal[i][1];
    out[2] = pal[i][2];
}

// ---- the river ----
static void waterPoint(mfloat_t x, mfloat_t z, mfloat_t *out) {
    mfloat_t px = x, py = WATER_Y, pz = z;

    // the rain landing on it. This is the whole difference between a river at
    // night and a river at night in the rain: the reflections stop being
    // ribbons and become stipple. Retired with distance, since there is no
    // texture here to mipmap.
    const mfloat_t ex = x - g_eye[0], ez = z - g_eye[2];
    const mfloat_t ed = sqrt(ex * ex + ez * ez);
    const mfloat_t fine = 1 - smooth01((ed - 26.0f) / 62.0f);

    py += (vnoise2(x * 6.5f + g_t * 31.0f, z * 6.5f - g_t * 23.0f) - 0.5f) * 0.032f * fine;
    py += (vnoise2(x * 2.1f - g_t * 11.0f, z * 2.1f + g_t * 9.0f) - 0.5f) * 0.048f
        * (1 - smooth01((ed - 70.0f) / 160.0f));

    for (int i = 0; i < WAVES; i += 1) {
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

// ---- the ground ----
// Roadway and pavement are the same surface with different relief: the road is
// cambered and rutted, the pavement is flagged. Both are displaced for real, so
// the finite-difference normal in the shader picks the relief up and the
// reflections break on it -- a bump map could not do that here, because the
// normal is derived from the geometry rather than supplied alongside it.
static mfloat_t paveRelief(mfloat_t x, mfloat_t z, int kind) {
    mfloat_t h = 0;

    const mfloat_t dx = x - g_eye[0], dz = z - g_eye[2];
    const mfloat_t d = sqrt(dx * dx + dz * dz);
    const mfloat_t fine = 1 - smooth01((d - GRAIN_FADE * 0.45f) / GRAIN_FADE);

    if (kind == 1) {
        // camber, and the settled ruts either side of the crown
        const mfloat_t t = x / KERB_R;
        const mfloat_t a = fabs(t) - 0.52f;

        h -= 0.075f * t * t;
        h -= 0.022f * exp(-(a * a) / 0.030f);

        h += (fbm2(x * 0.30f, z * 0.30f, 3) - 0.5f) * 0.055f;
        h += (fbm2(x * 1.35f, z * 1.35f, 2) - 0.5f) * 0.013f;
        h += (fbm2(x * 7.0f, z * 7.0f, 2) - 0.5f) * 0.0045f * fine;

        // and the rain landing on it, which is what actually breaks the
        // reflected neon into the stipple you see on a wet road
        h += (vnoise2(x * 13.0f + g_t * 41.0f, z * 13.0f - g_t * 17.0f) - 0.5f)
           * 0.0055f * fine;
    } else {
        // flagstones: a shallow bevel at every joint
        const mfloat_t fu = fabs(fract(x / 0.90f) - 0.5f) * 2;
        const mfloat_t fv = fabs(fract(z / 0.90f) - 0.5f) * 2;

        h -= 0.012f * (sstep(0.80f, 1.0f, fu) + sstep(0.80f, 1.0f, fv));
        h += (fbm2(x * 0.9f, z * 0.9f, 2) - 0.5f) * 0.016f;
        h += (fbm2(x * 6.0f, z * 6.0f, 2) - 0.5f) * 0.0035f * fine;
        h += (vnoise2(x * 15.0f - g_t * 33.0f, z * 15.0f + g_t * 29.0f) - 0.5f)
           * 0.0040f * fine;
    }

    return h;
}

// how wet a piece of ground is. It is raining, so the answer is mostly "very";
// what is left to say is where the standing water is -- the low places on the
// camber, and the gutters, which are running.
static mfloat_t wetness(mfloat_t x, mfloat_t z, int kind) {
    if (kind == 2) {
        return clamp01(0.68f + 0.30f * fbm2(x * 0.5f + 20.0f, z * 0.5f, 2));
    }

    const mfloat_t pools = smooth01((fbm2(x * 0.30f, z * 0.30f, 3) - 0.40f) * 5.5f);
    const mfloat_t gutter = smooth01((fabs(x) - KERB_R * 0.72f) * 3.4f);

    return clamp01(0.72f + 0.30f * pools + 0.24f * gutter);
}

static void patchEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct patch_conf *c = (struct patch_conf *)user_data;

    const mfloat_t x = c->x0 + (c->x1 - c->x0) * nu;
    const mfloat_t z = c->z0 + (c->z1 - c->z0) * nv;

    if (c->kind == 0) {
        vec3 s;
        waterPoint(x, z, s);

        p[0] = s[0]; p[1] = s[1]; p[2] = s[2]; p[3] = 1;
        return;
    }

    p[0] = x;
    p[1] = c->y + paveRelief(x, z, c->kind);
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

static void sphereEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    ry_spherePoint(p, nu, nv);
}

static void billboardEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    const mfloat_t x = (nu - 0.5f) * 2;
    const mfloat_t y = (nv - 0.5f) * 2;

    p[0] = g_cam_right[0] * x + g_cam_up[0] * y;
    p[1] = g_cam_right[1] * x + g_cam_up[1] * y;
    p[2] = g_cam_right[2] * x + g_cam_up[2] * y;
    p[3] = 1;
}

// the building mass: four walls, stepped back, with a cornice lip on each step
static mfloat_t massWidth(struct mass_conf *c, mfloat_t v) {
    mfloat_t s = 1;

    for (int i = 0; i < c->sets; i += 1) {
        s -= c->set_by[i] * smooth01((v - c->set_at[i]) * 90.0f);

        // the lip that sits on top of the step
        s += c->set_by[i] * 0.55f
           * smooth01((v - c->set_at[i] + 0.016f) * 260.0f)
           * (1 - smooth01((v - c->set_at[i] - 0.004f) * 260.0f));
    }

    return s;
}

// The wall itself, in metres out from the plane of the facade. This is real
// displacement, not a bump map: the shader takes its normal from finite
// differences of this same function, so the reveals round the windows and the
// bands between the floors light and shade themselves. A bump map could not do
// it here even in principle -- there is no normal being supplied alongside the
// surface for one to perturb.
static mfloat_t massRelief(struct mass_conf *c, mfloat_t u, mfloat_t y) {
    if (c->relief <= 0 || y < c->ground - 0.2f) {
        return 0;
    }

    const mfloat_t r = c->relief;
    mfloat_t d = 0;

    // the band at every floor line, and the sill under every window
    const mfloat_t fv = fract((y - c->ground) / 3.35f);
    d += 0.065f * r * sstep(0.90f, 0.96f, fv) * sstep(1.00f, 0.975f, fv);
    d += 0.040f * r * sstep(0.12f, 0.18f, fv) * sstep(0.24f, 0.20f, fv);

    // pilasters standing between the bays
    const mfloat_t wu = fract(u * 4 * c->bay);
    d += 0.055f * r * (sstep(0.00f, 0.06f, wu) * sstep(0.14f, 0.09f, wu)
                     + sstep(0.86f, 0.91f, wu) * sstep(1.00f, 0.94f, wu));

    // and the windows set back into it, which is where most of the read is
    const mfloat_t pane = sstep(0.18f, 0.24f, wu) * sstep(0.82f, 0.76f, wu)
                        * sstep(0.24f, 0.31f, fv) * sstep(0.86f, 0.79f, fv);
    d -= 0.090f * r * pane;

    // the stone itself
    d += (fbm2(u * 210.0f, y * 1.6f, 3) - 0.5f) * 0.022f * r;

    return d;
}

static void massEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct mass_conf *c = (struct mass_conf *)user_data;

    const mfloat_t s = massWidth(c, nv);
    const mfloat_t rel = massRelief(c, nu, nv * c->h);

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

    p[0] = ux * (c->w * s + rel);
    p[1] = nv * c->h;
    p[2] = uz * (c->d * s + rel);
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

// A person, abstracted the way the cars are: a surface of revolution with an
// elliptical section and a profile that runs shoes, legs, coat, shoulders,
// neck, head. One object each, so there can be ninety-six of them.
static mfloat_t figureRadius(struct figure_conf *c, mfloat_t v) {
    const mfloat_t g = c->girth;

    if (v < 0.030f) {                    // shoes
        return mixf(0.055f, 0.105f, v / 0.030f) * g;
    }
    if (v < 0.470f) {                    // legs, together
        const mfloat_t t = (v - 0.030f) / 0.440f;
        return mixf(0.105f, 0.150f, t * t) * g;
    }
    if (v < 0.760f) {                    // coat
        const mfloat_t t = (v - 0.470f) / 0.290f;
        return mixf(0.150f + c->bulk, 0.185f + c->bulk * 0.6f, smooth01(t)) * g;
    }
    if (v < 0.820f) {                    // shoulders
        const mfloat_t t = (v - 0.760f) / 0.060f;
        return mixf(0.205f, 0.170f, t) * g;
    }
    if (v < 0.868f) {                    // neck
        return 0.062f * g;
    }
    if (v < 0.980f) {                    // head
        const mfloat_t t = (v - 0.868f) / 0.112f;
        return sqrt(clamp01(1.0f - (2 * t - 1) * (2 * t - 1)) + 1e-4f) * 0.108f * g;
    }

    const mfloat_t t = (v - 0.980f) / 0.020f;
    return 0.108f * g * sqrt(clamp01(1 - t * t));
}

static void figureEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct figure_conf *c = (struct figure_conf *)user_data;

    const mfloat_t r = figureRadius(c, nv);
    const mfloat_t a = nu * (mfloat_t)M_PI * 2;

    // people are not round: narrow front to back, and they lean into the walk
    const mfloat_t lean = 0.055f * c->h * (nv - 0.3f);

    p[0] = cos(a) * r * 1.06f + lean;
    p[1] = nv * c->h;
    p[2] = sin(a) * r * 0.62f;
    p[3] = 1;
}

// an umbrella: a dome with the fabric sagging between its ribs. Sixty of them
// over the crowd, which is what makes a wet street read as a wet street.
static void brollyEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct brolly_conf *c = (struct brolly_conf *)user_data;

    const mfloat_t a = nu * (mfloat_t)M_PI * 2;
    const mfloat_t t = nv;

    const mfloat_t r = c->rad * cos(t * (mfloat_t)M_PI * 0.5f);
    const mfloat_t sag = c->sag * (1 - t) * (1 - t) * (0.5f - 0.5f * cos(a * 8));

    p[0] = cos(a) * r;
    p[1] = c->rise * sin(t * (mfloat_t)M_PI * 0.5f) - sag;
    p[2] = sin(a) * r;
    p[3] = 1;
}

// a railway carriage: a box with the corners knocked off, on the bridge
static void carriageEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct carriage_conf *c = (struct carriage_conf *)user_data;

    vec4 s;
    ry_superellipsoidPoint(s, nu, nv, 0.22f, 0.16f);

    const mfloat_t along = s[2];
    mfloat_t draw = 1;

    // the cab end is drawn in and raked back, so the unit has a front rather
    // than two identical square ends
    if (c->cab != 0) {
        const mfloat_t t = clamp01((along * (mfloat_t)c->cab - 0.80f) / 0.20f);
        draw = 1 - 0.42f * t * t * (0.55f + 0.45f * clamp01(s[1] + 0.3f));
    }

    // the tumblehome: coach sides lean in below the waist and again at the roof
    const mfloat_t up = s[1];
    const mfloat_t tumble = 1 - 0.16f * clamp01(-up - 0.35f) * 2.2f
                             - 0.20f * clamp01(up - 0.62f) * 2.6f;

    p[0] = along * c->len;
    p[1] = s[1] * c->hgt + c->hgt;
    p[2] = s[0] * c->wid * draw * tumble;
    p[3] = 1;
}

// A launch: a hull pinched to a point at the bow, riding the swell it is
// standing on rather than a flat plane, because the water under it is real
// geometry and can simply be asked how high it is.
static void hullEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct boat_conf *c = (struct boat_conf *)user_data;

    vec4 s;
    ry_superellipsoidPoint(s, nu, nv, 0.62f, 0.42f);

    const mfloat_t along = s[2];
    const mfloat_t bow = 1 - clamp01((along - 0.10f) / 0.90f) * 0.86f;
    const mfloat_t stern = 1 - clamp01((-along - 0.72f) / 0.28f) * 0.25f;

    p[0] = s[0] * c->beam * bow * stern;
    p[1] = s[1] * c->draft + c->draft * 0.42f;
    p[2] = s[2] * c->len;
    p[3] = 1;
}

// An airliner, a kilometre out and three hundred metres up. The fuselage is a
// lathe and the flying surfaces are one function used three times -- wing,
// tailplane and fin are the same planform with different numbers.
static void fuselageEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct fuse_conf *c = (struct fuse_conf *)user_data;

    const mfloat_t t = nv;
    mfloat_t r;

    if (t < 0.085f) {                    // the nose
        r = c->rad * sqrt(clamp01(1 - pow(1 - t / 0.085f, 2.0f)));
    } else if (t < 0.680f) {             // the barrel
        r = c->rad;
    } else {                             // the tail cone, swept up
        r = c->rad * pow(clamp01(1 - (t - 0.680f) / 0.320f), 0.62f);
    }

    const mfloat_t a = nu * (mfloat_t)M_PI * 2;
    const mfloat_t rise = 0.55f * c->rad * smooth01((t - 0.70f) / 0.30f);

    p[0] = (t - 0.5f) * c->len;
    p[1] = sin(a) * r + rise;
    p[2] = cos(a) * r;
    p[3] = 1;
}

// v wraps the section: down the top surface, back along the bottom, so the
// plate is closed and has a thickness rather than being a sheet of paper
static void wingEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct wing_conf *c = (struct wing_conf *)user_data;

    const mfloat_t t = (nu - 0.5f) * 2;
    const mfloat_t at = fabs(t);

    const mfloat_t chord = mixf(c->root, c->tip, at * at * 0.5f + at * 0.5f);
    const mfloat_t s = (nv < 0.5f) ? nv * 2 : (1 - nv) * 2;
    const mfloat_t side = (nv < 0.5f) ? 1.0f : -1.0f;

    const mfloat_t camber = sin(s * (mfloat_t)M_PI) * c->thick * chord
                          * (side > 0 ? 1.0f : 0.55f);

    p[0] = at * c->sweep + (s - 0.25f) * chord;
    p[1] = at * c->dihedral + side * camber;
    p[2] = t * c->span;
    p[3] = 1;
}

// A rounded square, which is the section a lantern and a cast column both
// want; n = 2 gives a circle and n = 8 nearly a box.
static mfloat_t squircle(mfloat_t a, mfloat_t n) {
    const mfloat_t ca = fabs(cos(a)), sa = fabs(sin(a));
    return 1.0f / pow(pow(ca, n) + pow(sa, n), 1.0f / n);
}

static mfloat_t postRadius(mfloat_t v) {
    if (v < 0.028f) { return 0.290f; }                                   // plinth
    if (v < 0.052f) { return mixf(0.290f, 0.215f, (v - 0.028f) / 0.024f); }
    if (v < 0.082f) { return 0.215f; }                                   // base drum
    if (v < 0.118f) { return mixf(0.215f, 0.118f, smooth01((v - 0.082f) / 0.036f)); }
    if (v < 0.620f) { return mixf(0.118f, 0.079f, (v - 0.118f) / 0.502f); }  // shaft
    if (v < 0.648f) { return 0.103f; }                                   // collar
    if (v < 0.930f) { return mixf(0.074f, 0.058f, (v - 0.648f) / 0.282f); }
    if (v < 0.968f) { return mixf(0.058f, 0.112f, smooth01((v - 0.930f) / 0.038f)); }

    return 0.112f;                                                       // the cap it stands on
}

static void postEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct post_conf *c = (struct post_conf *)user_data;

    const mfloat_t a = nu * (mfloat_t)M_PI * 2;
    mfloat_t r = postRadius(nv) * c->scale;

    // fluting up the shaft, and a square plinth at the bottom
    if (nv > 0.130f && nv < 0.610f) {
        r *= 1.0f + 0.055f * cos(a * 8);
    } else if (nv < 0.052f) {
        r *= squircle(a, 6.0f);
    }

    p[0] = cos(a) * r;
    p[1] = nv * c->h;
    p[2] = sin(a) * r;
    p[3] = 1;
}

static mfloat_t lanternRadius(mfloat_t v) {
    if (v < 0.070f) { return mixf(0.115f, 0.150f, v / 0.070f); }         // skirt
    if (v < 0.115f) { return 0.150f; }
    if (v < 0.700f) { return mixf(0.150f, 0.108f, (v - 0.115f) / 0.585f); }  // the glass
    if (v < 0.760f) { return mixf(0.108f, 0.165f, smooth01((v - 0.700f) / 0.060f)); }
    if (v < 0.930f) { return mixf(0.165f, 0.030f, pow((v - 0.760f) / 0.170f, 0.75f)); }  // roof
    if (v < 0.965f) { return 0.026f; }                                   // spike
    return sqrt(clamp01(1 - pow((v - 0.965f) / 0.035f, 2.0f))) * 0.048f;  // finial
}

static void lanternEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct lantern_conf *c = (struct lantern_conf *)user_data;

    const mfloat_t a = nu * (mfloat_t)M_PI * 2;
    const mfloat_t r = lanternRadius(nv) * c->scale * squircle(a, 5.0f);

    p[0] = cos(a) * r;
    p[1] = nv * c->h;
    p[2] = sin(a) * r;
    p[3] = 1;
}

// A raindrop: a short vertical streak, kept broadside to the camera by pivoting
// about world up rather than about the view axis, so it stays vertical.
static void rainEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct rain_conf *c = (struct rain_conf *)user_data;

    vec3 side;
    glm_vec3_cross((vec3){ 0, 1, 0 }, g_cam_fwd, side);
    if (glm_vec3_norm2(side) < 1e-8f) {
        glm_vec3_copy(g_cam_right, side);
    }
    glm_vec3_normalize(side);

    const mfloat_t x = (nu - 0.5f) * 2 * c->wid;

    p[0] = side[0] * x;
    p[1] = (nv - 0.5f) * 2 * c->len;
    p[2] = side[2] * x;
    p[3] = 1;
}

// a car, abstracted to a hull with the roof squeezed in over the middle
static void carEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct car_conf *c = (struct car_conf *)user_data;

    vec4 s;
    ry_superellipsoidPoint(s, nu, nv, 0.34f, 0.24f);

    // the greenhouse: pulled in above the waistline and cut off short of both
    // ends, so there is a bonnet and a boot rather than one continuous loaf
    const mfloat_t up = clamp01(s[1]);
    const mfloat_t along = fabs(s[2]);
    const mfloat_t cab = mixf(1.0f, c->cabin,
        smooth01((up - 0.22f) * 3.0f) * smooth01((along - 0.10f) * 2.6f));

    p[0] = s[0] * c->wid * cab;
    p[1] = s[1] * c->hgt + c->hgt + CAR_RIDE;
    p[2] = s[2] * c->len;
    p[3] = 1;
}

// ---- sky ----
// A city at night has no sky worth the name. What it has is its own light
// thrown back down off the muck in the air above it.
// It is raining, so there is a ceiling on it: a low overcast lit orange from
// underneath by the city, which is the brightest thing in the frame that is
// not a sign.
static void skyColor(mfloat_t *dir, mfloat_t *out) {
    const mfloat_t up = clamp01(dir[1]);
    const mfloat_t g = pow(1 - up, 2.2f);

    out[0] = mixf(0.0330f, 0.0900f, g);
    out[1] = mixf(0.0250f, 0.0620f, g);
    out[2] = mixf(0.0215f, 0.0430f, g);

    // the sodium dome sitting over the middle of town, downriver
    const mfloat_t glow = pow(clamp01(1 - fabs(dir[0] + 0.24f) * 1.35f), 3.0f)
                        * pow(clamp01(1 - up * 3.0f), 2.4f)
                        * clamp01(-dir[2] * 1.4f);

    out[0] += 0.130f * glow;
    out[1] += 0.074f * glow;
    out[2] += 0.031f * glow;

    // The break in the overcast, which is a thin place rather than a hole: the
    // cloud never fully clears, the stars only just show through it, and the
    // moon keeps the wide halo it gets when it is shining through rain cloud.
    const mfloat_t md = moonDot(dir);
    const mfloat_t rift = smooth01((md - 0.880f) * 7.2f);

    if (rift > 0.001f) {
        const vec3 clear = { 0.0080f, 0.0100f, 0.0215f };
        for (int i = 0; i < 3; i += 1) {
            out[i] = mixf(out[i], clear[i], rift * 0.52f);
        }

        // barely there, which is all you get through weather like this
        const mfloat_t st = starField(dir) * rift * rift * 0.30f;
        out[0] += st * 0.62f;
        out[1] += st * 0.68f;
        out[2] += st * 0.85f;

        // the halo first, because it is wider than everything else
        const mfloat_t halo = pow(clamp01((md - 0.9400f) / 0.0600f), 2.4f);
        out[0] += halo * 0.148f * mixf(0.45f, 1.0f, rift);
        out[1] += halo * 0.144f * mixf(0.45f, 1.0f, rift);
        out[2] += halo * 0.134f * mixf(0.45f, 1.0f, rift);

        // and the disc. Half of it: the terminator is a straight line through
        // the middle, so the phase is just the sign of the tangent coordinate.
        const mfloat_t a = dir[0] * MOON_UX + dir[1] * MOON_UY + dir[2] * MOON_UZ;
        const mfloat_t b = dir[0] * MOON_VX + dir[1] * MOON_VY + dir[2] * MOON_VZ;
        const mfloat_t r = sqrt(a * a + b * b);

        (void)a; (void)b; (void)r;
    }

    if (dir[1] < 0) {
        const mfloat_t k = clamp01(-dir[1] * 5.0f);
        for (int i = 0; i < 3; i += 1) {
            out[i] = mixf(out[i], 0.0045f, k);
        }
    }
}

// The air between you and a thing at night is lit, but nowhere near as
// brightly as the cloud base lighting it -- so the haze gets its own colour
// rather than the sky's. Tying the two together turned everything past forty
// metres into the same milky tan.
static void applyHaze(mfloat_t *color, mfloat_t dist, mfloat_t *view_dir) {
    const mfloat_t f = 1 - exp(-dist / HAZE_DIST);

    vec3 sky;
    skyColor(view_dir, sky);

    for (int i = 0; i < 3; i += 1) {
        const mfloat_t h = 0.0125f + sky[i] * 0.30f;
        color[i] = mixf(color[i], h, f);
    }
}

// ---- the light, all of which comes out of the sign array ----
//
// A mirror-sharp specular from a small bright source IS its reflection, so a
// tight enough lobe against the displaced normal gives real reflected neon:
// it smears towards the eye, breaks where the relief turns away, and pools
// where the surface is flat and wet.
static void glintSpec(mfloat_t *wp, mfloat_t *n, mfloat_t *toEye,
    mfloat_t shin, mfloat_t gain, mfloat_t maxd2, mfloat_t *acc) {
    if (gain <= 0) {
        return;
    }

    for (int i = 0; i < g_glint_count; i += 1) {
        vec3 ld;
        glm_vec3_sub(g_glint[i].pos, wp, ld);

        const mfloat_t d2 = glm_vec3_norm2(ld);
        if (d2 > maxd2) {
            continue;
        }
        glm_vec3_normalize(ld);

        vec3 h;
        glm_vec3_add(ld, toEye, h);
        glm_vec3_normalize(h);

        const mfloat_t d = glm_vec3_dot(h, n);
        if (d <= 0) {
            continue;
        }

        const mfloat_t s = exp(-(1 - d) * shin) * g_glint[i].power * gain / (d2 + 3.0f);

        acc[0] += g_glint[i].color[0] * s;
        acc[1] += g_glint[i].color[1] * s;
        acc[2] += g_glint[i].color[2] * s;
    }
}

// and the same array read as diffuse, which is the only lighting in the scene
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

        const mfloat_t s = nd * g_glint[i].power * gain / (d2 + 1.5f);

        acc[0] += g_glint[i].color[0] * s;
        acc[1] += g_glint[i].color[1] * s;
        acc[2] += g_glint[i].color[2] * s;
    }
}

// lettering, without any letters: a grid of glyph cells and a hash per cell
static mfloat_t signGlyphs(mfloat_t u, mfloat_t v, mfloat_t cols, mfloat_t rows, mfloat_t seed) {
    const mfloat_t gu = u * cols, gv = v * rows;
    const int iu = (int)gu, iv = (int)gv;
    const mfloat_t cu = fract(gu), cv = fract(gv);

    const mfloat_t on = hash2i(iu + (int)(seed * 37.0f), iv * 7 + (int)(seed * 91.0f));
    if (on < 0.28f) {
        return 0;
    }

    const mfloat_t bar = sstep(0.16f, 0.26f, cu) * sstep(0.86f, 0.76f, cu)
                       * sstep(0.14f, 0.24f, cv) * sstep(0.88f, 0.78f, cv);

    // a stroke taken out of the middle, so the cell is not just a block
    const mfloat_t cut = hash2i(iu * 3 + (int)(seed * 13.0f), iv + 5);
    const mfloat_t hole = (cut < 0.45f)
        ? sstep(0.40f, 0.47f, cv) * sstep(0.62f, 0.55f, cv)
        : sstep(0.42f, 0.49f, cu) * sstep(0.60f, 0.53f, cu);

    return bar * (1 - hole * 0.85f);
}

// ---- shading ----
static void nocturneShader(mfloat_t *rgba, struct ryShader *shader, struct ryCamera *camera,
    struct ryShaderParams *params) {
    struct fx_data *data = (struct fx_data *)shader->user_data;

    const mfloat_t u = params->uv[0], v = params->uv[1];

    mfloat_t alpha = shader->transparent ? data->alpha : 1;
    vec4 base = { data->albedo[0], data->albedo[1], data->albedo[2], 1 };

    // ---- the emissive layers, which is most of what you can actually see ----
    if (data->kind == KIND_GLOW) {
        const mfloat_t dx = (u - 0.5f) * 2, dy = (v - 0.5f) * 2;
        const mfloat_t r = clamp01(1 - sqrt(dx * dx + dy * dy));

        vec3 c = { data->emit[0], data->emit[1], data->emit[2] };
        tonemap3(c);

        alpha *= pow(r, data->k0);
        rgba[0] = c[0] * alpha; rgba[1] = c[1] * alpha; rgba[2] = c[2] * alpha;
        rgba[3] = alpha;
        return;
    }

    if (data->kind == KIND_MOON) {
        // lit as an actual sphere rather than drawn as a shape: the terminator
        // is where the sphere turns away from its own light, so it curves by
        // itself and the limb on the other side is the silhouette
        vec4 d;
        ry_spherePoint(d, u, v);

        const mfloat_t k = glm_vec3_dot(d, g_moon_sun);

        // soft enough to span several micropolygons; a hard cutoff would land
        // the terminator on the dice lattice and staircase down it
        const mfloat_t limb = smooth01(k * 5.5f);

        // maria, low frequency enough to survive the dice, plus a finer
        // speckle of craters that the extra dice here can actually resolve
        const mfloat_t mare = 0.84f + 0.16f * sin(d[0] * 5.3f + 1.1f)
                                          * sin(d[1] * 6.7f) * sin(d[2] * 4.9f);
        const mfloat_t pits = 0.93f + 0.07f * fbm2(d[0] * 11.0f + 4.0f, d[1] * 11.0f, 3);

        // The unlit half has to be dropped outright, not merely dimmed: with
        // no depth write, leaving it at a low alpha lets the sphere's own lit
        // BACK face composite through it, and the moon comes out nearly full
        // whatever the phase is set to.
        const mfloat_t face = mare * pits;
        const mfloat_t veil = 0.88f;

        vec3 c = { face * 2.60f * veil, face * 2.56f * veil, face * 2.42f * veil };
        tonemap3(c);

        alpha *= limb;
        rgba[0] = c[0]; rgba[1] = c[1]; rgba[2] = c[2];
        rgba[3] = alpha;
        return;
    }

    if (data->kind == KIND_RAIN) {
        // softened at both ends so a streak has no hard cut, and coloured by
        // whatever it happens to be falling through: the drops crossing a lamp
        // come out sodium, the ones in between stay slate
        const mfloat_t across = 1 - fabs(u - 0.5f) * 2;
        const mfloat_t along = sstep(0.0f, 0.16f, v) * sstep(1.0f, 0.84f, v);

        vec4 wpr;
        glm_mat4_mulv(data->model, (vec4){ 0, 0, 0, 1 }, wpr);

        vec3 c = { 0.16f, 0.19f, 0.26f };
        vec3 lit = { 0, 0, 0 };
        glintDiffuse(wpr, g_cam_up, 0.85f, 4.0e2f, lit);

        for (int i = 0; i < 3; i += 1) {
            c[i] += lit[i];
        }
        tonemap3(c);

        alpha *= pow(clamp01(across), 1.6f) * along;
        rgba[0] = c[0] * alpha; rgba[1] = c[1] * alpha; rgba[2] = c[2] * alpha;
        rgba[3] = alpha;
        return;
    }

    if (data->kind == KIND_WAKE) {
        // foam: a soft patch, torn along its length
        const mfloat_t dx = (u - 0.5f) * 2, dy = (v - 0.5f) * 2;
        const mfloat_t r = clamp01(1 - sqrt(dx * dx + dy * dy));
        const mfloat_t tear = 0.45f + 0.55f * fbm2(u * 9.0f + data->seed, v * 3.0f, 3);

        vec3 c = { data->emit[0], data->emit[1], data->emit[2] };
        tonemap3(c);

        alpha *= pow(r, 1.7f) * tear;
        rgba[0] = c[0] * alpha; rgba[1] = c[1] * alpha; rgba[2] = c[2] * alpha;
        rgba[3] = alpha;
        return;
    }

    if (data->kind == KIND_SIGN) {
        const mfloat_t glyph = signGlyphs(u, v, data->k0, data->k1, data->seed);

        // the tube outline round the edge of the box
        const mfloat_t eu = fabs(u - 0.5f) * 2, ev = fabs(v - 0.5f) * 2;
        const mfloat_t border = sstep(0.80f, 0.90f, eu) * sstep(1.00f, 0.94f, eu)
                              + sstep(0.80f, 0.90f, ev) * sstep(1.00f, 0.94f, ev);

        const mfloat_t flick = 0.88f + 0.12f * sin(g_t * 47.0f + data->seed * 11.0f);
        const mfloat_t k = (glyph * 1.15f + border * 0.85f) * flick;

        if (k < 0.004f) {
            rgba[0] = rgba[1] = rgba[2] = rgba[3] = 0;
            return;
        }

        vec3 c = { data->emit[0] * k, data->emit[1] * k, data->emit[2] * k };
        tonemap3(c);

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

    // emit is what the surface gives off, diff is the light landing on it and
    // spec is what bounces straight off it into the eye. Keeping the three
    // apart is what stops a wet road under a lamp going to white paper.
    vec3 emit = { 0, 0, 0 };
    vec3 diff = { 0, 0, 0 };
    vec3 spec = { 0, 0, 0 };
    mfloat_t amb = 1;

    if (data->kind == KIND_WATER) {
        const mfloat_t ndv = clamp01(glm_vec3_dot(n, toEye));
        const mfloat_t fres = 0.02f + 0.98f * pow(1 - ndv, 5.0f);

        vec3 r;
        const mfloat_t dd = glm_vec3_dot(viewDir, n);
        for (int i = 0; i < 3; i += 1) {
            r[i] = viewDir[i] - 2 * dd * n[i];
        }
        if (r[1] < 0.004f) {
            r[1] = 0.004f;
            glm_vec3_normalize(r);
        }

        vec3 sky;
        skyColor(r, sky);

        emit[0] = mixf(0.0020f, sky[0] * 0.30f, fres);
        emit[1] = mixf(0.0029f, sky[1] * 0.30f, fres);
        emit[2] = mixf(0.0050f, sky[2] * 0.30f, fres);

        // a mirror lobe against every sign in the city, which is the reflection
        glintSpec(wp, n, toEye, 2600.0f, 340.0f, 4.0e5f, spec);

        // and the moon, which is a direction and not a place, so it gets its
        // own lobe: a path straight down the river towards the eye
        vec3 mh = { MOON_X + toEye[0], MOON_Y + toEye[1], MOON_Z + toEye[2] };
        glm_vec3_normalize(mh);

        const mfloat_t mdot = glm_vec3_dot(mh, n);
        if (mdot > 0) {
            const mfloat_t mk = exp(-(1 - mdot) * 620.0f) * 0.34f;
            spec[0] += mk * 1.00f;
            spec[1] += mk * 1.02f;
            spec[2] += mk * 1.05f;
        }
        amb = 0;
    } else if (data->kind == KIND_PAVE) {
        const int road = (data->k0 > 0.5f);
        const mfloat_t wet = wetness(p0[0], p0[2], road ? 1 : 2);

        if (road) {
            const mfloat_t grit = fbm2(p0[0] * 5.5f, p0[2] * 5.5f, 3);
            base[0] = 0.062f * (0.55f + 0.9f * grit);
            base[1] = 0.060f * (0.55f + 0.9f * grit);
            base[2] = 0.064f * (0.55f + 0.9f * grit);

            // lane markings, worn
            const mfloat_t centre = sstep(0.16f, 0.10f, fabs(p0[0]))
                                  * sstep(0.42f, 0.50f, fract(p0[2] / 6.0f));
            const mfloat_t edge = sstep(0.14f, 0.07f, fabs(fabs(p0[0]) - (KERB_R - 0.55f)));
            const mfloat_t paint = clamp01(centre + edge)
                                 * (0.55f + 0.45f * fbm2(p0[0] * 2.2f, p0[2] * 2.2f, 2));

            for (int i = 0; i < 3; i += 1) {
                base[i] = mixf(base[i], 0.42f, paint);
            }

            // wet asphalt goes dark and glossy; thermoplastic paint stays matt
            const mfloat_t gloss = wet * (1 - paint * 0.75f);
            const mfloat_t dark = mixf(1.0f, 0.42f, wet * (1 - paint * 0.8f));

            for (int i = 0; i < 3; i += 1) {
                base[i] *= dark;
            }

            // the tight lobe is the reflected sign, the loose one is the sheen
            glintSpec(wp, n, toEye, mixf(120.0f, 1500.0f, gloss), 26.0f * gloss, 1.4e4f, spec);
            glintSpec(wp, n, toEye, 26.0f, 1.5f * gloss, 1.4e4f, spec);
        } else {
            const mfloat_t stone = fbm2(p0[0] * 3.0f + 9.0f, p0[2] * 3.0f, 3);
            base[0] = 0.082f * (0.62f + 0.8f * stone);
            base[1] = 0.078f * (0.62f + 0.8f * stone);
            base[2] = 0.075f * (0.62f + 0.8f * stone);

            const mfloat_t gloss = wet * 0.8f;
            glintSpec(wp, n, toEye, mixf(90.0f, 700.0f, gloss), 5.0f * gloss, 9.0e3f, spec);
        }

        glintDiffuse(wp, n, 4.2f, 6.4e3f, diff);
        amb = 0.55f;
    } else if (data->kind == KIND_FACADE || data->kind == KIND_TOWER) {
        struct mass_conf *c = (struct mass_conf *)data->eval_user_data;

        const mfloat_t grime = fbm2(p0[0] * 2.6f + c->seed, p0[1] * 2.6f, 4);
        const mfloat_t sooty = fbm2(p0[0] * 0.11f, p0[1] * 0.09f + c->seed, 2);

        // streaking, which is what rain actually does to a dirty wall
        const mfloat_t run = fbm2(p0[0] * 5.5f + c->seed, p0[1] * 0.28f, 2);

        const mfloat_t tint = (0.52f + 0.85f * grime) * (0.6f + 0.7f * sooty)
                            * (0.80f + 0.34f * run);
        base[0] = 0.140f * tint;
        base[1] = 0.134f * tint;
        base[2] = 0.146f * tint;

        // The windows. Tens of thousands of them and not one is an object: a
        // grid in facade coordinates and a hash saying which are burning.
        const mfloat_t wu = u * 4 * c->bay;
        const mfloat_t wv = (p0[1] - c->ground) / 3.35f;

        if (wv > 0) {
            const mfloat_t cu = fract(wu), cv = fract(wv);
            const int iu = (int)wu, iv = (int)wv;

            const mfloat_t pane = sstep(0.20f, 0.30f, cu) * sstep(0.80f, 0.70f, cu)
                                * sstep(0.22f, 0.34f, cv) * sstep(0.82f, 0.70f, cv);

            const mfloat_t roll = hash2i(iu + (int)(c->seed * 71.0f), iv * 5 + (int)(c->seed * 29.0f));

            if (roll < c->lit) {
                const mfloat_t k = hash1(roll * 53.0f + c->seed);
                const mfloat_t warm = clamp01(c->warm + (k - 0.5f) * 0.55f);

                // a blind pulled part way down on about a third of them
                const mfloat_t blind = (k < 0.34f) ? sstep(0.78f, 0.62f, cv) : 1.0f;
                const mfloat_t br = (0.30f + 0.70f * k) * pane * blind * 2.7f;

                emit[0] += br * mixf(0.60f, 1.00f, warm);
                emit[1] += br * mixf(0.78f, 0.70f, warm);
                emit[2] += br * mixf(1.00f, 0.36f, warm);
            }
        }

        // only the bottom few floors are near enough to be lit by the street
        if (p0[1] < 22.0f) {
            glintDiffuse(wp, n, 3.0f, 1.6e3f, diff);
        }
        amb = 0.9f;
    } else if (data->kind == KIND_SHOP) {
        // shopfront glass: a lit interior seen through it, plus the mullions
        const mfloat_t mull = sstep(0.030f, 0.060f, fract(u * data->k0))
                            * sstep(0.970f, 0.940f, fract(u * data->k0));

        const mfloat_t depth = 0.55f + 0.45f * sstep(0.05f, 0.75f, v);
        const mfloat_t rack = 0.62f + 0.38f * sin(v * 19.0f + data->seed * 3.0f);

        vec3 c;
        neonColor(data->k1, c);

        const mfloat_t k = depth * rack * mull * 0.60f;

        emit[0] = mixf(2.30f, c[0] * 0.42f, 0.45f) * k;
        emit[1] = mixf(2.05f, c[1] * 0.42f, 0.45f) * k;
        emit[2] = mixf(1.70f, c[2] * 0.42f, 0.45f) * k;

        base[0] = base[1] = base[2] = 0.004f;
        amb = 0.2f;
    } else if (data->kind == KIND_PERSON || data->kind == KIND_BROLLY) {
        // Silhouettes, and deliberately so: a wet coat at night is a shape with
        // a wet edge on it and nothing else, which is exactly what this
        // renderer can draw honestly. Almost all of the read is the rim.
        base[0] = data->albedo[0];
        base[1] = data->albedo[1];
        base[2] = data->albedo[2];

        const mfloat_t ndv = clamp01(glm_vec3_dot(n, toEye));
        const mfloat_t rim = pow(1 - ndv, 3.4f);

        glintDiffuse(wp, n, 2.6f, 3.6e3f, diff);
        glintSpec(wp, n, toEye, 22.0f, 0.85f + 5.5f * rim, 3.6e3f, spec);
        amb = 0.55f;
    } else if (data->kind == KIND_TRAIN) {
        struct carriage_conf *c = (struct carriage_conf *)data->eval_user_data;

        base[0] = 0.075f; base[1] = 0.078f; base[2] = 0.086f;

        // the livery: a band at the waist and a darker skirt below it
        const mfloat_t wl = (p0[1] - TRAIN_Y) / (c->hgt * 2);
        const mfloat_t stripe = sstep(0.400f, 0.425f, wl) * sstep(0.490f, 0.465f, wl);
        const mfloat_t skirt = sstep(0.240f, 0.200f, wl);

        base[0] = mixf(base[0], 0.240f, stripe);
        base[1] = mixf(base[1], 0.115f, stripe);
        base[2] = mixf(base[2], 0.055f, stripe);

        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(base[i], 0.030f, skirt);
        }

        // door shuts and the panel lines between them, cut as shading rather
        // than geometry -- at this distance they are a pixel wide at most
        const mfloat_t du = fract(p0[0] / 4.30f + c->seed * 0.31f);
        const mfloat_t shut = sstep(0.000f, 0.012f, du) * sstep(0.045f, 0.033f, du);
        for (int i = 0; i < 3; i += 1) {
            base[i] *= 1 - 0.55f * shut;
        }

        // The window band. The near side of it is not drawn at all -- alpha
        // zero, cut out by the alpha test -- so the line of sight goes through
        // the hole, past the passengers standing inside, and lands on the far
        // wall, which is blown out. That is what makes the figures read as
        // silhouettes: they are genuinely in front of the light, not painted
        // to look as though they are.
        const mfloat_t band = sstep(0.505f, 0.530f, v) * sstep(0.735f, 0.710f, v);
        const mfloat_t along = fabs(p0[0]) / c->len;

        const mfloat_t wu = (p0[0] / 2.15f) + c->seed;
        const mfloat_t mull = sstep(0.10f, 0.19f, fract(wu)) * sstep(0.90f, 0.81f, fract(wu));
        const mfloat_t door = sstep(0.86f, 0.90f, along);

        const mfloat_t glazed = band * mull * (1 - door);

        if (p0[2] > 0) {
            if (glazed > 0.5f) {
                rgba[0] = rgba[1] = rgba[2] = rgba[3] = 0;
                return;
            }
        } else {
            // the far wall, lit hard enough to print through everything in
            // front of it
            emit[0] += glazed * 5.60f;
            emit[1] += glazed * 5.70f;
            emit[2] += glazed * 5.30f;
        }

        // a strip light under the roof, and the spill down the near wall
        const mfloat_t strip = sstep(0.735f, 0.765f, v) * sstep(0.880f, 0.845f, v);
        emit[0] += strip * 0.55f;
        emit[1] += strip * 0.56f;
        emit[2] += strip * 0.52f;

        // and the ribs across the roof, which catch the wet
        const mfloat_t ribs = sstep(0.900f, 0.930f, v);
        if (ribs > 0) {
            const mfloat_t rr = fract(p0[0] / 1.15f);
            const mfloat_t rib = sstep(0.00f, 0.10f, rr) * sstep(0.30f, 0.20f, rr);
            glintSpec(wp, n, toEye, 90.0f, 2.4f * ribs * (0.3f + rib), 4.0e3f, spec);
        }

        glintSpec(wp, n, toEye, 400.0f, 3.0f, 4.0e3f, spec);
        amb = 1.1f;
    } else if (data->kind == KIND_BOAT) {
        const mfloat_t ndv = clamp01(glm_vec3_dot(n, toEye));
        const mfloat_t fres = 0.05f + 0.95f * pow(1 - ndv, 4.0f);

        // a boot topping, and the waterline it is wet up to
        const mfloat_t band = sstep(0.455f, 0.470f, v) * sstep(0.545f, 0.530f, v);
        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(base[i], 0.012f, band);
        }

        glintDiffuse(wp, n, 5.0f, 4.0e3f, diff);
        glintSpec(wp, n, toEye, 700.0f, 6.0f * (0.4f + fres), 4.0e3f, spec);
        amb = 1.2f;
    } else if (data->kind == KIND_PLANE) {
        base[0] = 0.150f; base[1] = 0.152f; base[2] = 0.160f;

        // it is above the murk, so it gets a fraction of the haze the city
        // does -- otherwise at a kilometre it dissolves completely
        // lit from underneath by the whole city, which is the only thing
        // down there to light it
        const mfloat_t belly = clamp01(0.5f - 0.5f * n[1]);

        vec3 sky;
        skyColor((vec3){ 0, 1, 0 }, sky);

        for (int i = 0; i < 3; i += 1) {
            diff[i] += sky[i] * 4.0f * clamp01(0.35f + 0.65f * n[1]) + 0.030f;
        }

        diff[0] += belly * 0.235f;
        diff[1] += belly * 0.155f;
        diff[2] += belly * 0.080f;

        for (int i = 0; i < 3; i += 1) {
            base[i] = base[i] * diff[i] + spec[i];
        }

        applyHaze(base, dist * 0.30f, viewDir);
        tonemap3(base);

        rgba[0] = base[0] * alpha; rgba[1] = base[1] * alpha;
        rgba[2] = base[2] * alpha; rgba[3] = alpha;
        return;
    } else if (data->kind == KIND_LANTERN) {
        base[0] = 0.055f; base[1] = 0.054f; base[2] = 0.058f;

        // the glazed panels, with the bars at the corners left dark
        const mfloat_t body = sstep(0.110f, 0.128f, v) * sstep(0.700f, 0.680f, v);
        const mfloat_t corner = sstep(0.055f, 0.020f, fabs(fract(u * 4 + 0.5f) - 0.5f));
        const mfloat_t pane = body * (1 - corner);

        // hotter in the middle where the mantle is, and dirty at the bottom
        const mfloat_t mantle = exp(-pow((v - 0.36f) / 0.20f, 2.0f));
        const mfloat_t soot = 0.55f + 0.45f * fbm2(u * 12.0f + data->seed, v * 7.0f, 2);
        const mfloat_t k = pane * (0.30f + 1.35f * mantle) * soot;

        emit[0] += k * 3.35f;
        emit[1] += k * 1.95f;
        emit[2] += k * 0.78f;

        glintSpec(wp, n, toEye, 120.0f, 2.0f, 2.6e3f, spec);
        amb = 0.9f;
    } else if (data->kind == KIND_GLASS) {
        // the carriage window itself: what you see through it is the layer
        // behind, so all this one contributes is a tint and the wet sheen
        const mfloat_t ndv = clamp01(glm_vec3_dot(n, toEye));
        const mfloat_t fres = 0.04f + 0.96f * pow(1 - ndv, 4.0f);

        // beading, because it is raining on it
        const mfloat_t bead = fbm2(u * 34.0f, v * 12.0f, 3);

        glintSpec(wp, n, toEye, mixf(240.0f, 30.0f, bead), 2.2f + 14.0f * fres,
            4.0e3f, spec);

        alpha *= 0.55f + 0.45f * fres;
        amb = 0.5f;
    } else if (data->kind == KIND_CAR) {
        struct car_conf *cc = (struct car_conf *)data->eval_user_data;

        const mfloat_t ndv = clamp01(glm_vec3_dot(n, toEye));
        const mfloat_t fres = 0.04f + 0.96f * pow(1 - ndv, 4.5f);

        // the glazing, taken off the world height of the waistline rather than
        // off v, so it lands in the same place whatever the body shape is
        const mfloat_t wl = (p0[1] - CAR_RIDE) / (cc->hgt * 2);
        const mfloat_t glass = sstep(0.56f, 0.63f, wl);

        // a rubbing strip along the flank, and the shut lines
        const mfloat_t strip = sstep(0.30f, 0.34f, wl) * sstep(0.40f, 0.36f, wl);

        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(base[i], 0.0075f, glass);
            base[i] = mixf(base[i], 0.012f, strip);
        }

        glintDiffuse(wp, n, 3.4f, 3.0e3f, diff);

        // wet paint is a mirror at grazing angles and nearly matt head on
        glintSpec(wp, n, toEye, mixf(1400.0f, 3200.0f, glass),
            (5.0f + 26.0f * fres) * mixf(1.0f, 1.8f, glass), 3.0e3f, spec);
        amb = 1.2f;
    } else {
        // stone and trim
        const mfloat_t stone = fbm2(p0[0] * 1.5f + data->seed, p0[1] * 1.5f, 3);

        base[0] *= 0.6f + 0.85f * stone;
        base[1] *= 0.6f + 0.85f * stone;
        base[2] *= 0.6f + 0.85f * stone;

        glintDiffuse(wp, n, 5.0f, 2.6e3f, diff);
        glintSpec(wp, n, toEye, 60.0f, 0.5f, 2.6e3f, spec);
    }

    // one dim sky light, which is all the ambient a night scene gets, plus a
    // constant scrape of city bounce so that nothing is ever absolutely black
    if (amb > 0) {
        vec3 sky;
        skyColor((vec3){ 0, 1, 0 }, sky);
        const mfloat_t up = clamp01(0.35f + 0.65f * n[1]);

        for (int i = 0; i < 3; i += 1) {
            diff[i] += sky[i] * 1.9f * up * amb + 0.011f;
        }
    }

    for (int i = 0; i < 3; i += 1) {
        base[i] = base[i] * diff[i] + spec[i] + emit[i];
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
    if (g_item_count >= FX_MAX_OBJECTS) {
        fprintf(stderr, "nocturne: out of object slots (%d)\n", FX_MAX_OBJECTS);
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
    glm_vec3_copy((vec3){ 0.150f, 0.145f, 0.140f }, it->data->albedo);
    glm_vec3_copy((vec3){ 1, 1, 1 }, it->data->emit);
    glm_mat4_identity(it->data->model);

    it->shader = ry_newShader(nocturneShader);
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

// a lamp globe, a headlamp, the halo round a sign: an additive disc
static struct fx_object *addBloom(struct rySceneNode *node, mfloat_t *pos, mfloat_t r,
    mfloat_t *color, mfloat_t falloff, mfloat_t alpha) {
    struct fx_object *o = addObject(node, billboardEval, NULL, KIND_GLOW, ADDITIVE, 1, alpha,
        1.0f, 30, pos, (vec3){ r, r, r }, NULL);

    glm_vec3_copy(color, o->data->emit);
    o->data->k0 = falloff;
    o->grid->step_u = 1.0f / 10.0f;
    o->grid->step_v = 1.0f / 10.0f;
    o->shader->shading = SMOOTH;
    o->shader->alpha_test = 0.003f;

    return o;
}

static struct fx_object *addSlab(mfloat_t x, mfloat_t y, mfloat_t z,
    mfloat_t w, mfloat_t h, mfloat_t d, int kind, mfloat_t *albedo, mint_t dice) {
    if (g_box_count >= (int)(sizeof(g_box) / sizeof(g_box[0]))) {
        fprintf(stderr, "nocturne: out of box slots\n");
        exit(1);
    }

    struct box_conf *b = &g_box[g_box_count++];

    b->w = w; b->h = h; b->d = d;
    b->e1 = 0.09f; b->e2 = 0.09f;

    struct fx_object *o = addObject(g_scene, boxEval, b, kind, NORMAL, 0, 1,
        shade_rate, dice, (vec3){ x, y, z }, (vec3){ 1, 1, 1 }, NULL);

    if (albedo) {
        glm_vec3_copy(albedo, o->data->albedo);
    }
    o->data->normal_eps = 0.0035f;
    o->data->normal_eps_v = 0.0035f;

    return o;
}

static struct fx_object *addLamp(mfloat_t x, mfloat_t y, mfloat_t z,
    mfloat_t scale, mfloat_t *color, mfloat_t glow, mint_t dice, mfloat_t rate);

// ---- ground ----
static void buildGround(void) {
    const mfloat_t len[WAVES] = { 17.0f, 9.5f, 5.2f, 2.6f, 1.25f };
    const mfloat_t amp[WAVES] = { 0.105f, 0.062f, 0.034f, 0.016f, 0.0072f };
    const mfloat_t ang[WAVES] = { 0.06f, -0.40f, 0.72f, -1.05f, 1.40f };
    const mfloat_t stp[WAVES] = { 0.82f, 0.74f, 0.64f, 0.50f, 0.38f };

    for (int i = 0; i < WAVES; i += 1) {
        g_wave[i].dx = sin(ang[i]);
        g_wave[i].dz = cos(ang[i]);
        g_wave[i].len = len[i];
        g_wave[i].amp = amp[i];
        g_wave[i].steep = stp[i];
        g_wave[i].speed = sqrt(9.81f * (mfloat_t)M_PI * 2 / len[i]) * 0.32f;
    }

    // z divisions, graded away from the camera and shared by everything flat
    mfloat_t zs[22];
    int zn = 0;

    zs[zn++] = 22.0f;
    mfloat_t z = 22.0f, step = 2.4f;
    while (z > -900.0f && zn < 21) {
        z -= step;
        step *= 1.42f;
        zs[zn++] = z;
    }

    // the water, out to the far bank
    const mfloat_t xs[11] = { RIVER_X, -13.0f, -17.0f, -23.5f, -34.0f, -52.0f,
                              -82.0f, -135.0f, -230.0f, -400.0f, -760.0f };

    for (int i = 0; i < zn - 1; i += 1) {
        for (int j = 0; j < 10; j += 1) {
            struct patch_conf *c = &g_patch[g_patch_count++];

            c->x0 = xs[j]; c->x1 = xs[j + 1];
            c->z0 = zs[i]; c->z1 = zs[i + 1];
            c->y = WATER_Y;
            c->kind = 0;

            const mfloat_t mx = (c->x0 + c->x1) * 0.5f - cam_pos[0];
            const mfloat_t mz = (c->z0 + c->z1) * 0.5f - cam_pos[2];
            const mfloat_t d = sqrt(mx * mx + mz * mz);

            const mint_t dice = d < 40 ? 260 : (d < 140 ? 150 : 70);

            struct fx_object *o = addObject(g_scene, patchEval, c, KIND_WATER, NORMAL, 0, 1,
                shade_rate, dice, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);

            // the normal has to sample a fixed metric distance, not a fixed uv
            // step, or the patch boundaries show up as contour seams
            o->data->normal_eps = 0.030f / fabs(c->x1 - c->x0);
            o->data->normal_eps_v = 0.030f / fabs(c->z1 - c->z0);
        }
    }

    // the roadway, in three lanes' worth of columns, and the two pavements
    const mfloat_t rx[4] = { KERB_L, -2.1f, 2.1f, KERB_R };

    for (int i = 0; i < zn - 1 && zs[i + 1] > -220.0f; i += 1) {
        const mfloat_t mz = (zs[i] + zs[i + 1]) * 0.5f - cam_pos[2];
        const mfloat_t d = fabs(mz);
        const mint_t dice = d < 22 ? 340 : (d < 70 ? 190 : 90);

        for (int j = 0; j < 3; j += 1) {
            struct patch_conf *c = &g_patch[g_patch_count++];

            c->x0 = rx[j]; c->x1 = rx[j + 1];
            c->z0 = zs[i]; c->z1 = zs[i + 1];
            c->y = 0;
            c->kind = 1;

            struct fx_object *o = addObject(g_scene, patchEval, c, KIND_PAVE, NORMAL, 0, 1,
                shade_rate, dice, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
            o->data->k0 = 1;
            o->data->normal_eps = 0.018f / fabs(c->x1 - c->x0);
            o->data->normal_eps_v = 0.018f / fabs(c->z1 - c->z0);
        }

        for (int j = 0; j < 2; j += 1) {
            struct patch_conf *c = &g_patch[g_patch_count++];

            c->x0 = j ? KERB_R : QUAI_X;
            c->x1 = j ? FRONT_X : KERB_L;
            c->z0 = zs[i]; c->z1 = zs[i + 1];
            c->y = WALK_Y;
            c->kind = 2;

            struct fx_object *o = addObject(g_scene, patchEval, c, KIND_PAVE, NORMAL, 0, 1,
                shade_rate, dice, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
            o->data->k0 = 0;
            o->data->normal_eps = 0.018f / fabs(c->x1 - c->x0);
            o->data->normal_eps_v = 0.018f / fabs(c->z1 - c->z0);
        }
    }

    // kerbs
    const vec3 kerb_col = { 0.170f, 0.165f, 0.158f };
    addSlab(KERB_L - 0.08f, WALK_Y * 0.5f, -100.0f, 0.10f, WALK_Y * 0.5f, 124.0f,
        KIND_STONE, (mfloat_t *)kerb_col, 200);
    addSlab(KERB_R + 0.08f, WALK_Y * 0.5f, -100.0f, 0.10f, WALK_Y * 0.5f, 124.0f,
        KIND_STONE, (mfloat_t *)kerb_col, 200);

    // The quai edge, built as courses rather than as one slab. A parapet that
    // is a single block reads as a rail hovering over the pavement; giving it a
    // plinth to stand on, and setting the courses back as they rise, is what
    // puts it on the ground.
    const mfloat_t qx = (RIVER_X + QUAI_X) * 0.5f;
    const mfloat_t qw = (QUAI_X - RIVER_X) * 0.5f;

    const vec3 wall_col = { 0.160f, 0.150f, 0.138f };
    const vec3 plinth_col = { 0.185f, 0.176f, 0.162f };
    const vec3 cope_col = { 0.150f, 0.143f, 0.133f };

    // the wall proper, going down past the waterline
    addSlab(qx, (WATER_Y - 1.4f + 0.34f) * 0.5f, -100.0f,
        qw, (0.34f - WATER_Y + 1.4f) * 0.5f, 124.0f,
        KIND_STONE, (mfloat_t *)wall_col, 260);

    // the plinth course, sitting on the pavement
    addSlab(qx - 0.03f, (0.34f + 0.62f) * 0.5f, -100.0f,
        qw - 0.03f, 0.14f, 124.0f,
        KIND_STONE, (mfloat_t *)plinth_col, 220);

    // the parapet, set back from it
    addSlab(qx - 0.09f, (0.62f + PARAPET_Y) * 0.5f, -100.0f,
        qw - 0.09f, (PARAPET_Y - 0.62f) * 0.5f, 124.0f,
        KIND_STONE, (mfloat_t *)wall_col, 240);

    // and the coping over the top, oversailing it by a hand's width
    addSlab(qx - 0.06f, PARAPET_Y + 0.055f, -100.0f,
        qw - 0.02f, 0.055f, 124.0f,
        KIND_STONE, (mfloat_t *)cope_col, 240);

    // Piers along the parapet. From eye height you never see the outer face of
    // a quai wall -- only the top of the coping -- so a plain run of it reads
    // as a rail hovering over the water however it is built underneath. The
    // piers are what put it on the pavement: each one is a visible vertical
    // that starts at your feet and ends at the coping.
    for (int i = 0; i < 26; i += 1) {
        const mfloat_t pz = 12.0f - (mfloat_t)i * 5.4f;

        addSlab(qx - 0.02f, (WALK_Y + PARAPET_Y) * 0.5f, pz,
            qw - 0.02f, (PARAPET_Y - WALK_Y) * 0.5f, 0.30f,
            KIND_STONE, (mfloat_t *)plinth_col, 110);

        // and a cap on each, which catches the lamps
        addSlab(qx - 0.05f, PARAPET_Y + 0.135f, pz,
            qw + 0.01f, 0.075f, 0.36f,
            KIND_STONE, (mfloat_t *)cope_col, 90);
    }

    // bollards along the pavement, which tie the edge to the ground
    for (int i = 0; i < 15; i += 1) {
        const mfloat_t bz = 4.0f - (mfloat_t)i * 7.6f;

        struct tube_conf *t = &g_tube[g_tube_count++];
        glm_vec3_copy((vec3){ QUAI_X + 0.40f, WALK_Y, bz }, t->a);
        glm_vec3_copy((vec3){ QUAI_X + 0.40f, WALK_Y + 0.62f, bz }, t->b);
        t->rad = 0.085f;
        t->sag = 0;

        struct fx_object *bo = addObject(g_scene, tubeEval, t, KIND_TRIM, NORMAL, 0, 1,
            shade_rate, 70, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
        glm_vec3_copy((vec3){ 0.055f, 0.054f, 0.058f }, bo->data->albedo);
    }
}

// ---- the buildings on the shop side ----
static void buildBlocks(void) {
    const vec3 trim_col = { 0.145f, 0.140f, 0.134f };
    const vec3 awn_col = { 0.115f, 0.098f, 0.092f };
    const vec3 roof_col = { 0.098f, 0.098f, 0.106f };

    mfloat_t z = 18.0f;

    for (int i = 0; i < BLOCKS; i += 1) {
        const mfloat_t f = (mfloat_t)i * 1.37f + 0.5f;

        const mfloat_t wid = 9.0f + hash1(f * 1.7f) * 14.0f;      // along the street
        const mfloat_t hgt = 16.0f + pow(hash1(f * 3.1f), 1.6f) * 44.0f;
        const mfloat_t dep = 13.0f + hash1(f * 5.3f) * 12.0f;

        const mfloat_t cz = z - wid * 0.5f;
        const mfloat_t cx = FRONT_X + dep;

        struct mass_conf *m = &g_mass[g_mass_count++];

        m->w = dep; m->d = wid * 0.5f; m->h = hgt;
        m->bay = 2 + (mfloat_t)(int)(2 + hash1(f * 7.1f) * 4);
        m->ground = 4.6f;
        m->lit = 0.30f + hash1(f * 9.7f) * 0.42f;
        m->warm = 0.35f + hash1(f * 11.3f) * 0.6f;
        m->seed = hash1(f * 13.9f) * 40.0f;

        m->relief = 1.0f;
        m->sets = (hgt > 34.0f) ? 2 : 1;
        m->set_at[0] = 0.135f;                    // the cornice over the shops
        m->set_by[0] = 0.055f;
        m->set_at[1] = 0.52f + hash1(f * 17.3f) * 0.22f;
        m->set_by[1] = 0.10f + hash1(f * 19.1f) * 0.08f;

        struct fx_object *b = addObject(g_scene, massEval, m, KIND_FACADE, NORMAL, 0, 1,
            shade_rate, 720, (vec3){ cx, 0, cz }, (vec3){ 1, 1, 1 }, NULL);

        // a fixed metric step, not a fixed uv step: u wraps the whole perimeter
        // and v climbs the whole height, so the two are nowhere near the same
        b->data->normal_eps = 0.030f / (4 * (dep + wid));
        b->data->normal_eps_v = 0.030f / hgt;

        // ---- the ground floor ----
        const mfloat_t shop_hue = hash1(f * 23.7f);
        vec3 shop_col;
        neonColor(shop_hue, shop_col);

        struct fx_object *g = addObject(g_scene, panelEval, NULL, KIND_SHOP, NORMAL, 0, 1,
            shade_rate, 90, (vec3){ FRONT_X - 0.22f, 2.30f, cz },
            (vec3){ 1, 1.35f, wid * 0.42f }, (vec3){ 0, 90.0f, 0 });
        g->data->k0 = 3 + floor(wid * 0.55f);
        g->data->k1 = shop_hue;

        addGlint((vec3){ FRONT_X - 0.9f, 2.2f, cz },
            (vec3){ mixf(2.4f, shop_col[0], 0.35f), mixf(2.1f, shop_col[1], 0.35f),
                    mixf(1.7f, shop_col[2], 0.35f) },
            wid * 0.115f);

        // the awning over it
        addSlab(FRONT_X - 0.85f, 3.62f, cz, 0.85f, 0.05f, wid * 0.44f,
            KIND_TRIM, (mfloat_t *)awn_col, 90);

        // the cornice band above the shops, and one more up the facade
        addSlab(FRONT_X - 0.18f, 4.72f, cz, 0.34f, 0.24f, wid * 0.5f,
            KIND_TRIM, (mfloat_t *)trim_col, 120);

        if (hgt > 26.0f) {
            addSlab(FRONT_X + 0.10f, hgt * 0.62f, cz, 0.30f, 0.20f, wid * 0.47f,
                KIND_TRIM, (mfloat_t *)trim_col, 100);
        }

        // balconies on the lower floors, each with a rail
        const int balconies = 1 + (int)(hash1(f * 29.3f) * 3);
        for (int k = 0; k < balconies; k += 1) {
            const mfloat_t by = m->ground + 3.35f * (mfloat_t)(1 + k * 2) + 0.2f;
            if (by > hgt - 3.0f) {
                break;
            }

            const mfloat_t bw = wid * (0.16f + hash1(f * 31.1f + k) * 0.16f);
            const mfloat_t bz = cz + (hash1(f * 37.7f + k * 3) - 0.5f) * wid * 0.5f;

            addSlab(FRONT_X - 0.42f, by, bz, 0.45f, 0.045f, bw,
                KIND_TRIM, (mfloat_t *)trim_col, 70);

            struct tube_conf *t = &g_tube[g_tube_count++];
            glm_vec3_copy((vec3){ FRONT_X - 0.85f, by + 0.90f, bz - bw }, t->a);
            glm_vec3_copy((vec3){ FRONT_X - 0.85f, by + 0.90f, bz + bw }, t->b);
            t->rad = 0.035f;
            t->sag = 0;

            addObject(g_scene, tubeEval, t, KIND_TRIM, NORMAL, 0, 1,
                shade_rate, 60, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
        }

        // ---- the signs ----
        // a blade hung out over the pavement, seen face on from down the street
        if (hash1(f * 41.3f) < 0.80f) {
            const mfloat_t sh = 2.2f + hash1(f * 43.9f) * 4.6f;
            const mfloat_t sw = 0.55f + hash1(f * 47.1f) * 0.55f;
            const mfloat_t sy = 5.4f + hash1(f * 53.3f) * 6.0f;

            vec3 col;
            neonColor(hash1(f * 59.7f), col);

            struct fx_object *s = addObject(g_scene, panelEval, NULL, KIND_SIGN,
                ADDITIVE, 1, 0.94f, shade_rate, 130,
                (vec3){ FRONT_X - 1.25f, sy, cz }, (vec3){ sw, sh, 1 }, NULL);
            glm_vec3_copy(col, s->data->emit);
            s->data->k0 = 1;
            s->data->k1 = floor(sh / 0.85f);
            s->shader->alpha_test = 0.003f;

            // the bracket it hangs off
            addSlab(FRONT_X - 0.65f, sy + sh - 0.1f, cz, 0.62f, 0.035f, 0.035f,
                KIND_TRIM, (mfloat_t *)trim_col, 40);

            addGlint((vec3){ FRONT_X - 1.25f, sy, cz }, col, sh * sw * 0.42f);
            addBloom(g_scene, (vec3){ FRONT_X - 1.25f, sy, cz }, sh * 0.62f, col, 3.4f, 0.28f);
        }

        // a band along the facade above the awning
        if (hash1(f * 61.1f) < 0.65f) {
            vec3 col;
            neonColor(hash1(f * 67.3f), col);

            struct fx_object *s = addObject(g_scene, panelEval, NULL, KIND_SIGN,
                ADDITIVE, 1, 0.92f, shade_rate, 120,
                (vec3){ FRONT_X - 0.30f, 5.35f, cz },
                (vec3){ 1, 0.42f, wid * 0.33f }, (vec3){ 0, 90.0f, 0 });
            glm_vec3_copy(col, s->data->emit);
            s->data->k0 = floor(wid * 0.42f);
            s->data->k1 = 1;
            s->shader->alpha_test = 0.003f;

            addGlint((vec3){ FRONT_X - 0.7f, 5.35f, cz }, col, wid * 0.10f);
        }

        // ---- roof clutter ----
        const int tanks = 1 + (int)(hash1(f * 71.9f) * 3);
        for (int k = 0; k < tanks; k += 1) {
            const mfloat_t tw = 0.7f + hash1(f * 73.1f + k) * 1.3f;

            addSlab(cx + (hash1(f * 79.3f + k) - 0.5f) * dep * 0.9f,
                hgt + tw * 0.7f, cz + (hash1(f * 83.7f + k) - 0.5f) * wid * 0.7f,
                tw, tw * 0.7f, tw * 0.8f, KIND_TRIM, (mfloat_t *)roof_col, 60);
        }

        z -= wid + 0.6f + hash1(f * 89.1f) * 1.2f;
    }
}

// ---- the far bank ----
static void buildFarBank(void) {
    for (int i = 0; i < FARTOWERS; i += 1) {
        const mfloat_t f = (mfloat_t)i * 2.11f + 7.0f;

        const mfloat_t depth = 150.0f + hash1(f * 1.7f) * 640.0f;
        const mfloat_t across = -(126.0f + pow(hash1(f * 3.1f), 0.75f) * 380.0f);

        struct mass_conf *m = &g_mass[g_mass_count++];

        m->w = 8.0f + hash1(f * 5.3f) * 20.0f;
        m->d = 8.0f + hash1(f * 7.1f) * 20.0f;
        m->h = 34.0f + pow(hash1(f * 9.7f), 1.8f) * 190.0f;
        m->bay = 4 + (mfloat_t)(int)(hash1(f * 11.3f) * 7);
        m->ground = 0;
        m->lit = 0.22f + hash1(f * 13.9f) * 0.45f;
        m->warm = hash1(f * 17.3f);
        m->seed = hash1(f * 19.1f) * 40.0f;
        m->relief = (depth < 300.0f) ? 0.45f : 0.0f;
        m->sets = 1;
        m->set_at[0] = 0.55f + hash1(f * 23.7f) * 0.3f;
        m->set_by[0] = 0.09f;

        struct fx_object *b = addObject(g_scene, massEval, m, KIND_TOWER, NORMAL, 0, 1,
            shade_rate * 1.6f, 260, (vec3){ across, FAR_BANK_Y, -depth },
            (vec3){ 1, 1, 1 }, NULL);
        b->data->normal_eps = 0.00030f;
        b->data->normal_eps_v = 0.00030f;

        // a sign facing back across the water on some of them
        if (hash1(f * 29.3f) < 0.42f) {
            const mfloat_t sw = m->d * (0.4f + hash1(f * 31.1f) * 0.45f);
            const mfloat_t sh = 4.0f + hash1(f * 37.7f) * 11.0f;
            const mfloat_t sy = m->h * (0.42f + hash1(f * 41.3f) * 0.5f);

            vec3 col;
            neonColor(hash1(f * 43.9f), col);

            struct fx_object *s = addObject(g_scene, panelEval, NULL, KIND_SIGN,
                ADDITIVE, 1, 0.90f, shade_rate * 2, 70,
                (vec3){ across + m->w + 0.5f, sy, -depth },
                (vec3){ sw, sh, 1 }, (vec3){ 0, -90.0f, 0 });
            glm_vec3_copy(col, s->data->emit);
            s->data->k0 = 1;
            s->data->k1 = floor(sh / 2.6f);
            s->shader->alpha_test = 0.003f;

            addGlint((vec3){ across + m->w + 0.5f, sy, -depth }, col, sh * sw * 0.9f);
        }
    }

    // The low town behind the wharf: the tall towers alone leave a hole between
    // the waterline and the skyline, and a city does not go straight from a
    // quay wall to a hundred metres of office block. These are the four and
    // five storey streets in between, packed close and mostly lit.
    for (int i = 0; i < FARBLOCKS; i += 1) {
        const mfloat_t f = (mfloat_t)i * 1.71f + 11.0f;

        struct mass_conf *m = &g_mass[g_mass_count++];

        m->w = 5.0f + hash1(f * 1.7f) * 11.0f;
        m->d = 5.0f + hash1(f * 3.1f) * 13.0f;
        m->h = 7.0f + pow(hash1(f * 5.3f), 1.5f) * 26.0f;
        m->bay = 2 + (mfloat_t)(int)(hash1(f * 7.1f) * 4);
        m->ground = 0;
        m->lit = 0.26f + hash1(f * 9.7f) * 0.44f;
        m->warm = 0.45f + hash1(f * 11.3f) * 0.55f;
        m->seed = hash1(f * 13.9f) * 40.0f;
        m->relief = 0.35f;
        m->sets = 1;
        m->set_at[0] = 0.86f;
        m->set_by[0] = 0.05f;

        // banked up away from the water so the roofline climbs behind the wharf
        const mfloat_t back = pow(hash1(f * 17.3f), 0.8f);
        const mfloat_t bx = -(112.0f + back * 165.0f);
        const mfloat_t bz = -20.0f - hash1(f * 19.1f) * 560.0f;

        struct fx_object *b = addObject(g_scene, massEval, m, KIND_TOWER, NORMAL, 0, 1,
            shade_rate * 1.5f, 180, (vec3){ bx, FAR_BANK_Y, bz },
            (vec3){ 1, 1, 1 }, NULL);
        b->data->normal_eps = 0.030f / (4 * (m->w + m->d));
        b->data->normal_eps_v = 0.030f / m->h;

        // a lit sign on the river face of a few of them
        if (hash1(f * 23.7f) < 0.22f) {
            vec3 col;
            neonColor(hash1(f * 29.3f), col);

            const mfloat_t sw = m->d * 0.55f;
            const mfloat_t sh = 1.6f + hash1(f * 31.1f) * 3.4f;

            struct fx_object *sg = addObject(g_scene, panelEval, NULL, KIND_SIGN,
                ADDITIVE, 1, 0.90f, shade_rate * 2, 50,
                (vec3){ bx + m->w + 0.4f, FAR_BANK_Y + m->h * 0.72f, bz },
                (vec3){ sw, sh, 1 }, (vec3){ 0, -90.0f, 0 });
            glm_vec3_copy(col, sg->data->emit);
            sg->data->k0 = 1;
            sg->data->k1 = floor(sh / 1.1f);
            sg->shader->alpha_test = 0.003f;
        }
    }

    // The far bank, which needs to be a bank: ground standing above the water,
    // a wall holding it up, a walkway lit along the top of it, and the
    // buildings set back behind all that. Without it the towers read as though
    // somebody stood them in the river.
    const vec3 bank_col = { 0.100f, 0.096f, 0.092f };
    const vec3 wall_col = { 0.190f, 0.180f, 0.168f };
    vec3 sodium = { 4.20f, 2.40f, 0.88f };

    addSlab(-500.0f, (WATER_Y + FAR_BANK_Y) * 0.5f, -320.0f,
        403.0f, (FAR_BANK_Y - WATER_Y) * 0.5f, 660.0f,
        KIND_STONE, (mfloat_t *)bank_col, 110);

    // the wall, standing a little proud of the ground behind it
    addSlab(-96.0f, (WATER_Y - 1.6f + FAR_BANK_Y + 0.75f) * 0.5f, -320.0f,
        1.1f, (FAR_BANK_Y + 0.75f - WATER_Y + 1.6f) * 0.5f, 660.0f,
        KIND_STONE, (mfloat_t *)wall_col, 130);

    // low sheds and wharf buildings right at the water, so the ground is
    // occupied rather than bare
    for (int i = 0; i < 16; i += 1) {
        const mfloat_t g = (mfloat_t)i * 1.93f + 2.0f;
        const mfloat_t sw = 6.0f + hash1(g * 1.7f) * 13.0f;
        const mfloat_t sh = 3.5f + hash1(g * 3.1f) * 7.0f;

        addSlab(-104.0f - hash1(g * 5.3f) * 16.0f, FAR_BANK_Y + sh * 0.5f,
            -30.0f - hash1(g * 7.1f) * 520.0f,
            5.0f + hash1(g * 9.7f) * 7.0f, sh * 0.5f, sw,
            KIND_STONE, (mfloat_t *)bank_col, 80);
    }

    // and a run of lamps along the far walkway, which is what actually says
    // "that is a bank and not a wall in the water"
    for (int i = 0; i < 14; i += 1) {
        addLamp(-99.5f, FAR_BANK_Y, -18.0f - (mfloat_t)i * 30.0f,
            1.0f, sodium, 0.68f, 80, shade_rate * 1.5f);
    }

    // the railing along the top of it, in four long runs
    for (int i = 0; i < 4; i += 1) {
        struct tube_conf *t = &g_tube[g_tube_count++];
        const mfloat_t z0 = 20.0f - (mfloat_t)i * 165.0f;

        glm_vec3_copy((vec3){ -97.6f, FAR_BANK_Y + 1.05f, z0 }, t->a);
        glm_vec3_copy((vec3){ -97.6f, FAR_BANK_Y + 1.05f, z0 - 165.0f }, t->b);
        t->rad = 0.055f;
        t->sag = 0;

        struct fx_object *rl = addObject(g_scene, tubeEval, t, KIND_TRIM, NORMAL, 0, 1,
            shade_rate, 200, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
        glm_vec3_copy((vec3){ 0.115f, 0.112f, 0.108f }, rl->data->albedo);
    }
}

static void buildTrain(void);

// ---- the bridge, crossing the frame ahead ----
static void buildBridge(void) {
    const vec3 stone = { 0.145f, 0.140f, 0.134f };
    vec3 sodium = { 4.10f, 2.30f, 0.80f };

    // the deck, running out over the river to the left
    addSlab(-150.0f, BRIDGE_Y, BRIDGE_Z, 172.0f, 0.9f, 5.4f,
        KIND_STONE, (mfloat_t *)stone, 220);

    // its parapet, and the beam under it
    addSlab(-150.0f, BRIDGE_Y + 1.35f, BRIDGE_Z + 5.3f, 172.0f, 0.55f, 0.22f,
        KIND_TRIM, (mfloat_t *)stone, 200);
    addSlab(-150.0f, BRIDGE_Y - 1.3f, BRIDGE_Z, 172.0f, 0.5f, 4.2f,
        KIND_TRIM, (mfloat_t *)stone, 160);

    // the abutment on this bank, back behind the shopfronts
    addSlab(24.0f, BRIDGE_Y * 0.5f, BRIDGE_Z, 11.0f, BRIDGE_Y * 0.5f, 6.5f,
        KIND_STONE, (mfloat_t *)stone, 160);

    // and the columns carrying the deck over the street itself
    for (int i = 0; i < 2; i += 1) {
        const mfloat_t px = i ? 8.0f : -8.0f;

        addSlab(px, (BRIDGE_Y - 1.6f) * 0.5f + WALK_Y, BRIDGE_Z,
            0.95f, (BRIDGE_Y - 1.6f) * 0.5f, 2.2f,
            KIND_STONE, (mfloat_t *)stone, 180);
    }

    // piers standing in the river
    for (int i = 0; i < 3; i += 1) {
        const mfloat_t px = -46.0f - (mfloat_t)i * 74.0f;

        addSlab(px, (WATER_Y + BRIDGE_Y - 1.6f) * 0.5f, BRIDGE_Z,
            3.0f, (BRIDGE_Y - 1.6f - WATER_Y) * 0.5f, 4.6f,
            KIND_STONE, (mfloat_t *)stone, 160);
    }

    // lamps along its edge, which the water sees first
    for (int i = 0; i < 14; i += 1) {
        addLamp(6.0f - (mfloat_t)i * 21.0f, BRIDGE_Y + 1.9f, BRIDGE_Z + 5.2f,
            0.80f, sodium, 0.58f, 110, shade_rate * 1.2f);
    }

    // a little road traffic on the near side of the deck
    for (int i = 0; i < BCARS; i += 1) {
        const mfloat_t f = (mfloat_t)i * 3.7f + 1.0f;
        const mfloat_t dir = (i & 1) ? 1.0f : -1.0f;

        struct mover *m = &g_bcar[i];

        m->node = ry_newSceneNode();
        ry_addSceneNode(g_scene, m->node);

        glm_vec3_copy((vec3){ -140.0f + hash1(f) * 150.0f, BRIDGE_Y + 1.5f,
                              BRIDGE_Z - 3.2f }, m->p0);
        m->speed = 15.0f + hash1(f * 2.3f) * 9.0f;
        m->dir = dir;
        m->phase = 0;

        const vec3 head = { 4.2f, 4.0f, 3.6f };
        const vec3 tail = { 4.6f, 0.32f, 0.14f };
        const int is_tail = (dir < 0);

        for (int k = 0; k < 2; k += 1) {
            addBloom(m->node, (vec3){ dir * 2.0f, 0, (k ? 0.5f : -0.5f) }, 0.30f,
                is_tail ? (mfloat_t *)tail : (mfloat_t *)head, 2.4f, 0.85f);
        }

        m->glint = addGlint(m->p0, (vec3){ 3.4f, 2.0f, 1.1f }, 0.28f);
    }

    buildTrain();
}

// ---- the train, crossing the bridge ----
//
// This is the deepest stack of A-buffer layers in the sample, and it is here on
// purpose. Along a pixel through the train the compositor is resolving, in
// depth order: the rain in front of the lens, the glow the train is throwing
// into that rain, the halo round each window, the glass, the lit interior
// behind the glass, and the carriage skin behind that. Six surfaces, three
// blend modes, one depth sort, and not one of them is a special case in the
// renderer -- it is all just transparency that happens to overlap.
//
// It is moving at twenty-two metres a second, so the accumulation smears the
// whole stack sideways; and the river, which reads every carriage as a light
// source, smears it a second time on the way down.
#define SPARKS 26

static struct rySceneNode *g_spark_node;

// pull an object off the scene root and hang it on the train instead, so it
// travels with it; addSlab always parents to the root
static void reparent(struct fx_object *o, struct rySceneNode *to) {
    ry_delSceneNodeObject(g_scene, o->obj);
    ry_addSceneNodeObject(to, o->obj);
    o->node = to;
}

static void buildTrain(void) {
    vec3 warm = { 3.05f, 3.10f, 2.85f };
    vec3 skin = { 0.075f, 0.078f, 0.086f };
    vec3 dark = { 0.030f, 0.030f, 0.033f };
    vec3 stone = { 0.130f, 0.126f, 0.120f };

    g_train = ry_newSceneNode();
    ry_addSceneNode(g_scene, g_train);

    g_train_x0 = -148.0f;
    g_train_v = -11.0f;

    // the trackbed, set behind the road deck
    addSlab(-150.0f, TRAIN_Y - 0.30f, TRAIN_Z, 172.0f, 0.30f, 1.9f,
        KIND_TRIM, (mfloat_t *)stone, 180);

    // the catenary, and the masts holding it up
    struct tube_conf *wire = &g_tube[g_tube_count++];
    glm_vec3_copy((vec3){ 20.0f, BRIDGE_Y + 6.85f, TRAIN_Z }, wire->a);
    glm_vec3_copy((vec3){ -330.0f, BRIDGE_Y + 6.85f, TRAIN_Z }, wire->b);
    wire->rad = 0.035f;
    wire->sag = 0;

    struct fx_object *w = addObject(g_scene, tubeEval, wire, KIND_TRIM, NORMAL, 0, 1,
        shade_rate, 220, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
    glm_vec3_copy(dark, w->data->albedo);

    for (int i = 0; i < 9; i += 1) {
        struct tube_conf *t = &g_tube[g_tube_count++];
        const mfloat_t mx = 12.0f - (mfloat_t)i * 34.0f;

        glm_vec3_copy((vec3){ mx, BRIDGE_Y + 0.9f, TRAIN_Z + 1.9f }, t->a);
        glm_vec3_copy((vec3){ mx, BRIDGE_Y + 7.6f, TRAIN_Z + 1.9f }, t->b);
        t->rad = 0.11f;
        t->sag = 0;

        struct fx_object *m = addObject(g_scene, tubeEval, t, KIND_TRIM, NORMAL, 0, 1,
            shade_rate, 90, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
        glm_vec3_copy(dark, m->data->albedo);
    }

    for (int i = 0; i < CARRIAGES; i += 1) {
        struct carriage_conf *c = &g_carriage[i];

        c->len = 10.6f;
        c->wid = 1.42f;
        c->hgt = 1.85f;
        c->seed = (mfloat_t)i * 4.7f;
        c->cab = (i == 0) ? -1 : ((i == CARRIAGES - 1) ? 1 : 0);

        const mfloat_t cx = (mfloat_t)i * TRAIN_PITCH;
        const mfloat_t band_y = TRAIN_Y + c->hgt * 2 * 0.685f;

        struct fx_object *o = addObject(g_train, carriageEval, c, KIND_TRAIN, NORMAL, 0, 1,
            shade_rate, 240, (vec3){ cx, TRAIN_Y, TRAIN_Z },
            (vec3){ 1, 1, 1 }, NULL);
        glm_vec3_copy(skin, o->data->albedo);
        o->data->normal_eps = 0.0012f;
        o->data->normal_eps_v = 0.0012f;
        o->shader->alpha_test = 0.5f;

        // bogies under it, boxes on the roof
        for (int k = 0; k < 2; k += 1) {
            const mfloat_t bx = cx + (k ? 1 : -1) * c->len * 0.62f;

            reparent(addSlab(bx, TRAIN_Y + 0.25f, TRAIN_Z,
                1.55f, 0.42f, 1.20f, KIND_TRIM, (mfloat_t *)dark, 80), g_train);
            reparent(addSlab(bx, TRAIN_Y + c->hgt * 2 + 0.16f, TRAIN_Z,
                1.10f, 0.16f, 0.85f, KIND_TRIM, (mfloat_t *)dark, 70), g_train);
        }

        // the glass in front of the lit interior: real depth-sorted
        // transparency composited over an emissive surface behind it
        struct fx_object *gl = addObject(g_train, panelEval, NULL, KIND_GLASS,
            NORMAL, 1, 0.20f, shade_rate, 110,
            (vec3){ cx, band_y, TRAIN_Z + c->wid + 0.02f },
            (vec3){ c->len * 0.96f, c->hgt * 0.42f, 1 }, NULL);
        glm_vec3_copy((vec3){ 0.030f, 0.038f, 0.048f }, gl->data->albedo);

        // a halo on every window, layered along the whole train
        for (int k = 0; k < 7; k += 1) {
            const mfloat_t wx = cx + ((mfloat_t)k - 3.0f) * (c->len * 2 * 0.135f);

            addBloom(g_train, (vec3){ wx, band_y, TRAIN_Z + c->wid + 0.4f },
                1.15f, (mfloat_t *)warm, 2.8f, 0.30f);
        }

        // and the light the whole carriage is throwing into the rain
        addBloom(g_train, (vec3){ cx, band_y, TRAIN_Z + c->wid + 1.2f },
            6.5f, (mfloat_t *)warm, 1.9f, 0.11f);

        // the destination board over the doors
        vec3 board = { 3.60f, 2.10f, 0.70f };
        struct fx_object *bd = addObject(g_train, panelEval, NULL, KIND_SIGN,
            ADDITIVE, 1, 0.92f, shade_rate, 60,
            (vec3){ cx + c->len * 0.55f, band_y + c->hgt * 0.55f, TRAIN_Z + c->wid + 0.05f },
            (vec3){ 1.25f, 0.19f, 1 }, NULL);
        glm_vec3_copy(board, bd->data->emit);
        bd->data->k0 = 7;
        bd->data->k1 = 1;
        bd->shader->alpha_test = 0.003f;

        // marker lights at both ends of every carriage
        vec3 marker = { 2.40f, 2.30f, 2.00f };
        for (int k = 0; k < 2; k += 1) {
            addBloom(g_train, (vec3){ cx + (k ? 1 : -1) * (c->len - 0.15f),
                TRAIN_Y + 0.55f, TRAIN_Z + c->wid + 0.1f },
                0.30f, (mfloat_t *)marker, 2.6f, 0.75f);
        }

        // the people inside, which is what the windows are for
        for (int k = 0; k < 6; k += 1) {
            const mfloat_t pf = (mfloat_t)i * 13.0f + (mfloat_t)k * 2.7f + 1.0f;
            if (hash1(pf * 3.1f) > 0.78f) {
                continue;
            }

            struct figure_conf *fc = &g_pax[g_pax_count++];
            const int seated = (hash1(pf * 5.3f) < 0.45f);

            fc->h = seated ? (1.20f + hash1(pf * 7.1f) * 0.12f)
                           : (1.62f + hash1(pf * 7.1f) * 0.22f);
            fc->girth = 0.90f + hash1(pf * 9.7f) * 0.30f;
            fc->bulk = hash1(pf * 11.3f) * 0.05f;
            fc->seed = hash1(pf * 13.9f) * 30.0f;

            struct fx_object *pp = addObject(g_train, figureEval, fc, KIND_PERSON,
                NORMAL, 0, 1, shade_rate, 90,
                (vec3){ cx + ((mfloat_t)k - 2.5f) * (c->len * 0.31f)
                           + (hash1(pf * 17.3f) - 0.5f) * 0.8f,
                        TRAIN_Y + 1.16f,
                        TRAIN_Z + (hash1(pf * 19.1f) - 0.5f) * 1.5f },
                (vec3){ 1, 1, 1 },
                (vec3){ 0, hash1(pf * 23.7f) * 360.0f, 0 });
            pp->data->normal_eps = 0.0022f;
            pp->data->normal_eps_v = 0.0022f;
            glm_vec3_copy((vec3){ 0.020f, 0.020f, 0.023f }, pp->data->albedo);
        }

        // the whole carriage is one light as far as the river is concerned
        g_train_glint[i] = addGlint((vec3){ cx, band_y, TRAIN_Z }, warm, 4.2f);
    }

    // the cab: a windscreen with the driver behind it, and a headcode panel
    {
        vec3 amber = { 3.20f, 1.90f, 0.62f };

        struct fx_object *ws = addObject(g_train, panelEval, NULL, KIND_GLASS,
            NORMAL, 1, 0.28f, shade_rate, 80,
            (vec3){ -g_carriage[0].len + 0.55f, TRAIN_Y + 2.55f, TRAIN_Z + 0.92f },
            (vec3){ 0.70f, 0.42f, 1 }, (vec3){ 0, 22.0f, 0 });
        glm_vec3_copy((vec3){ 0.026f, 0.032f, 0.042f }, ws->data->albedo);

        struct figure_conf *dc = &g_pax[g_pax_count++];
        dc->h = 1.32f; dc->girth = 1.0f; dc->bulk = 0.03f; dc->seed = 7.7f;

        struct fx_object *dr = addObject(g_train, figureEval, dc, KIND_PERSON,
            NORMAL, 0, 1, shade_rate, 80,
            (vec3){ -g_carriage[0].len + 1.35f, TRAIN_Y + 1.16f, TRAIN_Z + 0.55f },
            (vec3){ 1, 1, 1 }, (vec3){ 0, 90.0f, 0 });
        glm_vec3_copy((vec3){ 0.020f, 0.020f, 0.023f }, dr->data->albedo);

        struct fx_object *hc = addObject(g_train, panelEval, NULL, KIND_SIGN,
            ADDITIVE, 1, 0.90f, shade_rate, 50,
            (vec3){ -g_carriage[0].len + 0.30f, TRAIN_Y + 3.35f, TRAIN_Z + 0.70f },
            (vec3){ 0.42f, 0.14f, 1 }, NULL);
        glm_vec3_copy(amber, hc->data->emit);
        hc->data->k0 = 4;
        hc->data->k1 = 1;
        hc->shader->alpha_test = 0.003f;
    }

    // ---- the head end ----
    const mfloat_t hx = -g_carriage[0].len - 0.1f;
    vec3 lamp = { 6.40f, 6.20f, 5.70f };
    const mfloat_t hr[3] = { 0.34f, 1.05f, 3.20f };
    const mfloat_t ha[3] = { 0.98f, 0.42f, 0.14f };
    const mfloat_t hf[3] = { 1.6f, 2.4f, 2.0f };

    for (int k = 0; k < 3; k += 1) {
        for (int j = 0; j < 2; j += 1) {
            addBloom(g_train,
                (vec3){ hx, TRAIN_Y + 0.80f + (j ? 1.35f : 0.0f),
                        TRAIN_Z + (j ? 0.0f : (k == 0 ? 1.0f : 0.6f)) },
                hr[k], (mfloat_t *)lamp, hf[k], ha[k]);
        }
    }

    // ---- the tail end ----
    const mfloat_t tx = (mfloat_t)(CARRIAGES - 1) * TRAIN_PITCH + g_carriage[0].len + 0.1f;
    vec3 red = { 5.20f, 0.34f, 0.16f };

    for (int j = 0; j < 2; j += 1) {
        addBloom(g_train, (vec3){ tx, TRAIN_Y + 0.80f, TRAIN_Z + (j ? 0.9f : -0.9f) },
            0.36f, (mfloat_t *)red, 2.4f, 0.90f);
    }

    // ---- the pantograph, and what comes off it ----
    const mfloat_t px = 3.0f * TRAIN_PITCH;
    const mfloat_t roof = TRAIN_Y + g_carriage[0].hgt * 2 + 0.3f;

    struct tube_conf *arm = &g_tube[g_tube_count++];
    glm_vec3_copy((vec3){ px + 1.5f, roof, TRAIN_Z }, arm->a);
    glm_vec3_copy((vec3){ px - 0.4f, BRIDGE_Y + 6.80f, TRAIN_Z }, arm->b);
    arm->rad = 0.055f;
    arm->sag = 0;

    struct fx_object *pa = addObject(g_train, tubeEval, arm, KIND_TRIM, NORMAL, 0, 1,
        shade_rate, 80, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
    glm_vec3_copy(dark, pa->data->albedo);

    struct tube_conf *shoe = &g_tube[g_tube_count++];
    glm_vec3_copy((vec3){ px - 0.4f, BRIDGE_Y + 6.80f, TRAIN_Z - 0.65f }, shoe->a);
    glm_vec3_copy((vec3){ px - 0.4f, BRIDGE_Y + 6.80f, TRAIN_Z + 0.65f }, shoe->b);
    shoe->rad = 0.045f;
    shoe->sag = 0;

    struct fx_object *ps = addObject(g_train, tubeEval, shoe, KIND_TRIM, NORMAL, 0, 1,
        shade_rate, 60, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
    glm_vec3_copy(dark, ps->data->albedo);

    // the arc where the shoe meets the wire, and the sparks it throws back
    vec3 arc = { 5.40f, 5.60f, 6.40f };
    addBloom(g_train, (vec3){ px - 0.4f, BRIDGE_Y + 6.84f, TRAIN_Z },
        0.55f, (mfloat_t *)arc, 2.2f, 0.95f);
    addBloom(g_train, (vec3){ px - 0.4f, BRIDGE_Y + 6.84f, TRAIN_Z },
        2.40f, (mfloat_t *)arc, 2.4f, 0.20f);

    addGlint((vec3){ px - 0.4f, BRIDGE_Y + 6.84f, TRAIN_Z }, arc, 1.6f);

    g_spark_node = ry_newSceneNode();
    ry_addSceneNode(g_train, g_spark_node);

    for (int i = 0; i < SPARKS; i += 1) {
        const mfloat_t f = (mfloat_t)i * 1.7f + 2.0f;
        const mfloat_t trail = pow(hash1(f * 3.1f), 0.7f);

        vec3 sp = { 4.90f + hash1(f * 5.3f) * 1.0f, 3.60f, 1.20f };

        addBloom(g_spark_node,
            (vec3){ px - 0.4f + trail * 5.5f,
                    BRIDGE_Y + 6.80f - trail * trail * 2.6f
                        + (hash1(f * 7.1f) - 0.5f) * 0.5f,
                    TRAIN_Z + (hash1(f * 9.7f) - 0.5f) * 1.5f },
            0.055f + hash1(f * 11.3f) * 0.075f, (mfloat_t *)sp, 1.8f,
            0.85f * (1 - trail * 0.75f));
    }
}

// ---- a lamp standard ----
// The post used to be a plain cylinder with a glowing dot floating above it. A
// lamp is the one piece of street furniture the eye knows by heart, so it gets
// built properly: plinth, fluted shaft, collar, a glazed lantern with bars at
// its corners, a roof and a finial. Two lathes and one small halo.
static struct fx_object *addLamp(mfloat_t x, mfloat_t y, mfloat_t z,
    mfloat_t scale, mfloat_t *color, mfloat_t glow, mint_t dice, mfloat_t rate) {
    struct post_conf *pc = &g_post[g_lamp_count];
    struct lantern_conf *lc = &g_lant[g_lamp_count];
    g_lamp_count += 1;

    pc->h = 4.35f * scale;
    pc->scale = scale;
    lc->h = 0.72f * scale;
    lc->scale = scale;

    struct fx_object *po = addObject(g_scene, postEval, pc, KIND_TRIM, NORMAL, 0, 1,
        rate, dice, (vec3){ x, y, z }, (vec3){ 1, 1, 1 }, NULL);
    glm_vec3_copy((vec3){ 0.070f, 0.069f, 0.074f }, po->data->albedo);
    po->data->normal_eps = 0.0016f;
    po->data->normal_eps_v = 0.0016f;

    struct fx_object *lo = addObject(g_scene, lanternEval, lc, KIND_LANTERN, NORMAL, 0, 1,
        rate, dice, (vec3){ x, y + pc->h, z }, (vec3){ 1, 1, 1 }, NULL);
    lo->data->normal_eps = 0.0016f;
    lo->data->normal_eps_v = 0.0016f;

    // the halo the rain puts round it, and the light the ground sees
    const vec3 at = { x, y + pc->h + 0.32f * scale, z };

    addBloom(g_scene, (mfloat_t *)at, 0.62f * scale, color, 2.5f, glow);
    addGlint((mfloat_t *)at, color, 1.35f * scale * scale);

    return lo;
}

// ---- an airliner, going over ----
static void buildPlane(void) {
    vec3 skin = { 0.150f, 0.152f, 0.160f };
    vec3 nav_r = { 5.60f, 0.32f, 0.16f };
    vec3 nav_g = { 0.30f, 5.20f, 0.55f };
    vec3 white = { 4.20f, 4.20f, 4.35f };
    vec3 strobe = { 9.50f, 9.60f, 10.40f };

    g_plane = ry_newSceneNode();
    ry_addSceneNode(g_scene, g_plane);

    glm_vec3_copy((vec3){ -200.0f, 250.0f, -640.0f }, g_plane_p0);
    g_plane_v = 86.0f;

    g_fuse.len = 37.0f;
    g_fuse.rad = 1.95f;

    struct fx_object *fu = addObject(g_plane, fuselageEval, &g_fuse, KIND_PLANE,
        NORMAL, 0, 1, shade_rate, 120, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
    glm_vec3_copy(skin, fu->data->albedo);
    fu->data->normal_eps = 0.0022f;
    fu->data->normal_eps_v = 0.0022f;

    // the wing, the tailplane and the fin: one planform, three sets of numbers
    g_wing.span = 17.0f; g_wing.root = 6.4f; g_wing.tip = 1.7f;
    g_wing.sweep = 5.6f; g_wing.dihedral = 1.5f; g_wing.thick = 0.10f;

    g_tailplane.span = 6.2f; g_tailplane.root = 3.1f; g_tailplane.tip = 1.1f;
    g_tailplane.sweep = 2.2f; g_tailplane.dihedral = 0.35f; g_tailplane.thick = 0.08f;

    g_fin.span = 6.0f; g_fin.root = 4.6f; g_fin.tip = 1.9f;
    g_fin.sweep = 3.6f; g_fin.dihedral = 0.0f; g_fin.thick = 0.09f;

    struct fx_object *wg = addObject(g_plane, wingEval, &g_wing, KIND_PLANE,
        NORMAL, 0, 1, shade_rate, 110, (vec3){ -1.2f, -1.1f, 0 },
        (vec3){ 1, 1, 1 }, NULL);
    glm_vec3_copy(skin, wg->data->albedo);
    wg->data->normal_eps = 0.0022f;
    wg->data->normal_eps_v = 0.0022f;

    struct fx_object *tp = addObject(g_plane, wingEval, &g_tailplane, KIND_PLANE,
        NORMAL, 0, 1, shade_rate, 90, (vec3){ 15.6f, 0.55f, 0 },
        (vec3){ 1, 1, 1 }, NULL);
    glm_vec3_copy(skin, tp->data->albedo);
    tp->data->normal_eps = 0.0022f;
    tp->data->normal_eps_v = 0.0022f;

    // the fin is the same surface stood on edge
    struct fx_object *fn = addObject(g_plane, wingEval, &g_fin, KIND_PLANE,
        NORMAL, 0, 1, shade_rate, 90, (vec3){ 14.4f, 1.6f, 0 },
        (vec3){ 1, 1, 1 }, (vec3){ 90.0f, 0, 0 });
    glm_vec3_copy(skin, fn->data->albedo);
    fn->data->normal_eps = 0.0022f;
    fn->data->normal_eps_v = 0.0022f;

    // the engines
    for (int i = 0; i < 2; i += 1) {
        const mfloat_t ez = (i ? 1 : -1) * 6.8f;

        struct tube_conf *t = &g_tube[g_tube_count++];
        glm_vec3_copy((vec3){ -4.8f, -2.4f, ez }, t->a);
        glm_vec3_copy((vec3){ -0.4f, -2.1f, ez }, t->b);
        t->rad = 1.35f;
        t->sag = 0;

        struct fx_object *en = addObject(g_plane, tubeEval, t, KIND_PLANE,
            NORMAL, 0, 1, shade_rate, 80, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
        glm_vec3_copy(skin, en->data->albedo);
    }

    // And the lights, which at a kilometre through rain are most of what you
    // actually see of it: nav red and green out at the tips, a white one on the
    // tail, and the two anti-collision strobes that say aircraft and not star.
    addBloom(g_plane, (vec3){ 3.2f, 0.4f, -17.2f }, 1.05f, (mfloat_t *)nav_r, 2.4f, 0.95f);
    addBloom(g_plane, (vec3){ 3.2f, 0.4f, 17.2f }, 1.05f, (mfloat_t *)nav_g, 2.4f, 0.95f);
    addBloom(g_plane, (vec3){ 18.8f, 1.2f, 0 }, 0.95f, (mfloat_t *)white, 2.4f, 0.90f);
    addBloom(g_plane, (vec3){ 0.5f, 2.2f, 0 }, 1.45f, (mfloat_t *)strobe, 2.2f, 0.85f);
    addBloom(g_plane, (vec3){ 0.5f, -2.3f, 0 }, 1.45f, (mfloat_t *)strobe, 2.2f, 0.85f);
}

// ---- the moon ----
static void buildMoon(void) {
    const vec3 dir = { MOON_X, MOON_Y, MOON_Z };

    const mfloat_t tilt = 0.55f;    // ~31 degrees off upright
    const mfloat_t phase = 0.15f;   // a little past half, so it reads as a ball

    vec3 mright, mup;
    glm_vec3_cross((mfloat_t *)dir, (vec3){ 0, 1, 0 }, mright);
    glm_vec3_normalize(mright);
    glm_vec3_cross(mright, (mfloat_t *)dir, mup);
    glm_vec3_normalize(mup);

    for (int i = 0; i < 3; i += 1) {
        g_moon_sun[i] = cos(phase) * (cos(tilt) * mright[i] + sin(tilt) * mup[i])
                      - sin(phase) * dir[i];
    }
    glm_vec3_normalize(g_moon_sun);

    // far enough out that nothing in the city is in front of it, and sized to
    // subtend about half a degree from there
    vec3 at;
    glm_vec3_scale((mfloat_t *)dir, 1600.0f, at);

    // Diced far finer than the shading rate would ask for. The moon is only
    // twenty pixels across, so at the scene rate it would be about seven
    // micropolygons wide and the terminator would staircase down the dice
    // lattice. It costs nothing to dice one small sphere properly.
    struct fx_object *o = addObject(g_scene, sphereEval, NULL, KIND_MOON,
        NORMAL, 1, 1, 0.30f, 200, at, (vec3){ 17.5f, 17.5f, 17.5f }, NULL);
    o->grid->step_u = 1.0f / 40.0f;
    o->grid->step_v = 1.0f / 40.0f;
    o->shader->shading = SMOOTH;
    o->shader->alpha_test = 0.03f;
}

// ---- a launch working its way up the river ----
static void buildBoat(void) {
    vec3 hull_col = { 0.048f, 0.050f, 0.056f };
    vec3 house_col = { 0.130f, 0.126f, 0.118f };
    vec3 warm = { 2.85f, 2.35f, 1.55f };
    vec3 mast = { 3.60f, 3.55f, 3.30f };
    vec3 port = { 4.60f, 0.30f, 0.20f };
    vec3 stbd = { 0.30f, 4.20f, 0.55f };
    vec3 foam = { 0.28f, 0.31f, 0.36f };

    g_boat = ry_newSceneNode();
    ry_addSceneNode(g_scene, g_boat);

    glm_vec3_copy((vec3){ -31.0f, WATER_Y, -62.0f }, g_boat_p0);
    g_boat_v = 3.4f;

    g_boat_hull.len = 3.60f;
    g_boat_hull.beam = 0.86f;
    g_boat_hull.draft = 0.52f;

    struct fx_object *h = addObject(g_boat, hullEval, &g_boat_hull, KIND_BOAT, NORMAL, 0, 1,
        shade_rate, 220, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
    glm_vec3_copy(hull_col, h->data->albedo);
    h->data->normal_eps = 0.0018f;
    h->data->normal_eps_v = 0.0018f;

    // the wheelhouse, with the light on inside it
    struct fx_object *ho = addSlab(0, 1.02f, -0.55f, 0.62f, 0.44f, 0.80f,
        KIND_TRIM, (mfloat_t *)house_col, 110);
    ry_delSceneNodeObject(g_scene, ho->obj);
    ry_addSceneNodeObject(g_boat, ho->obj);
    ho->node = g_boat;

    struct fx_object *win = addObject(g_boat, panelEval, NULL, KIND_SHOP, NORMAL, 0, 1,
        shade_rate, 70, (vec3){ 0, 1.10f, 0.28f }, (vec3){ 0.56f, 0.22f, 1 }, NULL);
    win->data->k0 = 4;
    win->data->k1 = 0.55f;

    addBloom(g_boat, (vec3){ 0, 1.10f, 0.40f }, 1.35f, (mfloat_t *)warm, 2.2f, 0.22f);

    // the mast, and the lights on it
    struct tube_conf *m = &g_tube[g_tube_count++];
    glm_vec3_copy((vec3){ 0, 1.40f, -0.55f }, m->a);
    glm_vec3_copy((vec3){ 0, 2.55f, -0.55f }, m->b);
    m->rad = 0.030f;
    m->sag = 0;

    struct fx_object *mt = addObject(g_boat, tubeEval, m, KIND_TRIM, NORMAL, 0, 1,
        shade_rate, 50, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
    glm_vec3_copy((vec3){ 0.060f, 0.060f, 0.066f }, mt->data->albedo);

    addBloom(g_boat, (vec3){ 0, 2.62f, -0.55f }, 0.30f, (mfloat_t *)mast, 2.4f, 0.92f);
    addBloom(g_boat, (vec3){ -0.72f, 0.86f, 0.90f }, 0.22f, (mfloat_t *)port, 2.6f, 0.88f);
    addBloom(g_boat, (vec3){ 0.72f, 0.86f, 0.90f }, 0.22f, (mfloat_t *)stbd, 2.6f, 0.88f);

    // the wake it is dragging behind it
    for (int i = 0; i < 5; i += 1) {
        const mfloat_t t = (mfloat_t)i / 4.0f;

        struct fx_object *o = addObject(g_boat, billboardEval, NULL, KIND_WAKE,
            ADDITIVE, 1, 0.34f * (1 - t * 0.7f), 1.0f, 24,
            (vec3){ (i & 1 ? 1 : -1) * (0.5f + t * 2.2f), 0.06f, -1.6f - t * 5.5f },
            (vec3){ 0.9f + t * 1.9f, 0.9f + t * 1.9f, 0.9f + t * 1.9f }, NULL);
        glm_vec3_copy(foam, o->data->emit);
        o->grid->step_u = 1.0f / 8.0f;
        o->grid->step_v = 1.0f / 8.0f;
        o->shader->shading = SMOOTH;
        o->shader->alpha_test = 0.003f;
    }

    g_boat_glint = addGlint(g_boat_p0, warm, 1.1f);
}

// ---- street lamps along the quai ----
static void buildLamps(void) {
    vec3 sodium = { 4.30f, 2.45f, 0.90f };

    for (int i = 0; i < LAMPS; i += 1) {
        addLamp(QUAI_X + 0.86f, WALK_Y, 1.0f - (mfloat_t)i * 13.5f,
            1.0f, sodium, 0.62f, 200, shade_rate);
    }
}

// ---- the crowd ----
static void buildPeople(void) {
    for (int i = 0; i < PEOPLE; i += 1) {
        const mfloat_t f = (mfloat_t)i * 1.61f + 3.0f;

        struct figure_conf *c = &g_figure[i];
        c->h = 1.56f + hash1(f * 1.7f) * 0.34f;
        c->girth = 0.86f + hash1(f * 3.1f) * 0.34f;
        c->bulk = hash1(f * 5.3f) * 0.055f;
        c->seed = hash1(f * 7.1f) * 30.0f;

        struct mover *m = &g_person[i];

        m->node = ry_newSceneNode();
        ry_addSceneNode(g_scene, m->node);

        // two thirds of them on the busy pavement outside the shops
        const mfloat_t side = hash1(f * 11.3f);
        mfloat_t x, y;

        if (side < 0.64f) {
            x = KERB_R + 0.5f + hash1(f * 13.9f) * (FRONT_X - KERB_R - 1.0f);
            y = WALK_Y;
        } else if (side < 0.94f) {
            x = QUAI_X + 0.4f + hash1(f * 17.3f) * (KERB_L - QUAI_X - 0.8f);
            y = WALK_Y;
        } else {
            x = KERB_L + hash1(f * 19.1f) * (KERB_R - KERB_L);   // crossing
            y = 0;
        }

        glm_vec3_copy((vec3){ x, y, 6.0f - pow(hash1(f * 23.7f), 1.5f) * 138.0f }, m->p0);

        m->dir = (hash1(f * 29.3f) < 0.5f) ? 1.0f : -1.0f;
        m->speed = (side < 0.94f) ? (0.9f + hash1(f * 31.1f) * 0.7f) : 0.0f;
        m->phase = hash1(f * 37.7f) * 6.283f;
        m->glint = -1;

        struct fx_object *o = addObject(m->node, figureEval, c, KIND_PERSON, NORMAL, 0, 1,
            shade_rate, 130, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
        o->data->normal_eps = 0.0016f;
        o->data->normal_eps_v = 0.0016f;

        // a wet coat: dark, and mostly read off its rim
        const mfloat_t coat = hash1(f * 41.3f);
        glm_vec3_copy((vec3){ 0.030f + coat * 0.045f, 0.029f + coat * 0.038f,
                              0.036f + coat * 0.042f }, o->data->albedo);

        // and an umbrella over most of them
        if (hash1(f * 43.9f) < 0.66f && g_brolly_count < BROLLIES) {
            struct brolly_conf *b = &g_brolly[g_brolly_count++];

            b->rad = 0.44f + hash1(f * 47.1f) * 0.15f;
            b->rise = 0.16f + hash1(f * 53.3f) * 0.07f;
            b->sag = 0.045f;

            const mfloat_t hold = c->h * (0.93f + hash1(f * 59.7f) * 0.10f);
            const mfloat_t tilt = (hash1(f * 61.1f) - 0.5f) * 22.0f;

            struct fx_object *bo = addObject(m->node, brollyEval, b, KIND_BROLLY,
                NORMAL, 0, 1, shade_rate, 120,
                (vec3){ (hash1(f * 67.3f) - 0.5f) * 0.12f, hold, 0 },
                (vec3){ 1, 1, 1 }, (vec3){ tilt, 0, tilt * 0.4f });
            bo->data->normal_eps = 0.0022f;
            bo->data->normal_eps_v = 0.0022f;

            const mfloat_t fab = hash1(f * 71.9f);
            glm_vec3_copy((vec3){ 0.024f + fab * 0.055f, 0.024f + fab * 0.030f,
                                  0.030f + fab * 0.028f }, bo->data->albedo);

            // the shaft, so it is held rather than floating
            struct tube_conf *t = &g_tube[g_tube_count++];
            glm_vec3_copy((vec3){ 0, hold - 0.34f, 0 }, t->a);
            glm_vec3_copy((vec3){ 0, hold + b->rise + 0.06f, 0 }, t->b);
            t->rad = 0.016f;
            t->sag = 0;

            struct fx_object *sh = addObject(m->node, tubeEval, t, KIND_TRIM, NORMAL, 0, 1,
                shade_rate, 40, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
            glm_vec3_copy((vec3){ 0.045f, 0.044f, 0.048f }, sh->data->albedo);
        }
    }
}

// ---- the rain ----
// A column of drops standing in front of the lens, and nowhere else: past
// twenty metres a drop is a fraction of a pixel wide and contributes nothing
// but cost. The falling is done in updateScene so it smears over the shutter.
static void buildRain(void) {
    g_rain_shape.len = 0.135f;
    g_rain_shape.wid = 0.0042f;

    for (int i = 0; i < RAIN; i += 1) {
        struct drop *d = &g_drop[i];
        const mfloat_t f = (mfloat_t)i;

        const mfloat_t depth = 1.3f + pow(hash1(f * 2.3f), 0.8f) * 21.0f;
        const mfloat_t across = (hash1(f * 4.1f) * 2 - 1) * 0.80f;

        glm_vec3_copy((vec3){ cam_pos[0] + across * depth + 0.10f * depth,
                              0.2f, cam_pos[2] - depth }, d->p0);

        d->fall = 8.0f + hash1(f * 6.7f) * 5.0f;
        d->size = 0.70f + hash1(f * 8.9f) * 0.95f;
        d->bright = 0.26f + hash1(f * 11.1f) * 0.50f;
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

// ---- the traffic ----
static void buildCars(void) {
    for (int i = 0; i < CARS; i += 1) {
        const mfloat_t f = (mfloat_t)i * 2.31f + 5.0f;

        struct car_conf *c = &g_carbody[i];
        c->len = 2.05f + hash1(f * 1.7f) * 0.55f;
        c->wid = 0.86f + hash1(f * 3.1f) * 0.12f;
        c->hgt = 0.62f + hash1(f * 5.3f) * 0.14f;
        c->cabin = 0.58f + hash1(f * 7.1f) * 0.16f;

        struct mover *m = &g_car[i];

        m->node = ry_newSceneNode();
        ry_addSceneNode(g_scene, m->node);

        const mfloat_t dir = (i & 1) ? 1.0f : -1.0f;   // +1 comes towards us
        const mfloat_t lane = dir > 0 ? -3.2f : 3.2f;

        glm_vec3_copy((vec3){ lane + (hash1(f * 9.7f) - 0.5f) * 0.8f, 0,
                              -8.0f - hash1(f * 11.3f) * 148.0f }, m->p0);
        m->speed = 7.5f + hash1(f * 13.9f) * 7.0f;
        m->dir = dir;
        m->phase = 0;

        struct fx_object *b = addObject(m->node, carEval, c, KIND_CAR, NORMAL, 0, 1,
            shade_rate, 200, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
        b->data->normal_eps = 0.0016f;
        b->data->normal_eps_v = 0.0016f;

        const mfloat_t paint = hash1(f * 17.3f);
        glm_vec3_copy((vec3){ 0.022f + paint * 0.050f, 0.021f + paint * 0.030f,
                              0.026f + paint * 0.020f }, b->data->albedo);

        // wheels, and the mirrors, which is most of what says "car" at this size
        vec3 rubber = { 0.016f, 0.016f, 0.018f };

        for (int k = 0; k < 4; k += 1) {
            struct tube_conf *t = &g_tube[g_tube_count++];
            const mfloat_t wz = (k < 2 ? -1.0f : 1.0f) * c->len * 0.62f;
            const mfloat_t wx = (k & 1) ? 1.0f : -1.0f;

            glm_vec3_copy((vec3){ wx * (c->wid - 0.24f), CAR_WHEEL, wz }, t->a);
            glm_vec3_copy((vec3){ wx * (c->wid - 0.04f), CAR_WHEEL, wz }, t->b);
            t->rad = CAR_WHEEL;
            t->sag = 0;

            struct fx_object *wl = addObject(m->node, tubeEval, t, KIND_TRIM,
                NORMAL, 0, 1, shade_rate, 70, (vec3){ 0, 0, 0 },
                (vec3){ 1, 1, 1 }, NULL);
            glm_vec3_copy(rubber, wl->data->albedo);
        }

        for (int k = 0; k < 2; k += 1) {
            struct fx_object *mi = addSlab((k ? 1 : -1) * (c->wid + 0.16f),
                CAR_RIDE + c->hgt * 1.20f, -c->len * 0.30f, 0.13f, 0.07f, 0.05f,
                KIND_TRIM, (mfloat_t *)rubber, 40);
            ry_delSceneNodeObject(g_scene, mi->obj);
            ry_addSceneNodeObject(m->node, mi->obj);
            mi->node = m->node;
        }

        // The lamps, hung off the car's own node so they smear with it. Each is
        // a stack of three discs -- the filament, the lens, and the wet air
        // round it -- which is what a headlamp looks like through rain.
        // Two hot lamps and one soft disc behind them, and no more than that:
        // they are lamps on a car, not a light source for the scene. What makes
        // them read from a long way off is the smear the wet road draws towards
        // the eye, which the glint array is already doing.
        vec3 head = { 2.05f, 1.95f, 1.75f };
        vec3 head_soft = { 0.52f, 0.50f, 0.46f };
        vec3 tail = { 1.95f, 0.24f, 0.095f };
        vec3 tail_soft = { 0.50f, 0.062f, 0.026f };

        for (int k = 0; k < 4; k += 1) {
            const int is_tail = (k >= 2);
            const mfloat_t sx = (k & 1) ? 0.64f : -0.64f;
            const mfloat_t off = (is_tail ? 1.0f : -1.0f) * (c->len + 0.14f);

            addBloom(m->node,
                (vec3){ sx, CAR_RIDE + c->hgt * (is_tail ? 1.05f : 0.80f), off },
                is_tail ? 0.15f : 0.18f,
                is_tail ? (mfloat_t *)tail : (mfloat_t *)head,
                2.0f, is_tail ? 0.85f : 0.90f);
        }

        for (int k = 0; k < 2; k += 1) {
            addBloom(m->node,
                (vec3){ 0, CAR_RIDE + c->hgt * (k ? 1.05f : 0.80f),
                        (k ? 1.0f : -1.0f) * (c->len + 0.20f) },
                k ? 0.46f : 0.56f,
                k ? (mfloat_t *)tail_soft : (mfloat_t *)head_soft,
                2.2f, 0.11f);
        }

        // spray off the back wheels
        vec3 mist = { 0.30f, 0.31f, 0.34f };
        for (int k = 0; k < 3; k += 1) {
            const mfloat_t tt = (mfloat_t)k / 2.0f;

            struct fx_object *sp = addObject(m->node, billboardEval, NULL, KIND_WAKE,
                ADDITIVE, 1, 0.26f * (1 - tt * 0.6f), 1.0f, 20,
                (vec3){ (k & 1 ? 0.5f : -0.5f), 0.30f + tt * 0.35f,
                        c->len + 0.6f + tt * 2.2f },
                (vec3){ 0.75f + tt * 1.1f, 0.75f + tt * 1.1f, 0.75f + tt * 1.1f }, NULL);
            glm_vec3_copy(mist, sp->data->emit);
            sp->grid->step_u = 1.0f / 6.0f;
            sp->grid->step_v = 1.0f / 6.0f;
            sp->shader->shading = SMOOTH;
            sp->shader->alpha_test = 0.003f;
        }

        m->glint = addGlint(m->p0, dir > 0 ? (vec3){ 4.2f, 3.8f, 3.2f }
                                           : (vec3){ 3.8f, 0.62f, 0.36f },
            dir > 0 ? 0.90f : 0.55f);
    }
}

static void buildScene(void) {
    g_scene = ry_newSceneNode();
    glm_vec3_copy(cam_pos, g_eye);

    buildGround();
    buildBlocks();
    buildFarBank();
    buildBridge();
    buildLamps();
    buildMoon();
    buildPlane();
    buildBoat();
    buildPeople();
    buildCars();
    buildRain();
}

// everything that moves runs along z and is modelled facing local -z, so
// travelling +z has to turn round
static void moveMover(struct mover *m, mfloat_t t, mfloat_t bob, mfloat_t yaw_extra) {
    vec3 p;
    glm_vec3_copy(m->p0, p);
    p[2] += m->dir * m->speed * t;
    p[1] += bob;

    glm_mat4_identity(m->node->transform);
    glm_translate(m->node->transform, p);
    glm_rotate_y(m->node->transform,
        (m->dir > 0 ? (mfloat_t)M_PI : 0.0f) + yaw_extra, m->node->transform);

    if (m->glint >= 0) {
        glm_vec3_copy(p, g_glint[m->glint].pos);
        g_glint[m->glint].pos[1] += 0.7f;
    }
}

static void updateScene(mfloat_t t) {
    g_t = t;

    for (int i = 0; i < PEOPLE; i += 1) {
        struct mover *m = &g_person[i];
        const mfloat_t w = m->phase + t * m->speed * 3.4f;

        moveMover(m, t, m->speed > 0 ? 0.018f * sin(w * 2) : 0,
            m->speed > 0 ? 0.05f * sin(w) : 0.6f * sin(m->phase));
    }

    for (int i = 0; i < CARS; i += 1) {
        moveMover(&g_car[i], t, 0, 0);
    }

    // the bridge traffic runs along x instead, so it is placed by hand
    for (int i = 0; i < BCARS; i += 1) {
        struct mover *m = &g_bcar[i];

        vec3 p;
        glm_vec3_copy(m->p0, p);
        p[0] += m->dir * m->speed * t;

        glm_mat4_identity(m->node->transform);
        glm_translate(m->node->transform, p);

        if (m->glint >= 0) {
            glm_vec3_copy(p, g_glint[m->glint].pos);
        }
    }

    // the launch, which rides the swell rather than a flat plane: the water
    // under it is real geometry, so it can simply be asked how high it is
    {
        const mfloat_t bz = g_boat_p0[2] + g_boat_v * t;

        vec3 fore, aft;
        waterPoint(g_boat_p0[0], bz + 3.2f, fore);
        waterPoint(g_boat_p0[0], bz - 3.2f, aft);

        const mfloat_t y = (fore[1] + aft[1]) * 0.5f;
        const mfloat_t pitch = atan2(fore[1] - aft[1], 6.4f);
        const mfloat_t roll = 0.10f * sin(g_t * 1.7f + 0.6f);

        glm_mat4_identity(g_boat->transform);
        glm_translate(g_boat->transform, (vec3){ g_boat_p0[0], y - 0.06f, bz });
        glm_rotate_x(g_boat->transform, pitch, g_boat->transform);
        glm_rotate_z(g_boat->transform, roll, g_boat->transform);

        if (g_boat_glint >= 0) {
            glm_vec3_copy((vec3){ g_boat_p0[0], y + 1.1f, bz }, g_glint[g_boat_glint].pos);
        }
    }

    // the airliner, climbing away over the far bank and banked into its turn
    {
        const mfloat_t hdg = 0.985f;

        glm_mat4_identity(g_plane->transform);
        glm_translate(g_plane->transform,
            (vec3){ g_plane_p0[0] + cos(hdg) * g_plane_v * t,
                    g_plane_p0[1] + 0.09f * g_plane_v * t,
                    g_plane_p0[2] - sin(hdg) * g_plane_v * t });
        glm_rotate_y(g_plane->transform, hdg, g_plane->transform);
        glm_rotate_x(g_plane->transform, 0.26f, g_plane->transform);
    }

    // the train, and the light it is throwing on the water
    {
        const mfloat_t x = g_train_x0 + g_train_v * t;

        glm_mat4_identity(g_train->transform);
        glm_translate(g_train->transform, (vec3){ x, 0, 0 });

        for (int i = 0; i < CARRIAGES; i += 1) {
            if (g_train_glint[i] >= 0) {
                g_glint[g_train_glint[i]].pos[0] =
                    x + (mfloat_t)i * (g_carriage[i].len * 2 + 1.1f);
            }
        }
    }

    // each drop cycles through a five metre column on its own phase, so the
    // whole field never restarts together
    for (int i = 0; i < RAIN; i += 1) {
        struct drop *d = &g_drop[i];
        const mfloat_t h = 5.0f * (1 - fract(d->phase + t * d->fall / 5.0f));

        glm_mat4_identity(d->node->transform);
        glm_translate(d->node->transform, (vec3){ d->p0[0], d->p0[1] + h, d->p0[2] });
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

// see TIDELINE for why this is painted rather than diced onto a dome:
// ry_adaptGridDice gives up whenever a probe lands behind the camera, which
// inside a sky dome is always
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

    printf("NOCTURNE  %dx%d  ss %d (%dx%d)  passes %d  shading rate %.2fpx\n",
        out_w, out_h, ss, rw, rh, passes, shade_rate);

    enum RY_RENDERER_OPTIONS options = RY_ENABLE_RENDER_BUFFER | RY_ENABLE_DEPTH_BUFFER | RY_ENABLE_RASTERIZER_BUFFER;
    struct ryRenderer *renderer = ry_newRenderer(rw, rh, options);

    struct ryCamera *camera = ry_newCamera(CAM_FOV, (mfloat_t)rw / (mfloat_t)rh, 0.10f, 6000.0f);

    buildScene();

    printf("  %d objects (%d people, %d cars), %d reflected sources\n",
        g_item_count, PEOPLE, CARS + BCARS, g_glint_count);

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
