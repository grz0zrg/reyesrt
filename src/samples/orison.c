/**
 * ORISON : an offline render. A citadel on a sea rock, and the reef around it.
 *
 * High fantasy, in daylight, over water -- which is a different problem from
 * every other offline sample here. NOCTURNE and CINDER could hide behind the
 * dark; this one has nowhere to hide, and the thing it has to get right is the
 * sea.
 *
 * The whole scene comes out of one function.
 *
 * bedHeight(x, z) is the shape of the ground, above the water and below it, and
 * everything else in the sample asks it a question:
 *
 *  - the land grid uses it as geometry, so the island, the reef flat and the
 *    drop-off are all one surface with no seam anywhere;
 *  - the sea shader subtracts it from sea level to get the depth, and the depth
 *    is what makes tropical water look like tropical water -- the transparency
 *    is Beer's law on that number, so the reef shows through in the shallows,
 *    the lagoon goes turquoise, and the water outside the reef wall goes to
 *    solid blue over about fifteen metres;
 *  - the waves ask it too. A swell entering shallow water shortens, steepens
 *    and finally breaks, so the Gerstner amplitude is scaled by the shoaling
 *    factor and the foam is thrown where the steepened crest passes over the
 *    reef crest. The surf line draws itself along the reef because the reef is
 *    what is making it;
 *  - the coral heads and the beach are placed by it, and so is the citadel,
 *    which stands where the plateau is flat enough to build on.
 *
 * The water is real transparency, not a painted gradient: the seabed is proper
 * geometry, diced and shaded, and the sea composites over it through the
 * A-buffer with a per-point alpha. Look at the reef through the swell and the
 * coral moves with the surface above it, because it is genuinely being seen
 * through something.
 *
 * The sky is painted per-pixel rather than diced onto a dome -- see TIDELINE
 * for why -- which means the clouds can be a real procedural field with a
 * silver edge on the sun side, and the crepuscular rays can be cast through the
 * same field for nothing.
 *
 * Above it all: rock that decided not to fall. The floating islets carry their
 * own waterfalls off the underside, which is the one thing in the frame that
 * has no excuse other than that it is a fantasy.
 *
 * Usage : orison [--preview] [--passes N] [--width N] [-o out.png]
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
static int passes = 20;
static mfloat_t shade_rate = 1.30f;
static const char *out_path = "orison.png";

// ---- camera ----
#define CAM_FOV 44.0f
#define APERTURE 0.055f
#define SHUTTER 0.055f

static vec3 cam_pos = { 88.0f, 8.0f, 236.0f };
static vec3 cam_look = { -2.0f, 48.0f, -4.0f };

// ---- the world ----
#define SEA_LEVEL 0.0f
#define ISLAND_TOP 104.0f

// the sun, low and a little to the right of the way we are looking, so the
// island is rim lit and the glitter path comes back at the lens
#define SUN_X 0.3820f
#define SUN_Y 0.0620f
#define SUN_Z (-0.9220f)

// the way the entrance faces, which is towards the camera
#define GATE_A 1.213f

#define WAVES 6

#define L_RINGS 10
#define L_SECTORS 36

#define S_NEAR 3.0f
#define S_FAR 5200.0f
#define S_SLABS 13
#define S_COLS 7
#define S_HALF 0.78f
#define SEA_LAYERS 2

#define TOWERS 7
#define WALLS 4
#define FALLS 5
#define ISLETS 5
#define BIRDS 26
#define DRAGONS 3
#define SPRITES 1500
#define CORALS 44
#define TREES 240

#define HAZE_DIST 5200.0f

static mfloat_t g_t = 0;

// The lightning is a light as well as a shape. Keeping it as one number and one
// direction means every shader in the scene picks it up for free -- the rock,
// the cypresses, the wings of the dragons and, most of all, the water, which
// throws it straight back at the lens.
static mfloat_t g_flash = 0;
static vec3 g_bolt_dir = { -0.62f, 0.55f, -0.56f };
static vec3 g_cam_right = { 1, 0, 0 };
static vec3 g_cam_up = { 0, 1, 0 };
static vec3 g_fan_fwd = { 0, 0, -1 };
static vec3 g_fan_side = { 1, 0, 0 };

enum { KIND_SEA = 0, KIND_COLUMN, KIND_BED, KIND_CORAL, KIND_STONE, KIND_ROOF, KIND_TOWER,
       KIND_WALL, KIND_BANNER, KIND_FALL, KIND_MIST, KIND_ISLET, KIND_TREE,
       KIND_BIRD, KIND_ARCH, KIND_GLOW, KIND_DRAGON, KIND_MEMBRANE, KIND_SPRITE,
       KIND_BOLT, KIND_CAVE, KIND_LIGHTHOUSE, KIND_BEAM };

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

#define FX_MAX_OBJECTS 5200

struct wave {
    mfloat_t dx, dz, len, amp, steep, speed;
};

// one wedge of the seabed, in polar coordinates about the island
struct ring_conf {
    mfloat_t r0, r1, a0, a1;
};

// one slab of the sea, anchored to the camera and radiating out from it
struct fan_conf {
    mfloat_t d0, d1, c0, c1;
};

struct box_conf {
    mfloat_t w, h, d;
    mfloat_t e1, e2;
};

struct tube_conf {
    vec3 a, b;
    mfloat_t rad, sag;
};

// a tower: one radius profile walked as a surface of revolution, which gets the
// batter, the string course, the corbelled parapet, the roof and the finial out
// of a single object
struct tower_conf {
    mfloat_t h, rad;
    mfloat_t roof;           // roof height as a fraction of the whole
    mfloat_t seed;
    int windows;
};

// a curtain wall: an extrusion along a run, with the top stepping up and down
struct wall_conf {
    vec3 a, b;
    mfloat_t h, thick, merlon;
    mfloat_t merlons;
    mfloat_t seed;
};

struct fall_conf {
    vec3 top;
    mfloat_t drop, width, spread;
    mfloat_t seed;
};

struct islet_conf {
    mfloat_t rad, top, spike;
    mfloat_t seed;
};

struct bird_conf {
    mfloat_t span, chord, body;
    mfloat_t seed;
};

// a stroke of lightning, and a recess cut into the cliff
struct light_conf {
    mfloat_t h, rad;
};

struct beam_conf {
    mfloat_t len, near_r, far_r;
    mfloat_t seed;
};

struct bolt_conf {
    vec3 top, foot;
    mfloat_t rad, jag;
    mfloat_t seed;
};

struct cave_conf {
    mfloat_t wide, high, deep;
    mfloat_t seed;
};

struct dragon_conf {
    mfloat_t len, girth;
    mfloat_t seed;
};

struct membrane_conf {
    mfloat_t span, chord;
    mfloat_t seed;
    mfloat_t side;           // +1 right wing, -1 left
};

struct arch_conf {
    mfloat_t span, rise, thick;
    mfloat_t seed;
};

struct coral_conf {
    mfloat_t rad, height;
    mfloat_t seed;
    int kind;                // 0 brain, 1 plate, 2 branching
};

struct tree_conf {
    mfloat_t h, rad, lean;
    mfloat_t seed;
};

struct mover {
    struct rySceneNode *node;
    vec3 p0;
    mfloat_t radius, speed, phase, height;
};

static struct fx_object g_items[FX_MAX_OBJECTS];
static int g_item_count = 0;

static struct rySceneNode *g_scene;
static struct wave g_wave[WAVES];

static struct ring_conf g_ring[L_RINGS * L_SECTORS];
static int g_ring_count = 0;

static struct fan_conf g_fan[S_SLABS * S_COLS];
static int g_fan_count = 0;

static struct box_conf g_box[220];
static int g_box_count = 0;

static struct tube_conf g_tube[140];
static int g_tube_count = 0;

static struct tower_conf g_tower[TOWERS];
static struct wall_conf g_wall[WALLS];
static struct fall_conf g_fall[FALLS + ISLETS];
static int g_fall_count = 0;
static struct islet_conf g_islet[ISLETS];
static struct bird_conf g_bird[BIRDS];
static struct arch_conf g_arch;
static struct coral_conf g_coral[CORALS];
static struct tree_conf g_tree[TREES];

static struct mover g_flock[BIRDS];

#define BOLTS 3
#define CAVES 6

static struct light_conf g_light;
static struct beam_conf g_beam[2];
static struct rySceneNode *g_lamp_node;
static vec3 g_lamp_pos = { 0, 0, 0 };

static struct bolt_conf g_bolt[BOLTS];
static vec3 g_spire = { 0, 60, 0 };      // where the tall tower's finial is
static struct cave_conf g_cave[CAVES];

static struct dragon_conf g_dragon[DRAGONS];
static struct membrane_conf g_memb[DRAGONS * 2];
static struct mover g_wyrm[DRAGONS];

struct sprite {
    struct rySceneNode *node;
    vec3 p0;
    mfloat_t rad, drift, phase;
};

static struct sprite g_sprite[SPRITES];
static int g_sprite_count = 0;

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

// see ORRERY: rasterizer.c casts to unsigned char with no clamp, so anything
// over 1.0 wraps. Sun on water is nothing but over-range values.
#define EXPOSURE 0.90f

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

// ridged noise, which is what makes rock look like rock rather than like dough
static mfloat_t ridge2(mfloat_t x, mfloat_t y, int octaves) {
    mfloat_t sum = 0, amp = 0.5f, norm = 0;

    for (int i = 0; i < octaves; i += 1) {
        const mfloat_t n = 1 - fabs(vnoise2(x, y) * 2 - 1);
        sum += n * n * amp;
        norm += amp;
        amp *= 0.5f;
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

// ============================================================================
// The one function everything else asks questions of.
// ============================================================================
//
// Sea level is zero. Positive is land, negative is how deep the water is.
//
// The rock is built as three stacked BLOCKS combined with max() rather than as
// a smooth profile added up. A sum of exponentials gives a hill; a sum of
// smoothsteps gives a cylinder with a lid on it. Blocks give a massif: each one
// has its own irregular plan and its own uneven top, and where they overlap the
// max() leaves the ledge between them, which is what the eye reads as strata.
//
// On top of that go the two things that stop rock looking like geometry:
// bedding planes cut horizontally across every face, and gullies cut vertically
// down them. The crosshatch of the two is most of the difference between a
// crude CGI rock and a rock.
//
static mfloat_t blockTop(mfloat_t a, mfloat_t base, mfloat_t w1, mfloat_t p1,
    mfloat_t w2, mfloat_t p2) {
    return base + w1 * sin(a * 1.7f + p1) + w2 * sin(a * 3.1f + p2);
}

static mfloat_t blockRad(mfloat_t a, mfloat_t base, mfloat_t seed) {
    return base * (1 + 0.185f * sin(a * 2.1f + seed)
                     + 0.115f * sin(a * 3.3f - seed * 1.7f)
                     + 0.070f * sin(a * 5.9f + seed * 2.3f)
                     + 0.045f * sin(a * 9.1f - seed));
}

static mfloat_t bedHeight(mfloat_t x, mfloat_t z) {
    const mfloat_t r = sqrt(x * x + z * z) + 1e-4f;
    const mfloat_t a = atan2(z, x);

    mfloat_t h = -52.0f;

    // ---- the massif ----
    // Not a stack: a horseshoe. Sheer cliffs standing in a ring round a hollow,
    // with one narrow water gate cut through them facing the viewer, and the
    // floor of the hollow lifted just above the sea. It is the shape of
    // Boecklin's island, and the reason it works is that the eye is led in
    // through the gap and then held by the walls -- the composition is the
    // geometry, so it has to be built into bedHeight rather than staged.

    // how far round the ring we are from the gate
    const mfloat_t da = atan2(sin(a - GATE_A), cos(a - GATE_A));
    const mfloat_t gate = smooth01((fabs(da) - 0.21f) / 0.15f);

    // the ring itself: its radius wanders, and it stands taller away from the
    // entrance so the far wall reads as the back of a chamber
    const mfloat_t ringR = blockRad(a, 58.0f, 0.60f);
    const mfloat_t ringH = 60.0f + 34.0f * smooth01((-cos(da) + 0.15f) * 1.4f)
                         + 9.0f * sin(a * 3.1f + 1.4f);

    // The profile is deliberately not symmetrical. Outside it is a cliff, up
    // in ten metres; inside it is a long ramp down to the floor of the hollow.
    // A Gaussian ridge -- the same falloff both ways -- is what made it read as
    // a boulder, because nothing in nature that stands in the sea is round on
    // the side the sea is on.
    // the crest is a shoulder, not a knife edge: flat over the top of the wall,
    // sheer on the seaward side, and a long ramp down into the hollow
    const mfloat_t prof = (r > ringR - 9.0f)
        ? smooth01((ringR + 12.0f - r) / 12.0f)
        : smooth01((r - (ringR - 38.0f)) / 30.0f);

    mfloat_t rock = ringH * prof * gate;

    // the two headlands that flank the gate, which is what makes it a gate
    const mfloat_t horn = smooth01((0.42f - fabs(fabs(da) - 0.30f)) * 6.0f);
    const mfloat_t hprof = (r > ringR - 6.0f)
        ? smooth01((ringR + 9.0f - r) / 9.0f)
        : smooth01((r - (ringR - 26.0f)) / 21.0f);
    rock = maxf(rock, (ringH * 0.74f) * hprof * horn);

    // the floor of the hollow, lifted just clear of the water
    const mfloat_t court = 10.0f * smooth01((ringR - 18.0f - r) / 15.0f);
    rock = maxf(rock, court * smooth01((fabs(da) - 0.14f) / 0.12f));

    // the base the whole thing stands on, running out under the water
    const mfloat_t r3 = blockRad(a - 0.7f, 104.0f, 4.10f);
    rock = maxf(rock, 12.0f * smooth01((r3 - r) / 20.0f));

    // scree piled against the foot of every face
    rock += 8.0f * smooth01((r3 + 16.0f - r) / 24.0f) * smooth01((r - r3 * 0.55f) / 26.0f)
          * (0.55f + 0.9f * fbm2(x * 0.045f + 7.0f, z * 0.045f, 3));

    h += rock;

    // ---- what makes it rock ----
    // bedding planes: horizontal ledges every seven metres or so, wandering the
    // way real strata do, cut only into the steep faces
    const mfloat_t steepish = smooth01((rock - 5.0f) / 14.0f);

    const mfloat_t bedz = h / 7.3f + 0.9f * fbm2(x * 0.012f, z * 0.012f, 2);
    const mfloat_t bd = fract(bedz);
    h += (smooth01(bd * 5.0f) * smooth01((1 - bd) * 2.4f) - 0.42f) * 3.1f * steepish;

    // Gullies: vertical channels down the faces, which the ledges then
    // interrupt. The crosshatch of the two is the whole trick. They have to be
    // cut in world space -- doing it against the polar angle gives channels of
    // identical width all the way round, which reads as corduroy.
    h -= 4.4f * (ridge2(x * 0.055f + 3.0f, z * 0.055f, 3) - 0.36f) * steepish;
    h -= 1.7f * (ridge2(x * 0.155f, z * 0.155f + 7.0f, 3) - 0.40f) * steepish;

    // The chew of a weathered face, taken down as far as the dicer will
    // resolve it. This is the one thing a micropolygon renderer is for: there
    // is no normal map here and no displacement texture, just the function
    // being asked again at a finer scale, and the dicer subdividing until each
    // quad is a pixel. The octaves are retired by hand with distance because
    // there is nothing to mipmap.
    const mfloat_t solid = smooth01((rock - 3.0f) / 12.0f);

    const mfloat_t ex = x - cam_pos[0], ez = z - cam_pos[2];
    const mfloat_t ed = sqrt(ex * ex + ez * ez);

    const mfloat_t lod1 = 1 - smooth01((ed - 420.0f) / 400.0f);
    const mfloat_t lod2 = 1 - smooth01((ed - 260.0f) / 240.0f);
    const mfloat_t lod3 = 1 - smooth01((ed - 190.0f) / 190.0f);

    h += (fbm2(x * 0.055f + 11.0f, z * 0.055f, 4) - 0.5f) * 9.0f * solid;
    h += (fbm2(x * 0.23f, z * 0.23f + 5.0f, 3) - 0.5f) * 1.9f * lod1;

    // blocky spall, the way jointed rock comes away
    h += (ridge2(x * 0.62f + 3.0f, z * 0.62f, 3) - 0.46f) * 1.30f * solid * lod2;

    // and the grain of the stone itself
    h += (fbm2(x * 1.70f, z * 1.70f + 9.0f, 3) - 0.5f) * 0.42f * solid * lod3;
    h += (ridge2(x * 4.30f, z * 4.30f + 2.0f, 2) - 0.46f) * 0.16f * solid * lod3;

    // undercut at the waterline, where the sea has been working on it
    h -= 2.6f * smooth01((4.0f - h) / 5.0f) * smooth01((h + 5.0f) / 4.0f) * steepish;

    // ---- the reef ----
    h += 46.5f * smooth01((r - 132.0f) / 30.0f) * smooth01((252.0f - r) / 30.0f);

    // coral heads on the flat
    if (r > 120.0f && r < 262.0f) {
        const mfloat_t bommie = ridge2(x * 0.10f + 3.0f, z * 0.10f, 3);
        h += (bommie - 0.45f) * 5.0f * smooth01((r - 136.0f) / 24.0f)
                                     * smooth01((256.0f - r) / 24.0f);
    }

    return h;
}

// how the swell behaves over that ground: shallow water shortens and steepens
// it, and the crest finally throws itself over
static mfloat_t shoal(mfloat_t depth) {
    // 1 in deep water, growing as it shallows -- a swell entering the shallows
    // shortens and stands up before it breaks
    const mfloat_t d = maxf(depth, 0.7f);
    return 1.0f + 1.15f * clamp01(pow(clamp01(12.0f / d), 0.55f) - 0.35f);
}

// The light that gets through a moving surface does not arrive evenly: the
// wave faces act as lenses and throw it into a moving net. Two crossed
// distorted sines, raised to a power, is enough to read as that -- and it is
// what makes a reef look like it is underwater rather than merely blue.
static mfloat_t caustic(mfloat_t x, mfloat_t z) {
    const mfloat_t a = sin(x * 0.78f + sin(z * 0.61f + g_t * 1.10f) * 1.7f + g_t * 0.85f);
    const mfloat_t b = sin(z * 0.94f + sin(x * 0.71f - g_t * 0.80f) * 1.5f - g_t * 1.15f);

    const mfloat_t k = clamp01(a * b * 0.5f + 0.5f);
    return pow(k, 5.5f);
}

// ---- the sea ----
static void seaPoint(mfloat_t x, mfloat_t z, mfloat_t *out) {
    const mfloat_t depth = -bedHeight(x, z);
    const mfloat_t sh = shoal(depth);

    // waves cannot be taller than the water they are standing in
    const mfloat_t cap = clamp01(depth / 2.2f);

    // and the short ones have to be retired with distance: past a few hundred
    // metres a two metre wave is well under a pixel, and keeping it only buys
    // a sheet of noise. There is no texture here to mipmap, so they go by hand.
    const mfloat_t ex = x - cam_pos[0], ez = z - cam_pos[2];
    const mfloat_t ed = sqrt(ex * ex + ez * ez);

    mfloat_t px = x, py = SEA_LEVEL, pz = z;

    for (int i = 0; i < WAVES; i += 1) {
        const struct wave *w = &g_wave[i];

        const mfloat_t k = (mfloat_t)M_PI * 2 / w->len;
        const mfloat_t f = k * (w->dx * x + w->dz * z) + g_t * w->speed;
        const mfloat_t c = cos(f), s = sin(f);

        // a wave is worth keeping while it is still several pixels across
        const mfloat_t lod = 1 - smooth01((ed - w->len * 26.0f) / (w->len * 34.0f));

        // only the long swell feels the bottom; the chop rides on top of it
        const mfloat_t g = (i < 2) ? sh : 1.0f;
        const mfloat_t amp = w->amp * g * cap * lod;

        px += w->steep * amp * w->dx * c;
        pz += w->steep * amp * w->dz * c;
        py += amp * s;
    }

    out[0] = px;
    out[1] = py;
    out[2] = pz;
}

static void fanEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct fan_conf *c = (struct fan_conf *)user_data;

    const mfloat_t d = c->d0 + (c->d1 - c->d0) * nv;
    const mfloat_t t = c->c0 + (c->c1 - c->c0) * nu;
    const mfloat_t half = S_HALF * d;

    const mfloat_t x = cam_pos[0] + g_fan_fwd[0] * d + g_fan_side[0] * half * t;
    const mfloat_t z = cam_pos[2] + g_fan_fwd[2] * d + g_fan_side[2] * half * t;

    vec3 s;
    seaPoint(x, z, s);

    p[0] = s[0];
    p[1] = s[1];
    p[2] = s[2];
    p[3] = 1;
}

// ---- the ground ----
static void ringEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct ring_conf *c = (struct ring_conf *)user_data;

    const mfloat_t r = c->r0 + (c->r1 - c->r0) * nv;
    const mfloat_t a = c->a0 + (c->a1 - c->a0) * nu;

    const mfloat_t x = cos(a) * r;
    const mfloat_t z = sin(a) * r;

    p[0] = x;
    p[1] = bedHeight(x, z);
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

// A tower, as one radius profile: a battered shaft, a string course, the
// corbels the parapet sits out on, the parapet itself, then the roof cone and
// the finial on top of it. One object each, twenty-odd on the rock.
static mfloat_t towerRadius(struct tower_conf *c, mfloat_t v) {
    const mfloat_t body = 1 - c->roof;

    if (v < body * 0.03f) {                          // the plinth it stands on
        return c->rad * 1.16f;
    }
    if (v < body * 0.06f) {
        const mfloat_t t = (v - body * 0.03f) / (body * 0.03f);
        return c->rad * mixf(1.16f, 1.05f, smooth01(t));
    }
    if (v < body * 0.86f) {                          // the shaft, battered in
        const mfloat_t t = (v - body * 0.06f) / (body * 0.80f);
        return c->rad * mixf(1.05f, 0.94f, t);
    }
    if (v < body * 0.90f) {                          // string course
        return c->rad * 1.02f;
    }
    if (v < body * 0.945f) {                         // corbels
        const mfloat_t t = (v - body * 0.90f) / (body * 0.045f);
        return c->rad * mixf(0.96f, 1.18f, smooth01(t));
    }
    if (v < body) {                                  // the parapet
        return c->rad * 1.18f;
    }

    // the roof: a cone off the inside of the parapet, and a spike on the end
    const mfloat_t t = (v - body) / c->roof;
    if (t > 0.955f) {
        return c->rad * 0.055f * sqrt(clamp01(1 - pow((t - 0.955f) / 0.045f, 2.0f)));
    }

    return c->rad * mixf(1.06f, 0.02f, pow(t, 0.86f));
}

static void towerEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct tower_conf *c = (struct tower_conf *)user_data;

    const mfloat_t a = nu * (mfloat_t)M_PI * 2;
    mfloat_t r = towerRadius(c, nv);

    // crenellations round the parapet, cut as height rather than as holes
    const mfloat_t body = 1 - c->roof;
    mfloat_t y = nv * c->h;

    if (nv > body * 0.945f && nv < body) {
        const mfloat_t m = fract(a / ((mfloat_t)M_PI * 2) * 16.0f + c->seed);
        y += (sstep(0.10f, 0.16f, m) * sstep(0.60f, 0.54f, m)) * c->h * 0.018f;
    }

    // the stones, shallow enough to survive being diced
    r *= 1 + 0.006f * (fbm2(a * 5.0f + c->seed, nv * 34.0f, 2) - 0.5f);

    p[0] = cos(a) * r;
    p[1] = y;
    p[2] = sin(a) * r;
    p[3] = 1;
}

// A curtain wall: a rectangular section swept along a run, with merlons cut
// into the top by raising the section rather than by punching holes in it.
static void wallEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct wall_conf *c = (struct wall_conf *)user_data;

    vec3 dir, side;
    glm_vec3_sub(c->b, c->a, dir);
    dir[1] = 0;
    glm_vec3_normalize(dir);
    glm_vec3_cross((vec3){ 0, 1, 0 }, dir, side);
    glm_vec3_normalize(side);

    const mfloat_t run = nu;
    const mfloat_t m = fract(run * c->merlons + c->seed);
    const mfloat_t merl = sstep(0.06f, 0.14f, m) * sstep(0.58f, 0.50f, m);

    const mfloat_t h = c->h + c->merlon * merl;

    // walk the section: v goes up the outer face, across the top, down the
    // inner face and back along the base
    mfloat_t across, up;
    if (nv < 0.25f)      { across = -1;                 up = nv * 4;            }
    else if (nv < 0.50f) { across = -1 + (nv - 0.25f) * 8; up = 1;              }
    else if (nv < 0.75f) { across = 1;                  up = 1 - (nv - 0.5f) * 4; }
    else                 { across = 1 - (nv - 0.75f) * 8; up = 0;               }

    across = across < -1 ? -1 : (across > 1 ? 1 : across);

    // a batter on the outer face, and a walkway set below the merlons
    const mfloat_t batter = 1 + 0.16f * (1 - up);
    const mfloat_t hh = (across < 0) ? h : (c->h - 0.35f);

    vec3 pos;
    for (int i = 0; i < 3; i += 1) {
        pos[i] = c->a[i] + (c->b[i] - c->a[i]) * run + side[i] * across * c->thick * batter;
    }

    p[0] = pos[0];
    p[1] = pos[1] + up * hh;
    p[2] = pos[2];
    p[3] = 1;
}

// a banner, hanging off a pole and moving in the wind
static void bannerEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    const mfloat_t seed = *(mfloat_t *)user_data;

    const mfloat_t across = nu;
    const mfloat_t down = nv;

    const mfloat_t flap = sin(across * 5.4f - g_t * 7.0f + seed) * across * across;
    const mfloat_t swing = sin(across * 2.1f - g_t * 4.0f + seed * 0.7f) * across;

    // the swallowtail cut at the bottom
    const mfloat_t tail = 1 - 0.34f * clamp01(1 - fabs(down - 0.5f) * 4.0f) * across;

    p[0] = across * 3.4f;
    p[1] = -down * 2.6f * tail + swing * 0.28f;
    p[2] = flap * 0.55f;
    p[3] = 1;
}

// A waterfall: a curtain that widens and frays as it falls, cut into ribbons by
// the alpha test rather than modelled as separate strands.
static void fallEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct fall_conf *c = (struct fall_conf *)user_data;

    const mfloat_t t = nv;
    const mfloat_t wide = c->width * (1 + c->spread * t * t);

    // the whole sheet drifts back and sways as it falls
    const mfloat_t sway = sin(t * 2.4f + g_t * 1.1f + c->seed) * 0.9f * t;

    p[0] = (nu - 0.5f) * 2 * wide + sway;
    p[1] = -t * c->drop;
    p[2] = t * t * c->drop * 0.055f;
    p[3] = 1;
}

// a floating islet: a lathe again -- flat top, an overhanging rim, then the
// broken spike of rock underneath it
static void isletEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct islet_conf *c = (struct islet_conf *)user_data;

    const mfloat_t a = nu * (mfloat_t)M_PI * 2;
    mfloat_t r, y;

    if (nv < 0.10f) {                                // the crown, slightly domed
        const mfloat_t t = nv / 0.10f;
        r = c->rad * sqrt(clamp01(1 - pow(1 - t, 2.0f)));
        y = c->top * (1 - t * 0.25f);
    } else if (nv < 0.20f) {                         // the overhanging rim
        const mfloat_t t = (nv - 0.10f) / 0.10f;
        r = c->rad * mixf(1.0f, 1.06f, sin(t * (mfloat_t)M_PI));
        y = c->top * mixf(0.75f, 0.30f, t);
    } else {                                         // the spike below it
        const mfloat_t t = (nv - 0.20f) / 0.80f;
        r = c->rad * mixf(1.02f, 0.0f, pow(t, 0.62f));
        y = c->top * 0.30f - t * c->spike;
    }

    // rock, torn rather than turned
    r *= 1 + 0.20f * (ridge2(a * 1.6f + c->seed, nv * 4.5f, 3) - 0.45f);

    p[0] = cos(a) * r;
    p[1] = y;
    p[2] = sin(a) * r;
    p[3] = 1;
}

// a coral head, in three flavours off one profile
static void coralEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct coral_conf *c = (struct coral_conf *)user_data;

    const mfloat_t a = nu * (mfloat_t)M_PI * 2;
    mfloat_t r, y;

    if (c->kind == 1) {
        // A table coral: a stem, then a plate that grows out sideways with a
        // rolled rim. It has to stay convex -- a dish shape read from outside
        // is a bowl, and a bowl in the water reads as a broken pot.
        const mfloat_t t = nv;

        if (t < 0.34f) {
            const mfloat_t s = t / 0.34f;
            r = c->rad * mixf(0.30f, 0.20f, s);
            y = c->height * s * 0.55f;
        } else if (t < 0.78f) {
            const mfloat_t s = (t - 0.34f) / 0.44f;
            r = c->rad * mixf(0.20f, 1.00f, pow(s, 0.55f));
            y = c->height * (0.55f + 0.32f * s);
        } else {
            const mfloat_t s = (t - 0.78f) / 0.22f;
            r = c->rad * mixf(1.00f, 0.86f, s);
            y = c->height * (0.87f + 0.13f * sin(s * (mfloat_t)M_PI * 0.5f));
        }

        // the plate is lobed rather than round
        r *= 1 + 0.13f * sin(a * 5.0f + c->seed) + 0.06f * sin(a * 11.0f - c->seed);
    } else if (c->kind == 2) {
        // branching: a lumpy cone with fingers standing off it
        const mfloat_t t = nv;
        r = c->rad * (1 - t) * (0.65f + 0.75f * fabs(sin(a * 4.0f + c->seed)));
        y = c->height * t;
        r *= 1 + 0.30f * ridge2(a * 3.0f, t * 6.0f + c->seed, 3);
    } else {
        // A brain coral: a dome. Wide at the foot and closing at the top --
        // the other way round is a cup, and a cup sitting in the sea reads as
        // a broken pot.
        const mfloat_t t = nv;
        r = c->rad * cos(t * (mfloat_t)M_PI * 0.5f * 0.94f);
        y = c->height * sin(t * (mfloat_t)M_PI * 0.5f);
        r *= 1 + 0.07f * sin(a * 11.0f + t * 9.0f + c->seed);
    }

    p[0] = cos(a) * r;
    p[1] = y;
    p[2] = sin(a) * r;
    p[3] = 1;
}

// A cypress: a tall flame, wider a third of the way up and drawn to a point,
// with the crown broken into the vertical fronds it is actually made of. These
// are the dark columns the whole painting turns on, so they get their own
// profile rather than being a cone with the numbers changed.
static void treeEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct tree_conf *c = (struct tree_conf *)user_data;

    const mfloat_t a = nu * (mfloat_t)M_PI * 2;
    const mfloat_t t = nv;

    // the flame profile
    mfloat_t r = c->rad * pow(sin(pow(t, 0.72f) * (mfloat_t)M_PI), 0.62f);

    // the trunk showing at the foot
    r = maxf(r, c->rad * 0.10f * smooth01((0.14f - t) * 9.0f));

    // vertical fronds, and the ragged lumps a cypress crown is built out of
    r *= 1 + 0.12f * sin(a * 9.0f + c->seed + t * 2.0f);
    r *= 0.80f + 0.42f * fbm2(a * 2.6f + c->seed, t * 7.0f, 3);

    // they lean, and the tallest of them lean most
    const mfloat_t lean = c->lean * t * t;

    p[0] = cos(a) * r + lean;
    p[1] = t * c->h;
    p[2] = sin(a) * r + lean * 0.4f;
    p[3] = 1;
}

// A bird: two swept wings and a body, out of one surface. u runs from one
// wingtip through the body to the other, v across the chord.
static void birdEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct bird_conf *c = (struct bird_conf *)user_data;

    const mfloat_t t = (nu - 0.5f) * 2;
    const mfloat_t at = fabs(t);

    const mfloat_t flap = sin(g_t * 5.4f + c->seed) * 0.55f;

    const mfloat_t chord = c->chord * mixf(1.0f, 0.22f, pow(at, 1.4f));
    const mfloat_t sweep = at * at * c->chord * 0.9f;
    const mfloat_t body = c->body * exp(-pow(at / 0.16f, 2.0f));

    const mfloat_t s = (nv < 0.5f) ? nv * 2 : (1 - nv) * 2;
    const mfloat_t side = (nv < 0.5f) ? 1.0f : -1.0f;

    p[0] = t * c->span;
    p[1] = at * at * c->span * flap + side * sin(s * (mfloat_t)M_PI) * (0.02f * chord + body);
    p[2] = sweep + (s - 0.35f) * chord - body * 0.9f;
    p[3] = 1;
}

// A dragon. The body is one lathe swept along a curved spine -- nose, jaw,
// neck, chest, haunch, tail -- so head to tail is a single surface with no
// joins in it, and the spine flexes as it flies. u goes round the section, v
// runs from the snout to the tail tip.
static mfloat_t dragonRadius(mfloat_t v) {
    if (v < 0.045f) { return mixf(0.10f, 0.36f, v / 0.045f); }            // snout
    if (v < 0.090f) { return mixf(0.36f, 0.52f, (v - 0.045f) / 0.045f); } // skull
    if (v < 0.130f) { return mixf(0.52f, 0.26f, (v - 0.090f) / 0.040f); } // behind the jaw
    if (v < 0.300f) { return mixf(0.26f, 0.42f, (v - 0.130f) / 0.170f); } // neck
    if (v < 0.480f) { return mixf(0.42f, 0.95f, smooth01((v - 0.300f) / 0.180f)); }
    if (v < 0.620f) { return mixf(0.95f, 0.74f, (v - 0.480f) / 0.140f); } // waist
    if (v < 0.700f) { return mixf(0.74f, 0.80f, (v - 0.620f) / 0.080f); } // haunch
    if (v < 0.980f) { return 0.80f * pow(clamp01(1 - (v - 0.700f) / 0.280f), 0.85f); }

    return 0.80f * 0.10f * sqrt(clamp01(1 - pow((v - 0.980f) / 0.020f, 2.0f)));
}

static void dragonEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct dragon_conf *c = (struct dragon_conf *)user_data;

    const mfloat_t v = nv;
    const mfloat_t a = nu * (mfloat_t)M_PI * 2;

    mfloat_t r = dragonRadius(v) * c->girth;

    // the spine: the neck rises, the back dips, the tail streams out and lashes
    const mfloat_t lash = sin(v * 4.2f - g_t * 4.0f + c->seed) * smooth01((v - 0.60f) * 2.6f);

    const mfloat_t rise = 1.35f * smooth01((0.34f - v) * 4.0f)
                        - 0.30f * smooth01((v - 0.30f) * 5.0f) * smooth01((0.62f - v) * 5.0f);

    // and the spinal crest down the back
    const mfloat_t crest = smooth01((fabs(fract(a / ((mfloat_t)M_PI * 2) + 0.25f) - 0.5f) - 0.44f) * 24.0f)
                         * smooth01((v - 0.10f) * 8.0f) * smooth01((0.94f - v) * 8.0f);
    r *= 1 + crest * (0.55f + 0.45f * sin(v * 46.0f));

    // scales, fine enough that the dicer has something left to resolve
    r *= 1 + 0.035f * (fbm2(a * 3.4f + c->seed, v * 40.0f, 3) - 0.5f);

    p[0] = (v - 0.42f) * c->len + lash * 0.30f * c->girth;
    p[1] = cos(a) * r + rise * c->girth + lash * 1.10f * c->girth;
    p[2] = sin(a) * r * 0.86f;
    p[3] = 1;
}

// The wing: a membrane on four fingers. u runs root to tip, v across the chord.
// The trailing edge is scalloped between the fingers, and cut away by the alpha
// test rather than modelled, which is also how the tears in it are made.
static void membraneEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct membrane_conf *c = (struct membrane_conf *)user_data;

    const mfloat_t t = nu;
    const mfloat_t s = nv;

    const mfloat_t beat = sin(g_t * 2.6f + c->seed);

    // the arm folds and the hand sweeps back as it beats
    const mfloat_t dihedral = (0.42f + 0.55f * beat) * t * t;
    const mfloat_t sweep = (0.30f - 0.22f * beat) * t * t;

    const mfloat_t chord = c->chord * (0.42f + 0.58f * sin(t * (mfloat_t)M_PI * 0.82f + 0.28f));

    // the membrane bellies out between the fingers under the air
    const mfloat_t finger = fabs(fract(t * 4.0f) - 0.5f) * 2;
    const mfloat_t belly = sin(s * (mfloat_t)M_PI) * chord * 0.22f * (1 - finger) * (0.4f + 0.6f * t);

    const mfloat_t x = t * c->span;
    const mfloat_t y = dihedral * c->span - belly * (beat * 0.5f + 0.5f);
    const mfloat_t z = sweep * c->span + s * chord;

    p[0] = x * c->side;
    p[1] = y;
    p[2] = z;
    p[3] = 1;
}

// A lighthouse: base batter, shaft, gallery corbels, the gallery itself, the
// lantern room and the dome over it, all out of one radius profile. Same trick
// as the towers, different numbers -- which is rather the point of writing the
// towers as a profile in the first place.
static mfloat_t lighthouseRadius(mfloat_t v) {
    if (v < 0.055f) { return 1.42f; }                                     // plinth
    if (v < 0.085f) { return mixf(1.42f, 1.15f, (v - 0.055f) / 0.030f); }
    if (v < 0.660f) {                                                     // the shaft
        const mfloat_t t = (v - 0.085f) / 0.575f;
        return mixf(1.15f, 0.66f, pow(t, 0.80f));
    }
    if (v < 0.700f) { return mixf(0.66f, 0.98f, smooth01((v - 0.660f) / 0.040f)); }
    if (v < 0.745f) { return 0.98f; }                                     // gallery
    if (v < 0.775f) { return mixf(0.98f, 0.70f, (v - 0.745f) / 0.030f); }
    if (v < 0.905f) { return 0.70f; }                                     // lantern room
    if (v < 0.935f) { return mixf(0.70f, 0.80f, (v - 0.905f) / 0.030f); }
    if (v < 0.985f) {                                                     // the dome
        const mfloat_t t = (v - 0.935f) / 0.050f;
        return 0.80f * sqrt(clamp01(1 - t * t));
    }

    return 0.055f;                                                        // the vane
}

static void lighthouseEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct light_conf *c = (struct light_conf *)user_data;

    const mfloat_t a = nu * (mfloat_t)M_PI * 2;
    mfloat_t r = lighthouseRadius(nv) * c->rad;

    // the astragals: the vertical bars of the lantern glazing
    if (nv > 0.775f && nv < 0.905f) {
        r *= 1 + 0.045f * smooth01((fabs(fract(a / ((mfloat_t)M_PI * 2) * 8.0f) - 0.5f) - 0.36f) * 14.0f);
    }

    p[0] = cos(a) * r;
    p[1] = nv * c->h;
    p[2] = sin(a) * r;
    p[3] = 1;
}

// The beam. A cone of lit air going out from the lantern, additive, thinning as
// it goes. It is turning while the shutter is open, so what lands in the frame
// is the sweep rather than the beam -- which is what a photograph of a
// lighthouse actually shows.
static void beamEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct beam_conf *c = (struct beam_conf *)user_data;

    const mfloat_t t = nv;
    const mfloat_t r = mixf(c->near_r, c->far_r, t);
    const mfloat_t a = nu * (mfloat_t)M_PI * 2;

    p[0] = cos(a) * r;
    p[1] = sin(a) * r * 0.42f;
    p[2] = -t * c->len;
    p[3] = 1;
}

// A stroke of lightning: a tube whose spine is knocked sideways at every
// segment by a hash, so it is jagged in a way that stays put from one shutter
// sample to the next rather than crawling. It tapers as it goes down and the
// branches are the same function with a shorter run.
static void boltEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct bolt_conf *c = (struct bolt_conf *)user_data;

    const mfloat_t t = nv;

    vec3 axis;
    glm_vec3_sub(c->foot, c->top, axis);
    const mfloat_t len = sqrt(glm_vec3_norm2(axis));
    glm_vec3_normalize(axis);

    vec3 side, other;
    glm_vec3_cross(axis, (vec3){ 0.13f, 0.0f, 0.99f }, side);
    glm_vec3_normalize(side);
    glm_vec3_cross(axis, side, other);

    // the kink: a stack of segments, each thrown off by its own hash, with the
    // throw growing towards the ground the way a real leader wanders
    const mfloat_t segs = 13.0f;
    const mfloat_t g = t * segs;
    const int gi = (int)g;
    const mfloat_t gf = smooth01(g - (mfloat_t)gi);

    const mfloat_t k0 = (hash2i(gi, (int)(c->seed * 31.0f)) - 0.5f) * 2;
    const mfloat_t k1 = (hash2i(gi + 1, (int)(c->seed * 31.0f)) - 0.5f) * 2;
    const mfloat_t m0 = (hash2i(gi, (int)(c->seed * 77.0f) + 5) - 0.5f) * 2;
    const mfloat_t m1 = (hash2i(gi + 1, (int)(c->seed * 77.0f) + 5) - 0.5f) * 2;

    const mfloat_t off1 = mixf(k0, k1, gf) * c->jag * (0.35f + 0.65f * t);
    const mfloat_t off2 = mixf(m0, m1, gf) * c->jag * (0.35f + 0.65f * t);

    vec3 pos;
    for (int i = 0; i < 3; i += 1) {
        pos[i] = c->top[i] + axis[i] * len * t + side[i] * off1 + other[i] * off2;
    }

    const mfloat_t a = nu * (mfloat_t)M_PI * 2;
    const mfloat_t rad = c->rad * (1.15f - 0.75f * t);

    p[0] = pos[0] + (cos(a) * side[0] + sin(a) * other[0]) * rad;
    p[1] = pos[1] + (cos(a) * side[1] + sin(a) * other[1]) * rad;
    p[2] = pos[2] + (cos(a) * side[2] + sin(a) * other[2]) * rad;
    p[3] = 1;
}

// A recess cut into the cliff: a barrel-vaulted tunnel, closed at the back. u
// walks the arch from one springing over the crown to the other, v goes into
// the rock. It is the one thing a height field cannot do for itself -- a hole
// in a wall is not single valued in y -- so it is built as its own surface and
// pushed into the face.
static void caveEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct cave_conf *c = (struct cave_conf *)user_data;

    const mfloat_t d = nv;

    // the section: jambs up to the springing, then the semicircular head
    mfloat_t ax, ay;
    if (nu < 0.22f) {
        ax = -1;  ay = (nu / 0.22f) * 0.45f;
    } else if (nu < 0.78f) {
        const mfloat_t th = (nu - 0.22f) / 0.56f * (mfloat_t)M_PI;
        ax = -cos(th);
        ay = 0.45f + sin(th) * 0.55f;
    } else {
        ax = 1;   ay = (1 - (nu - 0.78f) / 0.22f) * 0.45f;
    }

    // the vault narrows and drops as it goes in, and the walls are not smooth
    const mfloat_t taper = 1 - 0.30f * d * d;
    const mfloat_t rough = 1 + 0.09f * (fbm2(nu * 7.0f + c->seed, d * 5.0f, 3) - 0.5f);

    p[0] = ax * c->wide * taper * rough;
    p[1] = ay * c->high * taper * rough;
    p[2] = -d * c->deep;
    p[3] = 1;
}

// a natural arch, standing in the water off the island
static void archEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct arch_conf *c = (struct arch_conf *)user_data;

    // nv walks the arch from one foot, over, to the other
    const mfloat_t t = nv;
    const mfloat_t ang = t * (mfloat_t)M_PI;

    const mfloat_t cx = -cos(ang) * c->span;
    const mfloat_t cy = sin(ang) * c->rise;

    // thicker at the feet than at the crown, the way weathered rock is
    const mfloat_t th = c->thick * (1 + 1.5f * pow(fabs(cos(ang)), 2.4f));

    const mfloat_t a = nu * (mfloat_t)M_PI * 2;
    const mfloat_t rr = th * (1 + 0.28f * (ridge2(a * 1.4f + c->seed, t * 7.0f, 3) - 0.45f));

    // the section is squashed the way a wave-cut arch is
    p[0] = cx + cos(a) * rr * 0.72f;
    p[1] = cy + sin(a) * rr;
    p[2] = cos(a) * rr * 0.62f + sin(ang) * 2.5f;
    p[3] = 1;
}

// ============================================================================
// sky
// ============================================================================
static void sunDir(mfloat_t *out) {
    out[0] = SUN_X; out[1] = SUN_Y; out[2] = SUN_Z;
}

// Painted per pixel rather than diced onto a dome -- see TIDELINE:
// ry_adaptGridDice gives up whenever a probe lands behind the camera, which
// inside a dome is always. Painting it means the clouds can be a real
// procedural field and the rays can be cast through the same field for nothing.
static mfloat_t cloudField(mfloat_t *dir, mfloat_t *edge) {
    if (dir[1] < 0.012f) {
        *edge = 0;
        return 0;
    }

    // Flatten the sphere onto a plane at cloud height so the deck foreshortens
    // the way a real one does. The trouble is 1/y: near the horizon it runs
    // away, and one cell of the noise ends up smeared across a quarter of the
    // sky as a featureless grey smudge. Clamping the denominator only moves the
    // problem; what fixes it is compressing the plane RADIALLY once it gets
    // far out, which piles more and more detail towards the horizon instead of
    // less -- which is also what a cloud deck actually does when you look along
    // it rather than up at it.
    const mfloat_t s = 1.0f / (dir[1] + 0.085f);

    mfloat_t sx = dir[0] * s, sz = dir[2] * s;
    const mfloat_t rr = sqrt(sx * sx + sz * sz) + 1e-4f;
    const mfloat_t squash = (rr > 3.4f) ? (3.4f + log(rr / 3.4f) * 2.6f) / rr : 1.0f;

    sx *= squash;
    sz *= squash;

    // sheared by the wind, so the deck streams rather than sitting in blobs
    const mfloat_t px = (sx * 0.42f + sz * 0.16f) * 0.55f + g_t * 0.02f;
    const mfloat_t pz = (sz * 1.35f - sx * 0.10f) * 0.55f;

    // Four scales, none of them dominant. A single strong low frequency octave
    // is what puts one enormous cell in a corner of the sky and leaves it
    // there; spreading the weight means the deck has structure at every size
    // and no one feature can own a region of the frame.
    mfloat_t k = 0;
    k += 0.34f * fbm2(px * 0.62f, pz * 0.62f, 4);
    k += 0.29f * fbm2(px * 1.55f + 4.0f, pz * 1.55f, 4);
    k += 0.23f * fbm2(px * 3.80f, pz * 3.80f + 8.0f, 3);
    k += 0.14f * fbm2(px * 9.10f + 2.0f, pz * 9.10f, 3);

    // fade the deck out at the very horizon, where even the compressed plane
    // has nothing useful left to say
    const mfloat_t fade = smooth01(dir[1] * 9.0f);

    const mfloat_t d = smooth01((k - 0.452f) * 2.6f) * fade;
    *edge = smooth01((k - 0.408f) * 3.0f) * fade - d;

    return d;
}

static void skyColor(mfloat_t *dir, mfloat_t *out) {
    vec3 sun;
    sunDir(sun);

    const mfloat_t up = clamp01(dir[1]);
    const mfloat_t md = glm_vec3_dot(dir, sun);

    // the gradient: warm and pale at the horizon, deep overhead
    const mfloat_t g = pow(1 - up, 2.6f);

    // A storm at dusk: nearly black overhead, and one narrow luminous rift low
    // down behind the island. The sea is mostly a mirror, so whatever is done
    // here is done to the water as well -- a pale sky and the sea comes out as
    // a sheet of ice however the water itself is written.
    const mfloat_t band = pow(clamp01(1 - up * 5.2f), 2.4f);

    // The overhead value matters more than it looks: it is what shows through
    // any gap in the cloud, and if it is much darker than the cloud around it
    // then every gap reads as a hole punched in the sky rather than as weather.
    out[0] = mixf(0.0345f, 0.0430f, pow(g, 1.6f)) + band * 0.150f;
    out[1] = mixf(0.0395f, 0.0490f, pow(g, 1.5f)) + band * 0.128f;
    out[2] = mixf(0.0560f, 0.0620f, pow(g, 1.3f)) + band * 0.110f;

    // the sun's own glow, and the aureole round it
    const mfloat_t glow = pow(clamp01(md), 14.0f);
    const mfloat_t aur = pow(clamp01(md), 160.0f);

    out[0] += glow * 0.220f + aur * 0.95f;
    out[1] += glow * 0.135f + aur * 0.76f;
    out[2] += glow * 0.055f + aur * 0.54f;

    // the disc
    // the sun itself is gone; what is left is where it went down
    const mfloat_t disc = sstep(0.99988f, 0.99996f, md);
    out[0] += disc * 3.0f;
    out[1] += disc * 2.2f;
    out[2] += disc * 1.4f;

    // clouds, lit from underneath and silver where they are thin
    mfloat_t edge = 0;
    const mfloat_t cl = cloudField(dir, &edge);

    if (cl > 0.001f || edge > 0.001f) {
        const mfloat_t warm = pow(clamp01(md * 0.5f + 0.5f), 3.0f);

        // and the cloud sits close to it in value, differing in texture and in
        // where the last of the light catches it rather than in brightness
        vec3 body = {
            mixf(0.0300f, 0.1150f, warm),
            mixf(0.0330f, 0.0950f, warm),
            mixf(0.0450f, 0.0820f, warm)
        };

        // darker underneath, catching what light there is on top: a deck with
        // no vertical gradient in it reads as paint
        const mfloat_t lift = 0.72f + 0.55f * smooth01(dir[1] * 3.2f);

        for (int i = 0; i < 3; i += 1) {
            out[i] = mixf(out[i], body[i] * lift, cl * 0.66f);
        }

        // the flash, lighting the deck from inside and below
        if (g_flash > 0.001f) {
            const mfloat_t near_bolt = pow(clamp01(glm_vec3_dot(dir, g_bolt_dir)), 3.2f);
            const mfloat_t k = g_flash * (0.25f + 0.75f * near_bolt) * (cl * 0.85f + 0.15f);

            out[0] += k * 0.62f;
            out[1] += k * 0.68f;
            out[2] += k * 0.90f;
        }

        // the silver lining, which is only bright where the cloud is thin AND
        // the sun is behind it
        const mfloat_t rim = edge * pow(clamp01(md * 0.5f + 0.5f), 6.0f);
        out[0] += rim * 0.72f;
        out[1] += rim * 0.58f;
        out[2] += rim * 0.42f;
    }

    // crepuscular rays: the same cloud field, sampled out along the ray towards
    // the sun, so the shafts line up with the gaps that are casting them
    if (md > 0.15f) {
        mfloat_t shaft = 0;

        for (int i = 1; i <= 5; i += 1) {
            const mfloat_t s = (mfloat_t)i * 0.09f;

            vec3 q;
            for (int k = 0; k < 3; k += 1) {
                q[k] = dir[k] + (sun[k] - dir[k]) * s;
            }
            glm_vec3_normalize(q);

            mfloat_t e2;
            shaft += 1 - cloudField(q, &e2);
        }

        shaft = shaft / 5.0f;
        const mfloat_t k = pow(clamp01((md - 0.15f) / 0.85f), 2.2f) * shaft * (1 - cl);

        out[0] += k * 0.155f;
        out[1] += k * 0.112f;
        out[2] += k * 0.058f;
    }

    // and the sea below the horizon, for anything looking down
    if (dir[1] < 0) {
        const mfloat_t k = clamp01(-dir[1] * 6.0f);
        out[0] = mixf(out[0], 0.0085f, k);
        out[1] = mixf(out[1], 0.0120f, k);
        out[2] = mixf(out[2], 0.0175f, k);
    }
}

static void applyHaze(mfloat_t *color, mfloat_t dist, mfloat_t *view_dir) {
    const mfloat_t f = 1 - exp(-dist / HAZE_DIST);

    vec3 sky;
    skyColor(view_dir, sky);

    for (int i = 0; i < 3; i += 1) {
        color[i] = mixf(color[i], sky[i] * 0.62f, f);
    }
}

// ============================================================================
// shading
// ============================================================================

// the light: one sun, one sky dome, one bounce up off the water
static void sunlight(mfloat_t *n, mfloat_t shadow, mfloat_t *out) {
    vec3 sun;
    sunDir(sun);

    const mfloat_t nl = clamp01(glm_vec3_dot(n, sun));
    const mfloat_t up = clamp01(0.5f + 0.5f * n[1]);
    const mfloat_t dn = clamp01(0.5f - 0.5f * n[1]);

    out[0] = nl * shadow * 1.30f + up * 0.098f + dn * 0.030f;
    out[1] = nl * shadow * 0.96f + up * 0.112f + dn * 0.040f;
    out[2] = nl * shadow * 0.62f + up * 0.148f + dn * 0.052f;

    // The bolt, which is the answer to wanting a dark sky and a readable
    // picture at the same time: the ambient can stay down at storm level and
    // the flash does the work of showing what is there.
    if (g_flash > 0.001f) {
        const mfloat_t fl = clamp01(glm_vec3_dot(n, g_bolt_dir)) * g_flash;
        const mfloat_t amb = g_flash * 0.16f;

        out[0] += fl * 1.05f + amb * 0.72f;
        out[1] += fl * 1.15f + amb * 0.80f;
        out[2] += fl * 1.45f + amb * 1.05f;
    }
}

static void orisonShader(mfloat_t *rgba, struct ryShader *shader, struct ryCamera *camera,
    struct ryShaderParams *params) {
    struct fx_data *data = (struct fx_data *)shader->user_data;

    const mfloat_t u = params->uv[0], v = params->uv[1];

    mfloat_t alpha = shader->transparent ? data->alpha : 1;
    vec4 base = { data->albedo[0], data->albedo[1], data->albedo[2], 1 };

    if (data->kind == KIND_BEAM) {
        // the shaft thins as it goes out and softens towards its edge; there is
        // nothing here but lit air
        const mfloat_t along = pow(clamp01(1 - v), 1.9f);
        const mfloat_t across = pow(clamp01(1 - fabs(fract(u + 0.5f) - 0.5f) * 2.0f), 1.3f);

        // and the air it is lighting is not uniform
        const mfloat_t murk = 0.55f + 0.45f * fbm2(u * 5.0f + data->seed, v * 9.0f - g_t * 2.0f, 3);

        vec3 c = { 3.10f, 2.55f, 1.60f };
        tonemap3(c);

        alpha = data->alpha * along * across * murk;
        rgba[0] = c[0] * alpha; rgba[1] = c[1] * alpha;
        rgba[2] = c[2] * alpha; rgba[3] = alpha;
        return;
    }

    if (data->kind == KIND_BOLT) {
        // the channel is white hot in the middle and violet at the edge
        const mfloat_t across = fabs(fract(u + 0.5f) - 0.5f) * 2;
        const mfloat_t core = pow(clamp01(1 - across), 2.4f);

        // and it fades out along its length, brightest where it started
        const mfloat_t along = (0.55f + 0.45f * (1 - v)) * g_flash;

        vec3 c = {
            (0.85f + 3.60f * core) * along,
            (0.95f + 3.70f * core) * along,
            (1.45f + 3.80f * core) * along
        };
        tonemap3(c);

        alpha = clamp01((0.25f + 0.85f * core) * along);
        rgba[0] = c[0] * alpha; rgba[1] = c[1] * alpha;
        rgba[2] = c[2] * alpha; rgba[3] = alpha;
        return;
    }

    if (data->kind == KIND_SPRITE) {
        const mfloat_t dx = (u - 0.5f) * 2, dy = (v - 0.5f) * 2;
        const mfloat_t rr = clamp01(1 - sqrt(dx * dx + dy * dy));

        const mfloat_t puls = 0.50f + 0.50f * sin(g_t * 9.0f + data->seed * 7.0f);

        vec3 c = { data->emit[0] * puls, data->emit[1] * puls, data->emit[2] * puls };
        tonemap3(c);

        alpha *= pow(rr, 2.6f);
        rgba[0] = c[0] * alpha; rgba[1] = c[1] * alpha;
        rgba[2] = c[2] * alpha; rgba[3] = alpha;
        return;
    }

    if (data->kind == KIND_GLOW || data->kind == KIND_MIST) {
        const mfloat_t dx = (u - 0.5f) * 2, dy = (v - 0.5f) * 2;
        const mfloat_t r = clamp01(1 - sqrt(dx * dx + dy * dy));

        vec3 c = { data->emit[0], data->emit[1], data->emit[2] };
        tonemap3(c);

        alpha *= pow(r, data->k0);
        rgba[0] = c[0] * alpha; rgba[1] = c[1] * alpha;
        rgba[2] = c[2] * alpha; rgba[3] = alpha;
        return;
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

    vec3 viewDir, toEye;
    glm_vec3_sub(wp, camera->position, viewDir);
    const mfloat_t dist = sqrt(glm_vec3_norm2(viewDir));
    glm_vec3_normalize(viewDir);
    glm_vec3_negate_to(viewDir, toEye);

    if (glm_vec3_dot(n, toEye) < 0) {
        glm_vec3_negate(n);
    }

    vec3 sun;
    sunDir(sun);

    vec3 lit = { 0, 0, 0 };
    vec3 spec = { 0, 0, 0 };
    mfloat_t shadow = 1;

    if (data->kind == KIND_COLUMN) {
        // ================================================================
        // THE WATER COLUMN
        //
        // The lower of the two sea layers, and the one that carries the depth.
        // Its alpha is Beer's law on how much water is standing here, so the
        // reef is genuinely SEEN THROUGH it -- and because it is a separate
        // layer from the surface above, the sky reflection does not get
        // diluted by the body colour on its way to the eye.
        // ================================================================
        const mfloat_t nx = n[0], nz = n[2];

        // refraction: the bed appears displaced by the surface it is under, so
        // sample the depth along the bent ray rather than straight down
        const mfloat_t depth = SEA_LEVEL - bedHeight(wp[0] + nx * 2.6f, wp[2] + nz * 2.6f);

        if (depth <= 0.02f) {
            rgba[0] = rgba[1] = rgba[2] = rgba[3] = 0;
            return;
        }

        // turquoise where it is shallow, and everything is gone by fifteen
        // metres; red goes first, which is why the deep is blue and not grey
        const mfloat_t k = clamp01(depth / 16.0f);

        base[0] = mixf(0.0500f, 0.0045f, pow(k, 0.45f));
        base[1] = mixf(0.1250f, 0.0170f, pow(k, 0.80f));
        base[2] = mixf(0.1300f, 0.0420f, pow(k, 1.15f));

        alpha = 1 - exp(-depth / 3.6f);

        // the light in the column itself, brightest looking into the sun
        vec3 sky;
        skyColor((vec3){ 0, 1, 0 }, sky);
        const mfloat_t glow = 0.55f + 0.75f * clamp01(glm_vec3_dot(sun, (vec3){ 0, 1, 0 }));

        for (int i = 0; i < 3; i += 1) {
            base[i] *= (0.55f + sky[i] * 0.9f) * glow;
        }

        applyHaze(base, dist, viewDir);
        tonemap3(base);

        rgba[0] = base[0] * alpha; rgba[1] = base[1] * alpha;
        rgba[2] = base[2] * alpha; rgba[3] = alpha;
        return;
    }

    if (data->kind == KIND_SEA) {
        // ================================================================
        // THE SEA
        //
        // Everything here is a consequence of one number: how deep the water
        // is at this point, which bedHeight already knows. The transparency is
        // Beer's law on it, so the reef is genuinely seen THROUGH the surface
        // rather than painted onto it, and the foam is where the shoaled swell
        // has run out of water to stand in.
        // ================================================================
        const mfloat_t depth = SEA_LEVEL - bedHeight(wp[0], wp[2]);

        if (depth <= 0.02f) {
            rgba[0] = rgba[1] = rgba[2] = rgba[3] = 0;
            return;
        }

        // ================================================================
        // THE SURFACE
        //
        // The upper layer: the interface itself, and nothing else. It carries
        // the sky, the glitter and the foam, and it is nearly clear where it
        // does none of those things -- the colour of the water is the column
        // layer's business, underneath.
        // ================================================================
        const mfloat_t ndv = clamp01(glm_vec3_dot(n, toEye));
        const mfloat_t fres = 0.020f + 0.980f * pow(1 - ndv, 5.0f);

        vec3 r;
        const mfloat_t dd = glm_vec3_dot(viewDir, n);
        for (int i = 0; i < 3; i += 1) {
            r[i] = viewDir[i] - 2 * dd * n[i];
        }
        if (r[1] < 0.008f) {
            r[1] = 0.008f;
            glm_vec3_normalize(r);
        }

        vec3 sky;
        skyColor(r, sky);

        // The reflection is the whole picture here, but it has to be a
        // reflection and not a coat of sky paint: hold the Fresnel back off 1
        // so the water keeps its own darkness even at the horizon.
        const mfloat_t mirror = clamp01(fres) * 0.78f;

        base[0] = sky[0]; base[1] = sky[1]; base[2] = sky[2];

        // the sun's own glitter path, tight enough to break up on the chop
        vec3 h;
        glm_vec3_add(sun, toEye, h);
        glm_vec3_normalize(h);
        const mfloat_t sp = pow(clamp01(glm_vec3_dot(h, n)), 900.0f);

        spec[0] = sp * 3.4f; spec[1] = sp * 3.0f; spec[2] = sp * 2.3f;

        // ---- foam ----
        // where the shoaled crest is higher than the water can hold, and along
        // the reef crest where it is already breaking
        // The break: a crest only throws itself over when it has run out of
        // water to stand in, so both conditions have to hold at once. Getting
        // this wrong turns the whole reef flat into a sheet of white.
        const mfloat_t crest = clamp01((wp[1] - 0.395f) / 0.55f);
        const mfloat_t shallow = smooth01((0.9f - depth) / 0.8f);
        const mfloat_t breaking = clamp01(crest * shallow * 1.3f);

        const mfloat_t lace = fbm2(wp[0] * 0.85f + g_t * 0.7f, wp[2] * 0.85f, 4);

        // and the residue washing on over the flat behind it
        // and whitecaps out in the deep, where a steep enough face breaks on
        // nothing but itself
        const mfloat_t cap = clamp01((wp[1] - 0.66f) / 0.30f)
                           * smooth01((lace - 0.56f) * 5.0f);

        const mfloat_t wash = maxf(smooth01((0.22f - depth) / 0.45f)
                                 * smooth01((lace - 0.60f) * 5.0f), cap * 0.75f);

        const mfloat_t foam = clamp01(maxf(breaking * smooth01((lace - 0.30f) * 3.2f),
                                           wash * 0.8f));

        sunlight(n, 1.0f, lit);

        vec3 white = { 0.90f * lit[0], 0.94f * lit[1], 0.99f * lit[2] };

        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(base[i], white[i], foam) + spec[i];
        }

        // clear where it is only an interface, opaque where it is foaming
        alpha = clamp01(mirror + foam * 1.15f);

        applyHaze(base, dist, viewDir);
        tonemap3(base);

        rgba[0] = base[0] * alpha; rgba[1] = base[1] * alpha;
        rgba[2] = base[2] * alpha; rgba[3] = alpha;
        return;
    }

    if (data->kind == KIND_BED) {
        const mfloat_t y = p0[1];
        const mfloat_t r = sqrt(p0[0] * p0[0] + p0[2] * p0[2]);

        const mfloat_t up = clamp01(n[1]);
        const mfloat_t grain = fbm2(p0[0] * 1.9f, p0[2] * 1.9f, 4);
        const mfloat_t fleck = fbm2(p0[0] * 7.5f + 4.0f, p0[2] * 7.5f, 3);

        // ---- the stone ----
        // Bedding again, but as colour this time: the same seven metre period
        // the geometry uses, so the bands and the ledges are the same beds.
        const mfloat_t bedz = y / 7.3f + 0.9f * fbm2(p0[0] * 0.012f, p0[2] * 0.012f, 2);
        const mfloat_t bd = fract(bedz);
        const mfloat_t warm = smooth01((bd - 0.15f) * 3.0f) * smooth01((0.72f - bd) * 3.4f);

        vec3 rock = {
            mixf(0.230f, 0.400f, warm),
            mixf(0.208f, 0.318f, warm),
            mixf(0.190f, 0.232f, warm)
        };

        for (int i = 0; i < 3; i += 1) {
            rock[i] *= 0.66f + 0.62f * grain;
            rock[i] *= 0.86f + 0.28f * fleck;
        }

        // lichen: it takes the flatter, higher, drier faces and nothing else
        const mfloat_t lich = smooth01((fbm2(p0[0] * 0.42f + 21.0f, p0[2] * 0.42f, 3) - 0.50f) * 5.0f)
                            * smooth01((y - 14.0f) / 22.0f) * smooth01((up - 0.15f) * 3.0f);
        rock[0] = mixf(rock[0], 0.300f, lich * 0.55f);
        rock[1] = mixf(rock[1], 0.330f, lich * 0.55f);
        rock[2] = mixf(rock[2], 0.215f, lich * 0.55f);

        // guano, running down out of the ledges the birds sit on. It is the
        // single most recognisable thing about a sea stack.
        const mfloat_t streak = smooth01((fbm2(p0[0] * 2.6f + 33.0f, p0[2] * 0.10f, 3) - 0.56f) * 7.0f);
        const mfloat_t roost = smooth01((up - 0.55f) * 4.0f);
        const mfloat_t drip = streak * smooth01((y - 20.0f) / 14.0f) * (1 - up) * 0.75f;

        for (int i = 0; i < 3; i += 1) {
            rock[i] = mixf(rock[i], 0.740f, clamp01(drip + roost * streak * 0.5f) * 0.7f);
        }

        // wet and dark where the sea works on it, salt bleached just above
        const mfloat_t wet = smooth01((1.6f - y) / 3.0f) * smooth01((y + 4.0f) / 3.0f);
        const mfloat_t salt = smooth01((y - 1.2f) / 2.2f) * smooth01((7.0f - y) / 4.0f);

        for (int i = 0; i < 3; i += 1) {
            rock[i] = mixf(rock[i], rock[i] * 0.42f, wet);
            rock[i] = mixf(rock[i], 0.560f, salt * 0.30f);
        }

        const vec3 sand = { 0.395f, 0.360f, 0.290f };
        const vec3 turf = { 0.170f, 0.255f, 0.110f };
        const vec3 reef = { 0.185f, 0.180f, 0.150f };

        // sand collects in pockets, not everywhere the ground happens to be
        // level; the rest of the flat is dead coral rock
        const mfloat_t flat = smooth01((up - 0.90f) * 12.0f);
        const mfloat_t pocket = smooth01((fbm2(p0[0] * 0.13f + 41.0f, p0[2] * 0.13f, 3) - 0.56f) * 5.0f);
        const mfloat_t sandy = flat * pocket * smooth01((5.0f - fabs(y + 1.0f)) / 7.0f);

        // turf on the top, and running down into the gullies where soil holds
        const mfloat_t green = smooth01((y - 40.0f) / 16.0f) * smooth01((up - 0.52f) * 4.0f)
                             + smooth01((fbm2(p0[0] * 0.30f + 8.0f, p0[2] * 0.30f, 3) - 0.60f) * 6.0f)
                               * smooth01((y - 12.0f) / 20.0f) * smooth01((up - 0.30f) * 3.0f) * 0.6f;

        const mfloat_t coral = smooth01((r - 140.0f) / 24.0f) * smooth01((256.0f - r) / 22.0f)
                             * smooth01((-y - 0.2f) / 1.5f) * smooth01((14.0f + y) / 6.0f);

        for (int i = 0; i < 3; i += 1) {
            base[i] = rock[i];
            base[i] = mixf(base[i], sand[i] * (0.82f + 0.35f * grain), sandy);
            base[i] = mixf(base[i], reef[i] * (0.75f + 0.5f * grain), coral * 0.8f);
            base[i] = mixf(base[i], turf[i] * (0.78f + 0.45f * grain), clamp01(green));
        }

        if (coral > 0.01f) {
            const mfloat_t patch = fbm2(p0[0] * 0.36f + 17.0f, p0[2] * 0.36f, 3);
            const mfloat_t hot = smooth01((patch - 0.56f) * 5.0f) * coral;

            base[0] = mixf(base[0], 0.360f, hot * 0.5f);
            base[1] = mixf(base[1], 0.245f, hot * 0.5f);
            base[2] = mixf(base[2], 0.230f, hot * 0.5f);
        }
    } else if (data->kind == KIND_CORAL) {
        struct coral_conf *c = (struct coral_conf *)data->eval_user_data;

        const mfloat_t tint = hash1(c->seed * 3.1f);
        const vec3 pal[4] = {
            { 0.330f, 0.240f, 0.195f },
            { 0.375f, 0.320f, 0.200f },
            { 0.215f, 0.275f, 0.265f },
            { 0.300f, 0.225f, 0.255f }
        };

        int pi = (int)(tint * 4);
        pi = pi < 0 ? 0 : (pi > 3 ? 3 : pi);

        const mfloat_t tex = fbm2(p0[0] * 6.0f + c->seed, p0[1] * 6.0f, 3);
        for (int i = 0; i < 3; i += 1) {
            base[i] = pal[pi][i] * (0.72f + 0.55f * tex);
        }
    } else if (data->kind == KIND_TOWER && v > 1 - ((struct tower_conf *)
                   data->eval_user_data)->roof) {
        // the roof is the top of the tower's own profile, so it is shaded here
        // rather than being a second object laid over the same surface
        struct tower_conf *c = (struct tower_conf *)data->eval_user_data;
        const mfloat_t t = (v - (1 - c->roof)) / c->roof;

        const mfloat_t row = fract(t * data->k0);
        const mfloat_t col = fract(u * 22.0f + floor(t * data->k0) * 0.5f);

        const mfloat_t lip = sstep(0.00f, 0.14f, row);
        const mfloat_t gap = sstep(0.03f, 0.07f, col) * sstep(0.97f, 0.93f, col);
        const mfloat_t tint = hash2i((int)(t * data->k0), (int)(u * 88.0f));

        const mfloat_t k = (0.70f + 0.60f * tint) * (0.55f + 0.45f * lip) * (0.62f + 0.38f * gap);

        // the roofs are not all the same material: slate, weathered copper,
        // and red tile, picked per tower off its seed
        const mfloat_t mat = hash1(c->seed * 13.0f + 1.0f);

        vec3 rc;
        if (mat < 0.42f) {
            glm_vec3_copy((vec3){ 0.145f, 0.158f, 0.192f }, rc);   // slate
        } else if (mat < 0.74f) {
            glm_vec3_copy((vec3){ 0.115f, 0.290f, 0.245f }, rc);   // verdigris
        } else {
            glm_vec3_copy((vec3){ 0.330f, 0.150f, 0.098f }, rc);   // tile
        }

        base[0] = rc[0] * k; base[1] = rc[1] * k; base[2] = rc[2] * k;

        vec3 h;
        glm_vec3_add(sun, toEye, h);
        glm_vec3_normalize(h);
        const mfloat_t sp = pow(clamp01(glm_vec3_dot(h, n)), 60.0f) * 0.60f;
        spec[0] = sp; spec[1] = sp; spec[2] = sp * 1.1f;
    } else if (data->kind == KIND_TOWER || data->kind == KIND_WALL
            || data->kind == KIND_STONE) {
        // ashlar: courses, and the joints between them
        const mfloat_t grain = fbm2(p0[0] * 2.4f + data->seed, p0[1] * 2.4f, 4);
        const mfloat_t course = fabs(fract(p0[1] / 0.62f) - 0.5f) * 2;
        const mfloat_t joint = sstep(0.88f, 1.00f, course);

        const mfloat_t warm = 0.80f + 0.40f * fbm2(p0[0] * 0.35f, p0[1] * 0.35f + data->seed, 3);

        // Each tower is a different quarry: some pale limestone, some a warmer
        // sandstone, one or two nearly grey. k1 carries the tint, set when the
        // tower was built, so a course does not change colour between them.
        const mfloat_t tint = data->k1;

        vec3 q = {
            mixf(0.365f, 0.455f, tint),
            mixf(0.355f, 0.385f, tint),
            mixf(0.340f, 0.290f, tint)
        };

        base[0] = q[0] * warm * (0.80f + 0.35f * grain);
        base[1] = q[1] * warm * (0.80f + 0.35f * grain);
        base[2] = q[2] * warm * (0.80f + 0.35f * grain);

        for (int i = 0; i < 3; i += 1) {
            base[i] *= 1 - 0.30f * joint;
        }

        // openings: arrow slits and windows, cut as shading, with the sill
        // stain running down out of each one
        if (data->kind == KIND_TOWER) {
            const mfloat_t wu = fract(u * 8.0f + data->seed);
            const mfloat_t wv = fract(p0[1] / 4.6f + 0.35f);

            const mfloat_t slot = sstep(0.455f, 0.480f, wu) * sstep(0.545f, 0.520f, wu)
                                * sstep(0.30f, 0.36f, wv) * sstep(0.62f, 0.56f, wv);
            const mfloat_t sill = sstep(0.430f, 0.470f, wu) * sstep(0.570f, 0.530f, wu)
                                * sstep(0.62f, 0.66f, wv) * sstep(0.98f, 0.80f, wv);

            for (int i = 0; i < 3; i += 1) {
                base[i] = mixf(base[i], 0.030f, slot);
                base[i] *= 1 - 0.30f * sill;
            }
        }

        // and the weathering that runs down out of every opening
        const mfloat_t run = fbm2(p0[0] * 3.5f + data->seed, p0[1] * 0.22f, 2);
        const mfloat_t moss = smooth01((fbm2(p0[0] * 0.9f + 13.0f, p0[1] * 0.30f, 3) - 0.55f) * 6.0f)
                            * smooth01((6.0f - p0[1]) / 8.0f);

        for (int i = 0; i < 3; i += 1) {
            base[i] *= 0.86f + 0.26f * run;
        }

        base[0] = mixf(base[0], 0.180f, moss * 0.55f);
        base[1] = mixf(base[1], 0.235f, moss * 0.55f);
        base[2] = mixf(base[2], 0.135f, moss * 0.55f);
    } else if (data->kind == KIND_ROOF) {
        // slate, laid in courses, blue grey and shiny when the sun catches it
        const mfloat_t row = fract(v * data->k0);
        const mfloat_t col = fract(u * data->k1 + floor(v * data->k0) * 0.5f);

        const mfloat_t lip = sstep(0.00f, 0.10f, row);
        const mfloat_t gap = sstep(0.02f, 0.05f, col) * sstep(0.98f, 0.95f, col);
        const mfloat_t tint = hash2i((int)(v * data->k0), (int)(u * data->k1 * 4));

        base[0] = 0.135f * (0.70f + 0.60f * tint) * (0.55f + 0.45f * lip) * (0.6f + 0.4f * gap);
        base[1] = 0.150f * (0.70f + 0.60f * tint) * (0.55f + 0.45f * lip) * (0.6f + 0.4f * gap);
        base[2] = 0.185f * (0.70f + 0.60f * tint) * (0.55f + 0.45f * lip) * (0.6f + 0.4f * gap);

        vec3 h;
        glm_vec3_add(sun, toEye, h);
        glm_vec3_normalize(h);
        const mfloat_t sp = pow(clamp01(glm_vec3_dot(h, n)), 60.0f) * 0.55f;
        spec[0] = sp; spec[1] = sp; spec[2] = sp * 1.1f;
    } else if (data->kind == KIND_BANNER) {
        const mfloat_t tail = clamp01(1 - fabs(v - 0.5f) * 4.0f) * u;
        if (tail > 0.72f) {
            rgba[0] = rgba[1] = rgba[2] = rgba[3] = 0;
            return;
        }

        vec3 col;
        glm_vec3_copy(data->albedo, col);

        // a device on the field, and a border
        const mfloat_t border = sstep(0.06f, 0.10f, v) * sstep(0.94f, 0.90f, v);
        const mfloat_t badge = smooth01((0.30f - sqrt(pow((u - 0.42f) * 1.5f, 2.0f)
                                                    + pow(v - 0.5f, 2.0f))) * 12.0f);

        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(col[i] * 0.55f, col[i], border);
            base[i] = mixf(base[i], data->emit[i], badge);
        }
    } else if (data->kind == KIND_FALL) {
        struct fall_conf *c = (struct fall_conf *)data->eval_user_data;

        // the sheet frays into ribbons as it falls, and the alpha test is what
        // actually cuts them out
        const mfloat_t frayed = smooth01((v - 0.12f) * 2.2f);
        const mfloat_t strand = fbm2(u * (9.0f + 18.0f * frayed) + c->seed,
                                     v * 3.4f - g_t * 6.5f, 3);

        const mfloat_t body = smooth01((strand - 0.30f - 0.30f * frayed) * 5.0f);
        const mfloat_t edge = sstep(0.00f, 0.10f, u) * sstep(1.00f, 0.90f, u);

        alpha = clamp01(body * edge * (1 - frayed * 0.45f)) * 0.95f;

        if (alpha < 0.02f) {
            rgba[0] = rgba[1] = rgba[2] = rgba[3] = 0;
            return;
        }

        // white water is mostly scattering, so it is bright and it barely cares
        // which way it is facing
        const mfloat_t aerated = 0.55f + 0.45f * frayed;

        vec3 sky;
        skyColor((vec3){ 0, 1, 0 }, sky);

        base[0] = mixf(0.480f, 0.960f, aerated) * (0.55f + sky[0] * 0.55f);
        base[1] = mixf(0.680f, 0.975f, aerated) * (0.55f + sky[1] * 0.55f);
        base[2] = mixf(0.780f, 0.990f, aerated) * (0.55f + sky[2] * 0.55f);

        const mfloat_t nl = clamp01(glm_vec3_dot(n, sun));
        for (int i = 0; i < 3; i += 1) {
            base[i] *= 0.55f + 0.85f * nl;
        }

        applyHaze(base, dist, viewDir);
        tonemap3(base);

        rgba[0] = base[0] * alpha; rgba[1] = base[1] * alpha;
        rgba[2] = base[2] * alpha; rgba[3] = alpha;
        return;
    } else if (data->kind == KIND_ISLET) {
        const mfloat_t y = p0[1];
        const mfloat_t grain = ridge2(p0[0] * 0.9f + data->seed, p0[1] * 0.9f, 4);

        vec3 rock = { 0.290f, 0.245f, 0.205f };
        const vec3 turf = { 0.185f, 0.290f, 0.120f };

        for (int i = 0; i < 3; i += 1) {
            rock[i] *= 0.68f + 0.62f * grain;
        }

        // turf on the crown, hanging a little over the rim
        const mfloat_t green = smooth01((n[1] - 0.55f) * 4.0f) * smooth01((y - 0.4f) * 2.4f);

        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(rock[i], turf[i] * (0.72f + 0.55f * grain), green);
        }
    } else if (data->kind == KIND_TREE) {
        struct tree_conf *c = (struct tree_conf *)data->eval_user_data;

        // foliage cut out of the cone rather than modelled needle by needle
        // the crown is cut out of the surface rather than modelled frond by
        // frond, and it thins towards the tip where the light gets through
        const mfloat_t sprig = fbm2(u * 34.0f + c->seed, v * 44.0f, 4);
        const mfloat_t thin = 0.36f + 0.22f * smooth01((v - 0.62f) * 3.0f);

        if (sprig < thin) {
            rgba[0] = rgba[1] = rgba[2] = rgba[3] = 0;
            return;
        }

        const mfloat_t deep = smooth01((sprig - thin) * 3.4f);
        const mfloat_t k = 0.72f + 0.48f * hash1(c->seed);

        // Cypress green is nearly black, and that is the point: they are the
        // darkest thing in the frame and everything else is measured off them.
        base[0] = mixf(0.0180f, 0.0430f, deep) * k;
        base[1] = mixf(0.0265f, 0.0620f, deep) * k;
        base[2] = mixf(0.0195f, 0.0330f, deep) * k;

        shadow = 1.0f;
        const mfloat_t through = clamp01(-glm_vec3_dot(n, sun)) * 0.40f;
        lit[0] = through * 0.30f; lit[1] = through * 0.36f; lit[2] = through * 0.16f;
    } else if (data->kind == KIND_BIRD) {
        base[0] = 0.075f; base[1] = 0.072f; base[2] = 0.078f;

        const mfloat_t tip = smooth01((fabs(u - 0.5f) * 2 - 0.55f) * 5.0f);
        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(base[i], 0.480f, 1 - tip);
        }
    } else if (data->kind == KIND_DRAGON) {
        struct dragon_conf *c = (struct dragon_conf *)data->eval_user_data;

        const mfloat_t belly = clamp01(0.5f - 0.5f * n[1]);
        const mfloat_t scale = fbm2(u * 60.0f + c->seed, v * 130.0f, 3);

        vec3 back = { 0.105f, 0.140f, 0.115f };
        vec3 under = { 0.360f, 0.300f, 0.185f };

        const mfloat_t hue = hash1(c->seed);
        back[0] = mixf(0.105f, 0.230f, hue);
        back[2] = mixf(0.115f, 0.075f, hue);

        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(back[i], under[i], belly * belly);
            base[i] *= 0.74f + 0.52f * scale;
        }

        vec3 h;
        glm_vec3_add(sun, toEye, h);
        glm_vec3_normalize(h);
        const mfloat_t sp = pow(clamp01(glm_vec3_dot(h, n)), 34.0f) * 0.55f;
        spec[0] = sp * 0.8f; spec[1] = sp; spec[2] = sp * 0.8f;
    } else if (data->kind == KIND_MEMBRANE) {
        struct membrane_conf *c = (struct membrane_conf *)data->eval_user_data;

        // the trailing edge is scalloped between the fingers, and there are
        // tears in it; both are cut by the alpha test
        const mfloat_t finger = fabs(fract(u * 4.0f) - 0.5f) * 2;
        const mfloat_t edge = 0.80f + 0.20f * finger;
        const mfloat_t tear = smooth01((fbm2(u * 9.0f + c->seed, v * 5.0f, 3) - 0.20f) * 8.0f);

        if (v > edge || tear < 0.15f) {
            rgba[0] = rgba[1] = rgba[2] = rgba[3] = 0;
            return;
        }

        // membrane is thin: most of what you see of a wing at altitude is the
        // sun coming through the far side of it
        const mfloat_t bone = smooth01((0.10f - finger) * 14.0f)
                            + smooth01((0.055f - v) * 22.0f);

        base[0] = mixf(0.300f, 0.115f, clamp01(bone));
        base[1] = mixf(0.185f, 0.105f, clamp01(bone));
        base[2] = mixf(0.170f, 0.100f, clamp01(bone));

        const mfloat_t through = clamp01(-glm_vec3_dot(n, sun)) * (1 - clamp01(bone));
        lit[0] = through * 2.30f;
        lit[1] = through * 1.10f;
        lit[2] = through * 0.75f;
    } else if (data->kind == KIND_SPRITE) {
        const mfloat_t dx = (u - 0.5f) * 2, dy = (v - 0.5f) * 2;
        const mfloat_t r = clamp01(1 - sqrt(dx * dx + dy * dy));

        const mfloat_t puls = 0.55f + 0.45f * sin(g_t * 9.0f + data->seed * 7.0f);

        vec3 c = { data->emit[0] * puls, data->emit[1] * puls, data->emit[2] * puls };
        tonemap3(c);

        alpha = data->alpha * pow(r, 2.6f);
        rgba[0] = c[0] * alpha; rgba[1] = c[1] * alpha;
        rgba[2] = c[2] * alpha; rgba[3] = alpha;
        return;
    } else if (data->kind == KIND_LIGHTHOUSE) {
        // painted, banded, and salt-eaten at the foot
        const mfloat_t band = fract(p0[1] / (data->k0 * 0.5f));
        const mfloat_t dark = smooth01((band - 0.02f) * 14.0f) * smooth01((0.46f - band) * 14.0f);

        const mfloat_t grime = fbm2(p0[0] * 3.0f + data->seed, p0[1] * 3.0f, 4);
        const mfloat_t salt = smooth01((6.0f - p0[1]) / 7.0f);

        vec3 pale = { 0.640f, 0.610f, 0.560f };
        vec3 red = { 0.300f, 0.115f, 0.090f };

        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(pale[i], red[i], dark);
            base[i] *= 0.80f + 0.34f * grime;
            base[i] = mixf(base[i], base[i] * 0.72f, salt * 0.5f);
        }

        // the lantern glazing, and the light standing behind it
        const mfloat_t glass = sstep(0.775f, 0.790f, v) * sstep(0.905f, 0.890f, v);
        const mfloat_t bar = smooth01((fabs(fract(u * 8.0f) - 0.5f) - 0.34f) * 12.0f);
        const mfloat_t lamp = glass * (1 - bar);

        base[0] = mixf(base[0], 0.055f, glass);
        base[1] = mixf(base[1], 0.060f, glass);
        base[2] = mixf(base[2], 0.070f, glass);

        lit[0] += lamp * 5.60f;
        lit[1] += lamp * 4.60f;
        lit[2] += lamp * 2.90f;
    } else if (data->kind == KIND_CAVE) {
        // A hole in a cliff is a light trap: what comes back out of it is
        // whatever bounced twice, and that is almost nothing. The read is the
        // lit jamb against the black, so the mouth is what has to be right.
        const mfloat_t into = clamp01(-p0[2] / 12.0f);
        const mfloat_t dark = exp(-into * 4.2f);

        const mfloat_t grain = ridge2(p0[0] * 1.6f + data->seed, p0[1] * 1.6f, 3);

        base[0] = 0.135f * (0.5f + 0.8f * grain) * dark;
        base[1] = 0.124f * (0.5f + 0.8f * grain) * dark;
        base[2] = 0.118f * (0.5f + 0.8f * grain) * dark;

        // the sky gets a little way in at the mouth and no further
        shadow = dark;
        lit[0] = 0.030f * dark; lit[1] = 0.036f * dark; lit[2] = 0.052f * dark;
    } else if (data->kind == KIND_ARCH) {
        const mfloat_t grain = ridge2(p0[0] * 0.55f + data->seed, p0[1] * 0.55f, 4);
        const mfloat_t salt = smooth01((7.0f - p0[1]) / 6.0f);

        base[0] = 0.285f * (0.66f + 0.62f * grain);
        base[1] = 0.248f * (0.66f + 0.62f * grain);
        base[2] = 0.210f * (0.66f + 0.62f * grain);

        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(base[i], 0.400f, salt * 0.40f);
        }
    }

    // ---- light ----
    vec3 day;
    sunlight(n, shadow, day);

    // Anything under water is lit through it, and water is a filter: red goes
    // in the first couple of metres, green by ten, blue lasts. The same
    // surface that filters it also focuses it, so the caustics come with it.
    if (data->kind == KIND_BED && wp[1] < 0) {
        const mfloat_t depth = -wp[1];
        const mfloat_t path = depth * 1.85f;

        const mfloat_t ar = exp(-path * 0.190f);
        const mfloat_t ag = exp(-path * 0.052f);
        const mfloat_t ab = exp(-path * 0.028f);

        // and the caustics are that same sunlight focused, so they are scaled
        // by how much of it there is: at dusk the net all but disappears,
        // which is exactly right
        const mfloat_t direct = clamp01(glm_vec3_dot(n, sun)) * 1.30f;
        const mfloat_t caus = caustic(wp[0], wp[2])
                            * exp(-depth / 6.0f) * clamp01(n[1]) * direct * 1.6f;

        day[0] = day[0] * ar + caus * 0.80f * ar;
        day[1] = day[1] * ag + caus * 1.00f * ag;
        day[2] = day[2] * ab + caus * 1.05f * ab;
    }

    for (int i = 0; i < 3; i += 1) {
        base[i] = base[i] * (day[i] + lit[i]) + spec[i];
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
        fprintf(stderr, "orison: out of object slots (%d)\n", FX_MAX_OBJECTS);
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
    glm_vec3_copy((vec3){ 0.42f, 0.40f, 0.36f }, it->data->albedo);
    glm_vec3_copy((vec3){ 1, 1, 1 }, it->data->emit);
    glm_mat4_identity(it->data->model);

    it->shader = ry_newShader(orisonShader);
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

static struct fx_object *addSlab(mfloat_t x, mfloat_t y, mfloat_t z,
    mfloat_t w, mfloat_t h, mfloat_t d, int kind, mfloat_t *albedo, mint_t dice) {
    struct box_conf *b = &g_box[g_box_count++];

    b->w = w; b->h = h; b->d = d;
    b->e1 = 0.10f; b->e2 = 0.10f;

    struct fx_object *o = addObject(g_scene, boxEval, b, kind, NORMAL, 0, 1,
        shade_rate, dice, (vec3){ x, y, z }, (vec3){ 1, 1, 1 }, NULL);

    if (albedo) {
        glm_vec3_copy(albedo, o->data->albedo);
    }
    o->data->normal_eps = 0.0035f;
    o->data->normal_eps_v = 0.0035f;

    return o;
}

static struct fx_object *addMist(struct rySceneNode *node, mfloat_t *pos, mfloat_t r,
    mfloat_t *color, mfloat_t falloff, mfloat_t alpha) {
    struct fx_object *o = addObject(node, billboardEval, NULL, KIND_MIST, ADDITIVE, 1, alpha,
        1.0f, 26, pos, (vec3){ r, r, r }, NULL);

    glm_vec3_copy(color, o->data->emit);
    o->data->k0 = falloff;
    o->grid->step_u = 1.0f / 8.0f;
    o->grid->step_v = 1.0f / 8.0f;
    o->shader->shading = SMOOTH;
    o->shader->alpha_test = 0.003f;

    return o;
}

// ---- ground ----
static void buildGround(void) {
    // The seabed and the island are one surface. A polar grid gets the
    // resolution where it is wanted -- tight rings round the rock, broad ones
    // out over the reef -- and every patch shares its edges with its neighbours
    // because they are all evaluating the same function at the same places.
    static const mfloat_t rr[L_RINGS + 1] = {
        0.0f, 22.0f, 46.0f, 68.0f, 84.0f, 104.0f,
        132.0f, 168.0f, 208.0f, 248.0f, 300.0f
    };

    for (int i = 0; i < L_RINGS; i += 1) {
        for (int j = 0; j < L_SECTORS; j += 1) {
            struct ring_conf *c = &g_ring[g_ring_count++];

            c->r0 = rr[i];
            c->r1 = rr[i + 1];
            c->a0 = (mfloat_t)j / L_SECTORS * (mfloat_t)M_PI * 2;
            c->a1 = (mfloat_t)(j + 1) / L_SECTORS * (mfloat_t)M_PI * 2;

            const mfloat_t mr = (c->r0 + c->r1) * 0.5f;
            const mfloat_t ma = (c->a0 + c->a1) * 0.5f;
            const mfloat_t mx = cos(ma) * mr, mz = sin(ma) * mr;
            const mfloat_t d = sqrt(pow(mx - cam_pos[0], 2.0f) + pow(mz - cam_pos[2], 2.0f));

            const mint_t dice = d < 120 ? 620 : (d < 260 ? 380 : 150);

            struct fx_object *o = addObject(g_scene, ringEval, c, KIND_BED, NORMAL, 0, 1,
                shade_rate, dice, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);

            // a fixed metric step, not a fixed uv step, or the patch boundaries
            // show up as contour seams
            const mfloat_t ext_u = (c->a1 - c->a0) * c->r1;
            const mfloat_t ext_v = c->r1 - c->r0;
            o->data->normal_eps = 0.16f / (ext_u > 0.01f ? ext_u : 0.01f);
            o->data->normal_eps_v = 0.16f / (ext_v > 0.01f ? ext_v : 0.01f);
        }
    }
}

static void buildSea(void) {
    // Almost nothing. The water in that painting is a sheet of dark glass with
    // the barest swell moving under it, and the whole mood depends on it: any
    // chop at all and the reflections break up and the stillness is gone.
    const mfloat_t len[WAVES] = { 96.0f, 52.0f, 26.0f, 12.0f, 5.4f, 2.4f };
    const mfloat_t amp[WAVES] = { 0.760f, 0.445f, 0.215f, 0.104f, 0.0480f, 0.0220f };
    const mfloat_t ang[WAVES] = { 0.16f, -0.10f, 0.52f, -0.78f, 1.10f, -1.42f };
    const mfloat_t stp[WAVES] = { 0.92f, 0.88f, 0.80f, 0.68f, 0.55f, 0.42f };

    for (int i = 0; i < WAVES; i += 1) {
        g_wave[i].dx = sin(ang[i]);
        g_wave[i].dz = cos(ang[i]);
        g_wave[i].len = len[i];
        g_wave[i].amp = amp[i];
        g_wave[i].steep = stp[i];
        g_wave[i].speed = sqrt(9.81f * (mfloat_t)M_PI * 2 / len[i]) * 0.30f;
    }

    const mfloat_t grow = pow(S_FAR / S_NEAR, 1.0f / S_SLABS);

    mfloat_t d = S_NEAR;
    for (int i = 0; i < S_SLABS; i += 1) {
        const mfloat_t d1 = d * grow;

        for (int j = 0; j < S_COLS; j += 1) {
            struct fan_conf *c = &g_fan[g_fan_count++];

            c->d0 = d;
            c->d1 = d1;
            c->c0 = (mfloat_t)j * 2 / S_COLS - 1;
            c->c1 = (mfloat_t)(j + 1) * 2 / S_COLS - 1;

            const mint_t dice = i < 5 ? 320 : (i < 9 ? 190 : 90);

            const mfloat_t ext_v = c->d1 - c->d0;
            const mfloat_t ext_u = (c->c1 - c->c0) * S_HALF * (c->d0 + c->d1) * 0.5f;

            // Two layers, the same surface twice: the column underneath
            // carrying the depth, and the interface a few centimetres above it
            // carrying the sky. Both transparent, both depth sorted, and the
            // seabed is a third surface under both of them.
            // Two layers, the same surface twice: the column underneath
            // carrying the depth, and the interface a few centimetres above it
            // carrying the sky.
            //
            // The column WRITES DEPTH even though it is transparent, and that
            // is not an optimisation -- it is the difference between water and
            // a grey sheet. Looking along a sea at eye level, the line of sight
            // passes through the back of every wave in front of you; with no
            // depth write all of them composite, twenty deep, and the sum of
            // twenty sky reflections is white. Writing depth means the first
            // surface the ray meets is the only one that gets to speak.
            for (int k = 0; k < SEA_LAYERS; k += 1) {
                struct fx_object *o = addObject(g_scene, fanEval, c,
                    k ? KIND_SEA : KIND_COLUMN, NORMAL, 1, 1,
                    shade_rate, dice, (vec3){ 0, k ? 0.05f : 0.0f, 0 },
                    (vec3){ 1, 1, 1 }, NULL);
                o->shader->alpha_test = 0.004f;
                o->shader->depth_write = k ? 0 : 1;

                o->data->normal_eps = 0.16f / (ext_u > 0.01f ? ext_u : 0.01f);
                o->data->normal_eps_v = 0.16f / (ext_v > 0.01f ? ext_v : 0.01f);
            }
        }

        d = d1;
    }
}

// ---- the coral heads that break the surface ----
static void buildCoral(void) {
    int placed = 0;

    for (int i = 0; i < 4000 && placed < CORALS; i += 1) {
        const mfloat_t f = (mfloat_t)i * 1.37f + 3.0f;

        const mfloat_t ang = hash1(f * 1.7f) * (mfloat_t)M_PI * 2;
        const mfloat_t rad = 140.0f + hash1(f * 3.1f) * 112.0f;

        const mfloat_t x = cos(ang) * rad, z = sin(ang) * rad;
        const mfloat_t y = bedHeight(x, z);

        // only where it is shallow enough to be worth seeing
        if (y < -6.0f || y > 0.6f) {
            continue;
        }

        // and never right under the lens: a coral head three metres from the
        // camera is a lump of geometry with no context, and reads as a mistake
        const mfloat_t ex = x - cam_pos[0], ez = z - cam_pos[2];
        if (ex * ex + ez * ez < 4200.0f) {
            continue;
        }

        struct coral_conf *c = &g_coral[placed];

        c->kind = (int)(hash1(f * 5.3f) * 3);
        c->rad = 0.8f + hash1(f * 7.1f) * 2.6f;
        c->height = c->rad * (0.6f + hash1(f * 9.7f) * 1.1f);
        c->seed = hash1(f * 11.3f) * 30.0f;

        struct fx_object *o = addObject(g_scene, coralEval, c, KIND_CORAL, NORMAL, 0, 1,
            shade_rate, 130, (vec3){ x, y - 0.25f, z }, (vec3){ 1, 1, 1 }, NULL);
        o->data->normal_eps = 0.0022f;
        o->data->normal_eps_v = 0.0022f;

        placed += 1;
    }
}

// ---- the citadel ----
static void buildCitadel(void) {
    vec3 stone = { 0.430f, 0.400f, 0.345f };

    // where the towers stand, in plan, on the plateau
    // set back on the rim, behind and around the grove, so they read as the
    // pale chambers cut into the rock rather than as a castle sitting on it
    // Set out round the rim by angle rather than by hand: the tall one on the
    // back wall where the eye ends up after coming in through the gate, and the
    // rest falling away round the ring towards the entrance.
    static const mfloat_t ta[TOWERS] = { 4.355f, 3.75f, 4.95f, 3.30f, 5.40f, 2.85f, 5.90f };
    static const mfloat_t th[TOWERS] = {  34.0f, 21.0f, 23.0f, 17.0f, 18.0f, 14.0f, 13.0f };
    static const mfloat_t tr[TOWERS] = {   5.2f,  4.0f,  4.2f,  3.4f,  3.6f,  3.0f,  2.9f };
    static const mfloat_t tk[TOWERS] = {   0.86f, 0.92f, 0.90f, 0.96f, 0.94f, 1.00f, 0.98f };

    mfloat_t tx[TOWERS], tz[TOWERS];

    for (int i = 0; i < TOWERS; i += 1) {
        const mfloat_t rr = blockRad(ta[i], 58.0f, 0.60f) * tk[i];
        tx[i] = cos(ta[i]) * rr;
        tz[i] = sin(ta[i]) * rr;
    }

    for (int i = 0; i < TOWERS; i += 1) {
        struct tower_conf *c = &g_tower[i];
        const mfloat_t f = (mfloat_t)i * 2.7f + 1.0f;

        c->h = th[i];
        c->rad = tr[i];
        c->roof = (i == 0) ? 0.40f : (0.26f + hash1(f * 3.1f) * 0.10f);
        c->seed = hash1(f * 5.3f);
        c->windows = 3 + (int)(hash1(f * 7.1f) * 3);

        const mfloat_t gy = bedHeight(tx[i], tz[i]) - 1.5f;

        if (i == 0) {
            glm_vec3_copy((vec3){ tx[i], gy + c->h + 5.4f, tz[i] }, g_spire);
        }

        // the shaft
        struct fx_object *o = addObject(g_scene, towerEval, c, KIND_TOWER, NORMAL, 0, 1,
            shade_rate, 340, (vec3){ tx[i], gy, tz[i] }, (vec3){ 1, 1, 1 }, NULL);
        glm_vec3_copy(stone, o->data->albedo);
        o->data->normal_eps = 0.0012f;
        o->data->normal_eps_v = 0.0007f;
        o->data->k0 = 26;
        o->data->k1 = hash1(f * 23.7f);
        o->data->seed = hash1(f * 29.3f) * 20.0f;

        // a pole and a banner off the tallest few
        if (th[i] > 24.0f) {
            const mfloat_t top = gy + c->h;

            struct tube_conf *t = &g_tube[g_tube_count++];
            glm_vec3_copy((vec3){ tx[i], top, tz[i] }, t->a);
            glm_vec3_copy((vec3){ tx[i], top + 5.2f, tz[i] }, t->b);
            t->rad = 0.14f;
            t->sag = 0;

            struct fx_object *po = addObject(g_scene, tubeEval, t, KIND_STONE, NORMAL, 0, 1,
                shade_rate, 70, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
            glm_vec3_copy((vec3){ 0.150f, 0.120f, 0.090f }, po->data->albedo);

            static mfloat_t bseed[TOWERS];
            bseed[i] = hash1(f * 13.9f) * 6.0f;

            struct fx_object *ba = addObject(g_scene, bannerEval, &bseed[i], KIND_BANNER,
                NORMAL, 0, 1, shade_rate, 120,
                (vec3){ tx[i] + 0.1f, top + 4.9f, tz[i] }, (vec3){ 1, 1, 1 },
                (vec3){ 0, hash1(f * 17.3f) * 360.0f, 0 });

            const mfloat_t hue = hash1(f * 19.1f);
            glm_vec3_copy((vec3){ mixf(0.480f, 0.120f, hue), mixf(0.090f, 0.180f, hue),
                                  mixf(0.140f, 0.420f, hue) }, ba->data->albedo);
            glm_vec3_copy((vec3){ 0.780f, 0.680f, 0.320f }, ba->data->emit);
            ba->shader->alpha_test = 0.02f;
        }
    }

    // The curtain wall used to run straight between towers, across the middle
    // of the hollow, and the grove grew up behind it -- which read as a fence
    // with a wood on the far side rather than as a wall holding anything.
    //
    // It follows the contour now: short runs chained round the FRONT lip of the
    // court, where the floor actually drops away, so it is retaining the
    // terrace the cypresses are standing on instead of standing in front of it.
    for (int i = 0; i < WALLS; i += 1) {
        struct wall_conf *c = &g_wall[i];

        const mfloat_t a0 = GATE_A + 0.62f + (mfloat_t)i * 1.30f;
        const mfloat_t a1 = a0 + 1.24f;

        // walk out along each end until the court floor gives way
        mfloat_t ra = 14.0f, rb = 14.0f;
        for (int k = 0; k < 90; k += 1) {
            if (bedHeight(cos(a0) * ra, sin(a0) * ra) > 3.0f) { ra += 0.5f; } else { break; }
        }
        for (int k = 0; k < 90; k += 1) {
            if (bedHeight(cos(a1) * rb, sin(a1) * rb) > 3.0f) { rb += 0.5f; } else { break; }
        }

        const mfloat_t ax = cos(a0) * ra, az = sin(a0) * ra;
        const mfloat_t bx = cos(a1) * rb, bz = sin(a1) * rb;

        glm_vec3_copy((vec3){ ax, bedHeight(ax, az) - 4.5f, az }, c->a);
        glm_vec3_copy((vec3){ bx, bedHeight(bx, bz) - 4.5f, bz }, c->b);

        c->h = 6.2f;
        c->thick = 1.15f;
        c->merlon = 0.75f;
        c->merlons = 26.0f;
        c->seed = hash1((mfloat_t)i * 3.7f);

        struct fx_object *o = addObject(g_scene, wallEval, c, KIND_WALL, NORMAL, 0, 1,
            shade_rate, 320, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
        glm_vec3_copy(stone, o->data->albedo);
        o->data->normal_eps = 0.0008f;
        o->data->normal_eps_v = 0.0016f;
    }

    // A low terrace wall round the grove instead of a hall. The great hall was
    // a box with a box on it standing where the cypresses are supposed to be,
    // and a box is the one shape this scene cannot carry.
    for (int i = 0; i < 9; i += 1) {
        const mfloat_t aa = GATE_A + 0.55f + (mfloat_t)i * 0.63f;
        const mfloat_t rr = 30.0f + 3.0f * sin(aa * 2.3f);

        const mfloat_t px = cos(aa) * rr, pz = sin(aa) * rr;
        const mfloat_t py = bedHeight(px, pz);

        if (py < 2.0f || py > 22.0f) {
            continue;
        }

        addSlab(px, py + 0.85f, pz, 2.6f, 0.85f, 1.0f,
            KIND_STONE, (mfloat_t *)stone, 100);
    }
}

// ---- water off the cliffs, and off the rock that is not attached to anything
static void addFall(mfloat_t x, mfloat_t y, mfloat_t z, mfloat_t drop,
    mfloat_t width, mfloat_t spread, mfloat_t yaw, mfloat_t base_y) {
    struct fall_conf *c = &g_fall[g_fall_count++];

    glm_vec3_copy((vec3){ x, y, z }, c->top);
    c->drop = drop;
    c->width = width;
    c->spread = spread;
    c->seed = hash1((mfloat_t)g_fall_count * 5.3f) * 20.0f;

    struct fx_object *o = addObject(g_scene, fallEval, c, KIND_FALL, NORMAL, 1, 1,
        shade_rate, 300, (vec3){ x, y, z }, (vec3){ 1, 1, 1 }, (vec3){ 0, yaw, 0 });
    o->shader->alpha_test = 0.02f;
    o->data->normal_eps = 0.004f;
    o->data->normal_eps_v = 0.004f;

    // the plume where it lands
    vec3 white = { 0.95f, 0.99f, 1.05f };
    const mfloat_t w2 = width * (1 + spread);

    for (int i = 0; i < 4; i += 1) {
        const mfloat_t t = (mfloat_t)i / 3.0f;

        addMist(g_scene,
            (vec3){ x + (hash1((mfloat_t)i * 3.1f + x) - 0.5f) * w2 * 2.4f,
                    base_y + w2 * (0.5f + t * 1.9f),
                    z + (hash1((mfloat_t)i * 7.1f + z) - 0.5f) * w2 * 1.6f },
            w2 * (1.1f + t * 1.5f), white, 1.9f, 0.30f * (1 - t * 0.55f));
    }
}

static void buildFalls(void) {
    // off the island: pick a few points on the cliff edge and drop water
    static const mfloat_t fa[FALLS] = { 0.55f, 1.85f, 3.05f, 4.35f, 5.55f };

    for (int i = 0; i < FALLS; i += 1) {
        const mfloat_t a = fa[i];

        // walk outwards until the ground drops below the lip
        mfloat_t r = 40.0f, ly = 0, lr = 0;
        for (int k = 0; k < 90; k += 1) {
            const mfloat_t y = bedHeight(cos(a) * r, sin(a) * r);
            if (y < 84.0f) {
                break;
            }
            ly = y; lr = r;
            r += 0.9f;
        }

        if (lr < 1.0f) {
            continue;
        }

        const mfloat_t x = cos(a) * (lr + 1.6f);
        const mfloat_t z = sin(a) * (lr + 1.6f);

        addFall(x, ly - 1.0f, z, ly + 2.0f, 1.7f + hash1(a * 7.0f) * 1.8f, 0.55f,
            -a * 180.0f / (mfloat_t)M_PI + 90.0f, 0.5f);
    }
}

// ---- rock that decided not to fall ----
static void buildIslets(void) {
    // Out on the wings, clear of the island. Anything hanging over the middle
    // fights the one thing the composition is for, which is the gap in the
    // cliffs and the dark of the grove behind it.
    static const mfloat_t ix[ISLETS] = { -148.0f, 150.0f, -206.0f, 214.0f, 96.0f };
    static const mfloat_t iy[ISLETS] = {  100.0f, 126.0f,  146.0f,  96.0f, 168.0f };
    static const mfloat_t iz[ISLETS] = {   16.0f, -86.0f, -118.0f,  30.0f, -158.0f };
    static const mfloat_t ir[ISLETS] = {   18.0f,  15.0f,   23.0f,  12.0f,  17.0f };

    for (int i = 0; i < ISLETS; i += 1) {
        struct islet_conf *c = &g_islet[i];
        const mfloat_t f = (mfloat_t)i * 3.1f + 2.0f;

        c->rad = ir[i];
        c->top = 3.0f + hash1(f * 1.7f) * 3.0f;
        c->spike = ir[i] * (1.6f + hash1(f * 3.1f) * 1.4f);
        c->seed = hash1(f * 5.3f) * 30.0f;

        struct fx_object *o = addObject(g_scene, isletEval, c, KIND_ISLET, NORMAL, 0, 1,
            shade_rate, 300, (vec3){ ix[i], iy[i], iz[i] }, (vec3){ 1, 1, 1 }, NULL);
        o->data->normal_eps = 0.0016f;
        o->data->normal_eps_v = 0.0016f;

        // water off the underside of the two biggest, all the way to the sea
        if (ir[i] > 13.0f) {
            addFall(ix[i] + ir[i] * 0.25f, iy[i] - c->top * 0.2f, iz[i],
                iy[i] + 2.0f, 1.1f + hash1(f * 7.1f) * 0.9f, 1.6f,
                hash1(f * 11.3f) * 360.0f, 0.5f);
        }

        // a ruin or a standing stone on top of a couple of them
        if (hash1(f * 13.9f) < 0.6f) {
            const vec3 grey = { 0.520f, 0.480f, 0.410f };
            const mfloat_t sy = iy[i] + c->top;

            addSlab(ix[i] + (hash1(f * 17.3f) - 0.5f) * ir[i],
                sy + 2.4f,
                iz[i] + (hash1(f * 19.1f) - 0.5f) * ir[i],
                0.9f, 2.6f, 0.9f, KIND_STONE, (mfloat_t *)grey, 90);
        }
    }
}

// ---- the arch, standing in the water off the rock ----
static void buildArch(void) {
    g_arch.span = 26.0f;
    g_arch.rise = 30.0f;
    g_arch.thick = 3.4f;
    g_arch.seed = 4.0f;

    struct fx_object *o = addObject(g_scene, archEval, &g_arch, KIND_ARCH, NORMAL, 0, 1,
        shade_rate, 340, (vec3){ 128.0f, -3.0f, 172.0f }, (vec3){ 1, 1, 1 },
        (vec3){ 0, -28.0f, 0 });
    o->data->normal_eps = 0.0016f;
    o->data->normal_eps_v = 0.0016f;
}

// ---- trees on the plateau ----
static void buildTrees(void) {
    int placed = 0;

    for (int i = 0; i < 40000 && placed < TREES; i += 1) {
        const mfloat_t f = (mfloat_t)i * 1.61f + 5.0f;

        const mfloat_t a = hash1(f * 1.7f) * (mfloat_t)M_PI * 2;
        const mfloat_t r = 3.0f + hash1(f * 3.1f) * 48.0f;

        const mfloat_t x = cos(a) * r, z = sin(a) * r;
        const mfloat_t y = bedHeight(x, z);

        // the grove stands on the floor of the hollow and climbs a little way
        // up the inner ramp, but never onto the rim
        if (y < 2.5f || y > 29.0f) {
            continue;
        }

        // and never on a slope: cypresses grow where there is soil, and soil
        // does not sit on a cliff. Sampling the ground either side is enough --
        // the same function the terrain is made of, asked a second question.
        const mfloat_t gx = (bedHeight(x + 1.4f, z) - bedHeight(x - 1.4f, z)) / 2.8f;
        const mfloat_t gz = (bedHeight(x, z + 1.4f) - bedHeight(x, z - 1.4f)) / 2.8f;

        if (sqrt(gx * gx + gz * gz) > 1.05f) {
            continue;
        }

        struct tree_conf *c = &g_tree[placed];

        // tall and narrow, and the ones deeper in are taller
        const mfloat_t deep = 1 - clamp01(r / 46.0f);
        c->h = 14.0f + hash1(f * 5.3f) * 12.0f + deep * 12.0f;
        c->rad = c->h * (0.085f + hash1(f * 7.1f) * 0.035f);
        c->lean = (hash1(f * 9.7f) - 0.5f) * c->h * 0.055f;
        c->seed = hash1(f * 11.3f) * 30.0f;

        struct fx_object *o = addObject(g_scene, treeEval, c, KIND_TREE, NORMAL, 0, 1,
            shade_rate, 150, (vec3){ x, y - 0.4f, z }, (vec3){ 1, 1, 1 }, NULL);
        o->shader->alpha_test = 0.02f;
        o->data->normal_eps = 0.0035f;
        o->data->normal_eps_v = 0.0035f;

        placed += 1;
    }
}

// ---- the light on the headland ----
static void buildLighthouse(void) {
    vec3 warm = { 4.20f, 3.40f, 2.10f };

    // out on the headland that flanks the gate, where the sea can see it
    const mfloat_t la = GATE_A - 0.78f;

    // Find the crest of the headland first, then step out along the radius
    // until the ground has fallen away from it, and stand on that shoulder --
    // seaward of the grove, with nothing behind it but weather.
    //
    // The obvious version of this walks outward until the ground drops below a
    // fraction of the highest point SO FAR, and that fails silently: the rim by
    // the gate is only about ten metres, the test never fires, and the loop
    // runs off the end and puts the light a hundred and sixty metres out and
    // six metres under water. Two passes, and no threshold that can be missed.
    mfloat_t crest = -1e9f, crestr = 40.0f;

    for (mfloat_t rr = 22.0f; rr < 118.0f; rr += 0.5f) {
        const mfloat_t g = bedHeight(cos(la) * rr, sin(la) * rr);
        if (g > crest) {
            crest = g;
            crestr = rr;
        }
    }

    mfloat_t bestr = crestr;
    while (bestr < crestr + 34.0f
        && bedHeight(cos(la) * bestr, sin(la) * bestr) > crest * 0.70f) {
        bestr += 0.5f;
    }
    bestr -= 1.5f;

    const mfloat_t x = cos(la) * bestr;
    const mfloat_t z = sin(la) * bestr;
    const mfloat_t y = bedHeight(x, z) - 1.2f;

    g_light.h = 30.0f;
    g_light.rad = 3.6f;

    struct fx_object *o = addObject(g_scene, lighthouseEval, &g_light, KIND_LIGHTHOUSE,
        NORMAL, 0, 1, shade_rate, 420, (vec3){ x, y, z }, (vec3){ 1, 1, 1 }, NULL);
    o->data->normal_eps = 0.0010f;
    o->data->normal_eps_v = 0.0006f;
    o->data->k0 = 6.4f;
    o->data->seed = 11.0f;

    glm_vec3_copy((vec3){ x, y + g_light.h * 0.84f, z }, g_lamp_pos);

    // the lamp itself, and the halo the weather puts round it
    addMist(g_scene, g_lamp_pos, 2.4f, warm, 1.9f, 0.85f);
    addMist(g_scene, g_lamp_pos, 8.0f, warm, 2.4f, 0.22f);
    addMist(g_scene, g_lamp_pos, 20.0f, warm, 2.8f, 0.08f);

    // and the two beams, turning
    g_lamp_node = ry_newSceneNode();
    ry_addSceneNode(g_scene, g_lamp_node);

    for (int i = 0; i < 2; i += 1) {
        struct beam_conf *b = &g_beam[i];

        b->len = 320.0f;
        b->near_r = 1.5f;
        b->far_r = 26.0f;
        b->seed = 3.0f + (mfloat_t)i * 9.0f;

        struct fx_object *bo = addObject(g_lamp_node, beamEval, b, KIND_BEAM,
            ADDITIVE, 1, 0.115f, shade_rate * 2.0f, 90,
            (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 },
            (vec3){ 0, i ? 180.0f : 0.0f, 0 });
        bo->shader->alpha_test = 0.002f;
        bo->data->seed = b->seed;
    }
}

// ---- the storm ----
static void buildBolts(void) {
    vec3 hot = { 3.4f, 3.6f, 4.6f };

    // Three strokes: one far out over the sea with its branches, one leaning the
    // other way behind the island, and one that comes down on the spire itself
    // -- which is the whole reason for putting a tower on the back wall.
    mfloat_t bx[BOLTS] = { -430.0f, -462.0f, 0 };
    mfloat_t by[BOLTS] = {  620.0f,  405.0f, 0 };
    mfloat_t bz[BOLTS] = { -880.0f, -898.0f, 0 };
    mfloat_t fx[BOLTS] = { -455.0f, -516.0f, 0 };
    mfloat_t fy[BOLTS] = {   30.0f,  225.0f, 0 };
    mfloat_t fz[BOLTS] = { -900.0f, -948.0f, 0 };
    mfloat_t br[BOLTS] = {    2.6f,    1.3f, 0.9f };

    // the strike on the spire: it starts in the cloud almost overhead and
    // finishes exactly on the finial
    bx[2] = g_spire[0] - 26.0f;
    by[2] = 430.0f;
    bz[2] = g_spire[2] - 54.0f;
    fx[2] = g_spire[0];
    fy[2] = g_spire[1];
    fz[2] = g_spire[2];

    for (int i = 0; i < BOLTS; i += 1) {
        struct bolt_conf *c = &g_bolt[i];

        glm_vec3_copy((vec3){ bx[i], by[i], bz[i] }, c->top);
        glm_vec3_copy((vec3){ fx[i], fy[i], fz[i] }, c->foot);
        c->rad = br[i];
        c->jag = (i == 2) ? 4.5f : (24.0f - (mfloat_t)i * 6.0f);
        c->seed = 3.0f + (mfloat_t)i * 7.0f;

        struct fx_object *o = addObject(g_scene, boltEval, c, KIND_BOLT,
            ADDITIVE, 1, 1, shade_rate, 300, (vec3){ 0, 0, 0 },
            (vec3){ 1, 1, 1 }, NULL);
        o->shader->alpha_test = 0.004f;

        // the air round the channel, which is most of what you see of it
        const mfloat_t halo = (i == 2) ? 7.0f : 30.0f;

        for (int k = 0; k < 5; k += 1) {
            const mfloat_t t = (mfloat_t)k / 4.0f;

            addMist(g_scene,
                (vec3){ mixf(bx[i], fx[i], t), mixf(by[i], fy[i], t), mixf(bz[i], fz[i], t) },
                halo * (1 - t * 0.35f), hot, 2.0f, i == 2 ? 0.20f : 0.09f);
        }

        // and where it lands on the spire, a burst
        if (i == 2) {
            addMist(g_scene, (vec3){ fx[i], fy[i], fz[i] }, 5.5f, hot, 1.7f, 0.55f);
            addMist(g_scene, (vec3){ fx[i], fy[i], fz[i] }, 14.0f, hot, 2.3f, 0.22f);
        }
    }

    // the direction the flash is coming from, for everything the light touches
    vec3 d = { fx[0] - 40.0f, fy[0] + 300.0f, fz[0] + 40.0f };
    glm_vec3_normalize(d);
    glm_vec3_copy(d, g_bolt_dir);
}

// ---- the chambers cut into the rock ----
static void buildCaves(void) {
    // The great chamber is cut into the FAR wall of the hollow, so the line of
    // sight goes in through the water gate and lands on it -- which is the
    // whole composition. The rest stand in the side walls looking inwards.
    //
    // Each is pushed back into the rock until its mouth is flush with the face,
    // which is what a recess is; putting them out in front of the cliff turns
    // them into boxes standing in the sea.
    static const mfloat_t ca[CAVES] = { 4.355f, 3.55f, 5.15f, 3.20f, 5.55f, 4.355f };
    static const mfloat_t cw[CAVES] = {   6.0f,  2.4f,  2.2f,  1.9f,  2.0f,   2.8f };
    static const mfloat_t ch[CAVES] = {  10.5f,  4.2f,  3.8f,  3.2f,  3.4f,   4.8f };
    static const mfloat_t cy[CAVES] = {   1.0f,  7.0f,  6.0f, 12.0f, 10.0f,  18.0f };

    for (int i = 0; i < CAVES; i += 1) {
        struct cave_conf *c = &g_cave[i];

        c->wide = cw[i];
        c->high = ch[i];
        c->deep = cw[i] * 3.2f;
        c->seed = hash1((mfloat_t)i * 5.3f) * 20.0f;

        // walk in from the middle of the hollow until the rock closes over the
        // height this chamber wants, and put the mouth there
        mfloat_t rr = 8.0f;
        for (int k = 0; k < 160; k += 1) {
            const mfloat_t g = bedHeight(cos(ca[i]) * rr, sin(ca[i]) * rr);
            if (g > cy[i] + ch[i] * 1.25f) {
                break;
            }
            rr += 0.45f;
        }

        const mfloat_t x = cos(ca[i]) * rr;
        const mfloat_t z = sin(ca[i]) * rr;

        // the mouth looks back down the radius, into the hollow
        const mfloat_t yaw = -ca[i] * 180.0f / (mfloat_t)M_PI - 90.0f;

        struct fx_object *o = addObject(g_scene, caveEval, c, KIND_CAVE, NORMAL, 0, 1,
            shade_rate, 260, (vec3){ x, cy[i], z }, (vec3){ 1, 1, 1 },
            (vec3){ 0, yaw, 0 });
        o->data->normal_eps = 0.0025f;
        o->data->normal_eps_v = 0.0025f;
    }
}

// ---- what else is in the air ----
static void buildDragons(void) {
    static const mfloat_t dr[DRAGONS] = { 78.0f, 118.0f, 64.0f };
    static const mfloat_t dy[DRAGONS] = { 124.0f, 78.0f, 152.0f };
    static const mfloat_t dl[DRAGONS] = { 15.0f, 11.0f, 9.0f };

    for (int i = 0; i < DRAGONS; i += 1) {
        const mfloat_t f = (mfloat_t)i * 4.3f + 2.0f;

        struct dragon_conf *c = &g_dragon[i];
        c->len = dl[i];
        c->girth = dl[i] * 0.085f;
        c->seed = hash1(f * 1.7f) * 20.0f;

        struct mover *m = &g_wyrm[i];

        m->node = ry_newSceneNode();
        ry_addSceneNode(g_scene, m->node);

        m->radius = dr[i];
        m->height = dy[i];
        m->speed = (i & 1) ? -0.085f : 0.070f;
        m->phase = hash1(f * 3.1f) * 6.283f;
        glm_vec3_copy((vec3){ 0, 0, 0 }, m->p0);

        struct fx_object *b = addObject(m->node, dragonEval, c, KIND_DRAGON, NORMAL, 0, 1,
            shade_rate, 380, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
        b->data->normal_eps = 0.0016f;
        b->data->normal_eps_v = 0.0009f;

        // the wings, one either side, off the shoulder
        for (int k = 0; k < 2; k += 1) {
            struct membrane_conf *w = &g_memb[i * 2 + k];

            w->span = dl[i] * 0.80f;
            w->chord = dl[i] * 0.46f;
            w->seed = c->seed + (mfloat_t)k * 0.2f;
            w->side = k ? 1.0f : -1.0f;

            // the left wing is the right one mirrored, which is a negative
            // scale on x and nothing else
            struct fx_object *o = addObject(m->node, membraneEval, w, KIND_MEMBRANE,
                NORMAL, 0, 1, shade_rate, 260,
                (vec3){ -c->len * 0.02f, c->girth * 0.75f,
                        k ? c->girth * 0.5f : -c->girth * 0.5f },
                (vec3){ 1, 1, 1 }, NULL);
            o->shader->alpha_test = 0.02f;
            o->data->normal_eps = 0.0035f;
            o->data->normal_eps_v = 0.0035f;
        }
    }
}

// Sprites: motes of light that hang about the water and the green places. They
// are the cheapest thing in the frame and they do more for it than anything
// else -- a few hundred additive discs, layered through the A-buffer, drifting
// over the shutter so each one draws itself as a short streak.
static void buildSprites(void) {
    vec3 gold = { 3.40f, 2.30f, 0.85f };
    vec3 teal = { 0.70f, 2.60f, 2.90f };
    vec3 rose = { 3.10f, 1.10f, 2.20f };

    int guard = 0;

    while (g_sprite_count < SPRITES && guard < 30000) {
        const mfloat_t f = (mfloat_t)guard * 1.37f + 3.0f;
        guard += 1;

        // three haunts: the waterfall plumes, the trees on the plateau, and
        // drifting up off the reef
        const mfloat_t pick = hash1(f * 1.7f);
        mfloat_t x, y, z, rad, bright;
        mfloat_t *col;

        if (pick < 0.42f && g_fall_count > 0) {
            const int wi = (int)(hash1(f * 3.1f) * g_fall_count);
            struct fall_conf *fc = &g_fall[wi < g_fall_count ? wi : 0];

            x = fc->top[0] + (hash1(f * 5.3f) - 0.5f) * 22.0f;
            z = fc->top[2] + (hash1(f * 7.1f) - 0.5f) * 22.0f;
            y = fc->top[1] - hash1(f * 9.7f) * fc->drop * 0.9f;
            rad = 0.16f + hash1(f * 11.3f) * 0.30f;
            bright = 0.55f + hash1(f * 13.9f) * 0.45f;
            col = teal;
        } else if (pick < 0.78f) {
            const mfloat_t a = hash1(f * 17.3f) * (mfloat_t)M_PI * 2;
            const mfloat_t r = 16.0f + hash1(f * 19.1f) * 70.0f;

            x = cos(a) * r;
            z = sin(a) * r;

            const mfloat_t g = bedHeight(x, z);
            if (g < 30.0f) {
                continue;
            }

            y = g + 1.0f + hash1(f * 23.7f) * 14.0f;
            rad = 0.14f + hash1(f * 29.3f) * 0.26f;
            bright = 0.50f + hash1(f * 31.1f) * 0.50f;
            col = (hash1(f * 37.7f) < 0.55f) ? gold : rose;
        } else {
            const mfloat_t a = hash1(f * 41.3f) * (mfloat_t)M_PI * 2;
            const mfloat_t r = 130.0f + hash1(f * 43.9f) * 130.0f;

            x = cos(a) * r;
            z = sin(a) * r;

            const mfloat_t g = bedHeight(x, z);
            if (g > 0.5f || g < -8.0f) {
                continue;
            }

            y = 0.6f + hash1(f * 47.1f) * 5.0f;
            rad = 0.12f + hash1(f * 53.3f) * 0.22f;
            bright = 0.35f + hash1(f * 59.7f) * 0.40f;
            col = teal;
        }

        struct sprite *sp = &g_sprite[g_sprite_count++];

        glm_vec3_copy((vec3){ x, y, z }, sp->p0);
        sp->rad = rad;
        sp->drift = 0.7f + hash1(f * 61.1f) * 1.5f;
        sp->phase = hash1(f * 67.3f) * 6.283f;

        sp->node = ry_newSceneNode();
        ry_addSceneNode(g_scene, sp->node);

        struct fx_object *o = addObject(sp->node, billboardEval, NULL, KIND_SPRITE,
            ADDITIVE, 1, bright, 1.0f, 20, (vec3){ 0, 0, 0 },
            (vec3){ rad, rad, rad }, NULL);
        glm_vec3_copy(col, o->data->emit);
        o->grid->step_u = 1.0f / 7.0f;
        o->grid->step_v = 1.0f / 7.0f;
        o->shader->shading = SMOOTH;
        o->shader->alpha_test = 0.003f;
    }
}

// ---- the flock ----
static void buildBirds(void) {
    for (int i = 0; i < BIRDS; i += 1) {
        struct bird_conf *c = &g_bird[i];
        const mfloat_t f = (mfloat_t)i * 1.93f + 7.0f;

        const int big = (i < 3);

        c->span = big ? (3.6f + hash1(f * 1.7f) * 1.6f) : (0.55f + hash1(f * 1.7f) * 0.35f);
        c->chord = c->span * 0.34f;
        c->body = c->span * 0.11f;
        c->seed = hash1(f * 3.1f) * 30.0f;

        struct mover *m = &g_flock[i];

        m->node = ry_newSceneNode();
        ry_addSceneNode(g_scene, m->node);

        m->radius = big ? (54.0f + hash1(f * 5.3f) * 44.0f)
                        : (34.0f + hash1(f * 5.3f) * 96.0f);
        m->height = big ? (86.0f + hash1(f * 7.1f) * 46.0f)
                        : (30.0f + hash1(f * 7.1f) * 70.0f);
        m->speed = (big ? 0.09f : 0.16f) * (hash1(f * 9.7f) < 0.5f ? -1.0f : 1.0f);
        m->phase = hash1(f * 11.3f) * 6.283f;

        glm_vec3_copy((vec3){ (hash1(f * 13.9f) - 0.5f) * 40.0f, 0,
                              (hash1(f * 17.3f) - 0.5f) * 40.0f }, m->p0);

        struct fx_object *o = addObject(m->node, birdEval, c, KIND_BIRD, NORMAL, 0, 1,
            shade_rate, 90, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
        o->data->normal_eps = 0.0035f;
        o->data->normal_eps_v = 0.0035f;
    }
}

static void buildScene(void) {
    g_scene = ry_newSceneNode();

    buildGround();
    buildCoral();
    buildCitadel();
    buildTrees();
    buildIslets();
    buildCaves();
    buildLighthouse();
    buildArch();
    buildFalls();
    buildSea();          // last, so the transparent surface is added after the
                         // things it is going to be seen over
    buildBirds();
    buildDragons();
    buildBolts();      // after the citadel: one of them is aimed at the spire
    buildSprites();
}

static void updateScene(mfloat_t t) {
    g_t = t;

    // The flash across the shutter: a hard rise and a long decay, with a second
    // stroke behind it. Because it is time varying and the accumulation walks
    // the shutter, what lands in the picture is the AVERAGE of the flash --
    // which is what a photograph of lightning actually is.
    {
        const mfloat_t u = t / SHUTTER;
        const mfloat_t s1 = exp(-clamp01(u - 0.10f) * 7.0f) * smooth01(u * 60.0f);
        const mfloat_t s2 = exp(-clamp01(u - 0.46f) * 9.0f) * smooth01((u - 0.44f) * 60.0f);

        g_flash = clamp01(s1 * 1.00f + s2 * 0.62f);
    }

    for (int i = 0; i < BIRDS; i += 1) {
        struct mover *m = &g_flock[i];

        const mfloat_t a = m->phase + t * m->speed * 6.0f;
        const mfloat_t x = m->p0[0] + cos(a) * m->radius;
        const mfloat_t z = m->p0[2] + sin(a) * m->radius;
        const mfloat_t y = m->height + sin(a * 2.3f + m->phase) * 5.0f;

        glm_mat4_identity(m->node->transform);
        glm_translate(m->node->transform, (vec3){ x, y, z });

        // face the way it is going, and bank into the turn
        glm_rotate_y(m->node->transform, -a + (mfloat_t)M_PI * 0.5f, m->node->transform);
        glm_rotate_z(m->node->transform, m->speed > 0 ? 0.34f : -0.34f, m->node->transform);
    }

    // the light turning on the headland
    {
        glm_mat4_identity(g_lamp_node->transform);
        glm_translate(g_lamp_node->transform, g_lamp_pos);
        glm_rotate_y(g_lamp_node->transform, 1.05f + t * 1.15f, g_lamp_node->transform);
    }

    // the dragons, wheeling round the rock
    for (int i = 0; i < DRAGONS; i += 1) {
        struct mover *m = &g_wyrm[i];

        const mfloat_t a = m->phase + t * m->speed * 6.0f;
        const mfloat_t x = cos(a) * m->radius;
        const mfloat_t z = sin(a) * m->radius;
        const mfloat_t y = m->height + sin(a * 1.7f + m->phase) * 9.0f;

        glm_mat4_identity(m->node->transform);
        glm_translate(m->node->transform, (vec3){ x, y, z });
        glm_rotate_y(m->node->transform, -a + (mfloat_t)M_PI * 0.5f, m->node->transform);
        glm_rotate_z(m->node->transform, m->speed > 0 ? -0.30f : 0.30f, m->node->transform);
    }

    // and the motes, which drift up and wander as they go
    for (int i = 0; i < g_sprite_count; i += 1) {
        struct sprite *sp = &g_sprite[i];

        const mfloat_t w = sp->phase + t * 2.2f;

        glm_mat4_identity(sp->node->transform);
        glm_translate(sp->node->transform,
            (vec3){ sp->p0[0] + sin(w) * 0.9f,
                    sp->p0[1] + t * sp->drift,
                    sp->p0[2] + cos(w * 0.8f) * 0.9f });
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

    printf("ORISON  %dx%d  ss %d (%dx%d)  passes %d  shading rate %.2fpx\n",
        out_w, out_h, ss, rw, rh, passes, shade_rate);

    enum RY_RENDERER_OPTIONS options = RY_ENABLE_RENDER_BUFFER | RY_ENABLE_DEPTH_BUFFER | RY_ENABLE_RASTERIZER_BUFFER;
    struct ryRenderer *renderer = ry_newRenderer(rw, rh, options);

    struct ryCamera *camera = ry_newCamera(CAM_FOV, (mfloat_t)rw / (mfloat_t)rh, 0.25f, 12000.0f);

    // the sea fan radiates from the camera along the way it is looking
    {
        vec3 fwd;
        glm_vec3_sub(cam_look, cam_pos, fwd);
        fwd[1] = 0;
        glm_vec3_normalize(fwd);
        glm_vec3_copy(fwd, g_fan_fwd);

        glm_vec3_cross(fwd, (vec3){ 0, 1, 0 }, g_fan_side);
        glm_vec3_normalize(g_fan_side);
    }

    buildScene();

    printf("  %d objects (%d coral, %d trees, %d birds, %d dragons, %d sprites)\n",
        g_item_count, CORALS, TREES, BIRDS, DRAGONS, g_sprite_count);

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
