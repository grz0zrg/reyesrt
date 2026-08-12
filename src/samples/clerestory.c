/**
 * CLERESTORY : an offline render. A nave, roofless in places, standing in water.
 *
 * Nobody has been in here for a long time. The river gets in every winter and
 * this is a while after it has gone down, so the paving is still wet and there
 * is water standing in the hollows of it -- in the channel worn down the middle
 * of the nave, along the slab joints, and in one real pool under the place
 * where three bays of the high vault came down. Everything that can grow on wet
 * stone is growing on wet stone. It is mid morning, and the only way the sun
 * can get into this building is through the windows.
 *
 * That last clause is the whole sample.
 *
 * ONE FUNCTION IS THE GLASS, THE SHADOW AND THE BEAM. traceryMask() says, for a
 * place on a window, whether that place is glass or stone bar. It gets asked
 * three separate questions and cannot give three inconsistent answers:
 *
 *   - the window object DISPLACES by it, so the mullions and the cusping stand
 *     proud of the glass as real geometry rather than as a pattern printed on a
 *     slab, and the whole window is one grid;
 *   - every shading point in the building runs a ray back to the sun, finds
 *     which window it would leave through, and asks the same function whether
 *     it gets out -- so the patches of light on the water are the shape of the
 *     tracery that made them, tinted by the pane they came through;
 *   - and the shafts hanging in the air are stacks of additive slices that ask
 *     the same question at their own position, which means the beam carries the
 *     tracery inside it, and where one of them crosses the arcade a pier cuts a
 *     real volumetric shadow through it. Nothing was told to do either. Both
 *     fall out of the beam and the floor being asked one function.
 *
 * THE POINTED ARCH IS ALSO ONE FUNCTION. archY() is a two-centred arch,
 * normalised; archS() is its inverse. Between them they are the arcade, every
 * window head, the blind arcading of the triforium, the wall ribs, both
 * diagonals of every vault cell and the cut of the tracery. A quadripartite
 * vault is just the HIGHER of two of these crossed at right angles: that one
 * max() makes the webs honest doubly-curved surfaces, puts the creases on the
 * diagonals, and hands you the transverse arch and the wall rib for nothing as
 * the cell's own edges -- so every rib sits exactly in its crease rather than
 * near it, and there is no seam anywhere in the vault to hide.
 *
 * THE STONE REMEMBERS THE WATER. There is one deposit term every solid calls.
 * How far above the winter line a surface is decides whether it is black with
 * algae, bearded with moss, or merely damp; how flat it is decides whether
 * anything settles at all; and that line is a single global, set well above
 * where the water is standing today, so every pier in the building carries the
 * same black band at the same height and you can read how deep it gets in
 * February off any one of them.
 *
 * The water is a mirror with a small renderer behind it. The reflected ray is
 * walked through the same planes and the same windows the sunlight was, plus
 * the arcade as twenty cylinders, so the nave hangs upside down in it --
 * windows where the windows are, sky where the vault is gone, and a dark flare
 * at the foot of every pier where it goes in.
 *
 * A WORD ON HOW MUCH WATER. The obvious version of this scene is a deep, level
 * flood, and it cannot be made to work from an eye a foot and a half above it:
 * every visible square inch is then inside nine degrees of grazing, which by
 * Fresnel is a mirror, so nothing shows through anywhere and the bottom of the
 * frame becomes one plane of uniform reflection cutting the building off at a
 * constant height. It reads as a slab of slate laid in the nave and no amount
 * of ripple, tint or extinction touches it, because the problem is not optical:
 * a deep flood hides the floor, and the floor -- the joints, the plinths, the
 * caustics, the perspective of the paving running away from you -- is where all
 * the depth in this picture was. Hence a hand's breadth of it, in the hollows.
 *
 * Usage : clerestory [--preview] [--passes N] [--width N] [-o out.png]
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
static const char *out_path = "clerestory.png";

// ---- camera ----
#define CAM_FOV 47.0f
#define APERTURE 0.052f
#define SHUTTER 0.085f

static vec3 cam_pos = { 2.15f, 1.74f, 13.2f };
static vec3 cam_look = { -1.20f, 9.50f, -47.0f };

// ---- the church, in metres ----
//   |x| < NAVE_X          the nave, between the two arcades
//   NAVE_X .. AISLE_X     an aisle, behind the arcade, on each side
//   the camera stands in the west bay, in the water, looking east
#define BAYS 9
#define BAY_Z 7.0f
#define PIER0_Z 10.0f
#define ZEAST (-60.5f)
#define ZWEST 17.0f

#define NAVE_X 4.70f
#define AISLE_X 9.90f

#define WATER_Y 0.0f

// THE RIVER GETS IN EVERY WINTER AND THIS IS AFTER IT HAS GONE DOWN. The bed
// sits within a hand's breadth of the waterline over the whole nave, so what is
// left is standing in the hollows -- in the worn channel down the middle, along
// the slab joints, in the broken bays, and in one real pool under the hole in
// the vault where the weather comes straight in.
//
// This is the third arrangement tried and the reason for it is worth keeping.
// A deep, level flood is the obvious way to do it and it cannot be made to
// work from an eye eighteen inches above it: every visible square inch of it is
// inside nine degrees of grazing, which by Fresnel is a mirror, so nothing
// shows through anywhere and the bottom of the frame becomes one plane of
// uniform reflection cutting the building off at a constant height. That reads
// as a slab of slate laid in the nave no matter what it is shaded with -- and
// the fix is not optical. It is that there must be FLOOR, everywhere, with
// water in it. The paving, the joints, the pier plinths and the caustics are
// the whole depth of the picture; the water's job is to be bright in the
// hollows and to hold the arcade upside down in the middle of it.
#define FLOOR_Y (-0.050f)

// the long fall of the bed towards the east end
#define SHORE_Z (-42.0f)
#define SHORE_RUN 56.0f
#define SHORE_RISE 0.115f

// and the one place it is genuinely deep, under the broken vault
#define POOL_Z (-28.0f)

#define PIER_R 0.78f
#define CAP_Y 8.10f
#define ARCADE_RISE 3.65f
#define ARCADE_EXCESS 0.30f

#define TRIF_Y0 12.20f
#define TRIF_Y1 14.70f
#define CLER_Y0 15.90f
#define CLER_Y1 22.30f

#define SPRING_Y 15.10f
#define VAULT_RISE 10.20f
#define VAULT_EXCESS 0.34f
#define VAULT_TOP (SPRING_Y + VAULT_RISE)

#define AISLE_TOP 13.60f
#define AISLE_SPRING 6.30f
#define AISLE_RISE 3.55f

// the bays whose high vault is lying in the water rather than over it
#define FALLEN_A 4
#define FALLEN_B 6

// ---- the sun ----
// Mid morning and well up, which is not a choice: a nave is a slot nine metres
// wide and twenty-five deep, and anything lower than about forty-five degrees
// puts every beam onto the opposite wall instead of onto the floor. Swung a
// little south of the axis so the south clerestory is the side that is lit.
#define SUN_X 0.2000f
#define SUN_Y 0.7750f
#define SUN_Z (-0.6000f)

#define SUN_R 1.00f
#define SUN_G 0.815f
#define SUN_B 0.570f
#define SUN_I 4.70f

// how high it gets in a wet winter, which is where the black band on every
// pier is; nothing to do with where the water is standing today
#define TIDE 0.78f          // how far above the flood the algae reaches
#define HAZE_DIST 240.0f
#define GRAIN_FADE 22.0f

#define MOTES 2100
#define GLINTS 96
#define OCCLUDERS 190
#define BLOCKERS 40
#define BIRDS 7
#define DRIPS 42

static mfloat_t g_t = 0;
static vec3 g_cam_right = { 1, 0, 0 };
static vec3 g_cam_up = { 0, 1, 0 };
static vec3 g_cam_fwd = { 0, 0, -1 };
static vec3 g_eye = { 0, 0, 0 };

// the sun direction, and two vectors across it that the shaft slices stand in
static vec3 g_sun = { SUN_X, SUN_Y, SUN_Z };
static vec3 g_beam = { -SUN_X, -SUN_Y, -SUN_Z };
static vec3 g_beam_u = { 1, 0, 0 };
static vec3 g_beam_v = { 0, 1, 0 };

enum { KIND_WATER = 0, KIND_FLOOR, KIND_STONE, KIND_PIER, KIND_WEB, KIND_RIB,
       KIND_WINDOW, KIND_RUBBLE, KIND_IVY, KIND_FROND, KIND_WEED, KIND_BARK,
       KIND_LEAF, KIND_SHAFT, KIND_MOTE, KIND_GLOW, KIND_BIRD, KIND_DRIP,
       KIND_EFFIGY, KIND_TIMBER };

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
    mfloat_t k0, k1, k2;
};

struct fx_object {
    struct ryObject *obj;
    struct ryGrid *grid;
    struct ryShader *shader;
    struct fx_data *data;
    struct rySceneNode *node;
};

#define FX_MAX_OBJECTS 9000

// ---- the pieces the building is made of ----

// a flat sheet of water or paving, in world coordinates
struct patch_conf {
    mfloat_t x0, x1, z0, z1;
};

struct box_conf {
    mfloat_t w, h, d;
    mfloat_t e1, e2;
};

// a length of something round swept along a straight line, with sag
struct tube_conf {
    vec3 a, b;
    mfloat_t rad, sag;
};

// A pointed arch with a moulding swept round it. This one struct is the arcade,
// every window head, the blind arcading of the triforium, both diagonals and
// both transverse ribs of every vault cell, and the wall ribs.
struct arch_conf {
    vec3 a, b;                   // the two springing points
    mfloat_t rise;
    mfloat_t excess;
    mfloat_t rad;                // half-width of the moulding
    mfloat_t roll;               // 0 a plain roll, 1 a heavily moulded order
    mfloat_t t0, t1;             // the part of it that is still standing
    mfloat_t seed;
};

// a compound pier: a drum with a cluster of shafts round it, a moulded base and
// a foliate capital, all out of one radius profile
struct pier_conf {
    mfloat_t h;                  // to the top of the abacus
    mfloat_t rad;
    mfloat_t shafts;
    mfloat_t seed;
    mfloat_t lean;
};

// a cell of the high vault: two crossed barrels, the lower of the two
struct web_conf {
    mfloat_t x0, x1;             // across
    mfloat_t z0, z1;             // along
    mfloat_t spring, rise, excess;
    mfloat_t seed;
};

// a wall, which is one function used twice: it displaces the geometry and it
// tells the shader what it just displaced
struct wall_conf {
    int plane;                   // which face of the building
    mfloat_t a0, a1;             // along the wall
    mfloat_t y0, y1;             // and up it
    mfloat_t seed;
    int spandrel;                // 1 = the bottom edge follows the arcade arch
    int bay;
};

// a window: the opening, the bars in it, and what colour the glass is
struct win_conf {
    mfloat_t wide, high;
    mfloat_t sill_v;             // where the head springs, as a fraction of high
    mfloat_t excess;
    int lights;                  // vertical lights
    int foil;                    // 1 = a big traceried circle in the head
    mfloat_t bar;                // half-width of a bar, in metres
    mfloat_t quarry;             // the leaded panes, in metres
    mfloat_t depth;              // how far the bars stand proud of the glass
    mfloat_t sink;               // how far back in the reveal the glass sits
    mfloat_t intact;             // how much of it still has glass in it
    mfloat_t seed;
};

// where a window is, so the sunlight can find it from the other side
struct window {
    int plane;
    mfloat_t a0, a1;             // z for the side walls, x for the east wall
    mfloat_t y0, y1;
    struct win_conf c;
    vec3 emit;
};

struct glint {
    vec3 pos;
    vec3 color;
    mfloat_t power;
};

struct mote {
    struct rySceneNode *node;
    vec3 p0;
    mfloat_t fall, drift, phase;
};

struct occluder {
    vec3 pos;
    mfloat_t rad, weight;
};

struct blocker {
    vec3 lo, hi;
};

struct figure_conf {
    mfloat_t h, girth, bulk, seed;
};

// crossed cards with the plants cut out of them by the shader
struct card_conf {
    mfloat_t w, h, bend;
    mfloat_t blades;
    mfloat_t blade_w;
    mfloat_t seed;
    int kind;
};

struct trunk_conf {
    mfloat_t h, r0, r1;
    mfloat_t lean_x, lean_z;
    mfloat_t seed;
};

struct bird_conf {
    mfloat_t len, span, seed;
};

struct bird {
    struct rySceneNode *node;
    struct rySceneNode *wing[2];
    vec3 p0, dir;
    mfloat_t v, flap, phase, bank;
};

struct drip {
    struct rySceneNode *node;
    vec3 p0;
    mfloat_t phase;
};


// a slice of air standing across the sun, which asks the light function what is
// reaching it
struct shaft_conf {
    mfloat_t w, h;
};

static struct fx_object g_items[FX_MAX_OBJECTS];
static int g_item_count = 0;

static struct rySceneNode *g_scene;

static struct patch_conf g_patch[220];
static int g_patch_count = 0;

static struct box_conf g_box[900];
static int g_box_count = 0;

static struct tube_conf g_tube[700];
static int g_tube_count = 0;

static struct arch_conf g_arch[520];
static int g_arch_count = 0;

static struct pier_conf g_pier[64];
static int g_pier_count = 0;

// where each pier stands, kept so that anything growing on one can ask the pier
// itself for its surface instead of guessing a radius
static struct { vec3 pos; struct pier_conf *c; } g_pier_at[64];
static int g_pier_at_count = 0;

static struct web_conf g_web[80];
static int g_web_count = 0;

static struct wall_conf g_wall[140];
static int g_wall_count = 0;

static struct window g_win[64];
static int g_win_count = 0;

static struct card_conf g_card[2600];
static int g_card_count = 0;

static struct trunk_conf g_trunk[120];
static int g_trunk_count = 0;

static struct figure_conf g_figure[8];
static int g_figure_count = 0;

static struct shaft_conf g_shaft[240];
static int g_shaft_count = 0;

static struct glint g_glint[GLINTS];
static int g_glint_count = 0;

static struct mote g_mote[MOTES];
static int g_mote_count = 0;

static struct occluder g_occluder[OCCLUDERS];
static int g_occluder_count = 0;

static struct blocker g_blocker[BLOCKERS];
static int g_blocker_count = 0;

static struct bird_conf g_birdshape[BIRDS];
static struct bird g_bird[BIRDS];
static int g_bird_count = 0;

static struct drip g_drip[DRIPS];
static int g_drip_count = 0;


// where the vault is open to the sky, so both the light and the reflection can
// find the hole
static mfloat_t g_hole_z0 = 0, g_hole_z1 = 0;

// ---- small math ----
static mfloat_t clamp01(mfloat_t x) { return x < 0 ? 0 : (x > 1 ? 1 : x); }
static mfloat_t mixf(mfloat_t a, mfloat_t b, mfloat_t t) { return a + (b - a) * t; }
static mfloat_t fract(mfloat_t x) { return x - floor(x); }
static mfloat_t maxf(mfloat_t a, mfloat_t b) { return a > b ? a : b; }
static mfloat_t minf(mfloat_t a, mfloat_t b) { return a < b ? a : b; }

static mfloat_t smooth01(mfloat_t x) {
    x = clamp01(x);
    return x * x * (3.0f - 2.0f * x);
}

static mfloat_t sstep(mfloat_t e0, mfloat_t e1, mfloat_t x) {
    return smooth01((x - e0) / (e1 - e0));
}

// see ORRERY: the direct path casts to unsigned char with no clamp
#define EXPOSURE 1.16f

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

// ============================================================================
// THE ARCH
// ============================================================================
//
// A two-centred arch, normalised: s runs -1..1 across the opening, the curve
// springs at s = +-1 and returns 0 there. excess 0 is a semicircle and anything
// above it is pointed. Nothing else in this file draws a curve.
static mfloat_t archY(mfloat_t s, mfloat_t rise, mfloat_t excess) {
    const mfloat_t R = 1 + excess;
    const mfloat_t a = fabs(s) + excess;
    const mfloat_t h2 = R * R - a * a;

    return rise * sqrt(h2 > 0 ? h2 : 0) / sqrt(1 + 2 * excess);
}

// and its inverse: the half-span still open at a height y above the springing.
// This is what cuts a window's tracery to the shape of its own head.
static mfloat_t archS(mfloat_t y, mfloat_t rise, mfloat_t excess) {
    if (rise <= 0) {
        return 0;
    }

    const mfloat_t R = 1 + excess;
    const mfloat_t k = y * sqrt(1 + 2 * excess) / rise;
    const mfloat_t a2 = R * R - k * k;
    const mfloat_t s = sqrt(a2 > 0 ? a2 : 0) - excess;

    return s > 0 ? s : 0;
}

// the moulding swept round an arch or up a rib: a roll with a hollow either
// side of it, which is the whole vocabulary and enough of it
static mfloat_t mouldR(mfloat_t a, mfloat_t roll) {
    const mfloat_t c = cos(a), s2 = cos(a * 2.0f), s3 = cos(a * 3.0f);

    return 1 + roll * (0.30f * c + 0.16f * s2 * s2 - 0.10f * s3);
}

// ---- the plan ----
static mfloat_t pierZ(int i) { return PIER0_Z - (mfloat_t)i * BAY_Z; }
static mfloat_t bayCZ(int b) { return PIER0_Z - ((mfloat_t)b + 0.5f) * BAY_Z; }

// The soffit of the arcade at a place along it, which is the bottom edge of the
// wall above and the ceiling of the way through into the aisle. Below CAP_Y at
// a pier, so it closes itself off.
static mfloat_t arcadeY(mfloat_t z) {
    const mfloat_t t = (PIER0_Z - z) / BAY_Z;

    if (t < 0 || t > (mfloat_t)BAYS) {
        return CAP_Y;
    }

    const mfloat_t half = BAY_Z * 0.5f - PIER_R * 0.95f;
    const mfloat_t s = (fract(t) - 0.5f) * BAY_Z / half;

    if (fabs(s) >= 1) {
        return CAP_Y;
    }

    return CAP_Y + archY(s, ARCADE_RISE, ARCADE_EXCESS);
}

// Where the wall above the arcade stops. It is the arch plus a hand's breadth
// everywhere except over a pier, where it carries on DOWN behind the capital --
// otherwise the wedge between two springings is open and you get a triangle of
// daylight sitting in the spandrel.
static mfloat_t spandrelFoot(mfloat_t z) {
    const mfloat_t t = (PIER0_Z - z) / BAY_Z;
    const mfloat_t half = BAY_Z * 0.5f - PIER_R * 0.95f;
    mfloat_t s = (fract(t) - 0.5f) * BAY_Z / half;

    s = s < -1 ? -1 : (s > 1 ? 1 : s);

    return CAP_Y + archY(s, ARCADE_RISE, ARCADE_EXCESS) + 0.16f
         - 1.90f * smooth01((fabs(s) - 0.86f) / 0.14f);
}

// the underside of a vault cell, asked in world coordinates
static mfloat_t vaultY(mfloat_t x, mfloat_t z, int aisle, mfloat_t side) {
    mfloat_t u, spring, rise;

    if (aisle) {
        u = (fabs(x) - (NAVE_X + AISLE_X) * 0.5f) / ((AISLE_X - NAVE_X) * 0.5f);
        spring = AISLE_SPRING;
        rise = AISLE_RISE;
        (void)side;
    } else {
        u = x / NAVE_X;
        spring = SPRING_Y;
        rise = VAULT_RISE;
    }

    const mfloat_t t = (PIER0_Z - z) / BAY_Z;
    const mfloat_t v = (fract(t) - 0.5f) * 2;

    const mfloat_t a = archY(u, rise, VAULT_EXCESS);
    const mfloat_t b = archY(v, rise, VAULT_EXCESS);

    return spring + maxf(a, b);
}

// ============================================================================
// THE TRACERY
// ============================================================================
//
// Given a place on a window, how much stone is standing there. u runs across
// the opening and v up it, both 0..1 over the window rectangle. It is soft
// rather than binary on purpose: the window object displaces by it, so a hard
// edge would be a cliff, and the sunlight reads it as a transmission, so a soft
// edge is also the penumbra a bar throws.
//
// This is the function the whole sample turns on. The window is modelled with
// it, the light is cut by it, and the beams in the air are shaped by it.
static mfloat_t traceryMask(const struct win_conf *w, mfloat_t u, mfloat_t v) {
    const mfloat_t hw = w->wide * 0.5f;
    const mfloat_t x = (u - 0.5f) * w->wide;
    const mfloat_t y = v * w->high;

    const mfloat_t sy = w->sill_v * w->high;
    const mfloat_t rise = w->high - sy;
    const mfloat_t feather = w->bar * 0.55f;

    // ---- the opening: a rectangle with a pointed head on it ----
    mfloat_t half = hw;
    if (y > sy) {
        half = hw * archS(y - sy, rise, w->excess);
    }

    // outside the jamb, or below the sill, is all stone
    mfloat_t stone = sstep(half - w->bar * 1.6f - feather, half - w->bar * 1.6f, fabs(x));
    stone = maxf(stone, 1 - sstep(w->bar * 1.2f, w->bar * 1.2f + feather, y));

    if (stone > 0.995f) {
        return 1;
    }

    const mfloat_t lw = w->wide / (mfloat_t)w->lights;

    // ---- below the springing: lights separated by mullions ----
    if (y <= sy) {
        for (int k = 1; k < w->lights; k += 1) {
            const mfloat_t mx = (-hw) + (mfloat_t)k * lw;
            stone = maxf(stone, 1 - sstep(w->bar, w->bar + feather, fabs(x - mx)));
        }

        // the transom, on the tall ones
        if (w->high > 7.0f) {
            const mfloat_t ty = sy * 0.46f;
            stone = maxf(stone, 1 - sstep(w->bar * 1.3f, w->bar * 1.3f + feather, fabs(y - ty)));
        }

        return clamp01(stone);
    }

    // ---- above it: the head, which is stone with the glass cut out of it ----
    //
    // Written the other way up from the lights on purpose. A traceried head is
    // not bars laid over an opening, it is a plate of stone with foils pierced
    // through it, and building it that way is the only version that stays
    // watertight where three curves meet.
    mfloat_t glass = 0;

    // a small pointed light over each light below, cusped
    const mfloat_t subw = lw * 0.40f;
    const mfloat_t subrise = minf(rise * 0.46f, lw * 0.78f);

    for (int k = 0; k < w->lights; k += 1) {
        const mfloat_t cx = (-hw) + ((mfloat_t)k + 0.5f) * lw;
        const mfloat_t dx = x - cx;

        if (fabs(dx) > subw) {
            continue;
        }

        const mfloat_t ay = archY(dx / subw, subrise, 0.26f);
        mfloat_t g = sstep(ay + feather, ay - feather, y - sy)
                   * sstep(-feather, feather, y - sy - w->bar);

        // the cusps, which are the two points of stone hanging into it
        const mfloat_t rc = subw * 0.52f;
        for (int c = -1; c <= 1; c += 2) {
            const mfloat_t px = cx + (mfloat_t)c * subw;
            const mfloat_t py = sy + subrise * 0.46f;
            const mfloat_t d = sqrt((x - px) * (x - px) + (y - py) * (y - py));

            g *= sstep(rc - feather, rc + feather, d);
        }

        glass = maxf(glass, g);
    }

    // ---- and the foil over the lot ----
    if (w->foil) {
        const mfloat_t cy = sy + rise * 0.66f;
        const mfloat_t R = minf(hw * 0.46f, rise * 0.30f);
        const int lobes = w->lights > 3 ? 6 : 4;
        const mfloat_t rl = R * (w->lights > 3 ? 0.46f : 0.52f);

        for (int l = 0; l < lobes; l += 1) {
            const mfloat_t a = ((mfloat_t)l + 0.5f) * (mfloat_t)M_PI * 2 / (mfloat_t)lobes;
            const mfloat_t px = cos(a) * (R - rl * 0.86f);
            const mfloat_t py = cy + sin(a) * (R - rl * 0.86f);
            const mfloat_t d = sqrt((x - px) * (x - px) + (y - py) * (y - py));

            glass = maxf(glass, sstep(rl + feather, rl - feather, d));
        }

        // and the eye in the middle of it
        const mfloat_t d0 = sqrt(x * x + (y - cy) * (y - cy));
        glass = maxf(glass, sstep(R * 0.30f + feather, R * 0.30f - feather, d0));
    }

    return clamp01(maxf(stone, 1 - glass));
}

// which quarry of leaded glass a place belongs to, and whether it is still
// there. A ruin loses its glass a pane at a time and from the top down.
static int paneAt(const struct win_conf *w, mfloat_t u, mfloat_t v, mfloat_t *out) {
    const mfloat_t x = (u - 0.5f) * w->wide;
    const mfloat_t y = v * w->high;

    const int qx = (int)floor(x / w->quarry + 64.0f);
    const int qy = (int)floor(y / w->quarry + 64.0f);

    const mfloat_t roll = hash2i(qx + (int)(w->seed * 37.0f), qy * 3 + (int)(w->seed * 91.0f));
    const mfloat_t keep = w->intact * (0.35f + 0.65f * (1 - v));

    // the leading, which is what stops a window reading as a sheet of colour
    const mfloat_t lx = fabs(fract(x / w->quarry + 0.5f) - 0.5f) * 2;
    const mfloat_t ly = fabs(fract(y / w->quarry + 0.5f) - 0.5f) * 2;
    out[3] = maxf(sstep(0.80f, 0.99f, lx), sstep(0.80f, 0.99f, ly));

    if (roll > keep) {
        out[0] = out[1] = out[2] = 1;
        return 0;                                  // the pane is gone
    }

    // ---- what colour the glass is ----
    // A window is bands: a coloured border up the jambs, pale quarries in the
    // body of the lights, and the saturated work kept for the head, which is
    // where it will still be read from the floor.
    const mfloat_t sy = w->sill_v * w->high;
    const mfloat_t edge = 1 - sstep(w->wide * 0.10f, w->wide * 0.17f, fabs(x));

    const mfloat_t pick = hash2i(qx * 7 + (int)(w->seed * 13.0f), qy + (int)(w->seed * 53.0f));

    vec3 c;
    if (y > sy) {
        // ruby, cobalt, amber and a green, in that order of how much of it there
        // usually is
        if (pick < 0.34f) {
            glm_vec3_copy((vec3){ 0.62f, 0.085f, 0.075f }, c);
        } else if (pick < 0.62f) {
            glm_vec3_copy((vec3){ 0.075f, 0.140f, 0.520f }, c);
        } else if (pick < 0.85f) {
            glm_vec3_copy((vec3){ 0.760f, 0.470f, 0.110f }, c);
        } else {
            glm_vec3_copy((vec3){ 0.130f, 0.400f, 0.230f }, c);
        }
    } else if (edge < 0.5f) {
        const mfloat_t g = 0.60f + 0.34f * pick;
        glm_vec3_copy((vec3){ g * 0.90f, g * 0.96f, g * 0.80f }, c);   // grisaille
    } else {
        if (pick < 0.5f) {
            glm_vec3_copy((vec3){ 0.55f, 0.10f, 0.10f }, c);
        } else {
            glm_vec3_copy((vec3){ 0.10f, 0.17f, 0.46f }, c);
        }
    }

    // and none of it has been cleaned in four hundred years
    const mfloat_t dirt = 0.55f + 0.45f * fbm2(u * 9.0f + w->seed, v * 9.0f, 3);
    out[0] = c[0] * dirt;
    out[1] = c[1] * dirt;
    out[2] = c[2] * dirt;

    return 1;
}

// ============================================================================
// THE LIGHT
// ============================================================================
//
// There is no lamp in this building. Every direct ray in the frame came in
// through a window or through the hole in the vault, which means the shading
// question is not "is this facing the sun" but "can this place see out".
//
// The walk is short because a church is a small number of parallel planes: a
// ray leaving a point goes south, east and up, so it crosses at most an arcade,
// an aisle and one outer wall before it is either out or stopped.

enum { PL_NAVE_S = 0, PL_NAVE_N, PL_AISLE_S, PL_AISLE_N, PL_EAST, PL_COUNT };

static int g_wlist[PL_COUNT][16];
static int g_wcount[PL_COUNT];

// does the ray get through a window on this plane, and what colour does it
// arrive as
static mfloat_t windowThrough(int plane, mfloat_t a, mfloat_t y, mfloat_t *tint) {
    for (int i = 0; i < g_wcount[plane]; i += 1) {
        struct window *w = &g_win[g_wlist[plane][i]];

        if (a < w->a0 || a > w->a1 || y < w->y0 || y > w->y1) {
            continue;
        }

        const mfloat_t u = (a - w->a0) / (w->a1 - w->a0);
        const mfloat_t v = (y - w->y0) / (w->y1 - w->y0);

        const mfloat_t stone = traceryMask(&w->c, u, v);
        if (stone > 0.98f) {
            return 0;
        }

        vec4 pane;
        const int glass = paneAt(&w->c, u, v, pane);

        if (glass) {
            // Through glass, which is why the light on the stone opposite a
            // window carries the colour of the window -- but only about half of
            // it. A pane is dark AND saturated; the patch it throws is neither,
            // because most of what reaches that patch got there off everything
            // else in the room. Left at full saturation the floor came out
            // covered in decals.
            const mfloat_t lum = pane[0] * 0.30f + pane[1] * 0.59f + pane[2] * 0.11f;

            tint[0] = mixf(lum, pane[0], 0.45f) * 2.10f;
            tint[1] = mixf(lum, pane[1], 0.45f) * 2.10f;
            tint[2] = mixf(lum, pane[2], 0.45f) * 2.10f;

            return (1 - stone) * (1 - pane[3] * 0.55f) * 0.92f;
        }

        tint[0] = tint[1] = tint[2] = 1;           // and where it is gone, all of it
        return 1 - stone;
    }

    return 0;
}

// the piers, which are the only things standing in the way of a ray crossing
// the arcade -- and therefore the only things that put a shadow in a beam
static mfloat_t pierShadow(mfloat_t *p, mfloat_t *d, mfloat_t tmax) {
    mfloat_t vis = 1;

    for (int s = -1; s <= 1; s += 2) {
        const mfloat_t px = (mfloat_t)s * NAVE_X;

        // where the ray is at the arcade line; if it never gets there, skip the
        // whole row
        if (fabs(d[0]) < 1e-5f) {
            continue;
        }

        const mfloat_t t = (px - p[0]) / d[0];
        if (t < 0 || t > tmax) {
            continue;
        }

        const mfloat_t zz = p[2] + d[2] * t;
        const mfloat_t yy = p[1] + d[1] * t;

        if (yy > CAP_Y || yy < FLOOR_Y) {
            continue;
        }

        const mfloat_t k = (PIER0_Z - zz) / BAY_Z;
        const int i0 = (int)floor(k + 0.5f);

        for (int i = i0 - 1; i <= i0 + 1; i += 1) {
            if (i < 0 || i > BAYS) {
                continue;
            }

            // the pier is a lot wider than its shaft where it has a base on it
            const mfloat_t grow = 1 + 0.55f * sstep(2.6f, 0.4f, yy - FLOOR_Y);
            const mfloat_t r = PIER_R * 1.18f * grow;
            const mfloat_t dz = fabs(zz - pierZ(i));

            vis *= sstep(r * 0.82f, r * 1.10f, dz);
        }
    }

    return clamp01(vis);
}

// the rubble, the tomb and the tree, which stop light where they stand
static mfloat_t blockShadow(mfloat_t *p, mfloat_t *d, mfloat_t tmax) {
    mfloat_t vis = 1;

    for (int i = 0; i < g_blocker_count; i += 1) {
        struct blocker *b = &g_blocker[i];

        mfloat_t t0 = 0, t1 = tmax;

        for (int k = 0; k < 3; k += 1) {
            if (fabs(d[k]) < 1e-6f) {
                if (p[k] < b->lo[k] || p[k] > b->hi[k]) {
                    t0 = 1e30f;
                }
                continue;
            }

            mfloat_t a = (b->lo[k] - p[k]) / d[k];
            mfloat_t c = (b->hi[k] - p[k]) / d[k];

            if (a > c) {
                const mfloat_t s = a; a = c; c = s;
            }

            t0 = a > t0 ? a : t0;
            t1 = c < t1 ? c : t1;
        }

        if (t1 <= t0) {
            continue;
        }

        vis *= 1 - smooth01((t1 - t0) / 1.6f);

        if (vis < 0.005f) {
            return 0;
        }
    }

    return vis;
}

// is the ray leaving through the part of the vault that is lying in the water
static int throughHole(mfloat_t *p, mfloat_t *d, mfloat_t *tout) {
    if (d[1] < 1e-4f) {
        return 0;
    }

    const mfloat_t t = (VAULT_TOP - p[1]) / d[1];
    if (t < 0) {
        return 0;
    }

    const mfloat_t x = p[0] + d[0] * t;
    const mfloat_t z = p[2] + d[2] * t;

    // and it must not have gone out through a wall on the way up, which the
    // exit x settles: the walls are parallel, so if it leaves inside them it
    // was inside them the whole way
    if (fabs(x) > NAVE_X - 0.25f || z < g_hole_z0 || z > g_hole_z1) {
        return 0;
    }

    *tout = t;

    return 1;
}

// ---- how much sun reaches a place, and what it looks like when it gets there
static mfloat_t sunPath(mfloat_t *wp, mfloat_t *tint) {
    tint[0] = tint[1] = tint[2] = 1;

    vec3 p = { wp[0], wp[1], wp[2] };
    mfloat_t *d = g_sun;

    // straight up and out of the hole, which is the one path that does not go
    // through glass
    mfloat_t thole;
    if (throughHole(p, d, &thole)) {
        return pierShadow(p, d, thole) * blockShadow(p, d, thole);
    }

    // The sun is south, east and up, so the walk is at most: north aisle, then
    // the nave, then the south aisle, then out.
    for (int seg = 0; seg < 3; seg += 1) {
        int room;
        mfloat_t wallx;

        if (p[0] < -NAVE_X)     { room = -1; wallx = -NAVE_X; }
        else if (p[0] < NAVE_X) { room =  0; wallx =  NAVE_X; }
        else                    { room =  1; wallx =  AISLE_X; }

        const mfloat_t tside = (wallx - p[0]) / d[0];
        const mfloat_t teast = (ZEAST - p[2]) / d[2];

        if (tside < 0) {
            return 0;
        }

        // the east wall, if the ray gets there first; only the nave has a
        // window in it
        if (teast > 0 && teast < tside) {
            const mfloat_t x = p[0] + d[0] * teast;
            const mfloat_t y = p[1] + d[1] * teast;

            const mfloat_t occ = pierShadow(p, d, teast) * blockShadow(p, d, teast);
            if (occ < 0.004f) {
                return 0;
            }

            return occ * windowThrough(PL_EAST, x, y, tint);
        }

        const mfloat_t y = p[1] + d[1] * tside;
        const mfloat_t z = p[2] + d[2] * tside;

        const mfloat_t occ = pierShadow(p, d, tside) * blockShadow(p, d, tside);
        if (occ < 0.004f) {
            return 0;
        }

        if (room == 1) {
            // the outer wall of the south aisle: its windows, or its roof
            if (y > AISLE_TOP) {
                return 0;
            }

            return occ * windowThrough(PL_AISLE_S, z, y, tint);
        }

        if (room == 0) {
            // the south arcade wall. Above the springing it is the haunch of
            // the vault, in the clerestory it is glass, in the triforium it is
            // blind, and below the arch it is the way through to the aisle.
            if (y > CLER_Y1 + 0.35f) {
                return 0;
            }

            if (y > CLER_Y0 - 0.35f) {
                return occ * windowThrough(PL_NAVE_S, z, y, tint);
            }
        } else if (y > AISLE_SPRING + AISLE_RISE) {
            return 0;                                  // the aisle vault
        }

        if (y > arcadeY(z)) {
            return 0;                                  // spandrel, or a pier
        }

        p[0] = wallx + 0.002f;
        p[1] = y;
        p[2] = z;
    }

    return 0;
}

// ============================================================================
// what the sky is doing, on the two square metres of it that can be seen
// ============================================================================
static void skyColor(mfloat_t *dir, mfloat_t *out) {
    const mfloat_t up = clamp01(dir[1] * 0.5f + 0.5f);
    const mfloat_t sd = clamp01(glm_vec3_dot(dir, g_sun));

    vec3 low = { 1.55f, 1.02f, 0.62f };
    vec3 high = { 0.44f, 0.60f, 0.92f };

    for (int i = 0; i < 3; i += 1) {
        out[i] = mixf(low[i], high[i], smooth01(up * 1.35f - 0.10f));
    }

    const mfloat_t glow = pow(sd, 6.0f);
    out[0] += glow * 2.60f;
    out[1] += glow * 1.55f;
    out[2] += glow * 0.62f;

    const mfloat_t disc = smooth01((sd - 0.99955f) * 9000.0f);
    out[0] += disc * 22.0f;
    out[1] += disc * 17.0f;
    out[2] += disc * 11.0f;
}

// ---- the windows, read as area lights ----
// The same array NOCTURNE used for its signs. It is what actually lights the
// building: a pier three metres from a window is lit down one side by it, and
// there is nothing else in here doing that.
static void glintDiffuse(mfloat_t *wp, mfloat_t *n, mfloat_t gain,
    mfloat_t maxd2, mfloat_t *acc) {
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

        const mfloat_t s = nd * g_glint[i].power * gain / (d2 + 2.5f);

        acc[0] += g_glint[i].color[0] * s;
        acc[1] += g_glint[i].color[1] * s;
        acc[2] += g_glint[i].color[2] * s;
    }
}

// a mirror-tight specular against the same array, which is the only reflection
// of a window this renderer can have
static void glintSpec(mfloat_t *wp, mfloat_t *n, mfloat_t *toEye,
    mfloat_t power, mfloat_t gain, mfloat_t *acc) {
    for (int i = 0; i < g_glint_count; i += 1) {
        vec3 ld;
        glm_vec3_sub(g_glint[i].pos, wp, ld);

        const mfloat_t d2 = glm_vec3_norm2(ld);
        if (d2 > 5200.0f) {
            continue;
        }
        glm_vec3_normalize(ld);

        vec3 h;
        glm_vec3_add(ld, (mfloat_t *)toEye, h);
        glm_vec3_normalize(h);

        const mfloat_t nh = glm_vec3_dot(h, n);
        if (nh <= 0) {
            continue;
        }

        const mfloat_t s = pow(nh, power) * g_glint[i].power * gain / (d2 * 0.09f + 1.0f);

        acc[0] += g_glint[i].color[0] * s;
        acc[1] += g_glint[i].color[1] * s;
        acc[2] += g_glint[i].color[2] * s;
    }
}

// ---- how much of the opening above a place can see ----
static mfloat_t holeOpen(mfloat_t *wp) {
    const mfloat_t along = sstep(g_hole_z0 - 13.0f, g_hole_z0 + 3.0f, wp[2])
                         * sstep(g_hole_z1 + 13.0f, g_hole_z1 - 3.0f, wp[2]);
    const mfloat_t across = sstep(AISLE_X + 3.0f, NAVE_X - 1.0f, fabs(wp[0]));

    return along * across;
}

// ---- the light that is not direct ----
// The vault is a lid, so there is no hemisphere of sky anywhere in here except
// under the hole. What there is instead: whatever comes off the windows, a
// little sky where the roof is gone, and the flood, which is a bright
// horizontal surface throwing light back up under every arch in the building.
static void ambientTerm(mfloat_t *wp, mfloat_t *n, mfloat_t open, mfloat_t *acc) {
    const mfloat_t up = clamp01(n[1]);
    const mfloat_t down = clamp01(-n[1]);

    vec3 sky;
    skyColor((vec3){ g_sun[0] * 0.25f, 0.95f, g_sun[2] * 0.25f }, sky);

    const mfloat_t k = (0.026f + 0.115f * up) * (0.14f + 0.86f * open);
    for (int i = 0; i < 3; i += 1) {
        acc[i] += sky[i] * k;
    }

    glintDiffuse(wp, n, 0.52f, 3600.0f, acc);

    // the flood, seen from underneath. It flickers, because it is water.
    const mfloat_t h = clamp01((wp[1] - WATER_Y) / 16.0f);
    const mfloat_t ripple = 0.86f + 0.14f * sin(wp[0] * 1.7f + wp[2] * 1.1f + g_t * 5.0f);
    const mfloat_t b = down * (1 - h * 0.75f) * 0.085f * ripple;

    acc[0] += b * 0.95f;
    acc[1] += b * 0.90f;
    acc[2] += b * 0.78f;
}

static void applyHaze(mfloat_t *color, mfloat_t dist, mfloat_t *view_dir) {
    const mfloat_t f = 1 - exp(-dist / HAZE_DIST);

    // the air in here is lit by the same windows as everything else, so looking
    // east down the nave into the light it goes pale, and looking back west it
    // does not
    const mfloat_t sd = clamp01(glm_vec3_dot(view_dir, g_sun));

    vec3 h = { 0.048f, 0.047f, 0.052f };
    for (int i = 0; i < 3; i += 1) {
        h[i] += (mfloat_t[3]){ 0.26f, 0.18f, 0.10f }[i] * pow(sd, 3.4f);
    }

    for (int i = 0; i < 3; i += 1) {
        color[i] = mixf(color[i], h[i], f);
    }
}

// ============================================================================
// THE STONE REMEMBERS THE WATER
// ============================================================================
//
// One term, called by every solid in the building. A wet ashlar wall is not one
// material: there is a black band of algae up to the tide line, a green beard
// of moss above it wherever the surface is flat enough to hold anything, and
// dry dusty stone above that. Which of the three a place gets is decided by how
// far above the flood it is and which way it faces, and nothing else.
static void deposit(mfloat_t *wp, mfloat_t *n, mfloat_t hold, mfloat_t seed,
    mfloat_t *algae, mfloat_t *moss) {
    const mfloat_t h = wp[1] - WATER_Y;

    const mfloat_t patch = fbm2(wp[0] * 1.7f + seed, wp[2] * 1.7f + wp[1] * 0.9f, 4);
    const mfloat_t fine = fbm2(wp[0] * 9.0f, wp[2] * 9.0f + wp[1] * 5.0f + seed, 3);

    // the tide line, ragged, and a little higher in the corners where it never
    // dries out
    const mfloat_t line = TIDE * (0.72f + 0.55f * patch);
    mfloat_t a = 1 - sstep(line - 0.10f, line + 0.16f, h);
    a *= 0.55f + 0.75f * fine;
    a = smooth01(a * 1.5f);

    // Moss wants a ledge and it wants to be damp, so it thins out with height --
    // and it wants AIR, which is the one that matters here. Without the last
    // term the paving under the flood came up green and the aisles read as
    // lawn seen through glass.
    const mfloat_t flat = smooth01((n[1] - 0.10f) / 0.55f);
    mfloat_t m = flat * hold * (0.30f + 0.90f * patch) * (1 - sstep(0.4f, 9.0f, h) * 0.72f);
    m = smooth01((m - 0.22f) * 2.4f + (fine - 0.5f) * 0.9f);
    m *= smooth01((h - 0.03f) / 0.22f);

    *algae = clamp01(a) * hold;
    *moss = clamp01(m) * (1 - clamp01(a) * 0.6f);
}

// ============================================================================
// UNDER THE FLOOD
// ============================================================================
//
// The surface on its own is a pane of glass: it reflects, and whatever is
// beneath shows through unchanged, which is exactly what a sheet of glass laid
// on the paving would do. What makes it read as two feet of river is what
// happens to the light BETWEEN the two -- so everything down there is tinted by
// the distance it is under, and lit through a moving surface rather than a flat
// one. Those two terms are most of the difference.

// The surface focusing the sun onto the bed. Two ripple systems beating against
// each other: the web of bright lines is where they agree.
static mfloat_t caustic(mfloat_t x, mfloat_t z) {
    const mfloat_t a = fbm2(x * 2.10f + g_t * 0.40f, z * 2.10f, 3);
    const mfloat_t b = fbm2(x * 3.30f - g_t * 0.26f, z * 3.30f + 4.0f, 3);

    return pow(clamp01(1 - fabs(a - b) * 3.4f), 3.2f);
}

// How much of a colour survives d metres of it. Red goes first, which is why
// anything under water goes green long before it goes dark.
static void underwater(mfloat_t *c, mfloat_t depth, mfloat_t open) {
    const mfloat_t d = maxf(depth, 0) + 0.22f;

    const mfloat_t er = exp(-d * 0.95f);
    const mfloat_t eg = exp(-d * 0.42f);
    const mfloat_t eb = exp(-d * 0.62f);

    // and the water itself is lit, so what it takes out it partly puts back as
    // its own colour
    const mfloat_t glow = 0.055f * (0.35f + 0.65f * open);

    c[0] = c[0] * er + glow * 0.62f * (1 - er);
    c[1] = c[1] * eg + glow * 1.00f * (1 - eg);
    c[2] = c[2] * eb + glow * 0.58f * (1 - eb);
}

// something sitting in the flood, for the darkening under it
static mfloat_t contactAO(mfloat_t *wp, mfloat_t *n) {
    mfloat_t k = 0;

    for (int i = 0; i < g_occluder_count; i += 1) {
        struct occluder *o = &g_occluder[i];

        vec3 d;
        glm_vec3_sub(o->pos, wp, d);

        const mfloat_t r2 = o->rad * o->rad * 4.2f;
        const mfloat_t d2 = glm_vec3_norm2(d);

        if (d2 > r2) {
            continue;
        }

        const mfloat_t up = clamp01(glm_vec3_dot(d, n) / (sqrt(d2) + 1e-4f));

        k += o->weight * up * (1 - d2 / r2);
    }

    return clamp01(1 - k * 0.80f);
}

// ============================================================================
// what a window looks like from in here
// ============================================================================
//
// Which is entirely a question of what is behind it. The south side and the
// east end have the sun behind them and go incandescent; the north side has
// nothing behind it but sky and stays cold and dim. One gain per plane, set at
// startup from the sun, and the same call serves the glass itself, the
// reflection in the flood and the bloom hung in front of it.
static mfloat_t g_plane_gain[PL_COUNT];

static int windowEmission(int plane, mfloat_t a, mfloat_t y, mfloat_t *out) {
    for (int i = 0; i < g_wcount[plane]; i += 1) {
        struct window *w = &g_win[g_wlist[plane][i]];

        if (a < w->a0 || a > w->a1 || y < w->y0 || y > w->y1) {
            continue;
        }

        const mfloat_t u = (a - w->a0) / (w->a1 - w->a0);
        const mfloat_t v = (y - w->y0) / (w->y1 - w->y0);

        if (traceryMask(&w->c, u, v) > 0.5f) {
            return 0;
        }

        vec4 pane;
        const int glass = paneAt(&w->c, u, v, pane);
        const mfloat_t g = g_plane_gain[plane] * (glass ? 1.0f : 2.30f);

        out[0] = pane[0] * g * (1 - pane[3] * 0.75f);
        out[1] = pane[1] * g * (1 - pane[3] * 0.75f);
        out[2] = pane[2] * g * (1 - pane[3] * 0.75f);

        return 1;
    }

    return 0;
}

// The arcade, as something a ray can run into. Without this the flood comes
// back as one flat sheet of wall colour and reads as a slab of slate laid in
// the nave: it is the piers standing in their own reflections, and the dark
// band where each one enters the water, that says the stuff is wet and deep.
static int pierHit(mfloat_t *o, mfloat_t *dir, mfloat_t tmax, mfloat_t *tout, mfloat_t *yout) {
    const mfloat_t a = dir[0] * dir[0] + dir[2] * dir[2];
    if (a < 1e-8f) {
        return 0;
    }

    mfloat_t best = tmax;
    int hit = 0;

    for (int s = -1; s <= 1; s += 2) {
        const mfloat_t px = (mfloat_t)s * NAVE_X;

        for (int i = 0; i <= BAYS; i += 1) {
            const mfloat_t pz = pierZ(i);
            const mfloat_t ox = o[0] - px, oz = o[2] - pz;

            // the base is wider than the shaft, so the waterline is wider than
            // the pier and the reflection flares where they meet
            const mfloat_t R = PIER_R * 1.30f;

            const mfloat_t b = 2 * (ox * dir[0] + oz * dir[2]);
            const mfloat_t c = ox * ox + oz * oz - R * R;
            const mfloat_t disc = b * b - 4 * a * c;

            if (disc <= 0) {
                continue;
            }

            const mfloat_t sq = sqrt(disc);
            mfloat_t t = (-b - sq) / (2 * a);
            if (t < 0.02f) {
                t = (-b + sq) / (2 * a);
            }
            if (t < 0.02f || t >= best) {
                continue;
            }

            const mfloat_t y = o[1] + dir[1] * t;
            if (y < FLOOR_Y || y > CAP_Y + 1.5f) {
                continue;
            }

            best = t;
            *yout = y;
            hit = 1;
        }
    }

    if (hit) {
        *tout = best;
    }

    return hit;
}

// what a piece of wet limestone looks like from across the room, which is all
// the reflection needs to know
static void stoneLook(mfloat_t y, mfloat_t x, mfloat_t z, mfloat_t open, mfloat_t *out) {
    const mfloat_t h = y - WATER_Y;

    mfloat_t k = 0.048f + 0.145f * clamp01(h / 11.0f) * (0.45f + 0.85f * open);

    // the tide line, which is the darkest band in the building and the one that
    // makes the water read as having a depth
    k *= 1 - 0.72f * (1 - sstep(TIDE * 0.5f, TIDE * 2.4f, h));

    // and enough grain that a wall is not a swatch
    k *= 0.70f + 0.62f * fbm2(x * 0.9f + z * 0.35f, y * 0.9f, 3);

    out[0] = k * 1.08f;
    out[1] = k * 1.00f;
    out[2] = k * 0.88f;

    // And whether the sun is on this piece of it, which costs one more walk to
    // the sun and is worth it: a wall with a patch of window light on it puts
    // that patch in the flood, and it is the brightest thing the water has to
    // work with apart from the windows themselves.
    vec3 tint;
    const mfloat_t t = sunPath((vec3){ x, y, z }, tint);

    if (t > 0.004f) {
        const mfloat_t g = t * k * 11.0f;

        out[0] += SUN_R * tint[0] * g;
        out[1] += SUN_G * tint[1] * g;
        out[2] += SUN_B * tint[2] * g;
    }
}

// ---- the reflection ----
//
// The flood is the biggest surface in the frame and it is horizontal, so
// whatever it does with the building is most of the picture. There is no
// reflection pass in this renderer, so the reflected ray is walked through the
// same planes and asks the same windows the sunlight did: what comes back is
// the nave upside down, with the windows where the windows are and sky through
// the hole where the vault is gone.
static void interiorLook(mfloat_t *o, mfloat_t *dir, mfloat_t *out) {
    vec3 p = { o[0], o[1], o[2] };

    // out of the hole first, since that is the brightest thing it can find
    mfloat_t thole;
    if (throughHole(p, dir, &thole)) {
        skyColor(dir, out);
        return;
    }

    const int sx = dir[0] > 0 ? 1 : -1;

    for (int seg = 0; seg < 3; seg += 1) {
        int room;
        mfloat_t wallx;

        if (p[0] < -NAVE_X)     { room = -1; }
        else if (p[0] < NAVE_X) { room =  0; }
        else                    { room =  1; }

        if (room == 0) {
            wallx = (mfloat_t)sx * NAVE_X;
        } else if (room == sx) {
            wallx = (mfloat_t)sx * AISLE_X;      // on out through the aisle
        } else {
            // in an aisle, heading back towards the nave: the arcade on THIS
            // side of the building, which is the room's own sign and not the
            // ray's
            wallx = (mfloat_t)room * NAVE_X;
        }

        mfloat_t tside = fabs(dir[0]) > 1e-5f ? (wallx - p[0]) / dir[0] : 1e30f;
        const mfloat_t teast = dir[2] < -1e-5f ? (ZEAST - p[2]) / dir[2] : 1e30f;

        if (tside < 0) {
            tside = 1e30f;
        }

        const mfloat_t t = minf(tside, teast);
        if (t > 1e29f) {
            break;
        }

        const mfloat_t x = p[0] + dir[0] * t;
        const mfloat_t y = p[1] + dir[1] * t;
        const mfloat_t z = p[2] + dir[2] * t;

        // the arcade first: a pier is nearer than the wall behind it
        mfloat_t pt, py;
        if (pierHit(p, dir, t, &pt, &py)) {
            stoneLook(py, p[0] + dir[0] * pt, p[2] + dir[2] * pt,
                holeOpen((vec3){ p[0] + dir[0] * pt, py, p[2] + dir[2] * pt }) * 0.5f, out);
            return;
        }

        // the vault gets in the way long before the wall does, for anything
        // pointed steeply enough up
        const int aisle = fabs(p[0]) > NAVE_X;
        const mfloat_t ceil_y = aisle ? AISLE_SPRING + AISLE_RISE * 0.92f : VAULT_TOP;

        if (y > ceil_y) {
            const mfloat_t tv = (ceil_y - p[1]) / (dir[1] + 1e-6f);
            const mfloat_t vx = p[0] + dir[0] * tv;
            const mfloat_t vz = p[2] + dir[2] * tv;

            if (!aisle && vz > g_hole_z0 && vz < g_hole_z1 && fabs(vx) < NAVE_X - 0.25f) {
                skyColor(dir, out);
                return;
            }

            // the underside of the vault, which is lit by the flood and by the
            // clerestory and is the palest large thing up there
            const mfloat_t lit = 0.052f + 0.055f * holeOpen((vec3){ vx, ceil_y, vz });
            out[0] = lit * 1.06f;
            out[1] = lit * 1.00f;
            out[2] = lit * 0.90f;
            return;
        }

        if (teast < tside) {
            if (windowEmission(PL_EAST, x, y, out)) {
                return;
            }
            stoneLook(y, x, z, holeOpen((vec3){ x, y, z }) * 0.5f, out);
            return;
        }

        const int plane = (room == 0)
            ? (sx > 0 ? PL_NAVE_S : PL_NAVE_N)
            : (sx > 0 ? PL_AISLE_S : PL_AISLE_N);

        if (windowEmission(plane, z, y, out)) {
            return;
        }

        // through the arcade into the next room, or a wall
        if (room == 0 && y < arcadeY(z) && pierShadow(p, dir, t) > 0.45f) {
            p[0] = wallx + (mfloat_t)sx * 0.002f;
            p[1] = y;
            p[2] = z;
            continue;
        }

        stoneLook(y, x, z, holeOpen((vec3){ x, y, z }), out);
        return;
    }

    out[0] = 0.020f; out[1] = 0.019f; out[2] = 0.020f;
}

// ============================================================================
// geometry
// ============================================================================
//
// Everything below is a grid eval: a function from (u, v) to a point. The
// renderer dices each one until its quads are about a pixel across and shades
// the corners, so anything written here as arithmetic arrives as geometry.

// ---- the flood, and the paving under it ----
static mfloat_t waterY(mfloat_t x, mfloat_t z) {
    mfloat_t y = WATER_Y;

    // Almost still: it is inside, out of the wind. What moves it is the drips
    // coming off the vault, so the surface is mostly a few interfering rings
    // plus a very long low swell.
    y += sin(x * 0.31f + z * 0.17f + g_t * 0.55f) * 0.0075f;
    y += sin(x * 0.09f - z * 0.21f - g_t * 0.41f) * 0.0110f;

    for (int i = 0; i < 5; i += 1) {
        const mfloat_t cx = -3.4f + (mfloat_t)i * 2.9f + sin((mfloat_t)i * 2.1f) * 3.0f;
        const mfloat_t cz = -8.0f - (mfloat_t)i * 9.3f;
        const mfloat_t ph = hash1((mfloat_t)i * 3.7f) * 6.283f;

        const mfloat_t d = sqrt((x - cx) * (x - cx) + (z - cz) * (z - cz));
        const mfloat_t k = g_t * 2.2f + ph - d * 2.6f;

        y += sin(k) * 0.013f * exp(-d * 0.30f) * (0.5f + 0.5f * sin(ph + g_t * 0.7f));
    }

    // and the finest scale, which is what actually breaks the reflection up
    y += (fbm2(x * 5.5f + g_t * 0.20f, z * 5.5f, 3) - 0.5f) * 0.0105f;
    y += (fbm2(x * 15.0f - g_t * 0.35f, z * 15.0f, 2) - 0.5f) * 0.0042f;
    y += (fbm2(x * 34.0f, z * 34.0f + g_t * 0.6f, 2) - 0.5f) * 0.0021f;

    return y;
}

static void waterEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct patch_conf *c = (struct patch_conf *)user_data;

    const mfloat_t x = c->x0 + (c->x1 - c->x0) * nu;
    const mfloat_t z = c->z0 + (c->z1 - c->z0) * nv;

    p[0] = x;
    p[1] = waterY(x, z);
    p[2] = z;
    p[3] = 1;
}

// the paving, which is under two feet of water and is mostly ledger stones
// How much the river left standing at a place. It is pulled out on its own
// because the shader wants it too: where the bed is banked it is mud, not
// paving, and it wants to look like mud.
static mfloat_t siltAt(mfloat_t x, mfloat_t z) {
    const mfloat_t bank = fbm2(x * 0.155f + 7.0f, z * 0.155f, 4);
    const mfloat_t lump = fbm2(x * 0.640f + 19.0f, z * 0.640f, 3);

    mfloat_t k = 0.020f + 0.105f * bank + 0.055f * (lump - 0.38f);
    k = maxf(k, 0);

    // it banks against anything vertical, so the deepest of it is up against
    // the arcade and the shallowest is out in the middle where the flow was
    return k * (0.42f + 0.58f * smooth01((fabs(x) - NAVE_X * 0.4f) / 3.0f));
}

static mfloat_t floorY(mfloat_t x, mfloat_t z) {
    mfloat_t y = FLOOR_Y;

    // THE BED IS NOT LEVEL, and everything about how this picture reads follows
    // from that. The river came in at the east end and dropped what it was
    // carrying as it went, so the nave silts up towards the west door and the
    // flood ends in a shoreline across it.
    //
    // The alternative was tried and it is worth writing down why it failed. A
    // level flood, seen from an eye eighteen inches above it, is inside nine
    // degrees of grazing over the ENTIRE visible surface -- which by Fresnel is
    // a mirror from the first metre to the last. Nothing shows through it
    // anywhere, so the bottom of the frame becomes one plane of uniform
    // reflection cutting every pier off at the same height: a slab, whatever it
    // is shaded with, and no amount of ripple or tint fixes it. With a
    // shoreline you get the paving and the pier bases in the near half, water
    // in the far half, and a ragged wet line between them doing the work.
    y += SHORE_RISE * smooth01((z - SHORE_Z) / SHORE_RUN);

    // The slab joints, which stand a couple of centimetres of water each and
    // draw the whole perspective of the floor in bright lines.
    const mfloat_t sx = fabs(fract(x / 1.15f) - 0.5f) * 2;
    const mfloat_t sz = fabs(fract(z / 1.15f + 0.37f) - 0.5f) * 2;

    y -= 0.030f * maxf(sstep(0.84f, 1.0f, sx), sstep(0.84f, 1.0f, sz));

    // and the channel worn down the middle of the nave by everybody who ever
    // walked up it, which is where most of the standing water is
    y -= 0.085f * exp(-pow(x / 3.4f, 2.0f)) * (0.55f + 0.45f * fbm2(x * 0.4f, z * 0.4f, 2));

    // the bays that have lost their paving altogether
    y -= 0.075f * smooth01((fbm2(x * 0.21f + 31.0f, z * 0.21f, 4) - 0.56f) * 6.0f);

    // and the one real pool, under the hole, where the weather comes in
    y -= 0.30f * exp(-pow((z - POOL_Z) / 15.0f, 2.0f)) * exp(-pow(x / 5.6f, 2.0f));

    // the silt that came in with the river, banked against the arcade
    // The banks. These matter more than they sound: at half a metre they push
    // the waterline eleven metres up or down the nave, so the flood stops being
    // a sheet with an edge and becomes a shape with islands and channels in it.
    // An unbroken plane reads as a plate however it is shaded -- what stops it
    // is things coming THROUGH it.
    y += siltAt(x, z);

    y += (fbm2(x * 2.6f, z * 2.6f + 3.0f, 3) - 0.5f) * 0.020f;

    return y;
}

static void floorEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct patch_conf *c = (struct patch_conf *)user_data;

    const mfloat_t x = c->x0 + (c->x1 - c->x0) * nu;
    const mfloat_t z = c->z0 + (c->z1 - c->z0) * nv;

    p[0] = x;
    p[1] = floorY(x, z);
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

// a block of fallen vault: a box that has been knocked about
static void rubbleEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct box_conf *c = (struct box_conf *)user_data;

    vec4 s;
    ry_superellipsoidPoint(s, nu, nv, c->e1, c->e2);

    // Knocked about hard enough that no two faces agree. With this at half the
    // amplitude the bigger blocks came out as clean cuboids and read as packing
    // crates left in the aisle.
    const mfloat_t k = 1 + 0.40f * (fbm2(nu * 4.0f + c->e1 * 31.0f, nv * 4.0f, 3) - 0.5f)
                         + 0.20f * (fbm2(nu * 11.0f, nv * 11.0f + c->e2 * 17.0f, 3) - 0.5f)
                         + 0.09f * (fbm2(nu * 27.0f, nv * 27.0f + c->e1 * 7.0f, 2) - 0.5f);

    p[0] = s[0] * c->w * k;
    p[1] = s[1] * c->h * k;
    p[2] = s[2] * c->d * k;
    p[3] = 1;
}

static void billboardEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    (void)user_data;

    const mfloat_t x = (nu - 0.5f) * 2;
    const mfloat_t y = (nv - 0.5f) * 2;

    p[0] = g_cam_right[0] * x + g_cam_up[0] * y;
    p[1] = g_cam_right[1] * x + g_cam_up[1] * y;
    p[2] = g_cam_right[2] * x + g_cam_up[2] * y;
    p[3] = 1;
}

// A slice of air. It is POSITIONED along the beam, so the stack of them is
// where the beam is -- but it is ORIENTED square to the lens, which matters
// more than it sounds: a slice standing across the sun is within forty degrees
// of lying flat, and seen from a camera a foot above the flood it covers half
// the frame in one uniform wash. They read as sheets of glass laid on the
// water. Turned to face the lens they have no plane to show, and the shape of
// the beam is not lost by it because the shape was never in the quad -- it is
// in what sunPath() says at each point of it.
static void shaftEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct shaft_conf *c = (struct shaft_conf *)user_data;

    const mfloat_t x = (nu - 0.5f) * c->w;
    const mfloat_t y = (nv - 0.5f) * c->h;

    p[0] = g_cam_right[0] * x + g_cam_up[0] * y;
    p[1] = g_cam_right[1] * x + g_cam_up[1] * y;
    p[2] = g_cam_right[2] * x + g_cam_up[2] * y;
    p[3] = 1;
}

// a mote of dust, kept broadside to the lens and long enough to smear
static void moteEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    (void)user_data;

    const mfloat_t x = (nu - 0.5f) * 2;
    const mfloat_t y = (nv - 0.5f) * 2;

    p[0] = g_cam_right[0] * x + g_cam_up[0] * y;
    p[1] = g_cam_right[1] * x + g_cam_up[1] * y;
    p[2] = g_cam_right[2] * x + g_cam_up[2] * y;
    p[3] = 1;
}

// a drip coming off the vault: a short vertical streak, broadside to the lens
static void dripEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    (void)user_data;

    vec3 side;
    glm_vec3_cross((vec3){ 0, 1, 0 }, g_cam_fwd, side);
    if (glm_vec3_norm2(side) < 1e-8f) {
        glm_vec3_copy(g_cam_right, side);
    }
    glm_vec3_normalize(side);

    const mfloat_t x = (nu - 0.5f) * 2 * 0.010f;

    p[0] = side[0] * x;
    p[1] = (nv - 0.5f) * 2;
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

// ---- the arch, as geometry ----
//
// A moulding swept along archY between two springing points. This one eval is
// the arcade, every window head, the blind arcading of the triforium, and every
// rib in both vaults -- including the diagonals, because the diagonal of a
// quadripartite cell IS an arch between two opposite corners.
static void archEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct arch_conf *c = (struct arch_conf *)user_data;

    const mfloat_t t = c->t0 + (c->t1 - c->t0) * nv;
    const mfloat_t s = (t - 0.5f) * 2;

    vec3 pos;
    for (int i = 0; i < 3; i += 1) {
        pos[i] = c->a[i] + (c->b[i] - c->a[i]) * t;
    }
    pos[1] += archY(s, c->rise, c->excess);

    // the tangent, by hand, so the moulding stays square to the curve where it
    // is steepest -- which is at the springing, where it matters
    const mfloat_t ds = 0.004f;
    vec3 tang;
    for (int i = 0; i < 3; i += 1) {
        tang[i] = (c->b[i] - c->a[i]) * ds;
    }
    tang[1] += archY(s + ds * 2, c->rise, c->excess) - archY(s, c->rise, c->excess);
    glm_vec3_normalize(tang);

    vec3 sv, nn;
    glm_vec3_cross((vec3){ 0, 1, 0 }, tang, sv);
    if (glm_vec3_norm2(sv) < 1e-8f) {
        glm_vec3_cross((vec3){ 1, 0, 0 }, tang, sv);
    }
    glm_vec3_normalize(sv);
    glm_vec3_cross(tang, sv, nn);

    const mfloat_t a = nu * (mfloat_t)M_PI * 2;
    const mfloat_t r = c->rad * mouldR(a, c->roll);

    // the voussoirs, cut a little proud of one another the way dry stone goes
    const mfloat_t joint = fract(t * (c->rise + 3.0f) * 1.35f + c->seed);
    const mfloat_t wear = 1 - 0.030f * sstep(0.06f, 0.0f, minf(joint, 1 - joint));

    p[0] = pos[0] + (cos(a) * sv[0] + sin(a) * nn[0]) * r * wear;
    p[1] = pos[1] + (cos(a) * sv[1] + sin(a) * nn[1]) * r * wear;
    p[2] = pos[2] + (cos(a) * sv[2] + sin(a) * nn[2]) * r * wear;
    p[3] = 1;
}

// ---- a compound pier ----
//
// One radius profile does the whole thing: the moulded base, the cluster of
// shafts up the drum, the bell of the capital and the square abacus over it.
// The cluster is a cosine in the angle, which is why the shafts stay put as the
// radius changes and the capital swells out of them instead of sitting on them.
static void pierEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct pier_conf *c = (struct pier_conf *)user_data;

    const mfloat_t a = nu * (mfloat_t)M_PI * 2;
    const mfloat_t y = nv * c->h;
    const mfloat_t fy = y / c->h;

    mfloat_t r = c->rad;
    mfloat_t cluster = 0.26f;

    // ---- the base ----
    if (y < 1.35f) {
        const mfloat_t t = y / 1.35f;
        r *= 1 + 0.62f * pow(1 - t, 2.2f);
        r *= 1 + 0.10f * sstep(0.30f, 0.22f, t) + 0.07f * sstep(0.62f, 0.54f, t);
        cluster *= 0.45f + 0.55f * t;
    }

    // ---- the capital ----
    const mfloat_t d2t = c->h - y;
    if (d2t < 1.55f) {
        const mfloat_t t = 1 - d2t / 1.55f;
        // the bell, then the necking, then the abacus over the top of it
        r *= 1 + 0.50f * smooth01((t - 0.10f) / 0.62f) + 0.22f * sstep(0.80f, 0.90f, t);
        r *= 1 - 0.06f * sstep(0.0f, 0.14f, t) * sstep(0.30f, 0.16f, t);
        cluster = mixf(cluster, 0.06f, smooth01((t - 0.15f) / 0.5f));

        // the foliage on the bell, which at this distance is a texture with a
        // silhouette rather than leaves
        r *= 1 + 0.11f * smooth01((t - 0.14f) / 0.4f) * sstep(0.88f, 0.72f, t)
                * (0.4f + 0.6f * fbm2(a * 3.2f, t * 9.0f + c->seed, 3));
    }

    // ---- the shafts ----
    const mfloat_t lobe = pow(fabs(cos(a * c->shafts * 0.5f)), 0.55f);
    r *= 1 + cluster * lobe;

    // and the fillet between them
    r *= 1 - 0.045f * pow(clamp01(1 - lobe * 1.6f), 2.0f);

    // four hundred years of damp, which does not attack it evenly
    r *= 1 - 0.020f * fbm2(a * 2.4f + c->seed, y * 1.7f, 4)
           * sstep(0.0f, 0.30f, fy);

    const mfloat_t lean = c->lean * fy * fy;

    p[0] = cos(a) * r + lean;
    p[1] = y;
    p[2] = sin(a) * r;
    p[3] = 1;
}

// ---- a cell of vault ----
//
// Two barrels crossed at right angles, and the cell is the HIGHER of the two --
// which is what makes it a groin rather than a dome, and puts the creases on
// the diagonals where they belong. That single max() is why the diagonal ribs
// land in the crease exactly rather than nearly: the rib is the same archY,
// along the same diagonal, out of the same call. The boundaries fall out too --
// at v = +-1 the cell IS the transverse arch, and at u = +-1 it is the wall
// rib, so the four ribs of the cell are its own edges.
static void webEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct web_conf *c = (struct web_conf *)user_data;

    const mfloat_t x = c->x0 + (c->x1 - c->x0) * nu;
    const mfloat_t z = c->z0 + (c->z1 - c->z0) * nv;

    const mfloat_t u = (nu - 0.5f) * 2;
    const mfloat_t v = (nv - 0.5f) * 2;

    const mfloat_t ha = archY(u, c->rise, c->excess);
    const mfloat_t hb = archY(v, c->rise, c->excess);

    mfloat_t y = c->spring + maxf(ha, hb);

    // the webbing is laid in courses between the ribs and is domed a little
    // between them, which is the difference between a vault and a tent
    const mfloat_t dg = fabs(fabs(u) - fabs(v));
    y += 0.20f * smooth01(dg * 1.6f) * (1 - maxf(fabs(u), fabs(v)));

    // the courses themselves, running parallel to the ridge
    y += 0.012f * sin((fabs(u) > fabs(v) ? x : z) * 7.2f + c->seed);
    y += (fbm2(x * 2.2f + c->seed, z * 2.2f, 3) - 0.5f) * 0.045f;

    p[0] = x;
    p[1] = y;
    p[2] = z;
    p[3] = 1;
}

// ---- the wall, which is one function used twice ----
//
// Given a place on a wall it says how far that place stands proud of the
// nominal plane and what it is: a string course, a blind arch, a wall shaft,
// the splay of a window reveal, or plain ashlar. wallEval() displaces by the
// first and the shader paints the second, so a string course is a real ledge
// with real moss on top of it and a reveal is a real hole with the glass at the
// bottom of it.
struct wall_feat {
    mfloat_t off;                // metres proud of the plane, into the room
    mfloat_t shelf;              // 0..1 how horizontal a ledge this is
    mfloat_t recess;             // 0..1 how far inside a hole
    mfloat_t shaft;              // 0..1 part of a wall shaft
    mfloat_t rough;              // 0..1 broken masonry rather than dressed
};

static mfloat_t band(mfloat_t y, mfloat_t y0, mfloat_t y1, mfloat_t soft) {
    return sstep(y0 - soft, y0, y) * sstep(y1 + soft, y1, y);
}

// how far along the wall we are from the nearest pier, which is what every
// vertical feature in the building is hung off
static mfloat_t toPier(mfloat_t z) {
    const mfloat_t t = (PIER0_Z - z) / BAY_Z;
    return fabs(fract(t + 0.5f) - 0.5f) * BAY_Z;
}

static void wallFeat(const struct wall_conf *c, mfloat_t a, mfloat_t y, struct wall_feat *o) {
    o->off = 0;
    o->shelf = 0;
    o->recess = 0;
    o->shaft = 0;
    o->rough = 0;

    const int east = (c->plane == PL_EAST);
    const int aisle = (c->plane == PL_AISLE_S || c->plane == PL_AISLE_N);

    // ---- the ashlar ----
    // Courses about a foot deep with the vertical joints staggered, cut a
    // centimetre into the face. It is the finest thing in the building and it
    // is the reason to dice a wall below the pixel at all.
    const mfloat_t course = y / 0.335f;
    const int ci = (int)floor(course);
    const mfloat_t cf = fabs(fract(course) - 0.5f) * 2;
    const mfloat_t vj = fabs(fract(a / 0.72f + (mfloat_t)(ci & 1) * 0.5f) - 0.5f) * 2;

    o->off -= 0.014f * sstep(0.80f, 1.0f, cf);
    o->off -= 0.011f * sstep(0.86f, 1.0f, vj) * sstep(0.99f, 0.80f, cf);
    o->off += 0.006f * (fbm2(a * 2.6f + c->seed, y * 2.6f, 3) - 0.5f);

    if (east) {
        // ---- the east wall ----
        // A plinth, then the great window, and the wall either side of it
        // running up into what is left of the gable.
        o->off += 0.34f * sstep(2.30f, 2.05f, y);
        o->shelf = sstep(2.30f, 2.05f, y) * sstep(1.95f, 2.05f, y);

        const mfloat_t rw = 6.60f, ry0 = 5.20f, ry1 = 23.20f;
        const mfloat_t hw = rw * 0.5f;
        const mfloat_t rise = (ry1 - ry0) * 0.34f;
        const mfloat_t sy = ry1 - rise;

        mfloat_t half = hw;
        if (y > sy) {
            half = hw * archS(y - sy, rise, 0.30f);
        }

        const mfloat_t inside = sstep(half + 0.10f, half - 0.10f, fabs(a))
                              * sstep(ry0 - 0.10f, ry0 + 0.10f, y);

        o->off -= 0.62f * inside;
        o->recess = inside;

        // the hood over it and the sill under it
        o->off += 0.30f * sstep(half + 0.14f, half + 0.34f, fabs(a))
                        * sstep(half + 0.80f, half + 0.56f, fabs(a));
        o->shelf = maxf(o->shelf, sstep(ry0 - 0.34f, ry0 - 0.14f, y) * sstep(ry0, ry0 - 0.16f, y)
                                * sstep(half + 0.5f, half, fabs(a)));

        // and the gable above it has lost its coping
        o->rough = sstep(24.5f, 26.5f, y);
        o->off += 0.20f * o->rough * (fbm2(a * 1.4f + 4.0f, y * 1.4f, 4) - 0.5f);

        return;
    }

    if (aisle) {
        // ---- the outer wall of an aisle ----
        // A wall arcade along the bottom, a string course, then the windows.
        const mfloat_t z = a;
        const mfloat_t dp = toPier(z);

        // the vaulting shaft, in the corner of every bay
        o->shaft = sstep(0.50f, 0.26f, dp);
        o->off += 0.26f * o->shaft;

        // the blind arcading, which is the pointed arch again at a small size
        if (y < 3.60f) {
            const mfloat_t k = (PIER0_Z - z) / BAY_Z;
            const mfloat_t f = fract(k) * 4;
            const mfloat_t s = (fract(f) - 0.5f) * 2;

            const mfloat_t head = 1.10f + archY(s, 0.62f, 0.28f);
            const mfloat_t in = sstep(0.86f, 0.70f, fabs(s)) * sstep(head + 0.06f, head - 0.06f, y)
                              * sstep(0.85f, 1.00f, y);

            o->off -= 0.15f * in * (1 - o->shaft);
            o->recess = maxf(o->recess, in * 0.6f);
        }

        o->off += 0.17f * band(y, 4.10f, 4.36f, 0.10f);
        o->shelf = maxf(o->shelf, band(y, 4.16f, 4.34f, 0.06f));

        // ---- the window ----
        const mfloat_t cz = pierZ((int)floor((PIER0_Z - z) / BAY_Z)) - BAY_Z * 0.5f;
        const mfloat_t rw = 3.10f, ry0 = 5.00f, ry1 = 10.60f;
        const mfloat_t hw = rw * 0.5f;
        const mfloat_t rise = (ry1 - ry0) * 0.36f;
        const mfloat_t sy = ry1 - rise;

        mfloat_t half = hw;
        if (y > sy) {
            half = hw * archS(y - sy, rise, 0.28f);
        }

        const mfloat_t inside = sstep(half + 0.10f, half - 0.10f, fabs(z - cz))
                              * sstep(ry0 - 0.10f, ry0 + 0.10f, y);

        o->off -= 0.55f * inside;
        o->recess = maxf(o->recess, inside);

        o->shelf = maxf(o->shelf, sstep(ry0 - 0.30f, ry0 - 0.12f, y) * sstep(ry0, ry0 - 0.14f, y)
                                * sstep(half + 0.55f, half, fabs(z - cz)));
        o->off += 0.13f * sstep(ry0 - 0.34f, ry0 - 0.16f, y) * sstep(ry0 - 0.06f, ry0 - 0.20f, y);

        // the top of it is a ruin: the parapet has gone in places
        o->rough = sstep(AISLE_TOP - 1.6f, AISLE_TOP, y);
        o->off += 0.22f * o->rough * (fbm2(z * 1.1f + c->seed, y * 1.1f, 4) - 0.5f);

        return;
    }

    // ---- the wall above the arcade ----
    const mfloat_t z = a;
    const mfloat_t dp = toPier(z);

    // the vaulting shaft, running from the capital of the pier below it all the
    // way to the springing; it is the vertical that ties the three storeys
    // together and without it the elevation falls apart
    o->shaft = sstep(0.55f, 0.28f, dp);
    o->off += 0.34f * o->shaft;
    o->off += 0.10f * o->shaft * band(y, TRIF_Y1 + 0.2f, TRIF_Y1 + 0.5f, 0.12f);

    // the hood mould over the arcade arch, which follows the arch because it is
    // the same curve
    const mfloat_t arc = arcadeY(z);
    o->off += 0.17f * band(y, arc + 0.10f, arc + 0.42f, 0.08f);

    // ---- the string courses ----
    o->off += 0.20f * band(y, TRIF_Y0 - 0.30f, TRIF_Y0 - 0.05f, 0.09f);
    o->shelf = maxf(o->shelf, band(y, TRIF_Y0 - 0.26f, TRIF_Y0 - 0.07f, 0.05f));

    o->off += 0.20f * band(y, TRIF_Y1 + 0.05f, TRIF_Y1 + 0.30f, 0.09f);
    o->shelf = maxf(o->shelf, band(y, TRIF_Y1 + 0.08f, TRIF_Y1 + 0.28f, 0.05f));

    // ---- the triforium ----
    // A blind arcade of four openings to the bay: the same arch again, small,
    // and recessed enough to hold its own shadow.
    if (y > TRIF_Y0 && y < TRIF_Y1) {
        const mfloat_t k = (PIER0_Z - z) / BAY_Z;
        const mfloat_t f = fract(k) * 4;
        const mfloat_t s = (fract(f) - 0.5f) * 2;

        const mfloat_t head = TRIF_Y0 + 1.05f + archY(s, 0.86f, 0.30f);
        const mfloat_t in = sstep(0.84f, 0.66f, fabs(s))
                          * sstep(head + 0.05f, head - 0.05f, y)
                          * sstep(TRIF_Y0 + 0.22f, TRIF_Y0 + 0.38f, y);

        o->off -= 0.30f * in * (1 - o->shaft);
        o->recess = maxf(o->recess, in);
    }

    // ---- the clerestory ----
    const mfloat_t cz = bayCZ(c->bay);
    const mfloat_t rw = 2.90f;
    const mfloat_t hw = rw * 0.5f;
    const mfloat_t rise = (CLER_Y1 - CLER_Y0) * 0.34f;
    const mfloat_t sy = CLER_Y1 - rise;

    mfloat_t half = hw;
    if (y > sy) {
        half = hw * archS(y - sy, rise, 0.28f);
    }

    const mfloat_t inside = sstep(half + 0.12f, half - 0.12f, fabs(z - cz))
                          * sstep(CLER_Y0 - 0.10f, CLER_Y0 + 0.12f, y);

    o->off -= 0.58f * inside * (1 - o->shaft * 0.7f);
    o->recess = maxf(o->recess, inside);

    o->shelf = maxf(o->shelf, sstep(CLER_Y0 - 0.36f, CLER_Y0 - 0.14f, y)
                            * sstep(CLER_Y0 - 0.02f, CLER_Y0 - 0.18f, y)
                            * sstep(half + 0.60f, half, fabs(z - cz)));
    o->off += 0.14f * sstep(CLER_Y0 - 0.40f, CLER_Y0 - 0.18f, y)
                    * sstep(CLER_Y0 - 0.06f, CLER_Y0 - 0.22f, y);

    // the passage in the thickness of the wall, in front of the clerestory sill
    o->off += 0.22f * band(y, CLER_Y0 - 0.70f, CLER_Y0 - 0.42f, 0.08f);
}

// which way is into the room, for each face of the building
static void planeFrame(int plane, mfloat_t *base, mfloat_t *inward, mfloat_t *along) {
    switch (plane) {
        case PL_NAVE_S:  glm_vec3_copy((vec3){ NAVE_X, 0, 0 }, base);
                         glm_vec3_copy((vec3){ -1, 0, 0 }, inward);
                         glm_vec3_copy((vec3){ 0, 0, 1 }, along); break;
        case PL_NAVE_N:  glm_vec3_copy((vec3){ -NAVE_X, 0, 0 }, base);
                         glm_vec3_copy((vec3){ 1, 0, 0 }, inward);
                         glm_vec3_copy((vec3){ 0, 0, 1 }, along); break;
        case PL_AISLE_S: glm_vec3_copy((vec3){ AISLE_X, 0, 0 }, base);
                         glm_vec3_copy((vec3){ -1, 0, 0 }, inward);
                         glm_vec3_copy((vec3){ 0, 0, 1 }, along); break;
        case PL_AISLE_N: glm_vec3_copy((vec3){ -AISLE_X, 0, 0 }, base);
                         glm_vec3_copy((vec3){ 1, 0, 0 }, inward);
                         glm_vec3_copy((vec3){ 0, 0, 1 }, along); break;
        default:         glm_vec3_copy((vec3){ 0, 0, ZEAST }, base);
                         glm_vec3_copy((vec3){ 0, 0, 1 }, inward);
                         glm_vec3_copy((vec3){ 1, 0, 0 }, along); break;
    }
}

static void wallEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct wall_conf *c = (struct wall_conf *)user_data;

    const mfloat_t a = c->a0 + (c->a1 - c->a0) * nu;

    // the bottom edge of the wall above an arcade is the arch itself, so the
    // spandrel comes out the right shape without anything being cut
    mfloat_t y0 = c->y0, y1 = c->y1;
    if (c->spandrel) {
        // the bottom edge is the arcade arch and the top edge is the wall rib:
        // this sheet is exactly the lunette between them, so it can neither
        // leave a gap under the vault nor stand up through it
        y0 = spandrelFoot(a);

        const mfloat_t sv = (fract((PIER0_Z - a) / BAY_Z) - 0.5f) * 2;
        y1 = SPRING_Y + archY(sv, VAULT_RISE, VAULT_EXCESS) + 1.80f;
        y1 = maxf(y1, y0 + 0.6f);
    }

    const mfloat_t y = y0 + (y1 - y0) * nv;

    struct wall_feat f;
    wallFeat(c, a, y, &f);

    vec3 base, inward, along;
    planeFrame(c->plane, base, inward, along);

    p[0] = base[0] + along[0] * a + inward[0] * f.off;
    p[1] = y;
    p[2] = base[2] + along[2] * a + inward[2] * f.off;
    p[3] = 1;
}

// ---- a window, which is the tracery function as geometry ----
static mfloat_t openingMask(const struct win_conf *w, mfloat_t u, mfloat_t v) {
    const mfloat_t hw = w->wide * 0.5f;
    const mfloat_t x = (u - 0.5f) * w->wide;
    const mfloat_t y = v * w->high;

    const mfloat_t sy = w->sill_v * w->high;
    const mfloat_t rise = w->high - sy;

    mfloat_t half = hw;
    if (y > sy) {
        half = hw * archS(y - sy, rise, w->excess);
    }

    return sstep(half + 0.03f, half - 0.03f, fabs(x)) * sstep(-0.02f, 0.02f, y);
}

static void windowEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct window *w = (struct window *)user_data;

    const mfloat_t a = w->a0 + (w->a1 - w->a0) * nu;
    const mfloat_t y = w->y0 + (w->y1 - w->y0) * nv;

    const mfloat_t stone = traceryMask(&w->c, nu, nv);

    // the bars stand proud of the glass; the glass itself has sagged the way
    // very old glass does, which is what breaks the light coming through it
    mfloat_t off = stone * w->c.depth - w->c.sink;
    off += (1 - stone) * 0.014f * sin(nv * 31.0f + w->c.seed) * sin(nu * 17.0f);

    vec3 base, inward, along;
    planeFrame(w->plane, base, inward, along);

    p[0] = base[0] + along[0] * a + inward[0] * off;
    p[1] = y;
    p[2] = base[2] + along[2] * a + inward[2] * off;
    p[3] = 1;
}

// ---- things that grow ----
// ---- the leaf field ----
//
// For a place on a card: which leaf owns it, how far in from that leaf's edge
// it is, and how far the leaf stands out of the card's plane.
//
// The relief is the point of it. A card is a flat quad, so a clump of leaves
// cut out of one shares a single normal and every leaf on it is lit exactly the
// same -- which is what makes a bank of ivy read as a flat green lump however
// good the silhouette is. Here each leaf is a shallow dome tilted its own way,
// cardEval() displaces by it, and the shader's finite-difference normal picks
// the whole thing up for nothing: the leaves light individually, catch separate
// highlights, and the clump gets a surface instead of an outline.
struct leaf_hit {
    mfloat_t a;                  // coverage, 0 outside
    mfloat_t relief;             // out of the card's plane, in u units
    mfloat_t id;                 // which leaf, for its own colour
    mfloat_t edge;               // 0 at the rim, 1 at the middle of the blade
};

static void leafField(const struct card_conf *c, mfloat_t u, mfloat_t v, struct leaf_hit *o) {
    o->a = 0;
    o->relief = 0;
    o->id = 0;
    o->edge = 0;

    const mfloat_t cols = c->blades;
    const mfloat_t rows = c->blades * 1.7f;

    for (int dy = -1; dy <= 1; dy += 1) {
        for (int dx = -1; dx <= 1; dx += 1) {
            const mfloat_t gx = floor(u * cols) + (mfloat_t)dx;
            const mfloat_t gy = floor(v * rows) + (mfloat_t)dy;

            const mfloat_t h = hash2i((int)gx + 40, (int)gy + 40 + (int)(c->seed * 17.0f));
            if (h > 0.62f) {
                continue;
            }

            const mfloat_t h2 = hash1(h * 53.0f + c->seed);

            const mfloat_t cx = (gx + 0.25f + 0.5f * h) / cols;
            const mfloat_t cy = (gy + 0.25f + 0.5f * hash1(h * 31.0f)) / rows;

            const mfloat_t r = (0.55f + 0.45f * h) / cols * 0.56f;

            const mfloat_t dxr = (u - cx);
            const mfloat_t dyr = (v - cy) * (cols / rows);

            const mfloat_t ang = h * 6.283f;
            const mfloat_t rx = dxr * cos(ang) - dyr * sin(ang);
            const mfloat_t ry = dxr * sin(ang) + dyr * cos(ang);

            // an ivy leaf is a lobed heart, and the lobes are what make it
            // read at ten metres
            const mfloat_t th = atan2(ry, rx);
            const mfloat_t lobe = r * (0.80f + 0.30f * fabs(cos(th * 1.5f))
                                          - 0.24f * smooth01(cos(th + 1.57f) * 3.0f));

            const mfloat_t d = sqrt(rx * rx + ry * ry);
            const mfloat_t k = sstep(lobe, lobe * 0.86f, d);

            if (k <= o->a) {
                continue;
            }

            o->a = k;
            o->id = h * 0.61f + h2 * 0.39f;
            o->edge = clamp01(1 - d / (lobe + 1e-5f));

            // the dome, and the slant it sits at; the midrib is the crease down
            // the middle of it
            const mfloat_t dome = r * (0.42f + 0.70f * h2) * sqrt(o->edge);
            const mfloat_t slant = (rx * cos(ang * 2.3f) + ry * sin(ang * 2.3f))
                                 * (0.85f + 0.95f * h);
            const mfloat_t rib = -r * 0.20f * (1 - fabs(cos(th))) * o->edge;

            o->relief = dome + slant + rib;
        }
    }
}

static void cardEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct card_conf *c = (struct card_conf *)user_data;

    mfloat_t off = c->bend * nv * nv * c->h;

    if (c->kind == KIND_IVY || c->kind == KIND_LEAF) {
        // every leaf stands out of the card in its own direction, which is what
        // gives the clump a surface instead of a silhouette
        struct leaf_hit lh;
        leafField(c, nu, nv, &lh);

        off += lh.relief * c->w;
    } else {
        // and a blade curls out of plane rather than lying in it
        const mfloat_t bi = floor(nu * c->blades);
        const mfloat_t curl = (hash1(bi * 4.7f + c->seed) - 0.5f) * 2;

        off += curl * 0.16f * c->w * nv * nv;
    }

    p[0] = (nu - 0.5f) * c->w;
    p[1] = nv * c->h;
    p[2] = off;
    p[3] = 1;
}

// what is cut out of a card. Grass and fern are blades; ivy is a stem with
// leaves on it, which is a different silhouette and has to be, because ivy is
// the thing the eye recognises on a ruin.
static mfloat_t plantAlpha(const struct card_conf *c, mfloat_t u, mfloat_t v) {
    if (c->kind == KIND_IVY || c->kind == KIND_LEAF) {
        struct leaf_hit lh;
        leafField(c, u, v, &lh);

        mfloat_t k = lh.a;

        // the stems, which hold the leaves together into a curtain
        const mfloat_t sx = fabs(fract(u * c->blades * 0.5f + 0.5f) - 0.5f) * 2;
        k = maxf(k, sstep(0.97f, 1.0f, sx) * sstep(0.02f, 0.06f, v));

        return k;
    }

    // ---- blades ----
    const mfloat_t bu = u * c->blades;
    const mfloat_t bi = floor(bu);
    const mfloat_t t = bu - bi;

    const mfloat_t hh = 0.40f + 0.60f * hash1(bi * 1.7f + c->seed);
    if (v > hh) {
        return 0;
    }

    const mfloat_t vv = v / hh;
    const mfloat_t lean = (hash1(bi * 3.1f + c->seed) - 0.5f) * 1.5f;
    const mfloat_t centre = 0.5f + lean * vv * vv;
    const mfloat_t halfw = c->blade_w * (1 - vv * 0.90f)
                         * (0.55f + 0.45f * hash1(bi * 5.3f + c->seed));

    return smooth01((halfw - fabs(t - centre)) * 60.0f);
}

static void trunkEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct trunk_conf *c = (struct trunk_conf *)user_data;

    const mfloat_t a = nu * (mfloat_t)M_PI * 2;
    const mfloat_t t = nv;

    mfloat_t r = mixf(c->r1, c->r0, pow(t, 0.72f));
    r *= 1 + 0.18f * (fbm2(a * 3.0f + c->seed, t * 13.0f, 3) - 0.5f);
    r *= 1 + 0.10f * cos(a * 5.0f + t * 2.0f + c->seed);

    p[0] = cos(a) * r + c->lean_x * t * t * c->h;
    p[1] = t * c->h;
    p[2] = sin(a) * r + c->lean_z * t * t * c->h;
    p[3] = 1;
}

static mfloat_t figureRadius(const struct figure_conf *c, mfloat_t v) {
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

// an effigy: the same lathe, laid on its back on a tomb chest, with its hands
// together on its chest because they always are
static void effigyEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct figure_conf *c = (struct figure_conf *)user_data;

    const mfloat_t r = figureRadius(c, nv);
    const mfloat_t a = nu * (mfloat_t)M_PI * 2;

    mfloat_t rr = r;
    if (nv > 0.50f && nv < 0.70f) {
        rr *= 1 + 0.30f * clamp01(cos(a)) * sstep(0.50f, 0.56f, nv) * sstep(0.70f, 0.64f, nv);
    }

    p[0] = sin(a) * rr * 0.86f;
    p[1] = cos(a) * rr * 0.70f + 0.30f;
    p[2] = -nv * c->h;
    p[3] = 1;
}

static void birdBodyEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct bird_conf *c = (struct bird_conf *)user_data;

    const mfloat_t a = nu * (mfloat_t)M_PI * 2;
    const mfloat_t t = nv;

    mfloat_t r = sin(pow(t, 0.72f) * (mfloat_t)M_PI) * 0.19f;
    r *= 1 + 0.35f * sstep(0.10f, 0.02f, t);           // the head
    r += 0.012f;

    p[0] = cos(a) * r * c->len * 0.9f;
    p[1] = sin(a) * r * c->len * 0.78f;
    p[2] = (t - 0.42f) * c->len;
    p[3] = 1;
}

static void wingEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct bird_conf *c = (struct bird_conf *)user_data;

    const mfloat_t s = nu;
    const mfloat_t chord = c->len * (0.46f - 0.30f * s * s);

    p[0] = s * c->span * 0.5f;
    p[1] = -s * s * c->span * 0.10f;
    p[2] = (nv - 0.42f) * chord + s * chord * 0.35f;
    p[3] = 1;
}

// ============================================================================
// shading
// ============================================================================
static void clerestoryShader(mfloat_t *rgba, struct ryShader *shader, struct ryCamera *camera,
    struct ryShaderParams *params) {
    struct fx_data *data = (struct fx_data *)shader->user_data;

    const mfloat_t u = params->uv[0], v = params->uv[1];

    mfloat_t alpha = shader->transparent ? data->alpha : 1;

    // ---- the air ----
    if (data->kind == KIND_SHAFT) {
        // A slice of the beam. It does not know it is in a beam: it asks the
        // light function what is reaching this exact place, which is the same
        // question the water asks, so the shape in the air and the shape on the
        // floor are the same shape and a pier standing in the way cuts both.
        vec4 p0, wp;
        data->eval_geom(data->eval_user_data, p0, u, v);
        glm_mat4_mulv(data->model, p0, wp);

        vec3 tint;
        mfloat_t t = sunPath(wp, tint);

        if (t < 0.004f) {
            rgba[0] = rgba[1] = rgba[2] = rgba[3] = 0;
            return;
        }

        // the air is not uniform; it is a room full of drifting dust
        const mfloat_t d = 0.55f + 0.75f * fbm2(wp[0] * 0.55f + g_t * 0.20f,
            wp[1] * 0.42f + wp[2] * 0.30f, 4)
            // and it is air, so it stops at the water rather than carrying on
            // down through it
            * sstep(WATER_Y - 0.05f, WATER_Y + 0.55f, wp[1]);

        // the slice is a rectangle and the beam is not, so it is faded out at
        // its own edge; without this the oversize shows as a straight line
        // hanging in the air
        const mfloat_t edge = sstep(0.0f, 0.13f, u) * sstep(1.0f, 0.87f, u)
                            * sstep(0.0f, 0.13f, v) * sstep(1.0f, 0.87f, v);

        t *= data->k0 * d * edge;

        vec3 c = { SUN_R * tint[0], SUN_G * tint[1], SUN_B * tint[2] };
        const mfloat_t k = clamp01(t) * data->k1;

        rgba[0] = c[0] * k;
        rgba[1] = c[1] * k;
        rgba[2] = c[2] * k;
        rgba[3] = k;
        return;
    }

    if (data->kind == KIND_MOTE) {
        // Dust. It is everywhere in the building and it can only be seen where
        // the light is, which is why it is here: it is what makes a beam look
        // like it has something in it.
        const mfloat_t dx = (u - 0.5f) * 2, dy = (v - 0.5f) * 2;
        const mfloat_t r = clamp01(1 - sqrt(dx * dx + dy * dy));

        vec4 wp;
        glm_mat4_mulv(data->model, (vec4){ 0, 0, 0, 1 }, wp);

        vec3 tint;
        const mfloat_t t = sunPath(wp, tint);

        vec3 c = { 0.030f, 0.030f, 0.032f };
        for (int i = 0; i < 3; i += 1) {
            c[i] += (mfloat_t[3]){ SUN_R, SUN_G, SUN_B }[i] * tint[i] * t * 1.35f;
        }
        tonemap3(c);

        alpha *= pow(r, 1.6f);
        rgba[0] = c[0] * alpha; rgba[1] = c[1] * alpha;
        rgba[2] = c[2] * alpha; rgba[3] = alpha;
        return;
    }

    if (data->kind == KIND_GLOW) {
        const mfloat_t dx = (u - 0.5f) * 2, dy = (v - 0.5f) * 2;
        const mfloat_t r = clamp01(1 - sqrt(dx * dx + dy * dy));

        vec3 c = { data->emit[0], data->emit[1], data->emit[2] };
        tonemap3(c);

        alpha *= pow(r, data->k0);
        rgba[0] = c[0] * alpha; rgba[1] = c[1] * alpha;
        rgba[2] = c[2] * alpha; rgba[3] = alpha;
        return;
    }

    if (data->kind == KIND_DRIP) {
        const mfloat_t across = 1 - fabs(u - 0.5f) * 2;
        const mfloat_t along = sstep(0.0f, 0.20f, v) * sstep(1.0f, 0.80f, v);

        vec4 wp;
        glm_mat4_mulv(data->model, (vec4){ 0, 0, 0, 1 }, wp);

        vec3 tint;
        const mfloat_t t = sunPath(wp, tint);

        vec3 c = { 0.055f, 0.056f, 0.060f };
        for (int i = 0; i < 3; i += 1) {
            c[i] += (mfloat_t[3]){ SUN_R, SUN_G, SUN_B }[i] * tint[i] * t * 2.6f;
        }
        tonemap3(c);

        alpha *= pow(clamp01(across), 1.4f) * along;
        rgba[0] = c[0] * alpha; rgba[1] = c[1] * alpha;
        rgba[2] = c[2] * alpha; rgba[3] = alpha;
        return;
    }

    // ---- the glass ----
    if (data->kind == KIND_WINDOW) {
        struct window *w = (struct window *)data->eval_user_data;

        if (openingMask(&w->c, u, v) < 0.5f) {
            rgba[0] = rgba[1] = rgba[2] = rgba[3] = 0;
            return;
        }

        const mfloat_t stone = traceryMask(&w->c, u, v);

        vec3 c;
        if (stone > 0.5f) {
            // a bar, seen against its own window: nearly a silhouette, with
            // just enough coming round it to keep it stone
            const mfloat_t lit = 0.055f + 0.045f * (1 - stone);
            glm_vec3_copy((vec3){ lit * 1.05f, lit, lit * 0.92f }, c);

            vec3 amb = { 0, 0, 0 };
            vec4 wp;
            data->eval_geom(data->eval_user_data, wp, u, v);
            glm_vec3_copy((vec3){ 0, 0, 0 }, amb);
            glintDiffuse(wp, (vec3){ 0, 1, 0 }, 0.30f, 900.0f, amb);

            for (int i = 0; i < 3; i += 1) {
                c[i] += amb[i] * 0.35f;
            }
        } else {
            vec4 pane;
            const int glass = paneAt(&w->c, u, v, pane);
            const mfloat_t g = g_plane_gain[w->plane] * (glass ? 1.0f : 2.40f);

            for (int i = 0; i < 3; i += 1) {
                c[i] = pane[i] * g * (1 - pane[3] * 0.72f);
            }

            // the glass is not flat and it is not clean, so it does not read as
            // a constant even within one quarry
            const mfloat_t mott = 0.72f + 0.56f * fbm2(u * 26.0f + w->c.seed, v * 26.0f, 3);
            for (int i = 0; i < 3; i += 1) {
                c[i] *= mott;
            }
        }

        tonemap3(c);
        rgba[0] = c[0]; rgba[1] = c[1]; rgba[2] = c[2]; rgba[3] = 1;
        return;
    }

    // ---- everything solid ----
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

    // ---- the flood ----
    if (data->kind == KIND_WATER) {
        const mfloat_t open = holeOpen(wp);

        // Duckweed. It collects where the water is dead, which is the corners
        // and the lee of anything standing in it, and it is the only saturated
        // green in the frame.
        // Duckweed, which collects where the water is dead. Two scales of it:
        // without the second the aisles came out as lawn, because one threshold
        // on one noise gives one big connected blanket.
        const mfloat_t weed = smooth01((fbm2(wp[0] * 0.60f + 11.0f, wp[2] * 0.60f, 5) - 0.660f) * 7.0f)
                            * smooth01((fbm2(wp[0] * 3.10f, wp[2] * 3.10f + 5.0f, 4) - 0.400f) * 4.5f)
                            * (0.30f + 0.70f * smooth01((fabs(wp[0]) - 2.6f) * 0.35f));

        vec3 refl;
        vec3 rd;
        const mfloat_t d = glm_vec3_dot(viewDir, n);
        for (int i = 0; i < 3; i += 1) {
            rd[i] = viewDir[i] - 2 * d * n[i];
        }
        glm_vec3_normalize(rd);

        interiorLook(wp, rd, refl);


        // Fresnel, pulled deliberately short of the physical curve. The eye is
        // a foot and a half above a flat plane, so EVERY square inch of flood
        // in this frame is inside nine degrees of grazing, and honest Fresnel
        // at nine degrees is most of the way to a mirror. Physically right, and
        // it turns the nave floor into a sheet of slate: you cannot see into
        // the water anywhere, and a surface you cannot see into is not water,
        // it is a lid. Capped at eight tenths, the paving reads through it.
        const mfloat_t fres = 0.020f + 0.800f * pow(clamp01(1 - glm_vec3_dot(n, toEye)), 4.2f);

        // ---- how much water the eye is looking through ----
        //
        // This is the whole difference between a body of water and a sheet of
        // glass. Straight down it is the depth and the paving shows; along the
        // nave the ray runs for twenty metres inside it and nothing shows at
        // all. A constant alpha cannot do both, and with one the flood came out
        // as a transparent slab laid over the floor.
        const mfloat_t bed = floorY(wp[0], wp[2]);

        // past the shoreline there is no water, so there is no surface either
        if (bed > wp[1] - 0.002f) {
            rgba[0] = rgba[1] = rgba[2] = rgba[3] = 0;
            return;
        }

        const mfloat_t depth = wp[1] - bed;

        // and for the last hand's breadth before that it thins away rather than
        // stopping: a shoreline is where water runs out, not where it is cut
        const mfloat_t shore = smooth01(depth / 0.030f);
        const mfloat_t path = depth / maxf(fabs(viewDir[1]), 0.030f);

        // and the water is fairly clear -- it is a river that stopped moving,
        // not soup. What hides the bottom at distance should be the reflection,
        // which is a thing with structure in it, and not extinction, which is
        // a fog that gets there first and flattens everything.
        const mfloat_t trans = exp(-path * 0.230f);

        vec3 lit = { 0, 0, 0 };
        glintSpec(wp, n, toEye, 520.0f, 0.34f, lit);

        vec3 tint;
        const mfloat_t st = sunPath(wp, tint);
        if (st > 0.004f) {
            vec3 h;
            glm_vec3_add(g_sun, toEye, h);
            glm_vec3_normalize(h);

            const mfloat_t nh = clamp01(glm_vec3_dot(h, n));
            // Tight enough to be a glint and no tighter. At an exponent of
            // fourteen hundred it was landing on one micropolygon in fifty and
            // coming out as fireflies that eighteen passes could not average
            // away.
            const mfloat_t s = pow(nh, 620.0f) * st * 9.0f;

            lit[0] += SUN_R * tint[0] * s;
            lit[1] += SUN_G * tint[1] * s;
            lit[2] += SUN_B * tint[2] * s;
        }

        // what is standing in it. A pier goes into water, it does not sit on
        // it: there is a dark flare of scum and shadow round the foot of every
        // one of them and it is what welds the two together.
        const mfloat_t foot = contactAO(wp, n);

        // ---- the body ----
        // What the water scatters back out of itself over that path, which is
        // what a deep look into it comes back as.
        vec3 amb = { 0, 0, 0 };
        ambientTerm(wp, n, open, amb);

        const mfloat_t inscat = (1 - trans) * (0.30f + 0.70f * foot);

        vec3 vol;
        vol[0] = (0.058f * amb[0] + 0.010f) * inscat;
        vol[1] = (0.082f * amb[1] + 0.015f) * inscat;
        vol[2] = (0.052f * amb[2] + 0.009f) * inscat;

        // A beam standing on the water lights the water as well as the bed --
        // but only just. Water scatters very little back at you, and with this
        // an order of magnitude higher every pool of sunlight came out as a
        // flat pale slab lying on the surface. What the light is supposed to do
        // here it does on the BOTTOM, as caustics, where it has some structure.
        vol[0] += SUN_R * tint[0] * st * inscat * 0.055f;
        vol[1] += SUN_G * tint[1] * st * inscat * 0.080f;
        vol[2] += SUN_B * tint[2] * st * inscat * 0.065f;

        vec3 c;
        for (int i = 0; i < 3; i += 1) {
            c[i] = refl[i] * fres * (0.30f + 0.70f * foot)
                 + vol[i] * (1 - fres)
                 + lit[i] * foot;
        }

        // and the alpha is what did NOT get through: the reflected share plus
        // everything the water absorbed on the way down and back
        mfloat_t a = clamp01(fres + (1 - fres) * (1 - trans)) * shore;

        if (weed > 0.02f) {
            const mfloat_t grain = 0.55f + 0.75f * fbm2(wp[0] * 22.0f, wp[2] * 22.0f, 3);

            vec3 g = { 0.042f * grain, 0.082f * grain, 0.026f * grain };
            for (int i = 0; i < 3; i += 1) {
                g[i] *= amb[i] + 0.15f;
                g[i] += (mfloat_t[3]){ SUN_R, SUN_G, SUN_B }[i] * tint[i] * st
                      * (mfloat_t[3]){ 0.030f, 0.058f, 0.018f }[i] * SUN_I;
                c[i] = mixf(c[i], g[i], weed);
            }

            a = mixf(a, 0.94f, weed);
        }

        applyHaze(c, dist, viewDir);
        tonemap3(c);

        rgba[0] = c[0] * a; rgba[1] = c[1] * a;
        rgba[2] = c[2] * a; rgba[3] = a;
        return;
    }

    // ---- what this surface is ----
    vec4 base = { data->albedo[0], data->albedo[1], data->albedo[2], 1 };
    vec3 emit = { 0, 0, 0 };

    mfloat_t hold = 1;                       // how well it holds a deposit
    mfloat_t gloss = 0;
    mfloat_t occ = 1;
    mfloat_t wrap = 0;                       // leaves are thin and let light past
    mfloat_t fill = 1;                       // and they are lit from every side

    const mfloat_t grime = fbm2(wp[0] * 1.9f + data->seed, wp[1] * 1.9f + wp[2] * 0.7f, 4);
    const mfloat_t fine = fbm2(wp[0] * 8.0f, wp[1] * 8.0f + wp[2] * 3.0f + data->seed, 3);

    switch (data->kind) {
        case KIND_STONE:
        case KIND_PIER:
        case KIND_RIB:
        case KIND_EFFIGY: {
            const mfloat_t k = (0.62f + 0.62f * grime) * (0.80f + 0.34f * fine);
            base[0] = 0.315f * k;
            base[1] = 0.292f * k;
            base[2] = 0.252f * k;

            // the soot of every candle ever lit in here, which collects in the
            // hollows and above anything that stands out of the wall
            base[0] *= 1 - 0.34f * smooth01((grime - 0.62f) * 4.0f);
            base[1] *= 1 - 0.36f * smooth01((grime - 0.62f) * 4.0f);
            base[2] *= 1 - 0.34f * smooth01((grime - 0.62f) * 4.0f);

            if (data->kind == KIND_STONE && data->eval_geom == wallEval) {
                struct wall_conf *wc = (struct wall_conf *)data->eval_user_data;
                const mfloat_t a = (wc->plane == PL_EAST) ? p0[0] : p0[2];

                struct wall_feat f;
                wallFeat(wc, a, p0[1], &f);

                hold = 0.35f + 0.90f * f.shelf;
                occ *= 1 - 0.55f * f.recess;

                // dressed stone where it was dressed, rubble where the wall has
                // come apart
                base[0] = mixf(base[0], base[0] * 0.82f, f.rough);
                base[1] = mixf(base[1], base[1] * 0.80f, f.rough);
                base[2] = mixf(base[2], base[2] * 0.78f, f.rough);
            } else {
                hold = 0.55f;
            }
        } break;

        case KIND_WEB: {
            // where the cell has come down, it has come down in pieces, and the
            // edge of what is left is torn along a course rather than cut
            if (data->k0 > 0) {
                const mfloat_t tear = fbm2(u * 3.4f + data->seed, v * 3.4f, 4)
                                    + 0.14f * (fbm2(u * 15.0f, v * 15.0f + data->seed, 2) - 0.5f);

                if (tear < data->k0) {
                    rgba[0] = rgba[1] = rgba[2] = rgba[3] = 0;
                    return;
                }
            }

            // the webbing between the ribs is thin stone rendered in plaster,
            // and it is the palest thing in the building
            const mfloat_t k = (0.62f + 0.60f * grime) * (0.76f + 0.40f * fine);
            base[0] = 0.235f * k;
            base[1] = 0.218f * k;
            base[2] = 0.190f * k;

            // and it is streaked with everything that has run down it
            const mfloat_t run = fbm2(wp[0] * 5.0f + data->seed, wp[2] * 0.6f, 4);
            const mfloat_t s = smooth01((run - 0.55f) * 3.5f);
            for (int i = 0; i < 3; i += 1) {
                base[i] *= 1 - 0.38f * s;
            }

            hold = 0.20f;
        } break;

        case KIND_FLOOR: {
            const mfloat_t k = (0.60f + 0.62f * grime);
            base[0] = 0.235f * k;
            base[1] = 0.242f * k;
            base[2] = 0.205f * k;

            // the joints, which is what makes a floor read as laid rather than
            // poured, and the only thing carrying the perspective down there
            const mfloat_t sx = fabs(fract(p0[0] / 1.15f) - 0.5f) * 2;
            const mfloat_t sz = fabs(fract(p0[2] / 1.15f + 0.37f) - 0.5f) * 2;
            const mfloat_t joint = maxf(sstep(0.84f, 0.99f, sx), sstep(0.84f, 0.99f, sz));

            for (int i = 0; i < 3; i += 1) {
                base[i] *= 1 - 0.45f * joint;
            }

            // and where the river banked up on it, it is not paving any more
            const mfloat_t mud = smooth01((siltAt(p0[0], p0[2]) - 0.16f) * 7.0f);

            base[0] = mixf(base[0], 0.128f * (0.55f + 0.80f * grime), mud);
            base[1] = mixf(base[1], 0.116f * (0.55f + 0.80f * grime), mud);
            base[2] = mixf(base[2], 0.092f * (0.55f + 0.80f * grime), mud);

            hold = 0.62f + 0.38f * mud;
            gloss = 0.15f * (1 - mud * 0.7f);
        } break;

        case KIND_RUBBLE: {
            const mfloat_t k = (0.60f + 0.68f * grime) * (0.78f + 0.36f * fine);
            base[0] = 0.290f * k;
            base[1] = 0.270f * k;
            base[2] = 0.234f * k;
            hold = 0.80f;
        } break;

        case KIND_BARK:
        case KIND_TIMBER: {
            const mfloat_t k = 0.55f + 0.70f * fine;
            base[0] = 0.108f * k;
            base[1] = 0.090f * k;
            base[2] = 0.070f * k;
            hold = 0.65f;
        } break;

        case KIND_IVY:
        case KIND_LEAF:
        case KIND_FROND: {
            struct card_conf *cc = (struct card_conf *)data->eval_user_data;
            const mfloat_t a = plantAlpha(cc, u, v);

            if (a < 0.5f) {
                rgba[0] = rgba[1] = rgba[2] = rgba[3] = 0;
                return;
            }

            // Which leaf this is, so that it can be its own colour. Keyed to
            // the column, as it was, a whole vertical strip of a card came out
            // one flat green and the clump read as a painted lump.
            mfloat_t age, mid = 1;

            if (data->kind == KIND_FROND) {
                age = hash1(data->seed * 3.3f + floor(u * cc->blades) * 1.7f);
            } else {
                struct leaf_hit lh;
                leafField(cc, u, v, &lh);

                age = lh.id;

                // and a leaf is darker in the middle than at its rim, because
                // the middle of it is under the one in front
                mid = 0.72f + 0.42f * (1 - lh.edge);
            }

            if (data->kind == KIND_FROND) {
                base[0] = mixf(0.098f, 0.158f, age) * (0.7f + 0.6f * fine);
                base[1] = mixf(0.176f, 0.228f, age) * (0.7f + 0.6f * fine);
                base[2] = mixf(0.064f, 0.086f, age) * (0.7f + 0.6f * fine);
            } else {
                // ivy on a north wall is nearly black, and that is what stops
                // it reading as moss painted on the stone
                base[0] = mixf(0.048f, 0.122f, age) * (0.78f + 0.44f * fine) * mid;
                base[1] = mixf(0.104f, 0.178f, age) * (0.78f + 0.44f * fine) * mid;
                base[2] = mixf(0.042f, 0.070f, age) * (0.78f + 0.44f * fine) * mid;

                // and one leaf in seven has turned, which is most of what stops
                // a wall of ivy reading as one colour
                const mfloat_t dead = smooth01((age - 0.84f) * 7.0f);

                base[0] = mixf(base[0], 0.185f, dead);
                base[1] = mixf(base[1], 0.125f, dead);
                base[2] = mixf(base[2], 0.040f, dead);
            }

            // A leaf is one cell thick. Backlit it goes to the colour of the
            // light coming through it, which with the sun where it is means the
            // ivy on the south arcade is the brightest green in the frame.
            // A leaf is lit from both sides and from every direction at once:
            // it is thin, it is glossy, and it is sitting in a thicket of other
            // leaves all bouncing light at it. Left on the same ambient as
            // masonry, a curtain of ivy on a face turned away from the windows
            // came out as a black blob with a hard edge.
            wrap = 1;
            fill = 1.55f;
            hold = 0;
            gloss = 0.25f;
        } break;

        case KIND_BIRD: {
            const mfloat_t k = 0.55f + 0.55f * fine;
            base[0] = 0.075f * k;
            base[1] = 0.072f * k;
            base[2] = 0.080f * k;
            hold = 0;
        } break;

        default: break;
    }

    // ---- what has grown on it ----
    if (hold > 0) {
        mfloat_t algae, moss;
        deposit(wp, n, hold, data->seed, &algae, &moss);

        // black algae to the tide line, and it is still wet
        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(base[i], base[i] * 0.22f, algae);
        }
        base[1] *= 1 + 0.10f * algae;
        gloss = maxf(gloss, algae * 0.85f);

        // and moss above it
        const mfloat_t mg = 0.72f + 0.55f * fine;
        base[0] = mixf(base[0], 0.052f * mg, moss);
        base[1] = mixf(base[1], 0.115f * mg, moss);
        base[2] = mixf(base[2], 0.040f * mg, moss);

        occ *= contactAO(wp, n);

        // The waterline: a dark wet band where a thing goes into the flood. It
        // has to be narrow AND it has to know where the shore is -- on a bed
        // this shallowly sloped, a band keyed to height alone paints six metres
        // of dry nave black.
        const mfloat_t wl = (1 - sstep(0.0f, 0.055f, fabs(wp[1] - WATER_Y)))
                          * sstep(WATER_Y + 0.02f, WATER_Y - 0.06f, floorY(wp[0], wp[2]));
        for (int i = 0; i < 3; i += 1) {
            base[i] *= 1 - 0.45f * wl;
        }
        gloss = maxf(gloss, wl * 0.9f);
    }

    // ---- the light ----
    const mfloat_t open = holeOpen(wp);

    vec3 acc = { 0, 0, 0 };
    ambientTerm(wp, n, open, acc);
    for (int i = 0; i < 3; i += 1) {
        acc[i] *= occ * fill;
    }

    const mfloat_t ndl = glm_vec3_dot(n, g_sun);

    if (ndl > 0 || wrap > 0) {
        vec3 tint;
        const mfloat_t t = sunPath(wp, tint);

        if (t > 0.003f) {
            const mfloat_t lambert = clamp01(ndl);
            const mfloat_t through = wrap * clamp01(-ndl) * 0.95f;

            mfloat_t k = (lambert + through) * t * SUN_I;

            // Under the flood the sun arrives through a moving surface, so it
            // arrives as a web rather than as a wash. This is the one term that
            // says there is water over the paving rather than in front of it.
            if (wp[1] < WATER_Y) {
                k *= 0.24f + 3.00f * caustic(wp[0], wp[2]);
            }

            acc[0] += SUN_R * tint[0] * k;
            acc[1] += SUN_G * tint[1] * k;
            acc[2] += SUN_B * tint[2] * k;

            if (gloss > 0 && ndl > 0) {
                vec3 h;
                glm_vec3_add(g_sun, toEye, h);
                glm_vec3_normalize(h);

                const mfloat_t nh = clamp01(glm_vec3_dot(h, n));
                const mfloat_t s = pow(nh, 40.0f + 320.0f * gloss) * gloss * t * SUN_I * 0.75f;

                acc[0] += SUN_R * tint[0] * s;
                acc[1] += SUN_G * tint[1] * s;
                acc[2] += SUN_B * tint[2] * s;
            }
        }
    }

    vec3 c;
    for (int i = 0; i < 3; i += 1) {
        c[i] = base[i] * acc[i] + emit[i];
    }

    // a wet surface also has the windows in it
    if (gloss > 0.25f) {
        vec3 lit = { 0, 0, 0 };
        glintSpec(wp, n, toEye, 60.0f + 260.0f * gloss, 0.11f * gloss, lit);

        for (int i = 0; i < 3; i += 1) {
            c[i] += lit[i];
        }
    }

    // ---- under the flood ----
    if (wp[1] < WATER_Y) {
        underwater(c, WATER_Y - wp[1], open);
    }

    applyHaze(c, dist, viewDir);
    tonemap3(c);

    rgba[0] = c[0] * alpha;
    rgba[1] = c[1] * alpha;
    rgba[2] = c[2] * alpha;
    rgba[3] = alpha;
}

// ============================================================================
// the building
// ============================================================================
static struct fx_object *addObject(struct rySceneNode *node,
    void (*eval)(void *, mfloat_t *, mfloat_t, mfloat_t), void *eval_ud,
    int kind, enum BlendMode blend, int transparent, mfloat_t alpha,
    mfloat_t rate, mint_t dice, mfloat_t *pos, mfloat_t *scale, mfloat_t *rot) {
    if (g_item_count >= FX_MAX_OBJECTS) {
        fprintf(stderr, "clerestory: out of object slots (%d)\n", FX_MAX_OBJECTS);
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
    glm_vec3_copy((vec3){ 0.300f, 0.280f, 0.244f }, it->data->albedo);
    glm_vec3_copy((vec3){ 1, 1, 1 }, it->data->emit);
    glm_mat4_identity(it->data->model);

    it->shader = ry_newShader(clerestoryShader);
    it->shader->mode = FILL;
    it->shader->side = DOUBLE;
    it->shader->shading = FLAT;
    it->shader->blend = blend;
    it->shader->transparent = transparent;
    it->shader->depth_test = 1;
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

static void addOccluder(mfloat_t x, mfloat_t y, mfloat_t z, mfloat_t rad, mfloat_t weight) {
    if (g_occluder_count >= OCCLUDERS) {
        return;
    }

    struct occluder *o = &g_occluder[g_occluder_count++];

    glm_vec3_copy((vec3){ x, y, z }, o->pos);
    o->rad = rad;
    o->weight = weight;
}

static void addBlocker(mfloat_t x0, mfloat_t y0, mfloat_t z0,
    mfloat_t x1, mfloat_t y1, mfloat_t z1) {
    if (g_blocker_count >= BLOCKERS) {
        return;
    }

    struct blocker *b = &g_blocker[g_blocker_count++];

    glm_vec3_copy((vec3){ x0, y0, z0 }, b->lo);
    glm_vec3_copy((vec3){ x1, y1, z1 }, b->hi);
}

static struct fx_object *addBloom(mfloat_t *pos, mfloat_t r, mfloat_t *color,
    mfloat_t falloff, mfloat_t alpha) {
    struct fx_object *o = addObject(g_scene, billboardEval, NULL, KIND_GLOW, ADDITIVE, 1, alpha,
        1.6f, 22, pos, (vec3){ r, r, r }, NULL);

    glm_vec3_copy(color, o->data->emit);
    o->data->k0 = falloff;
    o->grid->step_u = 1.0f / 9.0f;
    o->grid->step_v = 1.0f / 9.0f;
    o->shader->shading = SMOOTH;
    o->shader->alpha_test = 0.003f;

    return o;
}

static struct fx_object *addRod(mfloat_t *a, mfloat_t *b, mfloat_t rad, mfloat_t sag,
    int kind, mint_t dice) {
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

// the one arch primitive, which is most of the building
static struct fx_object *addArch(mfloat_t *a, mfloat_t *b, mfloat_t rise, mfloat_t excess,
    mfloat_t rad, mfloat_t roll, mfloat_t t0, mfloat_t t1, int kind, mint_t dice) {
    if (g_arch_count >= (int)(sizeof(g_arch) / sizeof(g_arch[0]))) {
        return &g_items[0];
    }

    struct arch_conf *c = &g_arch[g_arch_count++];

    glm_vec3_copy(a, c->a);
    glm_vec3_copy(b, c->b);
    c->rise = rise;
    c->excess = excess;
    c->rad = rad;
    c->roll = roll;
    c->t0 = t0;
    c->t1 = t1;
    c->seed = hash1((mfloat_t)g_arch_count * 7.1f) * 20.0f;

    struct fx_object *o = addObject(g_scene, archEval, c, kind, NORMAL, 0, 1,
        shade_rate, dice, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
    o->data->normal_eps = 0.0025f;
    o->data->normal_eps_v = 0.0025f;

    return o;
}

static void addCard(mfloat_t x, mfloat_t y, mfloat_t z, mfloat_t yaw,
    mfloat_t w, mfloat_t h, mfloat_t bend, mfloat_t blades, mfloat_t blade_w,
    int kind, mfloat_t seed) {
    if (g_card_count >= (int)(sizeof(g_card) / sizeof(g_card[0]))) {
        return;
    }

    struct card_conf *c = &g_card[g_card_count++];

    c->w = w; c->h = h; c->bend = bend;
    c->blades = blades;
    c->blade_w = blade_w;
    c->seed = seed;
    c->kind = kind;

    struct fx_object *o = addObject(g_scene, cardEval, c, kind, NORMAL, 0, 1,
        shade_rate * 0.85f, 340, (vec3){ x, y, z }, (vec3){ 1, 1, 1 }, (vec3){ 0, yaw, 0 });

    o->shader->alpha_test = 0.5f;
    o->data->normal_eps = 0.006f;
    o->data->normal_eps_v = 0.006f;
    o->data->seed = seed;
}

// ---- the windows ----
static void addWindow(int plane, mfloat_t a0, mfloat_t a1, mfloat_t y0, mfloat_t y1,
    int lights, int foil, mfloat_t intact, mfloat_t seed, mint_t dice) {
    if (g_win_count >= (int)(sizeof(g_win) / sizeof(g_win[0]))) {
        return;
    }

    struct window *w = &g_win[g_win_count];

    w->plane = plane;
    w->a0 = a0; w->a1 = a1;
    w->y0 = y0; w->y1 = y1;

    w->c.wide = a1 - a0;
    w->c.high = y1 - y0;
    w->c.sill_v = 1 - ((y1 - y0) > 12.0f ? 0.34f : 0.35f);
    w->c.excess = 0.30f;
    w->c.lights = lights;
    w->c.foil = foil;
    w->c.bar = (y1 - y0) > 12.0f ? 0.115f : 0.075f;
    w->c.quarry = (y1 - y0) > 12.0f ? 0.30f : 0.20f;
    w->c.depth = (y1 - y0) > 12.0f ? 0.16f : 0.11f;
    w->c.sink = (plane == PL_EAST) ? 0.60f : ((plane == PL_NAVE_S || plane == PL_NAVE_N) ? 0.56f : 0.53f);
    w->c.intact = intact;
    w->c.seed = seed;

    g_wlist[plane][g_wcount[plane]++] = g_win_count;
    g_win_count += 1;

    struct fx_object *o = addObject(g_scene, windowEval, w, KIND_WINDOW, NORMAL, 0, 1,
        shade_rate * 0.85f, dice, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
    o->shader->alpha_test = 0.5f;
    o->data->normal_eps = 0.0016f;
    o->data->normal_eps_v = 0.0016f;
}

// ---- the flood, and what is under it ----
static void buildGround(void) {
    static const mfloat_t zs[] = { 12.0f, 7.0f, 2.0f, -3.5f, -10.0f, -18.0f,
                                  -27.0f, -37.0f, -48.0f, ZEAST - 0.4f };
    static const mfloat_t xs[] = { -AISLE_X - 0.4f, -NAVE_X - 0.9f, -NAVE_X + 0.9f,
                                   NAVE_X - 0.9f, NAVE_X + 0.9f, AISLE_X + 0.4f };

    const int zn = (int)(sizeof(zs) / sizeof(zs[0])) - 1;
    const int xn = (int)(sizeof(xs) / sizeof(xs[0])) - 1;

    for (int j = 0; j < zn; j += 1) {
        for (int i = 0; i < xn; i += 1) {
            if (g_patch_count + 2 >= (int)(sizeof(g_patch) / sizeof(g_patch[0]))) {
                return;
            }

            struct patch_conf *f = &g_patch[g_patch_count++];
            f->x0 = xs[i]; f->x1 = xs[i + 1];
            f->z0 = zs[j]; f->z1 = zs[j + 1];

            struct fx_object *o = addObject(g_scene, floorEval, f, KIND_FLOOR,
                NORMAL, 0, 1, shade_rate * 1.5f, 620, (vec3){ 0, 0, 0 },
                (vec3){ 1, 1, 1 }, NULL);
            o->data->normal_eps = 0.030f / (f->x1 - f->x0);
            o->data->normal_eps_v = 0.030f / fabs(f->z1 - f->z0);

            struct patch_conf *g = &g_patch[g_patch_count++];
            *g = *f;

            struct fx_object *w = addObject(g_scene, waterEval, g, KIND_WATER,
                NORMAL, 1, 1, shade_rate, 900, (vec3){ 0, 0, 0 },
                (vec3){ 1, 1, 1 }, NULL);

            // Two things at once. In uv, a wide patch and a narrow one next to
            // it were sampling the same water two different distances apart and
            // coming back with two different normals -- at this grazing an
            // angle, two different reflections and a hard seam straight down
            // the nave. And the step has to be SHORT: at two centimetres it
            // straddled the finest ripple and averaged it out, which left a
            // sheet of glass that gave back every patch of window light on the
            // far wall as a hard-edged plate lying on the surface. At six
            // millimetres the ripple survives into the normal and the same
            // patch arrives as a shimmer, which is what water does with it.
            w->data->normal_eps = 0.006f / (g->x1 - g->x0);
            w->data->normal_eps_v = 0.006f / fabs(g->z1 - g->z0);
            w->shader->alpha_test = 0.004f;
        }
    }
}

// ---- the arcade ----
static void buildArcade(void) {
    for (int s = -1; s <= 1; s += 2) {
        const mfloat_t px = (mfloat_t)s * NAVE_X;

        for (int i = 0; i <= BAYS; i += 1) {
            const mfloat_t z = pierZ(i);

            // it stands on the paving, which slopes, so its foot has to be
            // asked where the paving is rather than told
            const mfloat_t foot = floorY(px, z) - 0.06f;

            struct pier_conf *c = &g_pier[g_pier_count++];
            c->h = CAP_Y - foot;
            c->rad = PIER_R;
            c->shafts = 8;
            c->seed = hash1((mfloat_t)(i * 3 + s) * 5.7f) * 30.0f;
            c->lean = (hash1((mfloat_t)i * 2.3f + (mfloat_t)s) - 0.5f) * 0.07f;

            if (g_pier_at_count < (int)(sizeof(g_pier_at) / sizeof(g_pier_at[0]))) {
                glm_vec3_copy((vec3){ px, foot, z }, g_pier_at[g_pier_at_count].pos);
                g_pier_at[g_pier_at_count].c = c;
                g_pier_at_count += 1;
            }

            struct fx_object *o = addObject(g_scene, pierEval, c, KIND_PIER, NORMAL, 0, 1,
                shade_rate, 640, (vec3){ px, foot, z },
                (vec3){ 1, 1, 1 }, NULL);
            o->data->normal_eps = 0.0016f;
            o->data->normal_eps_v = 0.0016f;

            addOccluder(px, maxf(foot, WATER_Y), z, PIER_R * 2.1f, 0.85f);
            addBlocker(px - PIER_R * 1.2f, foot, z - PIER_R * 1.2f,
                       px + PIER_R * 1.2f, CAP_Y, z + PIER_R * 1.2f);

            // the vaulting shaft, standing on the capital and running up the
            // wall to the springing of the vault
            if (i < BAYS) {
                addRod((vec3){ px - (mfloat_t)s * 0.34f, CAP_Y + 0.2f, z },
                       (vec3){ px - (mfloat_t)s * 0.34f, SPRING_Y + 0.4f, z },
                       0.19f, 0, KIND_STONE, 200);
            }

            if (i == BAYS) {
                continue;
            }

            // ---- the arch ----
            const mfloat_t za = z - PIER_R * 0.95f;
            const mfloat_t zb = pierZ(i + 1) + PIER_R * 0.95f;

            // three orders of moulding, each a little further in
            for (int k = 0; k < 3; k += 1) {
                const mfloat_t off = (mfloat_t)s * (0.30f - (mfloat_t)k * 0.22f);

                addArch((vec3){ px + off, CAP_Y, za }, (vec3){ px + off, CAP_Y, zb },
                    ARCADE_RISE - (mfloat_t)k * 0.02f, ARCADE_EXCESS,
                    0.20f - (mfloat_t)k * 0.03f, 1.0f - (mfloat_t)k * 0.25f,
                    0, 1, KIND_RIB, 420);
            }
        }
    }
}

// ---- the walls ----
static void buildWalls(void) {
    for (int s = -1; s <= 1; s += 2) {
        const int nave_plane = s > 0 ? PL_NAVE_S : PL_NAVE_N;
        const int aisle_plane = s > 0 ? PL_AISLE_S : PL_AISLE_N;

        for (int b = 0; b < BAYS; b += 1) {
            const mfloat_t z0 = pierZ(b + 1), z1 = pierZ(b);

            // the wall above the arcade: spandrel, triforium, clerestory
            struct wall_conf *w = &g_wall[g_wall_count++];
            w->plane = nave_plane;
            w->a0 = z0; w->a1 = z1;
            w->y0 = CAP_Y; w->y1 = CLER_Y1 + 2.6f;
            w->seed = hash1((mfloat_t)(b * 7 + s) * 3.1f) * 30.0f;
            w->spandrel = 1;
            w->bay = b;

            struct fx_object *o = addObject(g_scene, wallEval, w, KIND_STONE, NORMAL, 0, 1,
                shade_rate, 900, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
            o->data->normal_eps = 0.0011f;
            o->data->normal_eps_v = 0.0011f;

            // the outer wall of the aisle behind it
            struct wall_conf *a = &g_wall[g_wall_count++];
            a->plane = aisle_plane;
            a->a0 = z0; a->a1 = z1;
            a->y0 = FLOOR_Y - 0.2f; a->y1 = AISLE_TOP;
            a->seed = hash1((mfloat_t)(b * 11 + s) * 5.3f) * 30.0f;
            a->spandrel = 0;
            a->bay = b;

            struct fx_object *p = addObject(g_scene, wallEval, a, KIND_STONE, NORMAL, 0, 1,
                shade_rate, 900, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
            p->data->normal_eps = 0.0011f;
            p->data->normal_eps_v = 0.0011f;

            // ---- the glass ----
            const mfloat_t cz = bayCZ(b);
            const mfloat_t intact = 0.92f - 0.42f * smooth01(((mfloat_t)b - 4.0f) / 4.0f);

            addWindow(nave_plane, cz - 1.45f, cz + 1.45f, CLER_Y0, CLER_Y1,
                3, 1, intact, hash1((mfloat_t)(b * 5 + s) * 9.1f) * 40.0f, 520);

            addWindow(aisle_plane, cz - 1.55f, cz + 1.55f, 5.00f, 10.60f,
                2, 1, intact * 0.92f, hash1((mfloat_t)(b * 13 + s) * 4.7f) * 40.0f, 380);
        }
    }

    // ---- the east wall, and the great window in it ----
    for (int i = 0; i < 3; i += 1) {
        static const mfloat_t xs[] = { -AISLE_X - 0.5f, -3.6f, 3.6f, AISLE_X + 0.5f };

        struct wall_conf *w = &g_wall[g_wall_count++];
        w->plane = PL_EAST;
        w->a0 = xs[i]; w->a1 = xs[i + 1];
        w->y0 = FLOOR_Y - 0.2f; w->y1 = 27.5f;
        w->seed = 3.7f + (mfloat_t)i;
        w->spandrel = 0;
        w->bay = 0;

        struct fx_object *o = addObject(g_scene, wallEval, w, KIND_STONE, NORMAL, 0, 1,
            shade_rate, 900, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
        o->data->normal_eps = 0.0011f;
        o->data->normal_eps_v = 0.0011f;
    }

    addWindow(PL_EAST, -3.30f, 3.30f, 5.20f, 23.20f, 5, 1, 0.80f, 17.0f, 1100);
}

// ---- the vault ----
//
// Nine cells of it, of which three are in the water. Each cell is one web
// object and its own four ribs, and both come out of archY, so the ribs are in
// the creases rather than near them.
static void buildVault(void) {
    g_hole_z0 = pierZ(FALLEN_B + 1) - 0.6f;
    g_hole_z1 = pierZ(FALLEN_A) + 0.6f;

    for (int b = 0; b < BAYS; b += 1) {
        const mfloat_t z0 = pierZ(b + 1), z1 = pierZ(b);

        mfloat_t fallen = 0;
        if (b >= FALLEN_A && b <= FALLEN_B) {
            fallen = 0.82f;
        } else if (b == FALLEN_A - 1 || b == FALLEN_B + 1) {
            fallen = 0.30f;
        }

        struct web_conf *c = &g_web[g_web_count++];
        c->x0 = -NAVE_X; c->x1 = NAVE_X;
        c->z0 = z0; c->z1 = z1;
        c->spring = SPRING_Y;
        c->rise = VAULT_RISE;
        c->excess = VAULT_EXCESS;
        c->seed = hash1((mfloat_t)b * 6.1f) * 30.0f;

        struct fx_object *o = addObject(g_scene, webEval, c, KIND_WEB, NORMAL, 0, 1,
            shade_rate * 1.25f, 640, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
        o->data->k0 = fallen;
        o->data->normal_eps = 0.0022f;
        o->data->normal_eps_v = 0.0022f;
        o->shader->alpha_test = 0.5f;

        // ---- the ribs ----
        // The two diagonals, which ARE the cell along u = v. A rib that has
        // lost its web usually survives, so the fallen bays keep theirs and it
        // is the best thing in the frame: four ribs standing over nothing.
        const mfloat_t keep = fallen > 0.5f ? 0.86f : 1.0f;

        addArch((vec3){ -NAVE_X, SPRING_Y, z0 }, (vec3){ NAVE_X, SPRING_Y, z1 },
            VAULT_RISE, VAULT_EXCESS, 0.19f, 1.0f, 0, keep, KIND_RIB, 560);
        addArch((vec3){ -NAVE_X, SPRING_Y, z1 }, (vec3){ NAVE_X, SPRING_Y, z0 },
            VAULT_RISE, VAULT_EXCESS, 0.19f, 1.0f, 1 - keep, 1, KIND_RIB, 560);

        // the transverse arch on the west edge of the cell
        addArch((vec3){ -NAVE_X, SPRING_Y, z1 }, (vec3){ NAVE_X, SPRING_Y, z1 },
            VAULT_RISE, VAULT_EXCESS, 0.24f, 1.0f, 0, 1, KIND_RIB, 520);

        // and the wall ribs down either side
        for (int s = -1; s <= 1; s += 2) {
            addArch((vec3){ (mfloat_t)s * NAVE_X, SPRING_Y, z0 },
                    (vec3){ (mfloat_t)s * NAVE_X, SPRING_Y, z1 },
                    VAULT_RISE, VAULT_EXCESS, 0.15f, 0.7f, 0, 1, KIND_RIB, 420);
        }

        // the boss where they cross
        if (fallen < 0.5f) {
            struct box_conf *bx = &g_box[g_box_count++];
            bx->w = 0.34f; bx->h = 0.30f; bx->d = 0.34f;
            bx->e1 = 0.75f; bx->e2 = 0.65f;

            addObject(g_scene, rubbleEval, bx, KIND_RIB, NORMAL, 0, 1, shade_rate, 160,
                (vec3){ 0, SPRING_Y + VAULT_RISE - 0.18f, (z0 + z1) * 0.5f },
                (vec3){ 1, 1, 1 }, NULL);
        }

        // ---- the aisles, which are vaulted lower and darker ----
        for (int s = -1; s <= 1; s += 2) {
            struct web_conf *a = &g_web[g_web_count++];
            a->x0 = (mfloat_t)s * NAVE_X; a->x1 = (mfloat_t)s * AISLE_X;
            a->z0 = z0; a->z1 = z1;
            a->spring = AISLE_SPRING;
            a->rise = AISLE_RISE;
            a->excess = VAULT_EXCESS;
            a->seed = hash1((mfloat_t)(b * 3 + s) * 8.3f) * 30.0f;

            struct fx_object *w = addObject(g_scene, webEval, a, KIND_WEB, NORMAL, 0, 1,
                shade_rate * 1.4f, 420, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
            w->data->normal_eps = 0.0026f;
            w->data->normal_eps_v = 0.0026f;

            const mfloat_t xa = (mfloat_t)s * NAVE_X, xb = (mfloat_t)s * AISLE_X;

            addArch((vec3){ xa, AISLE_SPRING, z0 }, (vec3){ xb, AISLE_SPRING, z1 },
                AISLE_RISE, VAULT_EXCESS, 0.13f, 0.8f, 0, 1, KIND_RIB, 300);
            addArch((vec3){ xa, AISLE_SPRING, z1 }, (vec3){ xb, AISLE_SPRING, z0 },
                AISLE_RISE, VAULT_EXCESS, 0.13f, 0.8f, 0, 1, KIND_RIB, 300);
            addArch((vec3){ xa, AISLE_SPRING, z1 }, (vec3){ xb, AISLE_SPRING, z1 },
                AISLE_RISE, VAULT_EXCESS, 0.15f, 0.8f, 0, 1, KIND_RIB, 300);
        }
    }
}

// ---- what came down with the vault ----
static void buildRubble(void) {
    // the heap in the nave, under the hole: three cells of ashlar, in the water
    for (int i = 0; i < 150; i += 1) {
        const mfloat_t f = (mfloat_t)i;

        const mfloat_t along = hash1(f * 1.7f);
        const mfloat_t z = mixf(g_hole_z1 + 2.0f, g_hole_z0 - 2.0f, along);
        const mfloat_t heap = exp(-pow((z - (g_hole_z0 + g_hole_z1) * 0.5f) / 9.0f, 2.0f));

        const mfloat_t x = (hash1(f * 3.1f) - 0.5f) * 2 * (NAVE_X + 1.4f * hash1(f * 5.3f));
        const mfloat_t r = 0.22f + 0.55f * hash1(f * 7.9f) * (0.45f + 0.75f * heap);

        const mfloat_t y = floorY(x, z) + 0.10f + r * 0.55f
                         + heap * 1.65f * hash1(f * 11.3f) * hash1(f * 2.9f);

        struct box_conf *b = &g_box[g_box_count++];
        b->w = r * (0.7f + 0.9f * hash1(f * 13.7f));
        b->h = r * (0.4f + 0.5f * hash1(f * 17.1f));
        b->d = r * (0.7f + 0.9f * hash1(f * 19.3f));
        b->e1 = 0.34f; b->e2 = 0.30f;

        struct fx_object *o = addObject(g_scene, rubbleEval, b, KIND_RUBBLE, NORMAL, 0, 1,
            shade_rate, 220, (vec3){ x, y, z }, (vec3){ 1, 1, 1 },
            (vec3){ (hash1(f * 23.1f) - 0.5f) * 1.2f, hash1(f * 29.7f) * 6.283f,
                    (hash1(f * 31.1f) - 0.5f) * 1.2f });
        o->data->normal_eps = 0.004f;
        o->data->normal_eps_v = 0.004f;

        addOccluder(x, y, z, r * 1.5f, 0.55f);

        if (r > 0.55f && y > WATER_Y) {
            addBlocker(x - b->w, y - b->h, z - b->d, x + b->w, y + b->h, z + b->d);
        }
    }

    // ---- and what is standing up out of the flood ----
    //
    // The single most useful population in the frame. A sheet of water with
    // nothing coming through it is a plate; put two hundred stones through it
    // and it is a flood, because every one of them is a place where the eye can
    // see the surface end against something.
    for (int i = 0; i < 210; i += 1) {
        const mfloat_t f = (mfloat_t)i + 1200.0f;

        const mfloat_t x = (hash1(f * 1.7f) - 0.5f) * 2 * (AISLE_X - 0.6f);
        const mfloat_t z = mixf(2.0f, ZEAST + 2.0f, hash1(f * 2.3f));

        // a single block close to the lens is a lump of geometry rather than a
        // piece of a building, and it reads as one
        if ((x - cam_pos[0]) * (x - cam_pos[0]) + (z - cam_pos[2]) * (z - cam_pos[2])
            < 12.0f * 12.0f) {
            continue;
        }

        const mfloat_t bed = floorY(x, z);
        const mfloat_t deep = WATER_Y - bed;

        // only where it can actually break the surface
        if (deep < 0.02f || deep > 0.62f) {
            continue;
        }

        const mfloat_t r = deep * (0.55f + 0.95f * hash1(f * 3.1f));

        struct box_conf *b = &g_box[g_box_count++];
        b->w = r * (0.9f + 1.1f * hash1(f * 5.3f));
        b->h = r * (0.55f + 0.75f * hash1(f * 7.9f));
        b->d = r * (0.9f + 1.1f * hash1(f * 11.3f));
        b->e1 = 0.36f; b->e2 = 0.32f;

        struct fx_object *o = addObject(g_scene, rubbleEval, b, KIND_RUBBLE, NORMAL, 0, 1,
            shade_rate, 200, (vec3){ x, bed + b->h * 0.62f, z }, (vec3){ 1, 1, 1 },
            (vec3){ (hash1(f * 13.7f) - 0.5f) * 0.7f, hash1(f * 17.1f) * 6.283f,
                    (hash1(f * 19.3f) - 0.5f) * 0.7f });
        o->data->normal_eps = 0.004f;
        o->data->normal_eps_v = 0.004f;

        addOccluder(x, bed, z, r * 1.6f, 0.40f);
    }

    // and the odd block everywhere else, because a ruin does not tidy itself
    for (int i = 0; i < 46; i += 1) {
        const mfloat_t f = (mfloat_t)i + 400.0f;

        const mfloat_t x = (hash1(f * 2.3f) - 0.5f) * 2 * (AISLE_X - 0.8f);
        const mfloat_t z = mixf(10.0f, ZEAST + 2.0f, hash1(f * 3.7f));

        if ((x - cam_pos[0]) * (x - cam_pos[0]) + (z - cam_pos[2]) * (z - cam_pos[2])
            < 13.0f * 13.0f) {
            continue;
        }

        const mfloat_t r = 0.16f + 0.34f * hash1(f * 5.1f);

        struct box_conf *b = &g_box[g_box_count++];
        b->w = r * 1.3f; b->h = r * 0.5f; b->d = r * 1.1f;
        b->e1 = 0.38f; b->e2 = 0.34f;

        addObject(g_scene, rubbleEval, b, KIND_RUBBLE, NORMAL, 0, 1, shade_rate, 160,
            (vec3){ x, floorY(x, z) + 0.16f + r * 0.4f, z }, (vec3){ 1, 1, 1 },
            (vec3){ 0, hash1(f * 7.3f) * 6.283f, (hash1(f * 11.9f) - 0.5f) * 0.5f });

        addOccluder(x, floorY(x, z) + 0.3f, z, r * 1.4f, 0.35f);
    }
}

// ---- what has grown since ----
static void buildGreen(void) {
    // Ivy, which comes in at the bottom of something and works up it.
    //
    // Two things this has to get right and did not. It has to TOUCH: a card at
    // a fixed radius off a pier hangs in the air wherever the pier is thinner
    // than that, and a pier is a cluster of shafts with a base and a capital,
    // so it is thinner than that nearly everywhere. It asks pierEval where the
    // stone actually is and sits two centimetres off it. And the leaves have to
    // be BIG: at eight per card they came out under a pixel each at fifteen
    // metres, which is not ivy, it is noise with a green cast.
    for (int i = 0; i < 360; i += 1) {
        const mfloat_t f = (mfloat_t)i;

        const mfloat_t s = hash1(f * 1.3f) < 0.62f ? -1.0f : 1.0f;
        const mfloat_t pick = hash1(f * 2.1f);

        mfloat_t x, y, z, yaw;
        const mfloat_t up = pow(hash1(f * 3.9f), 1.7f);

        if (pick < 0.46f && g_pier_at_count > 0) {
            // round a pier, on the pier
            int k = (int)(hash1(f * 5.1f) * (mfloat_t)g_pier_at_count);
            k = k < 0 ? 0 : (k >= g_pier_at_count ? g_pier_at_count - 1 : k);

            const mfloat_t nu = hash1(f * 7.3f);
            const mfloat_t a = nu * (mfloat_t)M_PI * 2;
            const mfloat_t nv = 0.02f + up * 0.80f;

            vec4 lp;
            pierEval(g_pier_at[k].c, lp, nu, nv);

            // the evaluated point itself, nudged out along the radius; taking a
            // radius out of it instead loses the lean the pier is built with
            x = g_pier_at[k].pos[0] + lp[0] + cos(a) * 0.025f;
            y = g_pier_at[k].pos[1] + lp[1];
            z = g_pier_at[k].pos[2] + lp[2] + sin(a) * 0.025f;

            // the card's own normal is +z, so this turns it to face outwards
            yaw = 1.5708f - a;
        } else if (pick < 0.78f) {
            // the outer wall of an aisle, on the wall
            z = mixf(PIER0_Z + 1.0f, ZEAST + 1.5f, hash1(f * 9.7f));
            y = WATER_Y - 0.05f + up * 8.6f;

            struct wall_conf wc;
            wc.plane = s > 0 ? PL_AISLE_S : PL_AISLE_N;
            wc.a0 = 0; wc.a1 = 1; wc.y0 = 0; wc.y1 = 1;
            wc.seed = 0; wc.spandrel = 0; wc.bay = 0;

            struct wall_feat wf;
            wallFeat(&wc, z, y, &wf);

            // a window is a hole: the wall steps back half a metre there, and a
            // card following it lands in the middle of the opening with the
            // glass behind it and nothing under it
            if (wf.recess > 0.12f) {
                continue;
            }

            x = s * (AISLE_X - wf.off - 0.03f);
            yaw = s > 0 ? -1.5708f : 1.5708f;
        } else {
            // and the spandrels, which it can only have reached by way of the
            // pier next to them
            z = mixf(PIER0_Z + 1.0f, ZEAST + 1.5f, hash1(f * 11.3f));
            y = arcadeY(z) + 0.35f + up * 4.2f;

            struct wall_conf wc;
            wc.plane = s > 0 ? PL_NAVE_S : PL_NAVE_N;
            wc.a0 = 0; wc.a1 = 1; wc.y0 = 0; wc.y1 = 1;
            wc.seed = 0; wc.spandrel = 1;
            wc.bay = (int)((PIER0_Z - z) / BAY_Z);

            struct wall_feat wf;
            wallFeat(&wc, z, y, &wf);

            if (wf.recess > 0.12f) {
                continue;
            }

            x = s * (NAVE_X - wf.off - 0.03f);
            yaw = s > 0 ? -1.5708f : 1.5708f;
        }

        // and nothing within a few metres of the lens, where one card is a
        // green wall across the corner of the frame
        if ((x - cam_pos[0]) * (x - cam_pos[0]) + (z - cam_pos[2]) * (z - cam_pos[2])
            < 8.5f * 8.5f) {
            continue;
        }

        const mfloat_t w = 0.52f + 0.72f * hash1(f * 13.1f);

        addCard(x, y, z, yaw + (hash1(f * 17.3f) - 0.5f) * 0.45f,
            w, w * (1.1f + 1.0f * hash1(f * 19.7f)), (hash1(f * 23.3f) - 0.5f) * 0.08f,
            3.4f + 2.2f * hash1(f * 29.1f), 0.11f, KIND_IVY, hash1(f * 31.7f) * 40.0f);
    }

    // ---- the ledges ----
    //
    // Every string course and every window sill in the building has something
    // growing out of it -- but ONLY where there is one. A sill exists for the
    // width of its window and no further, and a card planted at sill height in
    // the middle of a blank bay is a clump of weed hanging in clear air a
    // storey up. So this asks the same wallFeat() the wall was modelled with
    // whether there is a shelf at that exact place, and how far it sticks out,
    // and puts the plant on it.
    for (int i = 0; i < 620; i += 1) {
        const mfloat_t f = (mfloat_t)i + 900.0f;

        const mfloat_t s = hash1(f * 1.9f) < 0.5f ? -1.0f : 1.0f;
        const mfloat_t z = mixf(PIER0_Z + 1.0f, ZEAST + 1.5f, hash1(f * 2.3f));

        const mfloat_t pick = hash1(f * 3.1f);

        struct wall_conf wc;
        mfloat_t planex, y;

        if (pick < 0.58f) {
            wc.plane = s > 0 ? PL_NAVE_S : PL_NAVE_N;
            wc.spandrel = 1;
            planex = NAVE_X;
            y = (pick < 0.24f) ? 12.03f : ((pick < 0.42f) ? 14.88f : 15.70f);
        } else {
            wc.plane = s > 0 ? PL_AISLE_S : PL_AISLE_N;
            wc.spandrel = 0;
            planex = AISLE_X;
            y = (pick < 0.82f) ? 4.25f : 4.78f;
        }

        wc.a0 = 0; wc.a1 = 1; wc.y0 = 0; wc.y1 = 1;
        wc.seed = 0;
        wc.bay = (int)((PIER0_Z - z) / BAY_Z);

        struct wall_feat wf;
        wallFeat(&wc, z, y, &wf);

        if (wf.shelf < 0.35f) {
            continue;
        }

        // on the ledge, a little back from its front edge
        const mfloat_t x = s * (planex - wf.off * 0.55f);
        const mfloat_t h = 0.26f + 0.48f * hash1(f * 5.7f);

        addCard(x, y - 0.06f, z, hash1(f * 7.1f) * 3.1416f, h * 1.5f, h, s * 0.22f,
            11.0f + 7.0f * hash1(f * 9.3f), 0.100f, KIND_FROND,
            hash1(f * 11.1f) * 40.0f);
    }

    // and everything at the waterline, in the silt against the walls and on top
    // of every stone that is standing out of the flood
    for (int i = 0; i < 620; i += 1) {
        const mfloat_t f = (mfloat_t)i + 2000.0f;

        const mfloat_t x = (hash1(f * 1.7f) - 0.5f) * 2 * (AISLE_X - 0.5f);
        const mfloat_t z = mixf(9.0f, ZEAST + 1.5f, pow(hash1(f * 2.9f), 0.75f));

        // out of the traffic in the dry part -- nothing colonises the middle of
        // a floor while there is a wall to do it against -- but anywhere at all
        // on a bank, which is where it would be
        const mfloat_t fy = floorY(x, z);
        const mfloat_t bank = siltAt(x, z);

        if (z > -6.0f && fabs(x) < 2.9f && bank < 0.15f) {
            continue;
        }

        // and only where it is shallow enough to stand up out of it
        if (fy < WATER_Y - 0.11f) {
            continue;
        }

        const mfloat_t h = 0.24f + 0.60f * hash1(f * 3.3f);

        // Planted a few centimetres INTO the paving. A card is flat and the
        // floor is not -- joints, the worn channel, silt -- so one pinned to
        // the floor height of its own centre has both its ends in the air. It
        // is the cheapest fix in the file and the most obvious when missing.
        addCard(x, fy - 0.07f, z, hash1(f * 5.9f) * 3.1416f, h * 1.7f, h,
            (hash1(f * 7.7f) - 0.5f) * 0.3f, 13.0f + 9.0f * hash1(f * 9.9f), 0.105f,
            KIND_FROND, hash1(f * 13.3f) * 40.0f);
    }
}

// ---- the tree ----
//
// An ash, seeded in the rubble under the hole about thirty years ago, which is
// what happens to a building with no roof.
static void buildTree(void) {
    // off the axis, so it does not stand in front of the great window, which
    // is the one thing in here the eye is going to look for
    const mfloat_t tx = -3.05f, tz = (g_hole_z0 + g_hole_z1) * 0.5f + 4.5f;
    const mfloat_t ty = floorY(tx, tz) + 1.15f;

    struct trunk_conf *t = &g_trunk[g_trunk_count++];
    t->h = 7.4f; t->r0 = 0.10f; t->r1 = 0.30f;
    t->lean_x = 0.016f; t->lean_z = -0.008f;
    t->seed = 4.7f;

    struct fx_object *o = addObject(g_scene, trunkEval, t, KIND_BARK, NORMAL, 0, 1,
        shade_rate, 420, (vec3){ tx, ty, tz }, (vec3){ 1, 1, 1 }, NULL);
    o->data->normal_eps = 0.0022f;
    o->data->normal_eps_v = 0.0022f;

    addBlocker(tx - 0.6f, ty, tz - 0.6f, tx + 0.6f, ty + 7.4f, tz + 0.6f);
    addOccluder(tx, ty, tz, 1.2f, 0.7f);

    for (int i = 0; i < 36; i += 1) {
        const mfloat_t f = (mfloat_t)i;
        const mfloat_t up = 0.38f + 0.58f * hash1(f * 1.7f);
        const mfloat_t a = hash1(f * 3.1f) * 6.283f;
        const mfloat_t len = 1.4f + 2.4f * hash1(f * 5.3f);

        const mfloat_t bx = tx + t->lean_x * up * up * t->h;
        const mfloat_t by = ty + up * t->h;
        const mfloat_t bz = tz + t->lean_z * up * up * t->h;

        vec3 a0 = { bx, by, bz };
        vec3 a1 = { bx + cos(a) * len, by + len * (0.55f + 0.5f * hash1(f * 7.1f)),
                    bz + sin(a) * len };

        addRod(a0, a1, 0.055f + 0.045f * hash1(f * 9.7f), 0.10f, KIND_BARK, 130);

        // The leaves, which are cards facing every way at once -- but hung ON
        // the bough. Scattered by most of their own width, as they were, half
        // of them end up in clear air with nothing under them and the tree
        // reads as a cloud of litter.
        for (int k = 0; k < 17; k += 1) {
            const mfloat_t g = f * 23.0f + (mfloat_t)k;
            const mfloat_t m = 0.30f + 0.70f * hash1(g * 2.3f);

            // Small clusters. At nearly two metres across with two leaves to
            // the side, one card's "leaves" were half a metre wide -- twelve
            // pixels each at this distance, which is why the canopy read as a
            // handful of blobs while everything else in the frame was resolving
            // ashlar joints. Three times as many cards, a third the size, and
            // the leaves come out about a hand across.
            addCard(mixf(a0[0], a1[0], m) + (hash1(g * 3.7f) - 0.5f) * 0.42f,
                    mixf(a0[1], a1[1], m) + (hash1(g * 5.1f) - 0.5f) * 0.34f - 0.14f,
                    mixf(a0[2], a1[2], m) + (hash1(g * 7.3f) - 0.5f) * 0.42f,
                    hash1(g * 9.1f) * 6.283f, 0.92f, 0.80f,
                    (hash1(g * 11.3f) - 0.5f) * 0.3f, 3.6f, 0.13f, KIND_LEAF,
                    hash1(g * 13.9f) * 40.0f);
        }
    }

    // the buddleia that has got into the vault break, sixty feet up
    for (int i = 0; i < 90; i += 1) {
        const mfloat_t f = (mfloat_t)i + 700.0f;

        const mfloat_t s = hash1(f * 1.3f) < 0.5f ? -1.0f : 1.0f;
        const mfloat_t z = mixf(g_hole_z0 - 1.0f, g_hole_z1 + 1.0f, hash1(f * 2.7f));

        addCard(s * (NAVE_X - 0.28f), SPRING_Y + 1.2f + 7.5f * hash1(f * 3.9f), z,
            hash1(f * 5.1f) * 3.1416f, 0.95f, 0.85f, -s * 0.25f, 3.4f, 0.12f,
            KIND_LEAF, hash1(f * 7.7f) * 40.0f);
    }
}

// ---- a tomb, in the north aisle, which is where they are ----
static void buildTomb(void) {
    const mfloat_t tx = -(NAVE_X + AISLE_X) * 0.5f, tz = -19.5f;

    struct box_conf *b = &g_box[g_box_count++];
    b->w = 1.05f; b->h = 0.62f; b->d = 2.30f;
    b->e1 = 0.10f; b->e2 = 0.10f;

    const mfloat_t tby = floorY(tx, tz) + 0.60f;

    addObject(g_scene, boxEval, b, KIND_STONE, NORMAL, 0, 1, shade_rate, 320,
        (vec3){ tx, tby, tz }, (vec3){ 1, 1, 1 }, NULL);

    struct figure_conf *fg = &g_figure[g_figure_count++];
    fg->h = 1.82f; fg->girth = 1.10f; fg->bulk = 0.030f; fg->seed = 3.1f;

    struct fx_object *o = addObject(g_scene, effigyEval, fg, KIND_EFFIGY, NORMAL, 0, 1,
        shade_rate, 380, (vec3){ tx, tby + 0.62f, tz + 0.95f },
        (vec3){ 1, 1, 1 }, NULL);
    o->data->normal_eps = 0.0022f;
    o->data->normal_eps_v = 0.0022f;

    addOccluder(tx, tby, tz, 1.8f, 0.75f);
    addBlocker(tx - 1.1f, tby - 0.7f, tz - 2.4f, tx + 1.1f, tby + 1.0f, tz + 2.4f);

    // the timbers of the roof that came down with the vault, standing in the
    // water at whatever angle they landed
    for (int i = 0; i < 14; i += 1) {
        const mfloat_t f = (mfloat_t)i;

        const mfloat_t x = (hash1(f * 1.9f) - 0.5f) * 2 * NAVE_X;
        const mfloat_t z = mixf(g_hole_z0, g_hole_z1, hash1(f * 3.3f));
        const mfloat_t a = hash1(f * 5.7f) * 6.283f;
        const mfloat_t len = 2.2f + 3.6f * hash1(f * 7.1f);
        const mfloat_t tilt = 0.25f + 0.85f * hash1(f * 9.3f);

        const mfloat_t ry = floorY(x, z);

        addRod((vec3){ x, ry, z },
               (vec3){ x + cos(a) * len * tilt, ry + 0.35f + len * (1 - tilt * 0.7f),
                       z + sin(a) * len * tilt },
               0.075f + 0.05f * hash1(f * 11.7f), 0, KIND_TIMBER, 180);
    }
}

// ---- the beams ----
//
// A stack of slices standing square across the sun, walking away from the
// window that made them. None of them is told what shape to be.
struct shaft_inst {
    struct rySceneNode *node;
    vec3 origin;
    mfloat_t t, step;
};

static struct shaft_inst g_sh[260];
static int g_sh_count = 0;

static void addShaftRun(mfloat_t *origin, mfloat_t w, mfloat_t h, mfloat_t t0, mfloat_t t1,
    int n, mfloat_t density) {
    const mfloat_t step = (t1 - t0) / (mfloat_t)n;

    for (int i = 0; i < n; i += 1) {
        if (g_sh_count >= (int)(sizeof(g_sh) / sizeof(g_sh[0]))
            || g_shaft_count >= (int)(sizeof(g_shaft) / sizeof(g_shaft[0]))) {
            return;
        }

        const mfloat_t at = t0 + ((mfloat_t)i + 0.5f) * step;

        // A slice standing a couple of metres in front of the lens is a sheet
        // of fog across the whole frame rather than a beam in it, so the run
        // stops short of the camera.
        vec3 c0;
        for (int k = 0; k < 3; k += 1) {
            c0[k] = origin[k] + g_beam[k] * at - cam_pos[k];
        }
        if (glm_vec3_norm2(c0) < 13.5f * 13.5f) {
            continue;
        }

        struct shaft_conf *c = &g_shaft[g_shaft_count++];
        c->w = w; c->h = h;

        struct rySceneNode *node = ry_newSceneNode();
        ry_addSceneNode(g_scene, node);

        struct fx_object *o = addObject(node, shaftEval, c, KIND_SHAFT, ADDITIVE, 1, 1,
            shade_rate * 3.4f, 70, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);

        o->data->k0 = 1.0f;
        o->data->k1 = density;
        o->shader->alpha_test = 0.0025f;

        struct shaft_inst *s = &g_sh[g_sh_count++];
        s->node = node;
        glm_vec3_copy(origin, s->origin);
        s->t = at;
        s->step = step;
    }
}

static void buildShafts(void) {
    // the great east window, which is the one that reaches all the way up the
    // nave to the camera
    addShaftRun((vec3){ 0.4f, 14.0f, ZEAST + 0.5f }, 20.0f, 20.0f, 1.0f, 22.0f, 18, 0.044f);

    // and one off every clerestory window on the south side
    for (int b = 0; b < BAYS; b += 1) {
        addShaftRun((vec3){ NAVE_X - 0.4f, (CLER_Y0 + CLER_Y1) * 0.5f, bayCZ(b) },
            7.0f, 7.0f, 0.6f, 25.0f, 18, 0.044f);
    }

    // and the broad one coming through the hole where the vault was
    addShaftRun((vec3){ 0, VAULT_TOP - 0.5f, (g_hole_z0 + g_hole_z1) * 0.5f },
        22.0f, 22.0f, 1.0f, 31.0f, 20, 0.030f);
}

// ---- the dust ----
static void buildMotes(void) {
    for (int i = 0; i < MOTES; i += 1) {
        const mfloat_t f = (mfloat_t)i;

        vec3 p;

        if (hash1(f * 1.3f) < 0.72f) {
            // most of it put where it will be seen: inside a beam
            const mfloat_t pick = hash1(f * 2.7f);

            vec3 o;
            mfloat_t w, h, tmax;

            if (pick < 0.45f) {
                glm_vec3_copy((vec3){ 0.6f, 14.0f, ZEAST + 0.6f }, o);
                w = 8.4f; h = 20.0f; tmax = 21.0f;
            } else if (pick < 0.85f) {
                const int b = (int)(hash1(f * 3.9f) * BAYS);
                glm_vec3_copy((vec3){ NAVE_X - 0.4f, (CLER_Y0 + CLER_Y1) * 0.5f,
                                      bayCZ(b < BAYS ? b : BAYS - 1) }, o);
                w = 3.8f; h = 8.0f; tmax = 24.0f;
            } else {
                glm_vec3_copy((vec3){ 0, VAULT_TOP - 0.5f,
                                      (g_hole_z0 + g_hole_z1) * 0.5f }, o);
                w = 10.0f; h = 22.0f; tmax = 30.0f;
            }

            const mfloat_t t = hash1(f * 5.1f) * tmax;
            const mfloat_t su = (hash1(f * 7.3f) - 0.5f) * w;
            const mfloat_t sv = (hash1(f * 9.7f) - 0.5f) * h;

            for (int k = 0; k < 3; k += 1) {
                p[k] = o[k] + g_beam[k] * t + g_beam_u[k] * su + g_beam_v[k] * sv;
            }
        } else {
            p[0] = (hash1(f * 11.3f) - 0.5f) * 2 * AISLE_X;
            p[1] = WATER_Y + 0.4f + hash1(f * 13.7f) * 22.0f;
            p[2] = mixf(11.0f, ZEAST + 1.0f, hash1(f * 17.1f));
        }

        if (p[1] < WATER_Y + 0.15f) {
            continue;
        }

        const mfloat_t r = 0.012f + 0.020f * hash1(f * 19.3f);

        struct rySceneNode *node = ry_newSceneNode();
        ry_addSceneNode(g_scene, node);

        struct fx_object *o = addObject(node, moteEval, NULL, KIND_MOTE, ADDITIVE, 1,
            0.85f, 2.6f, 8, (vec3){ 0, 0, 0 }, (vec3){ r, r, r }, NULL);
        o->grid->step_u = 1.0f / 5.0f;
        o->grid->step_v = 1.0f / 5.0f;
        o->shader->shading = SMOOTH;
        o->shader->alpha_test = 0.004f;

        struct mote *m = &g_mote[g_mote_count++];
        m->node = node;
        glm_vec3_copy(p, m->p0);
        m->fall = 0.030f + 0.075f * hash1(f * 23.7f);
        m->drift = 0.18f + 0.55f * hash1(f * 29.1f);
        m->phase = hash1(f * 31.3f);
    }
}

// ---- the drips ----
static void buildDrips(void) {
    for (int i = 0; i < DRIPS; i += 1) {
        const mfloat_t f = (mfloat_t)i;

        const mfloat_t x = (hash1(f * 1.7f) - 0.5f) * 2 * (NAVE_X - 0.5f);
        const mfloat_t z = mixf(PIER0_Z - 2.0f, ZEAST + 3.0f, hash1(f * 3.1f));
        const mfloat_t y = vaultY(x, z, 0, 1) - 0.3f;

        struct rySceneNode *node = ry_newSceneNode();
        ry_addSceneNode(g_scene, node);

        const mfloat_t len = 0.12f + 0.16f * hash1(f * 5.7f);

        struct fx_object *o = addObject(node, dripEval, NULL, KIND_DRIP, ADDITIVE, 1,
            0.55f, 2.2f, 10, (vec3){ 0, 0, 0 }, (vec3){ 1, len, 1 }, NULL);
        o->grid->step_u = 1.0f / 3.0f;
        o->grid->step_v = 1.0f / 7.0f;
        o->shader->shading = SMOOTH;
        o->shader->alpha_test = 0.004f;

        struct drip *d = &g_drip[g_drip_count++];
        d->node = node;
        glm_vec3_copy((vec3){ x, y, z }, d->p0);
        d->phase = hash1(f * 11.3f);
    }
}

// ---- the pigeons ----
static void buildBirds(void) {
    for (int i = 0; i < BIRDS; i += 1) {
        const mfloat_t f = (mfloat_t)i;

        struct bird_conf *c = &g_birdshape[i];
        c->len = 0.30f + 0.05f * hash1(f * 1.3f);
        c->span = 0.62f + 0.10f * hash1(f * 2.7f);
        c->seed = hash1(f * 3.9f) * 20.0f;

        struct rySceneNode *node = ry_newSceneNode();
        ry_addSceneNode(g_scene, node);

        addObject(node, birdBodyEval, c, KIND_BIRD, NORMAL, 0, 1, shade_rate, 120,
            (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);

        struct bird *b = &g_bird[g_bird_count++];
        b->node = node;

        for (int k = 0; k < 2; k += 1) {
            struct rySceneNode *wn = ry_newSceneNode();
            ry_addSceneNode(node, wn);

            struct fx_object *o = addObject(wn, wingEval, c, KIND_BIRD, NORMAL, 0, 1,
                shade_rate, 120, (vec3){ 0, 0, 0 },
                (vec3){ k ? -1.0f : 1.0f, 1, 1 }, NULL);
            o->data->normal_eps = 0.01f;
            o->data->normal_eps_v = 0.01f;

            b->wing[k] = wn;
        }

        glm_vec3_copy((vec3){ (hash1(f * 5.1f) - 0.5f) * 6.0f,
                              9.0f + hash1(f * 7.3f) * 9.0f,
                              mixf(2.0f, -46.0f, hash1(f * 9.7f)) }, b->p0);

        const mfloat_t a = hash1(f * 11.9f) * 6.283f;
        glm_vec3_copy((vec3){ cos(a) * 0.55f, 0.06f, sin(a) * 0.83f }, b->dir);
        glm_vec3_normalize(b->dir);

        b->v = 5.5f + 3.0f * hash1(f * 13.1f);
        b->flap = 7.0f + 3.0f * hash1(f * 17.3f);
        b->phase = hash1(f * 19.7f) * 6.283f;
        b->bank = (hash1(f * 23.1f) - 0.5f) * 0.6f;
    }
}

// ---- the windows, once they exist, become the lights ----
static void lightFromWindows(void) {
    for (int i = 0; i < g_win_count; i += 1) {
        struct window *w = &g_win[i];

        // what colour this one is, on average, which is what it throws
        vec3 sum = { 0, 0, 0 };
        int n = 0;

        for (int b = 0; b < 9; b += 1) {
            for (int a = 0; a < 5; a += 1) {
                const mfloat_t u = ((mfloat_t)a + 0.5f) / 5.0f;
                const mfloat_t v = ((mfloat_t)b + 0.5f) / 9.0f;

                if (traceryMask(&w->c, u, v) > 0.5f || openingMask(&w->c, u, v) < 0.5f) {
                    continue;
                }

                vec4 pane;
                const int glass = paneAt(&w->c, u, v, pane);

                for (int k = 0; k < 3; k += 1) {
                    sum[k] += glass ? pane[k] : 1.0f;
                }
                n += 1;
            }
        }

        if (!n) {
            continue;
        }

        const mfloat_t gain = g_plane_gain[w->plane];
        for (int k = 0; k < 3; k += 1) {
            sum[k] = sum[k] / (mfloat_t)n;
            w->emit[k] = sum[k] * gain;
        }

        vec3 base, inward, along;
        planeFrame(w->plane, base, inward, along);

        const mfloat_t ac = (w->a0 + w->a1) * 0.5f;
        const mfloat_t yc = (w->y0 + w->y1) * 0.5f;
        const mfloat_t area = (w->a1 - w->a0) * (w->y1 - w->y0);

        vec3 pos = { base[0] + along[0] * ac + inward[0] * 0.35f, yc,
                     base[2] + along[2] * ac + inward[2] * 0.35f };

        addGlint(pos, sum, gain * 0.075f * area);

        // the glare round it, which is most of what a window looks like from
        // the dark side of it
        if (gain > 4.0f) {
            vec3 bp = { base[0] + along[0] * ac + inward[0] * 0.55f, yc,
                        base[2] + along[2] * ac + inward[2] * 0.55f };

            const mfloat_t r = 0.62f * sqrt(area);

            vec3 c = { sum[0] * gain * 0.09f, sum[1] * gain * 0.09f, sum[2] * gain * 0.09f };
            addBloom(bp, r, c, 2.4f, 0.30f);
            addBloom(bp, r * 2.3f, c, 3.0f, 0.10f);
        }
    }
}

static void buildScene(void) {
    g_scene = ry_newSceneNode();
    glm_vec3_copy(cam_pos, g_eye);

    glm_vec3_normalize(g_sun);
    glm_vec3_negate_to(g_sun, g_beam);

    glm_vec3_cross(g_beam, (vec3){ 0, 1, 0 }, g_beam_u);
    glm_vec3_normalize(g_beam_u);
    glm_vec3_cross(g_beam_u, g_beam, g_beam_v);
    glm_vec3_normalize(g_beam_v);

    for (int i = 0; i < PL_COUNT; i += 1) {
        vec3 nrm = { 0, 0, 0 };
        switch (i) {
            case PL_NAVE_S: case PL_AISLE_S: nrm[0] = 1; break;
            case PL_NAVE_N: case PL_AISLE_N: nrm[0] = -1; break;
            default: nrm[2] = -1; break;
        }

        g_plane_gain[i] = 3.20f + 21.0f * clamp01(glm_vec3_dot(nrm, g_sun));
    }

    buildGround();
    buildArcade();
    buildWalls();
    buildVault();
    buildRubble();
    buildTomb();
    buildTree();
    buildGreen();
    lightFromWindows();
    buildShafts();
    buildBirds();
    buildDrips();
    buildMotes();
}

static void updateScene(mfloat_t t) {
    g_t = t;

    // the dust barely moves; it only has to move enough to smear
    for (int i = 0; i < g_mote_count; i += 1) {
        struct mote *m = &g_mote[i];

        const mfloat_t w = m->phase * 6.283f + t * 0.9f;

        glm_mat4_identity(m->node->transform);
        glm_translate(m->node->transform,
            (vec3){ m->p0[0] + sin(w) * m->drift,
                    m->p0[1] - fract(m->phase + t * m->fall * 0.1f) * 0.6f,
                    m->p0[2] + cos(w * 0.73f) * m->drift * 0.8f });
    }

    // and the drips do the opposite: they are the fastest thing in the frame
    for (int i = 0; i < g_drip_count; i += 1) {
        struct drip *d = &g_drip[i];

        const mfloat_t k = fract(d->phase + t * 0.30f);
        const mfloat_t fallen = k * k * (d->p0[1] - WATER_Y + 2.0f);

        glm_mat4_identity(d->node->transform);
        glm_translate(d->node->transform,
            (vec3){ d->p0[0], maxf(d->p0[1] - fallen, WATER_Y - 0.4f), d->p0[2] });
    }

    // the birds are re-posed rather than blurred: what comes out is whatever
    // the wing actually did in that eightieth of a second
    for (int i = 0; i < g_bird_count; i += 1) {
        struct bird *b = &g_bird[i];

        const mfloat_t s = t * b->v;

        glm_mat4_identity(b->node->transform);
        glm_translate(b->node->transform,
            (vec3){ b->p0[0] + b->dir[0] * s,
                    b->p0[1] + b->dir[1] * s + sin(t * b->flap + b->phase) * 0.10f,
                    b->p0[2] + b->dir[2] * s });
        glm_rotate(b->node->transform, atan2(b->dir[0], b->dir[2]), (vec3){ 0, 1, 0 });
        glm_rotate(b->node->transform, b->bank, (vec3){ 0, 0, 1 });

        const mfloat_t flap = sin(t * b->flap * 6.283f + b->phase);

        for (int k = 0; k < 2; k += 1) {
            glm_mat4_identity(b->wing[k]->transform);
            glm_rotate(b->wing[k]->transform, (k ? -1.0f : 1.0f) * flap * 0.85f,
                (vec3){ 0, 0, 1 });
        }
    }

    // the slices are shuffled along the beam every pass, so twenty passes of
    // them average into something continuous instead of into a stack of plates
    for (int i = 0; i < g_sh_count; i += 1) {
        struct shaft_inst *s = &g_sh[i];

        const mfloat_t j = (hash1((mfloat_t)i * 5.3f + t * 91.0f) - 0.5f) * s->step;
        const mfloat_t tt = s->t + j;

        glm_mat4_identity(s->node->transform);
        glm_translate(s->node->transform,
            (vec3){ s->origin[0] + g_beam[0] * tt,
                    s->origin[1] + g_beam[1] * tt,
                    s->origin[2] + g_beam[2] * tt });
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

// see TIDELINE for why this is painted rather than diced onto a dome. In here
// it is only ever seen through the hole and through the broken panes, which is
// the point: two square metres of sky, and it is the brightest thing in the
// building by a factor of thirty.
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

static void writePNG(const char *path, mfloat_t *accum, int n, mfloat_t gamma_recip) {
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

    printf("CLERESTORY  %dx%d  ss %d (%dx%d)  passes %d  shading rate %.2fpx\n",
        out_w, out_h, ss, rw, rh, passes, shade_rate);

    enum RY_RENDERER_OPTIONS options = RY_ENABLE_RENDER_BUFFER | RY_ENABLE_DEPTH_BUFFER | RY_ENABLE_RASTERIZER_BUFFER;
    struct ryRenderer *renderer = ry_newRenderer(rw, rh, options);

    struct ryCamera *camera = ry_newCamera(CAM_FOV, (mfloat_t)rw / (mfloat_t)rh, 0.10f, 4000.0f);

    buildScene();

    printf("  %d objects : %d windows, %d arches, %d cards, %d motes, %d slices, %d lights\n",
        g_item_count, g_win_count, g_arch_count, g_card_count, g_mote_count,
        g_sh_count, g_glint_count);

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
