/**
 * CANTRIP : an offline render. The box art, not the screenshot.
 *
 * After Might and Magic: World of Xeen (1993) -- a first person party RPG set
 * on a world that is flat, in the literal sense: a disc with two faces, an
 * edge you can walk to, and other worlds hanging in the sky over it. The game
 * itself was 320x200 in 256 colours and drew that world as tiles. This is the
 * painting on the box: the same world, the same palette, but with the geometry
 * actually there.
 *
 * Three things carry it.
 *
 * THE PALETTE IS THE MATERIAL SYSTEM. Every shading point in this frame ends
 * up on one of ninety colours -- eighteen ramps of five, built at startup the
 * way a VGA artist built one, and shared by everything. The sky, the moss on
 * the cliff and the shadow under the gatehouse are all drawing from the same
 * ninety, which is what gave those images their particular coherence: you had
 * no choice but to reuse the sky's blues in the stonework.
 *
 * And it dithers, because a five step ramp has to. But the dither is anchored
 * to the SURFACE, not to the screen -- a 4x4 Bayer cell projected triplanar
 * onto the geometry at a fixed size in metres. That one decision is what makes
 * it work here:
 *
 *   - the shading is per micropolygon, and the micropolygons are diced under
 *     the pixel, so the dither cell IS the shading cell. The stipple in a
 *     gradient is not painted on afterwards -- it comes out of the geometry;
 *   - it is scale correct. A fixed metric cell is several pixels across in the
 *     foreground and far under one at the rim, so the near ground stipples
 *     like a 90s gradient and the far ground resolves to smooth colour, by
 *     itself, with nothing switching over;
 *   - and it SURVIVES THE ACCUMULATION. Twelve passes through a jittered lens
 *     average a screen space dither straight back into the continuous tone it
 *     was hiding. A dither that belongs to the surface does not move between
 *     passes, so it is still there at the end.
 *
 * Which is the difference between a screenshot and the box art: the picture
 * lands on the palette, the file does not have to. Edges average between
 * entries and come out antialiased, the way they were on the box.
 *
 * THE WORLD IS A MAP. Not a fractal -- a map, baked once at startup into a
 * 256x256 table of tile heights and tile types, exactly like the game's. The
 * terrain is terraced to that grid, so hills come out as steps with a bevel
 * on the join; the ground shader reads the same table with the same weights,
 * so the colour of a tile and the shape of a tile cannot disagree. Roads,
 * meadow, forest, rock and the castle plaza are tile types, because that is
 * what they were.
 *
 * AND THE WORLD ENDS. The ground is a disc of about five hundred metres,
 * carried on a polar grid whose outer edge is the rim curve itself, so the
 * ground patches, the cliff hanging under them and the river going over the
 * lip are the same surface with no seam. The river reaches the edge and simply
 * leaves, and the frame's whole depth cue is that you can see under the far
 * side of the world you are standing on.
 *
 * Usage : cantrip [--preview] [--passes N] [--width N] [--truecolor] [-o out.png]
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
static int passes = 12;
static mfloat_t shade_rate = 1.45f;
static int use_palette = 1;
static const char *out_path = "cantrip.png";

// ---- camera ----
// Off the edge, looking back.
//
// The first version of this shot stood on the ground, and it could not work:
// from anywhere ON a flat world the rim is the last thing in its own
// direction, so it occludes everything under it. The drop, the plume and the
// cloud deck below the disc were all being rendered and none of them could
// ever be seen. The camera has to leave.
//
// So it hangs two hundred and eighty metres past the edge and ninety above
// the plane, which buys the whole premise back: the near rim crosses the
// lower third, the world is a wafer seen three quarters on, the river goes
// over the lip and keeps going, and there is weather underneath it.
#define CAM_FOV 44.0f
#define APERTURE 0.35f
#define SHUTTER 0.75f

static vec3 cam_pos = { 447.0f, 90.0f, -519.0f };
static vec3 cam_look = { 172.0f, 18.0f, -202.0f };

// ---- the sun ----
// Behind the camera and to the right, a third of the way up. Poster light:
// both visible faces of the castle are lit and the shadows run away to the
// left, which is where the eye wants to go anyway.
#define SUN_X 0.6000f
#define SUN_Y 0.5600f
#define SUN_Z 0.5700f

// ---- the disc ----
#define W_CX 0.0f
#define W_CZ 120.0f
#define R_BASE 500.0f
#define RIM_LIP 3.6f
// A kilometre across and fifty-five metres thick. Xeen is described as flat;
// a slab you could carve a canyon into is not flat, it is a mesa. This is a
// wafer, and the proportion is doing as much work as anything in the frame.
#define CLIFF_DROP 55.0f

// ---- the map ----
#define TILES_N 256
#define TILE_SZ 5.0f
#define TILE_OX (-640.0f)
#define TILE_OZ (-520.0f)
#define TERRACE 1.55f
#define BEVEL 0.34f

enum {
    T_GRASS = 0, T_MEADOW, T_FOREST, T_DIRT, T_ROAD,
    T_ROCK, T_SAND, T_WATER, T_PLAZA, T_COUNT
};

static mfloat_t g_tile_h[TILES_N * TILES_N];
static unsigned char g_tile_t[TILES_N * TILES_N];

// ---- the castle ----
#define CASTLE_X 222.0f
#define CASTLE_Z (-95.0f)
#define CASTLE_Y 12.0f
#define MESA_R 74.0f
#define CASTLE_YAW 152.0f

// ---- the ground fan ----
// Graded to BOTH ends now. Standing off the edge, the near rim and the far
// rim are the closest and the furthest things on the disc and the middle of
// it is neither, so the radius bands are tight at the outside and loose
// through the centre -- the opposite of what they wanted from a camera
// standing in the middle of the map.
#define G_RINGS 9
#define G_SECTORS 20

// ---- the river ----
#define RIVER_PTS 7
#define RIVER_W 11.0f

// ---- populations ----
#define TREE_CELL 15.0f
#define MAX_TREES 620
#define ISLES 9
#define CLOUDS 26
#define WYVERNS 4
#define SHADOW_CASTERS 40

static mfloat_t g_t = 0;

static vec3 g_cam_right = { 1, 0, 0 };
static vec3 g_cam_up = { 0, 1, 0 };
static vec3 g_cam_fwd = { 0, 0, -1 };
static vec3 g_eye = { 0, 0, 0 };
static mfloat_t g_cone = 0.75f;

// ============================================================================
// small math
// ============================================================================
static mfloat_t clamp01(mfloat_t x) { return x < 0 ? 0 : (x > 1 ? 1 : x); }
static mfloat_t mixf(mfloat_t a, mfloat_t b, mfloat_t t) { return a + (b - a) * t; }
static mfloat_t maxf(mfloat_t a, mfloat_t b) { return a > b ? a : b; }
static mfloat_t minf(mfloat_t a, mfloat_t b) { return a < b ? a : b; }

static mfloat_t smooth01(mfloat_t x) {
    x = clamp01(x);
    return x * x * (3.0f - 2.0f * x);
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

static mfloat_t hash3i(int x, int y, int z) {
    unsigned int h = (unsigned int)x * 374761393u + (unsigned int)y * 668265263u
                   + (unsigned int)z * 2147483647u;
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

static mfloat_t vnoise3(mfloat_t x, mfloat_t y, mfloat_t z) {
    const mfloat_t fx = floor(x), fy = floor(y), fz = floor(z);
    const int ix = (int)fx, iy = (int)fy, iz = (int)fz;

    const mfloat_t tx = smooth01(x - fx), ty = smooth01(y - fy), tz = smooth01(z - fz);

    const mfloat_t n000 = hash3i(ix, iy, iz), n100 = hash3i(ix + 1, iy, iz);
    const mfloat_t n010 = hash3i(ix, iy + 1, iz), n110 = hash3i(ix + 1, iy + 1, iz);
    const mfloat_t n001 = hash3i(ix, iy, iz + 1), n101 = hash3i(ix + 1, iy, iz + 1);
    const mfloat_t n011 = hash3i(ix, iy + 1, iz + 1), n111 = hash3i(ix + 1, iy + 1, iz + 1);

    return mixf(mixf(mixf(n000, n100, tx), mixf(n010, n110, tx), ty),
                mixf(mixf(n001, n101, tx), mixf(n011, n111, tx), ty), tz);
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

static mfloat_t fbm3(mfloat_t x, mfloat_t y, mfloat_t z, int octaves) {
    mfloat_t sum = 0, amp = 0.5f, norm = 0;

    for (int i = 0; i < octaves; i += 1) {
        sum += vnoise3(x, y, z) * amp;
        norm += amp;
        amp *= 0.5f;
        x *= 2.03f; y *= 2.07f; z *= 2.01f;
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
    glm_vec3_normalize(out);
}

// ============================================================================
// THE PALETTE
// ============================================================================
//
// Eighteen ramps of five. Written the way they were written -- as 8 bit sRGB
// endpoints, dark to light, one ramp per material family -- then interpolated
// and decoded to linear once at startup.
//
// The endpoints are not the same hue. Every ramp turns toward blue as it goes
// down and toward yellow as it goes up, which is the oldest trick in the
// indexed colour book and the reason these palettes read as lit rather than as
// tinted: the shadow end of the grass ramp is a blue green, the lit end is a
// yellow green, and a single index walk carries the light direction with it.
#define PAL_RAMPS 18
#define PAL_LEVELS 5
#define PAL_SIZE (PAL_RAMPS * PAL_LEVELS)

static const unsigned char pal_ramp[PAL_RAMPS][2][3] = {
    { {  16,  44,  40 }, { 132, 208,  92 } },   //  0 grass
    { {  10,  54,  56 }, {  96, 214, 150 } },   //  1 lush grass / meadow
    { {   8,  34,  26 }, {  76, 156,  70 } },   //  2 forest canopy
    { {  44,  32,  30 }, { 198, 158, 112 } },   //  3 dirt / road
    { {  62,  52,  44 }, { 236, 216, 170 } },   //  4 sand / plaza
    { {  28,  34,  52 }, { 198, 208, 226 } },   //  5 cool stone
    { {  56,  46,  44 }, { 248, 238, 216 } },   //  6 warm plaster
    { {  26,  16,  54 }, { 172, 118, 234 } },   //  7 roof violet
    { {   8,  42,  56 }, {  96, 216, 226 } },   //  8 roof teal
    { {  46,  10,  28 }, { 234,  90, 106 } },   //  9 roof crimson
    { {  54,  32,   8 }, { 255, 224, 122 } },   // 10 gold
    { {   6,  40,  74 }, { 124, 226, 238 } },   // 11 river water
    { {   8,  10,  46 }, {  88, 106, 208 } },   // 12 the void under the world
    { {  30,  60, 162 }, { 178, 228, 255 } },   // 13 sky
    { {  84,  86, 152 }, { 255, 252, 246 } },   // 14 cloud
    { {  36,  26,  24 }, { 180, 142, 114 } },   // 15 rock
    { {  70,  10,  56 }, { 255, 142, 224 } },   // 16 flowers
    { { 120, 108,  70 }, { 255, 255, 255 } }    // 17 highlight / sun struck
};

static vec3 g_pal_lin[PAL_SIZE];
static vec3 g_pal_s[PAL_SIZE];

// One index per cell of a 64^3 cube in sqrt space. The straight search is
// ninety distance tests per shading point, which is more than the noise costs;
// this turns it into three sqrts and a fetch. Built in about forty
// milliseconds and never touched again.
#define PAL_LUT 64
static unsigned char *g_pal_lut = NULL;

#define PAL_DITHER 0.070f
#define DITHER_CELL 0.085f

static const mfloat_t bayer4[16] = {
     0.0f,  8.0f,  2.0f, 10.0f,
    12.0f,  4.0f, 14.0f,  6.0f,
     3.0f, 11.0f,  1.0f,  9.0f,
    15.0f,  7.0f, 13.0f,  5.0f
};

static mfloat_t srgbToLinear(mfloat_t c) {
    return (c <= 0.04045f) ? c / 12.92f : pow((c + 0.055f) / 1.055f, 2.4f);
}

static void palBuild(void) {
    for (int r = 0; r < PAL_RAMPS; r += 1) {
        for (int l = 0; l < PAL_LEVELS; l += 1) {
            const mfloat_t t = (mfloat_t)l / (mfloat_t)(PAL_LEVELS - 1);
            const int idx = r * PAL_LEVELS + l;

            for (int k = 0; k < 3; k += 1) {
                const mfloat_t a = (mfloat_t)pal_ramp[r][0][k] / 255.0f;
                const mfloat_t b = (mfloat_t)pal_ramp[r][1][k] / 255.0f;
                const mfloat_t c = mixf(a, b, t);

                g_pal_lin[idx][k] = srgbToLinear(c);
                g_pal_s[idx][k] = sqrt(g_pal_lin[idx][k]);
            }
        }
    }

    g_pal_lut = (unsigned char *)malloc(PAL_LUT * PAL_LUT * PAL_LUT);

    for (int b = 0; b < PAL_LUT; b += 1) {
        for (int g = 0; g < PAL_LUT; g += 1) {
            for (int r = 0; r < PAL_LUT; r += 1) {
                const mfloat_t sr = (mfloat_t)r / (mfloat_t)(PAL_LUT - 1);
                const mfloat_t sg = (mfloat_t)g / (mfloat_t)(PAL_LUT - 1);
                const mfloat_t sb = (mfloat_t)b / (mfloat_t)(PAL_LUT - 1);

                int best = 0;
                mfloat_t bd = 1e9f;

                for (int i = 0; i < PAL_SIZE; i += 1) {
                    const mfloat_t dr = sr - g_pal_s[i][0];
                    const mfloat_t dg = sg - g_pal_s[i][1];
                    const mfloat_t db = sb - g_pal_s[i][2];

                    // weighted toward green the way the eye is; keeps a lit
                    // face from jumping ramp on a hue it would not notice
                    const mfloat_t d = dr * dr * 0.90f + dg * dg * 1.35f + db * db * 0.75f;

                    if (d < bd) {
                        bd = d;
                        best = i;
                    }
                }

                g_pal_lut[(b * PAL_LUT + g) * PAL_LUT + r] = (unsigned char)best;
            }
        }
    }
}

// dither threshold for a point on a surface: a 4x4 Bayer cell of fixed metric
// size, projected onto whichever pair of axes the normal is most side on to
static mfloat_t ditherAt(const mfloat_t *wp, const mfloat_t *n) {
    mfloat_t a, b;

    const mfloat_t ax = fabs(n[0]), ay = fabs(n[1]), az = fabs(n[2]);

    if (ay >= ax && ay >= az) {
        a = wp[0]; b = wp[2];
    } else if (ax >= az) {
        a = wp[2]; b = wp[1];
    } else {
        a = wp[0]; b = wp[1];
    }

    const int i = (int)floor(a / DITHER_CELL);
    const int j = (int)floor(b / DITHER_CELL);

    return (bayer4[(j & 3) * 4 + (i & 3)] + 0.5f) / 16.0f - 0.5f;
}

// snap a linear colour to the palette, offset by an ordered dither threshold
static void palMap(mfloat_t *c, mfloat_t dith) {
    if (!use_palette) {
        c[0] = clamp01(c[0]); c[1] = clamp01(c[1]); c[2] = clamp01(c[2]);
        return;
    }

    const mfloat_t d = dith * PAL_DITHER;

    int idx[3];
    for (int k = 0; k < 3; k += 1) {
        const mfloat_t s = sqrt(clamp01(c[k])) + d;
        int i = (int)(clamp01(s) * (mfloat_t)(PAL_LUT - 1) + 0.5f);

        if (i < 0) { i = 0; } else if (i > PAL_LUT - 1) { i = PAL_LUT - 1; }

        idx[k] = i;
    }

    const unsigned char id = g_pal_lut[(idx[2] * PAL_LUT + idx[1]) * PAL_LUT + idx[0]];

    c[0] = g_pal_lin[id][0];
    c[1] = g_pal_lin[id][1];
    c[2] = g_pal_lin[id][2];
}

// see ORRERY: the rasterizer casts to unsigned char with no clamp, so anything
// over one has to come down before it leaves the shader. The palette would
// clamp it anyway -- but not with --truecolor, and not on the sky.
// A soft knee rather than a filmic curve. Reinhard applied hard enough to
// tame a specular also drags every saturated colour toward the neutral it
// shares a luminance with -- and that is exactly what a nearest colour lookup
// punishes, because the ramps are separated by hue. Compress late, compress
// gently, and let the palette do the clamping.
#define EXPOSURE 0.86f

static void tonemap3(mfloat_t *c) {
    for (int i = 0; i < 3; i += 1) {
        const mfloat_t x = c[i] < 0 ? 0 : c[i] * EXPOSURE;
        c[i] = x / (1 + x * 0.34f);
    }
}

// ============================================================================
// THE WORLD
// ============================================================================
//
// A disc of about five hundred metres with a bitten edge. rimRadius() is the
// only thing that knows where the world stops, and it is periodic by
// construction -- the noise is sampled on the unit circle rather than on the
// angle, so there is no seam at two pi.
static mfloat_t rimRadius(mfloat_t a) {
    const mfloat_t cx = cos(a), sz = sin(a);

    const mfloat_t n1 = fbm2(cx * 2.6f + 11.0f, sz * 2.6f, 4);
    const mfloat_t n2 = fbm2(cx * 7.3f, sz * 7.3f + 5.0f, 3);

    return R_BASE + (n1 - 0.5f) * 76.0f + (n2 - 0.5f) * 24.0f;
}

static mfloat_t discRadius(mfloat_t x, mfloat_t z) {
    const mfloat_t dx = x - W_CX, dz = z - W_CZ;
    return sqrt(dx * dx + dz * dz);
}

static mfloat_t discAngle(mfloat_t x, mfloat_t z) {
    return atan2(z - W_CZ, x - W_CX);
}

// ---- the river ----
// It comes in from the right, works its way down the map and leaves. The last
// control point is deliberately off the edge of the world; where the polyline
// crosses the rim is found once at startup and that is where the fall is.
static const mfloat_t river_pt[RIVER_PTS][2] = {
    { 380.0f,  150.0f }, { 350.0f,   40.0f }, { 320.0f,  -70.0f },
    { 280.0f, -180.0f }, { 230.0f, -280.0f }, { 175.0f, -370.0f },
    { 120.0f, -470.0f }
};

static mfloat_t g_river_len[RIVER_PTS];
static mfloat_t g_river_total = 0;

static vec3 g_fall_pos = { 80.0f, 0, -368.0f };
static mfloat_t g_fall_dir[2] = { 0, -1 };
static mfloat_t g_fall_s = 0;

static void riverInit(void) {
    g_river_len[0] = 0;

    for (int i = 1; i < RIVER_PTS; i += 1) {
        const mfloat_t dx = river_pt[i][0] - river_pt[i - 1][0];
        const mfloat_t dz = river_pt[i][1] - river_pt[i - 1][1];

        g_river_len[i] = g_river_len[i - 1] + sqrt(dx * dx + dz * dz);
    }

    g_river_total = g_river_len[RIVER_PTS - 1];
}

// where the water is along its own length, and how far this point is from it
static void riverAt(mfloat_t x, mfloat_t z, mfloat_t *out_dist, mfloat_t *out_s) {
    mfloat_t best = 1e9f, bs = 0;

    for (int i = 1; i < RIVER_PTS; i += 1) {
        const mfloat_t ax = river_pt[i - 1][0], az = river_pt[i - 1][1];
        const mfloat_t bx = river_pt[i][0], bz = river_pt[i][1];

        const mfloat_t ex = bx - ax, ez = bz - az;
        const mfloat_t len2 = ex * ex + ez * ez;

        mfloat_t t = ((x - ax) * ex + (z - az) * ez) / (len2 > 1e-6f ? len2 : 1e-6f);
        t = clamp01(t);

        const mfloat_t px = ax + ex * t, pz = az + ez * t;
        const mfloat_t dx = x - px, dz = z - pz;
        const mfloat_t d = sqrt(dx * dx + dz * dz);

        if (d < best) {
            best = d;
            bs = g_river_len[i - 1] + (g_river_len[i] - g_river_len[i - 1]) * t;
        }
    }

    *out_dist = best;
    *out_s = bs;
}

// the water surface, as a function of distance along the river. It only ever
// goes down, which is the one thing a river has to do.
static mfloat_t riverSurfaceY(mfloat_t s) {
    const mfloat_t t = clamp01(s / (g_river_total > 1 ? g_river_total : 1));

    // a long easy grade, then it picks up in the last stretch before the lip
    return mixf(15.0f, -1.6f, t * t * (3.0f - 2.0f * t)) - 5.0f * t * t * t * t;
}

// how much of a river there is here at all (0 outside the banks)
static mfloat_t riverMask(mfloat_t x, mfloat_t z, mfloat_t *out_s) {
    mfloat_t d, s;
    riverAt(x, z, &d, &s);

    if (out_s) {
        *out_s = s;
    }

    // it narrows as it approaches the edge, which is what makes the fall a
    // spout rather than a curtain the width of the map
    const mfloat_t t = clamp01(s / (g_river_total > 1 ? g_river_total : 1));
    const mfloat_t w = RIVER_W * mixf(1.35f, 0.72f, t);

    return 1 - smooth01((d - w) / (w * 0.9f));
}

// ---- the road ----
#define ROAD_PTS 6
static const mfloat_t road_pt[ROAD_PTS][2] = {
    { -280.0f,   30.0f }, { -160.0f,  -25.0f }, {  -40.0f,  -65.0f },
    {   80.0f,  -88.0f }, {  170.0f, -110.0f }, {  242.0f, -132.0f }
};

static mfloat_t roadDist(mfloat_t x, mfloat_t z) {
    mfloat_t best = 1e9f;

    for (int i = 1; i < ROAD_PTS; i += 1) {
        const mfloat_t ax = road_pt[i - 1][0], az = road_pt[i - 1][1];
        const mfloat_t bx = road_pt[i][0], bz = road_pt[i][1];

        const mfloat_t ex = bx - ax, ez = bz - az;
        const mfloat_t len2 = ex * ex + ez * ez;

        mfloat_t t = ((x - ax) * ex + (z - az) * ez) / (len2 > 1e-6f ? len2 : 1e-6f);
        t = clamp01(t);

        const mfloat_t px = ax + ex * t, pz = az + ez * t;
        const mfloat_t dx = x - px, dz = z - pz;

        best = minf(best, sqrt(dx * dx + dz * dz));
    }

    return best;
}

// ============================================================================
// the map, before it is a map
// ============================================================================
//
// The continuous height. Everything that shapes the world is here and nothing
// else reads it directly: the tile bake is the only caller.
static mfloat_t landBase(mfloat_t x, mfloat_t z) {
    mfloat_t h = (fbm2(x * 0.0026f + 3.0f, z * 0.0026f, 5) - 0.44f) * 34.0f;

    h += (fbm2(x * 0.0092f, z * 0.0092f + 7.0f, 4) - 0.5f) * 8.0f;

    // the mesa the castle stands on, with its own skirt
    const mfloat_t md = sqrt((x - CASTLE_X) * (x - CASTLE_X) + (z - CASTLE_Z) * (z - CASTLE_Z));
    h = mixf(h, CASTLE_Y, smooth01((MESA_R + 8.0f - md) / 30.0f));

    // the valley the river runs in
    mfloat_t rs;
    const mfloat_t rm = riverMask(x, z, &rs);
    if (rm > 0.001f) {
        const mfloat_t bed = riverSurfaceY(rs) - 2.6f;
        h = mixf(h, minf(h, bed), rm);
    }

    // the lip. A flat world with a bevelled edge would drain, so the ground
    // rises into the rim everywhere the river has not cut through it.
    const mfloat_t r = discRadius(x, z);
    const mfloat_t lip = sstep(R_BASE - 92.0f, R_BASE - 14.0f, r) * RIM_LIP;

    h += lip * (1 - rm);

    // the road grades itself into whatever it crosses
    const mfloat_t rd = roadDist(x, z);
    if (rd < 26.0f) {
        const mfloat_t k = smooth01((16.0f - rd) / 12.0f);
        const mfloat_t sm = (fbm2(x * 0.0026f + 3.0f, z * 0.0026f, 3) - 0.44f) * 34.0f;

        h = mixf(h, mixf(h, sm, 0.75f), k);
    }

    return h;
}

static int tileType(mfloat_t x, mfloat_t z, mfloat_t h, mfloat_t slope) {
    const mfloat_t r = discRadius(x, z);

    mfloat_t rs;
    const mfloat_t rm = riverMask(x, z, &rs);

    if (rm > 0.45f && h < riverSurfaceY(rs) + 0.3f) {
        return T_WATER;
    }

    const mfloat_t md = sqrt((x - CASTLE_X) * (x - CASTLE_X) + (z - CASTLE_Z) * (z - CASTLE_Z));
    if (md < MESA_R - 12.0f) {
        return T_PLAZA;
    }

    if (roadDist(x, z) < 7.0f) {
        return T_ROAD;
    }

    if (rm > 0.12f) {
        return T_SAND;
    }

    // Bare rock on the steep ground and along the lip -- measured against the
    // ACTUAL rim rather than a circle of the nominal radius, or the band comes
    // out inland of the edge on one side of the world and off it on the other.
    if (slope > 0.95f || r > rimRadius(discAngle(x, z)) - 26.0f) {
        return T_ROCK;
    }

    const mfloat_t forest = fbm2(x * 0.0062f + 21.0f, z * 0.0062f, 4);
    if (forest > 0.545f) {
        return T_FOREST;
    }

    const mfloat_t flowers = fbm2(x * 0.0135f, z * 0.0135f + 31.0f, 3);
    if (flowers > 0.585f) {
        return T_MEADOW;
    }

    if (fbm2(x * 0.0210f + 9.0f, z * 0.0210f, 2) > 0.66f) {
        return T_DIRT;
    }

    return T_GRASS;
}

// ---- the bake ----
//
// 256 x 256 tiles of height and type, computed once. The terrain is terraced
// onto the grid here and nowhere else, so nothing downstream can disagree
// about where a step is -- and everything downstream is four table reads
// instead of a dozen octaves of noise.
static void bakeMap(void) {
    for (int j = 0; j < TILES_N; j += 1) {
        const mfloat_t z = TILE_OZ + ((mfloat_t)j + 0.5f) * TILE_SZ;

        for (int i = 0; i < TILES_N; i += 1) {
            const mfloat_t x = TILE_OX + ((mfloat_t)i + 0.5f) * TILE_SZ;

            const mfloat_t h = landBase(x, z);

            // the river bed is left smooth; terracing a channel gives it a
            // staircase for a floor and the water sits in it in slabs
            mfloat_t rs;
            const mfloat_t rm = riverMask(x, z, &rs);
            const mfloat_t terraced = floor(h / TERRACE) * TERRACE + TERRACE * 0.5f;

            g_tile_h[j * TILES_N + i] = mixf(terraced, h, clamp01(rm * 1.4f));
        }
    }

    for (int j = 0; j < TILES_N; j += 1) {
        const mfloat_t z = TILE_OZ + ((mfloat_t)j + 0.5f) * TILE_SZ;

        for (int i = 0; i < TILES_N; i += 1) {
            const mfloat_t x = TILE_OX + ((mfloat_t)i + 0.5f) * TILE_SZ;

            const int i0 = i > 0 ? i - 1 : i, i1 = i < TILES_N - 1 ? i + 1 : i;
            const int j0 = j > 0 ? j - 1 : j, j1 = j < TILES_N - 1 ? j + 1 : j;

            const mfloat_t dx = g_tile_h[j * TILES_N + i1] - g_tile_h[j * TILES_N + i0];
            const mfloat_t dz = g_tile_h[j1 * TILES_N + i] - g_tile_h[j0 * TILES_N + i];

            const mfloat_t slope = sqrt(dx * dx + dz * dz) / (2.0f * TILE_SZ) * 3.0f;

            g_tile_t[j * TILES_N + i] = (unsigned char)tileType(x, z, g_tile_h[j * TILES_N + i], slope);
        }
    }
}

static mfloat_t tileH(int i, int j) {
    if (i < 0) { i = 0; } else if (i > TILES_N - 1) { i = TILES_N - 1; }
    if (j < 0) { j = 0; } else if (j > TILES_N - 1) { j = TILES_N - 1; }

    return g_tile_h[j * TILES_N + i];
}

static int tileT(int i, int j) {
    if (i < 0) { i = 0; } else if (i > TILES_N - 1) { i = TILES_N - 1; }
    if (j < 0) { j = 0; } else if (j > TILES_N - 1) { j = TILES_N - 1; }

    return (int)g_tile_t[j * TILES_N + i];
}

// The bevel. A tile is flat over most of its width and ramps to its neighbour
// over the last third, which is the whole difference between a terraced map
// and a lumpy heightfield: the plateaus have to be actually plateau.
static mfloat_t bevel(mfloat_t t) {
    return smooth01((t - 0.5f) / BEVEL + 0.5f);
}

static void tileCoord(mfloat_t x, mfloat_t z, int *i, int *j, mfloat_t *tx, mfloat_t *tz) {
    const mfloat_t fx = (x - TILE_OX) / TILE_SZ - 0.5f;
    const mfloat_t fz = (z - TILE_OZ) / TILE_SZ - 0.5f;

    const mfloat_t ffx = floor(fx), ffz = floor(fz);

    *i = (int)ffx;
    *j = (int)ffz;
    *tx = fx - ffx;
    *tz = fz - ffz;
}

static mfloat_t groundHeight(mfloat_t x, mfloat_t z) {
    int i, j;
    mfloat_t tx, tz;
    tileCoord(x, z, &i, &j, &tx, &tz);

    const mfloat_t bx = bevel(tx), bz = bevel(tz);

    const mfloat_t h0 = mixf(tileH(i, j), tileH(i + 1, j), bx);
    const mfloat_t h1 = mixf(tileH(i, j + 1), tileH(i + 1, j + 1), bx);

    return mixf(h0, h1, bz);
}

// ============================================================================
// what grows where
// ============================================================================
//
// See SWITCHBACK: one placement function, asked two ways. buildForest() walks
// the cells and grows geometry from treeAt(); the ground shader walks the
// cells the sun came through and asks the same function what is standing in
// them. The dapple cannot drift away from the trees making it.
static int treeAt(int ci, int cj, mfloat_t *out) {
    const mfloat_t r = hash2i(ci * 3 + 17, cj * 7 + 3);
    if (r > 0.62f) {
        return 0;
    }

    const mfloat_t x = ((mfloat_t)ci + 0.18f + hash2i(ci, cj) * 0.64f) * TREE_CELL;
    const mfloat_t z = ((mfloat_t)cj + 0.18f + hash2i(ci + 91, cj + 7) * 0.64f) * TREE_CELL;

    int i, j;
    mfloat_t tx, tz;
    tileCoord(x, z, &i, &j, &tx, &tz);

    const int type = tileT(i, j);
    if (type != T_FOREST && type != T_GRASS && type != T_MEADOW) {
        return 0;
    }

    // thinner outside the woods
    if (type != T_FOREST && r > 0.16f) {
        return 0;
    }

    if (discRadius(x, z) > R_BASE - 30.0f) {
        return 0;
    }

    out[0] = x;
    out[1] = groundHeight(x, z);
    out[2] = z;
    out[3] = 5.5f + hash2i(ci + 5, cj + 41) * 7.5f;   // height

    return 1;
}

// ---- the big shadow casters ----
// The castle does not fit in a tree cell. Towers, the keep and the standing
// stones go in a short list of spheres and every solid shader marches the sun
// against it.
struct caster {
    vec3 c;
    mfloat_t r;
};

static struct caster g_caster[SHADOW_CASTERS];
static int g_caster_count = 0;

static void addCaster(mfloat_t x, mfloat_t y, mfloat_t z, mfloat_t r) {
    if (g_caster_count >= SHADOW_CASTERS) {
        return;
    }

    struct caster *c = &g_caster[g_caster_count++];

    glm_vec3_copy((vec3){ x, y, z }, c->c);
    c->r = r;
}

static mfloat_t sunShadow(mfloat_t *p) {
    vec3 sun;
    sunDir(sun);

    mfloat_t vis = 1;

    for (int i = 0; i < g_caster_count; i += 1) {
        struct caster *c = &g_caster[i];

        vec3 d;
        glm_vec3_sub(c->c, p, d);

        const mfloat_t t = glm_vec3_dot(d, sun);
        if (t <= 0) {
            continue;
        }

        const mfloat_t perp2 = glm_vec3_norm2(d) - t * t;
        if (perp2 >= c->r * c->r) {
            continue;
        }

        vis = minf(vis, smooth01(sqrt(maxf(perp2, 0)) / c->r * 1.25f - 0.10f));
    }

    // and the canopy, from the cells the light came through
    vec3 sunh = { sun[0], 0, sun[2] };
    glm_vec3_normalize(sunh);

    for (int k = 1; k <= 2; k += 1) {
        const mfloat_t reach = 9.0f * (mfloat_t)k;
        const mfloat_t sx = p[0] + sunh[0] * reach;
        const mfloat_t sz = p[2] + sunh[2] * reach;

        const int ci = (int)floor(sx / TREE_CELL), cj = (int)floor(sz / TREE_CELL);

        for (int j = -1; j <= 1; j += 1) {
            for (int i = -1; i <= 1; i += 1) {
                vec4 t;
                if (!treeAt(ci + i, cj + j, t)) {
                    continue;
                }

                if (t[1] + t[3] < p[1] + 0.5f) {
                    continue;
                }

                const mfloat_t dx = sx - t[0], dz = sz - t[2];
                const mfloat_t rr = t[3] * 0.42f;

                vis = minf(vis, smooth01(sqrt(dx * dx + dz * dz) / rr - 0.15f) * 0.72f + 0.28f);
            }
        }
    }

    return vis;
}

// ============================================================================
// objects
// ============================================================================
enum {
    KIND_GROUND = 0, KIND_CLIFF, KIND_WATER, KIND_FALL, KIND_MIST,
    KIND_STONE, KIND_PLASTER, KIND_ROOF, KIND_GOLD, KIND_WOOD,
    KIND_CLOTH, KIND_TRUNK, KIND_CANOPY, KIND_ISLE, KIND_CLOUD,
    KIND_FARWORLD, KIND_WING, KIND_FIGURE, KIND_CRYSTAL, KIND_GLOW
};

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

#define FX_MAX_OBJECTS 1800

static struct fx_object g_items[FX_MAX_OBJECTS];
static int g_item_count = 0;

static struct rySceneNode *g_scene;

// ---- eval configs ----
struct ring_conf { mfloat_t t0, t1, a0, a1; };
struct rim_conf { mfloat_t a0, a1; };
struct ribbon_conf { mfloat_t s0, s1; };
struct box_conf { mfloat_t w, h, d, e1, e2; };
struct wall_conf { mfloat_t len, hgt, thk, merlon_h; int merlons; };
struct roof_conf { mfloat_t r, h, rings; };
struct tree_conf { mfloat_t h, r, seed; };
struct isle_conf { mfloat_t r, top, keel, seed; };
struct cloud_conf { mfloat_t r, seed, squash; };
struct world_conf { mfloat_t r, top, keel, seed; };
struct wing_conf { mfloat_t span, chord, seed; };
struct fall_conf { mfloat_t w, drop, seed; };

static struct ring_conf g_ring[G_RINGS * G_SECTORS];
static int g_ring_count = 0;
static struct rim_conf g_rim[G_SECTORS];
static int g_rim_count = 0;
static struct ribbon_conf g_ribbon[14];
static int g_ribbon_count = 0;
static struct box_conf g_box[420];
static int g_box_count = 0;
static struct wall_conf g_wall[12];
static int g_wall_count = 0;
static struct roof_conf g_roof[64];
static int g_roof_count = 0;
static struct tree_conf g_tree[MAX_TREES];
static int g_tree_count = 0;
// the crystals and the party are shaped by the same struct but they are NOT
// trees: the forest fills its array to the cap, and anything else drawing
// from it would be writing past the end
static struct tree_conf g_prop[24];
static int g_prop_count = 0;
static struct isle_conf g_isle[ISLES];
static struct cloud_conf g_cloud[CLOUDS];
static struct world_conf g_world[3];
static struct wing_conf g_wing[WYVERNS];
static struct fall_conf g_fall[6];
static int g_fall_count = 0;

struct mover {
    struct rySceneNode *node;
    vec3 p0;
    mfloat_t radius, speed, phase, height, roll;
};

static struct mover g_flock[WYVERNS];
static struct mover g_drift[CLOUDS];

static struct fx_object *addObject(struct rySceneNode *node,
    void (*eval)(void *, mfloat_t *, mfloat_t, mfloat_t), void *eval_ud,
    int kind, enum BlendMode blend, int transparent, mfloat_t alpha,
    mfloat_t rate, mint_t dice, mfloat_t *pos, mfloat_t *scale, mfloat_t *rot);

// ---- is it worth building? ----
// The camera never moves between passes by more than the lens, so a patch that
// is behind it or well outside the cone can be left out of the scene entirely
// rather than diced and thrown away a million micropolygons at a time.
static int inView(mfloat_t *c, mfloat_t r) {
    vec3 d;
    glm_vec3_sub(c, g_eye, d);

    const mfloat_t t = glm_vec3_dot(d, g_cam_fwd);
    if (t < -r) {
        return 0;
    }

    const mfloat_t perp = sqrt(maxf(glm_vec3_norm2(d) - t * t, 0));

    return perp <= r + maxf(t, 0) * g_cone;
}

// ============================================================================
// geometry
// ============================================================================
//
// The ground. A polar patch in (normalized radius, angle): the outer edge of
// the last ring is the rim curve exactly, because the radius is a FRACTION of
// rimRadius() rather than a length. Neighbours share their edges by
// construction -- both sides evaluate the same function at the same (t, a).
static void groundEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct ring_conf *c = (struct ring_conf *)user_data;

    const mfloat_t a = c->a0 + (c->a1 - c->a0) * nu;
    const mfloat_t t = c->t0 + (c->t1 - c->t0) * nv;

    const mfloat_t r = t * rimRadius(a);

    const mfloat_t x = W_CX + cos(a) * r;
    const mfloat_t z = W_CZ + sin(a) * r;

    p[0] = x;
    p[1] = groundHeight(x, z);
    p[2] = z;
    p[3] = 1;
}

// The cliff hanging under the rim. At v = 0 it is the ground edge, to the
// metre, so the two surfaces meet without a join; below that it pulls inward
// and breaks up into buttresses and hanging spurs.
static void cliffEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct rim_conf *c = (struct rim_conf *)user_data;

    const mfloat_t a = c->a0 + (c->a1 - c->a0) * nu;
    const mfloat_t R = rimRadius(a);

    const mfloat_t cx = cos(a), sz = sin(a);
    const mfloat_t top = groundHeight(W_CX + cx * R, W_CZ + sz * R);

    // A wafer's edge: it undercuts straight away, runs down almost vertical
    // and rounds into a keel. All of the numbers here are fractions of the
    // radius and all of them are small, because the whole slab is a ninth of
    // one percent of the disc thick.
    const mfloat_t v = nv;
    const mfloat_t taper = 0.010f * smooth01(v * 3.0f) + 0.058f * v * v * v;

    const mfloat_t fold = (fbm2(cx * 26.0f + 3.0f, sz * 26.0f + v * 5.0f, 4) - 0.5f) * 0.020f;
    const mfloat_t grit = (fbm2(cx * 90.0f, sz * 90.0f + v * 21.0f, 3) - 0.5f) * 0.0045f;

    const mfloat_t r = R * (1 - taper + fold * (1 - v * 0.4f) + grit);

    p[0] = W_CX + cos(a) * r;
    p[1] = top - CLIFF_DROP * (v * 0.55f + v * v * 0.45f)
         - (fbm2(cx * 14.0f + 7.0f, sz * 14.0f, 3) - 0.5f) * 11.0f * smooth01(v * 2.2f);
    p[2] = W_CZ + sin(a) * r;
    p[3] = 1;
}

// ---- the river surface ----
static void riverEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct ribbon_conf *c = (struct ribbon_conf *)user_data;

    const mfloat_t s = c->s0 + (c->s1 - c->s0) * nv;

    // walk the polyline to the point at arc length s
    mfloat_t px = river_pt[0][0], pz = river_pt[0][1];
    mfloat_t tx = 0, tz = -1;

    for (int i = 1; i < RIVER_PTS; i += 1) {
        if (s <= g_river_len[i] || i == RIVER_PTS - 1) {
            const mfloat_t seg = g_river_len[i] - g_river_len[i - 1];
            const mfloat_t t = clamp01((s - g_river_len[i - 1]) / (seg > 1e-4f ? seg : 1));

            px = mixf(river_pt[i - 1][0], river_pt[i][0], t);
            pz = mixf(river_pt[i - 1][1], river_pt[i][1], t);

            tx = river_pt[i][0] - river_pt[i - 1][0];
            tz = river_pt[i][1] - river_pt[i - 1][1];

            const mfloat_t l = sqrt(tx * tx + tz * tz);
            tx /= l; tz /= l;
            break;
        }
    }

    const mfloat_t st = clamp01(s / (g_river_total > 1 ? g_river_total : 1));
    const mfloat_t w = RIVER_W * mixf(1.35f, 0.72f, st);

    const mfloat_t across = (nu - 0.5f) * 2.2f * w;

    const mfloat_t x = px - tz * across;
    const mfloat_t z = pz + tx * across;

    // ripples: small, fast, and stretched along the flow
    const mfloat_t ripple =
        sin(s * 0.42f - g_t * 4.2f + across * 0.10f) * 0.075f +
        (fbm2(x * 0.32f + g_t * 1.1f, z * 0.32f, 3) - 0.5f) * 0.16f;

    // and it steepens where the bed does
    const mfloat_t rapid = smooth01((groundHeight(x, z) - (riverSurfaceY(s) - 2.6f)) * 0.6f);

    p[0] = x;
    p[1] = riverSurfaceY(s) + ripple * (1 + rapid * 2.6f);
    p[2] = z;
    p[3] = 1;
}

// ---- what leaves the world ----
// A sheet hanging off the lip, spreading and thinning as it goes, torn into
// vertical ropes by the time it is a hundred metres down.
static void fallEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct fall_conf *c = (struct fall_conf *)user_data;

    const mfloat_t across = (nu - 0.5f) * 2;
    const mfloat_t v = nv;

    // it leaves the lip on the tangent and then gravity takes it
    const mfloat_t out = 7.0f * v + 3.0f * v * v;
    const mfloat_t drop = c->drop * (v * 0.18f + v * v * 0.82f);

    const mfloat_t spread = 1 + v * 0.55f;
    const mfloat_t wander = (fbm2(across * 3.0f + c->seed, v * 5.0f - g_t * 2.4f, 3) - 0.5f) * 6.0f * v;

    p[0] = g_fall_dir[0] * out + (-g_fall_dir[1]) * across * c->w * spread + wander * 0.4f;
    p[1] = -drop;
    p[2] = g_fall_dir[1] * out + (g_fall_dir[0]) * across * c->w * spread + wander * 0.4f;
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

// ---- built things ----
static void boxEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct box_conf *c = (struct box_conf *)user_data;

    vec4 s;
    ry_superellipsoidPoint(s, nu, nv, c->e1, c->e2);

    p[0] = s[0] * c->w;
    p[1] = s[1] * c->h;
    p[2] = s[2] * c->d;
    p[3] = 1;
}

// A curtain wall with its crenellation as real geometry. u runs the length,
// v walks the cross section: up the outer face, across the walk, down the
// inner face. The top height is a square wave in u, so the step between two
// dice columns IS the side of a merlon.
//
// Which is why this object does not use the adaptive dicer. A square wave
// sampled at a rate that is not a multiple of its own frequency beats against
// it, and the merlons come out different widths -- and worse, DIFFERENT
// widths in every accumulation pass, because the dice rate follows the
// projected size and the lens moves. The step is pinned to eight per merlon
// instead. Fixed dice is the right answer whenever the surface has a
// frequency of its own.
static void wallEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct wall_conf *c = (struct wall_conf *)user_data;

    const mfloat_t x = (nu - 0.5f) * c->len;

    const mfloat_t m = nu * (mfloat_t)c->merlons;
    const mfloat_t frac = m - floor(m);
    const mfloat_t top = c->hgt + ((frac < 0.56f) ? c->merlon_h : 0);

    const mfloat_t half = c->thk * 0.5f;

    mfloat_t z, y;

    if (nv < 0.44f) {
        // outer face, bottom to top; battered slightly so it reads as built
        const mfloat_t t = nv / 0.44f;
        y = top * t;
        z = -half - (1 - t) * c->thk * 0.16f;
    } else if (nv < 0.56f) {
        const mfloat_t t = (nv - 0.44f) / 0.12f;
        y = top;
        z = mixf(-half, half, t);
    } else {
        const mfloat_t t = (nv - 0.56f) / 0.44f;
        y = top * (1 - t);
        z = half + t * c->thk * 0.10f;
    }

    p[0] = x;
    p[1] = y;
    p[2] = z;
    p[3] = 1;
}

static void towerEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct roof_conf *c = (struct roof_conf *)user_data;

    ry_cylinderPoint(p, nu, nv, c->r, c->h);

    // Courses of stone, cut in -- a fraction of a dice cell deep, which is
    // exactly the sort of thing this renderer is for. The groove is a smooth
    // power of a cosine rather than a thresholded one: a hard edged notch a
    // tenth of a course wide would be sampled by whatever the dicer happened
    // to choose, and would crawl from pass to pass.
    const mfloat_t course = 0.5f + 0.5f * cos(nv * c->h * 0.55f * (mfloat_t)M_PI * 2);
    const mfloat_t joint = pow(course, 6.0f) * 0.050f;

    const mfloat_t k = 1 - joint;

    p[0] *= k;
    p[2] *= k;
}

// a cone with courses of shingles turned into it
static void roofEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct roof_conf *c = (struct roof_conf *)user_data;

    ry_conePoint(p, nu, nv, c->r, c->h);

    const mfloat_t row = nv * c->rings;
    const mfloat_t rf = row - floor(row);

    // each course stands a little proud of the one above it, and the tiles in
    // it are scalloped across
    const mfloat_t scallop = 0.5f + 0.5f * cos(nu * (mfloat_t)M_PI * 2 * 18.0f);
    const mfloat_t lift = (0.10f + 0.05f * scallop) * smooth01(rf * 4.0f) * (1 - smooth01((rf - 0.82f) * 6.0f));

    const mfloat_t k = 1 + lift * 0.13f;

    p[0] *= k;
    p[2] *= k;
    p[1] += lift * 0.10f;
}

// A pitched roof for the cottages -- hipped, not gabled. A gable is a prism
// with two open ends, and an open end on a DOUBLE sided shader is a hole you
// can see the inside of the roof through. Bringing the ridge down to the
// eaves over the last fifth of its length closes the surface and gets a hip,
// which is what these would have had anyway.
static void gableEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct box_conf *c = (struct box_conf *)user_data;

    const mfloat_t t = (nv - 0.5f) * 2;
    const mfloat_t at = fabs(t);

    const mfloat_t hip = minf(1.0f, minf(nu, 1 - nu) / 0.20f);

    const mfloat_t course = 0.5f + 0.5f * cos(at * 5.0f * (mfloat_t)M_PI * 2);

    p[0] = (nu - 0.5f) * 2 * c->w;
    p[1] = (1 - at) * c->h * hip + pow(course, 5.0f) * 0.06f;
    p[2] = t * c->d;
    p[3] = 1;
}

// cloth. Two travelling waves and a taper; the free end moves more than the
// hoisted one, which is all a flag really does.
static void pennantEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct box_conf *c = (struct box_conf *)user_data;

    const mfloat_t u = nu;
    const mfloat_t swallow = 1 - smooth01((u - 0.62f) / 0.38f) * (fabs(nv - 0.5f) < 0.22f ? 1.0f : 0.0f);

    const mfloat_t wave = sin(u * 7.4f - g_t * 6.2f) * 0.22f + sin(u * 3.1f - g_t * 3.7f) * 0.14f;

    p[0] = u * c->w * swallow;
    p[1] = (nv - 0.5f) * c->h * (1 - u * 0.18f) + wave * u * c->h * 0.35f;
    p[2] = wave * u * c->w * 0.30f;
    p[3] = 1;
}

// ---- growing things ----
static void trunkEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct tree_conf *c = (struct tree_conf *)user_data;

    // c->r is the CANOPY radius; a trunk is a tenth of it
    const mfloat_t v = 1 - nv;
    const mfloat_t r = c->r * 0.11f * (1 - v * 0.42f) * (1 + 0.20f * sin(v * 9.0f + c->seed));

    const mfloat_t a = nu * (mfloat_t)M_PI * 2;
    const mfloat_t lean = sin(c->seed) * 0.35f;

    p[0] = sin(a) * r + lean * v * v;
    p[1] = v * c->h;
    p[2] = cos(a) * r + cos(c->seed) * 0.30f * v * v;
    p[3] = 1;
}

// A canopy is three stacked lobes with a bite of noise in them. Read at
// twenty pixels it is a tree; read at two hundred it is a tree with branches
// standing out of the silhouette, which is the difference between a forest
// and a green blanket.
static void canopyEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct tree_conf *c = (struct tree_conf *)user_data;

    vec4 s;
    ry_spherePoint(s, nu, nv);

    const mfloat_t up = s[1] * 0.5f + 0.5f;

    // conical, like the conifers these are supposed to be, with the whorls of
    // branches standing out of the silhouette
    const mfloat_t prof = pow(1 - up, 1.20f) * (1 + 0.42f * sin(up * 9.0f + c->seed));

    const mfloat_t lump = 0.78f + 0.46f * fbm3(s[0] * 2.4f + c->seed, s[1] * 2.4f, s[2] * 2.4f, 3);

    const mfloat_t r = c->r * prof * lump;

    p[0] = s[0] * r;
    p[1] = up * c->h + (1 - up) * 0.4f;
    p[2] = s[2] * r;
    p[3] = 1;
}

// ---- the things in the void ----
//
// An island off the edge, which is the same shape as the world it fell off:
// a flat green top, a rim, and a keel of rock tapering away underneath. v
// walks from the centre of the top out over the rim and down to the point.
static void isleEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct isle_conf *c = (struct isle_conf *)user_data;

    const mfloat_t a = nu * (mfloat_t)M_PI * 2;
    const mfloat_t cx = cos(a), sz = sin(a);

    // the outline is not a circle
    const mfloat_t wob = 0.80f + 0.40f * fbm2(cx * 1.9f + c->seed, sz * 1.9f, 4);

    mfloat_t r, y;

    if (nv < 0.42f) {
        const mfloat_t t = nv / 0.42f;

        r = c->r * wob * t;
        y = c->top * (1 - t * t * 0.34f)
          + (fbm2(cx * t * 3.4f + c->seed, sz * t * 3.4f, 4) - 0.5f) * c->top * 1.6f * t;
    } else {
        const mfloat_t t = (nv - 0.42f) / 0.58f;
        const mfloat_t k = pow(1 - t, 0.55f);

        r = c->r * wob * k * (1 + (fbm2(cx * 5.0f, sz * 5.0f + t * 4.0f + c->seed, 3) - 0.5f) * 0.30f * t);
        y = -c->keel * (t * 0.35f + t * t * 0.65f)
          - (fbm2(cx * 8.0f + 3.0f, sz * 8.0f + c->seed, 3) - 0.5f) * c->keel * 0.22f * t;
    }

    p[0] = cx * r;
    p[1] = y;
    p[2] = sz * r;
    p[3] = 1;
}

// Cumulus as solid geometry. CORNICE integrated a real density field through
// seventy-two slices because it was flying through the weather; this is a
// poster, and the clouds on a poster are objects with a lit top and a lilac
// underside. A lumped sphere gets there for a thousandth of the cost.
static void cloudEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct cloud_conf *c = (struct cloud_conf *)user_data;

    vec4 s;
    ry_spherePoint(s, nu, nv);

    const mfloat_t lobes = fbm3(s[0] * 1.55f + c->seed, s[1] * 1.55f, s[2] * 1.55f, 3);
    const mfloat_t fine = fbm3(s[0] * 4.10f, s[1] * 4.10f + c->seed, s[2] * 4.10f, 3);

    mfloat_t r = c->r * (0.58f + 0.62f * lobes + 0.16f * fine);

    // flat bottomed, because cumulus condenses at one altitude
    const mfloat_t flat = smooth01((-s[1] - 0.10f) * 3.4f);
    const mfloat_t y = s[1] * c->squash * r * mixf(1.0f, 0.30f, flat);

    p[0] = s[0] * r;
    p[1] = y;
    p[2] = s[2] * r;
    p[3] = 1;
}

// another one of these, a long way off
static void farWorldEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct world_conf *c = (struct world_conf *)user_data;

    const mfloat_t a = nu * (mfloat_t)M_PI * 2;
    const mfloat_t cx = cos(a), sz = sin(a);

    const mfloat_t wob = 0.86f + 0.28f * fbm2(cx * 2.2f + c->seed, sz * 2.2f, 4);

    mfloat_t r, y;

    if (nv < 0.38f) {
        const mfloat_t t = nv / 0.38f;

        r = c->r * wob * t;
        y = c->top + (fbm2(cx * t * 4.0f + c->seed, sz * t * 4.0f, 5) - 0.5f) * c->top * 2.2f * t;
    } else {
        const mfloat_t t = (nv - 0.38f) / 0.62f;
        const mfloat_t k = pow(1 - t, 0.62f);

        r = c->r * wob * k;
        y = -c->keel * (t * 0.30f + t * t * 0.70f)
          - (fbm2(cx * 6.0f, sz * 6.0f + c->seed, 4) - 0.5f) * c->keel * 0.26f * t;
    }

    p[0] = cx * r;
    p[1] = y;
    p[2] = sz * r;
    p[3] = 1;
}

// ---- things with wings ----
static void wyvernEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct wing_conf *c = (struct wing_conf *)user_data;

    const mfloat_t t = (nu - 0.5f) * 2;
    const mfloat_t at = fabs(t);

    // A slow wingbeat, for the same reason the orbits are slow: a flap that
    // carries the tip through a radian inside one shutter has no silhouette
    // left by the time fourteen passes have averaged it
    const mfloat_t flap = sin(g_t * 0.85f + c->seed) * 0.42f;

    // wing at the sides, body and tail down the middle
    const mfloat_t chord = c->chord * mixf(1.0f, 0.18f, pow(at, 1.4f));
    const mfloat_t sweep = at * at * c->chord * 1.30f;

    const mfloat_t s = (nv < 0.5f) ? nv * 2 : (1 - nv) * 2;
    const mfloat_t side = (nv < 0.5f) ? 1.0f : -1.0f;

    const mfloat_t body = (1 - smooth01(at * 7.0f)) * c->chord * 0.55f;
    const mfloat_t tail = (1 - smooth01(at * 7.0f)) * c->chord * 2.6f * smooth01((nv - 0.5f) * 2.0f);

    p[0] = t * c->span;
    p[1] = at * at * c->span * flap + side * sin(s * (mfloat_t)M_PI) * (chord * 0.07f + body * 0.30f);
    p[2] = sweep + (s - 0.30f) * chord + tail;
    p[3] = 1;
}

// ---- the party ----
// Four of them, on the road, for scale. At this range they are eleven pixels
// tall and the only thing that has to read is the silhouette and the colour
// of the cloak.
static void figureEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct tree_conf *c = (struct tree_conf *)user_data;

    vec4 s;
    ry_superellipsoidPoint(s, nu, nv, 0.72f, 0.86f);

    const mfloat_t up = s[1] * 0.5f + 0.5f;

    // a cloak: wide at the hem, in at the waist, shoulders, then the head
    mfloat_t r = c->r * (0.42f + 0.62f * pow(1 - up, 0.85f));
    if (up > 0.86f) {
        r = c->r * 0.34f * (1 - smooth01((up - 0.86f) / 0.14f) * 0.5f);
    }

    const mfloat_t stride = sin(g_t * 3.4f + c->seed) * 0.10f * (1 - up);

    p[0] = s[0] * r + stride;
    p[1] = up * c->h;
    p[2] = s[2] * r * 0.78f;
    p[3] = 1;
}

// a shard, faceted six ways, because gems in this world are the size of a cart
static void crystalEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct tree_conf *c = (struct tree_conf *)user_data;

    const mfloat_t a = nu * (mfloat_t)M_PI * 2;

    // hexagonal cross section: snap the radius to the facet plane
    const mfloat_t fa = a * 3.0f / (mfloat_t)M_PI;
    const mfloat_t facet = 1.0f / cos((fa - floor(fa) - 0.5f) * (mfloat_t)M_PI / 3.0f);

    const mfloat_t v = nv;
    mfloat_t prof;

    if (v < 0.16f) {
        prof = v / 0.16f;
    } else if (v < 0.74f) {
        prof = 1;
    } else {
        prof = pow(1 - (v - 0.74f) / 0.26f, 0.75f);
    }

    const mfloat_t r = c->r * prof * facet;

    p[0] = cos(a) * r;
    p[1] = v * c->h;
    p[2] = sin(a) * r + sin(c->seed) * v * c->h * 0.18f;
    p[3] = 1;
}

// ============================================================================
// sky, air
// ============================================================================
static void skyColor(mfloat_t *dir, mfloat_t *out) {
    vec3 sun;
    sunDir(sun);

    const mfloat_t up = dir[1];

    // Saturated, and staying saturated all the way down to the horizon. A sky
    // that washes out to near white at the bottom is what a photograph does;
    // it is also what walks this straight off the sky ramp and onto the grey
    // end of the cloud ramp, because nearest colour does not care what you
    // meant. In a fixed palette the ramps have to be kept apart.
    if (up >= 0) {
        const mfloat_t g = pow(1 - clamp01(up), 2.7f);

        out[0] = mixf(0.022f, 0.185f, g);
        out[1] = mixf(0.105f, 0.480f, g);
        out[2] = mixf(0.620f, 0.900f, g);
    } else {
        // Under the plane of the world there is no ground and no horizon,
        // only the drop getting colder. It falls away fast on purpose: the
        // contrast across the rim line IS the picture, and a few degrees of
        // sky below the edge have to be visibly darker than the few degrees
        // above it or the world stops reading as a thing with an edge.
        const mfloat_t k = smooth01(-up * 5.2f);

        out[0] = mixf(0.185f, 0.014f, k);
        out[1] = mixf(0.480f, 0.030f, k);
        out[2] = mixf(0.900f, 0.230f, k);

        const mfloat_t k2 = clamp01(-up * 9.0f - 0.55f);

        out[0] = mixf(out[0], 0.006f, k2);
        out[1] = mixf(out[1], 0.009f, k2);
        out[2] = mixf(out[2], 0.070f, k2);
    }

    const mfloat_t mu = glm_vec3_dot(dir, sun);
    const mfloat_t glow = pow(clamp01(mu), 8.0f) * 0.30f;

    out[0] += glow * 0.90f;
    out[1] += glow * 0.78f;
    out[2] += glow * 0.52f;
}

static void applyHaze(mfloat_t *color, mfloat_t dist, mfloat_t *view_dir, mfloat_t y) {
    // The whole world is five hundred metres across. Twenty kilometres of air
    // is CORNICE's problem, not this one: here the haze only has to separate
    // the castle from the far woods, and anything stronger turns a colour
    // picture into a grey one.
    const mfloat_t rho = exp(-clamp01((y + 30.0f) / 400.0f) * 0.75f);
    const mfloat_t f = 1 - exp(-dist * rho / 2600.0f);

    vec3 sky;
    skyColor(view_dir, sky);

    for (int i = 0; i < 3; i += 1) {
        color[i] = mixf(color[i], sky[i] * 0.95f, f);
    }
}

// ============================================================================
// what the tiles are made of
// ============================================================================
static vec3 g_tile_albedo[T_COUNT];

static void srgb3(mfloat_t r, mfloat_t g, mfloat_t b, mfloat_t *out) {
    out[0] = srgbToLinear(r);
    out[1] = srgbToLinear(g);
    out[2] = srgbToLinear(b);
}

static void tileAlbedoInit(void) {
    srgb3(0.33f, 0.60f, 0.24f, g_tile_albedo[T_GRASS]);
    srgb3(0.40f, 0.72f, 0.34f, g_tile_albedo[T_MEADOW]);
    srgb3(0.15f, 0.36f, 0.19f, g_tile_albedo[T_FOREST]);
    srgb3(0.48f, 0.35f, 0.22f, g_tile_albedo[T_DIRT]);
    srgb3(0.58f, 0.48f, 0.34f, g_tile_albedo[T_ROAD]);
    srgb3(0.46f, 0.45f, 0.47f, g_tile_albedo[T_ROCK]);
    srgb3(0.78f, 0.70f, 0.48f, g_tile_albedo[T_SAND]);
    srgb3(0.16f, 0.38f, 0.42f, g_tile_albedo[T_WATER]);
    srgb3(0.70f, 0.66f, 0.56f, g_tile_albedo[T_PLAZA]);
}

// The colour of a tile, read with the SAME bevel weights the geometry used.
// One table, one pair of weights: a tile cannot be green in the shader and
// flat in the height, and the join in the colour is exactly the join in the
// shape.
static void groundAlbedo(mfloat_t x, mfloat_t z, mfloat_t *out) {
    int i, j;
    mfloat_t tx, tz;
    tileCoord(x, z, &i, &j, &tx, &tz);

    const mfloat_t bx = bevel(tx), bz = bevel(tz);

    const mfloat_t w[4] = {
        (1 - bx) * (1 - bz), bx * (1 - bz),
        (1 - bx) * bz, bx * bz
    };

    const int ti[4] = { tileT(i, j), tileT(i + 1, j), tileT(i, j + 1), tileT(i + 1, j + 1) };
    const int ii[4] = { i, i + 1, i, i + 1 };
    const int jj[4] = { j, j, j + 1, j + 1 };

    out[0] = out[1] = out[2] = 0;

    for (int k = 0; k < 4; k += 1) {
        // every tile is its own shade, the way a hand painted map is
        const mfloat_t vary = 0.86f + 0.28f * hash2i(ii[k] * 13 + 5, jj[k] * 7 + 11);

        for (int c = 0; c < 3; c += 1) {
            out[c] += g_tile_albedo[ti[k]][c] * vary * w[k];
        }
    }
}

// ============================================================================
// the shader
// ============================================================================
static void cantripShader(mfloat_t *rgba, struct ryShader *shader, struct ryCamera *camera,
    struct ryShaderParams *params) {
    struct fx_data *data = (struct fx_data *)shader->user_data;

    const mfloat_t u = params->uv[0], v = params->uv[1];

    mfloat_t alpha = shader->transparent ? data->alpha : 1;
    vec4 base = { data->albedo[0], data->albedo[1], data->albedo[2], 1 };

    vec3 sun;
    sunDir(sun);

    // ---- the additive billboards ----
    if (data->kind == KIND_MIST || data->kind == KIND_GLOW) {
        const mfloat_t dx = (u - 0.5f) * 2, dy = (v - 0.5f) * 2;
        const mfloat_t r = sqrt(dx * dx + dy * dy);

        mfloat_t a = pow(clamp01(1 - r), data->k0) * alpha;

        if (data->kind == KIND_MIST) {
            a *= 0.55f + 0.75f * fbm3(dx * 2.2f + data->seed, dy * 2.2f, g_t * 0.6f, 3);
        }

        if (a < 0.002f) {
            rgba[0] = rgba[1] = rgba[2] = rgba[3] = 0;
            return;
        }

        vec3 c = { data->emit[0], data->emit[1], data->emit[2] };
        tonemap3(c);

        // no palette on the additive layers: they are a fraction of a colour
        // that is already on it, and snapping the fraction would put a hard
        // edge on the one thing in the frame that has none
        rgba[0] = c[0] * a; rgba[1] = c[1] * a;
        rgba[2] = c[2] * a; rgba[3] = a;
        return;
    }

    // ---- geometry ----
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

    vec3 spec = { 0, 0, 0 };
    mfloat_t shadow = 1;
    mfloat_t rough = 1;
    mfloat_t wrap = 0;

    // ---- water ----
    if (data->kind == KIND_WATER || data->kind == KIND_FALL) {
        vec3 h;
        glm_vec3_add(sun, toEye, h);
        glm_vec3_normalize(h);

        const mfloat_t nl = clamp01(glm_vec3_dot(n, sun));
        const mfloat_t fres = 0.05f + 0.95f * pow(1 - clamp01(glm_vec3_dot(n, toEye)), 4.0f);

        vec3 sky;
        vec3 refl = { n[0] * 2, n[1] * 2, n[2] * 2 };
        glm_vec3_scale(refl, glm_vec3_dot(n, toEye), refl);
        glm_vec3_sub(refl, toEye, refl);
        glm_vec3_normalize(refl);
        skyColor(refl, sky);

        if (data->kind == KIND_WATER) {
            const mfloat_t depth = maxf(wp[1] - groundHeight(wp[0], wp[2]), 0);

            // Beer on the depth: the shallows show the bed, the pools go
            // green then blue, and the bank is a soft line rather than a cut
            const mfloat_t k = 1 - exp(-depth * 0.85f);

            vec3 shallow, deep;
            srgb3(0.42f, 0.80f, 0.72f, shallow);
            srgb3(0.05f, 0.28f, 0.52f, deep);

            for (int i = 0; i < 3; i += 1) {
                base[i] = mixf(shallow[i], deep[i], k) * (0.45f + 0.75f * nl);
                base[i] = mixf(base[i], sky[i] * 0.85f, fres * 0.80f);
            }

            const mfloat_t sp = pow(clamp01(glm_vec3_dot(h, n)), 180.0f) * 3.4f;
            spec[0] = sp * 1.05f; spec[1] = sp; spec[2] = sp * 0.9f;

            alpha = clamp01(0.42f + 0.55f * fres + k * 0.30f);

            // rapids go white where the surface is torn
            const mfloat_t tear = clamp01((1 - clamp01(glm_vec3_dot(n, (vec3){ 0, 1, 0 }))) * 6.0f);
            for (int i = 0; i < 3; i += 1) {
                base[i] = mixf(base[i], 1.20f, tear * 0.75f);
            }
            alpha = clamp01(alpha + tear * 0.5f);
        } else {
            struct fall_conf *c = (struct fall_conf *)data->eval_user_data;

            // Ropes. A falling sheet does not stay a sheet: it separates into
            // strands, and the gaps between them are what you actually see
            // through.
            const mfloat_t strand = fbm2(u * 46.0f + data->seed, v * 5.0f - g_t * 9.0f, 3);
            const mfloat_t edge = 1 - smooth01((fabs(u - 0.5f) * 2 - 0.72f) / 0.28f);

            mfloat_t body = clamp01((strand - 0.30f) * 2.4f) * edge;

            // and it turns to vapour on the way down
            body *= mixf(1.0f, 0.16f, smooth01(v * 1.25f));

            vec3 white, foam;
            srgb3(0.86f, 0.95f, 1.00f, white);
            srgb3(0.55f, 0.82f, 0.92f, foam);

            for (int i = 0; i < 3; i += 1) {
                base[i] = mixf(foam[i], white[i], smooth01(v * 2.2f)) * (0.85f + 1.35f * clamp01(nl + 0.35f));
                base[i] = mixf(base[i], sky[i], fres * 0.35f);
            }

            alpha = clamp01(body * 0.92f);
            (void)c;
        }

        if (alpha < 0.004f) {
            rgba[0] = rgba[1] = rgba[2] = rgba[3] = 0;
            return;
        }

        for (int i = 0; i < 3; i += 1) {
            base[i] += spec[i];
        }

        applyHaze(base, dist, viewDir, wp[1]);
        tonemap3(base);
        palMap(base, ditherAt(wp, n));

        rgba[0] = base[0] * alpha; rgba[1] = base[1] * alpha;
        rgba[2] = base[2] * alpha; rgba[3] = alpha;
        return;
    }

    // ---- solids ----
    if (data->kind == KIND_GROUND) {
        // The normal comes from the map, not from the patch. Every ground
        // patch is a different number of metres wide, so a finite difference
        // in uv is a different finite difference in each of them -- and the
        // bevels would come out sharp in one ring and soft in the next.
        const mfloat_t e = 0.42f;
        const mfloat_t hx = groundHeight(wp[0] + e, wp[2]) - groundHeight(wp[0] - e, wp[2]);
        const mfloat_t hz = groundHeight(wp[0], wp[2] + e) - groundHeight(wp[0], wp[2] - e);

        glm_vec3_copy((vec3){ -hx, 2 * e, -hz }, n);
        glm_vec3_normalize(n);

        groundAlbedo(wp[0], wp[2], base);

        int ti, tj;
        mfloat_t ttx, ttz;
        tileCoord(wp[0], wp[2], &ti, &tj, &ttx, &ttz);
        const int type = tileT(ti + (ttx > 0.5f ? 1 : 0), tj + (ttz > 0.5f ? 1 : 0));

        // ground cover, under the tile colour
        const mfloat_t blades = fbm2(wp[0] * 1.35f, wp[2] * 1.35f + 3.0f, 3);
        const mfloat_t patch = fbm2(wp[0] * 0.16f + 5.0f, wp[2] * 0.16f, 3);

        for (int i = 0; i < 3; i += 1) {
            base[i] *= 0.80f + 0.34f * blades * (0.5f + patch);
        }

        if (type == T_MEADOW) {
            // flowers, on their own grid so they come in drifts
            const int fx = (int)floor(wp[0] * 1.6f), fz = (int)floor(wp[2] * 1.6f);
            const mfloat_t f = hash2i(fx * 3 + 7, fz * 5 + 2);

            if (f > 0.80f) {
                vec3 petal;
                if (f > 0.93f) {
                    srgb3(1.00f, 0.86f, 0.28f, petal);
                } else {
                    srgb3(0.94f, 0.42f, 0.82f, petal);
                }

                const mfloat_t k = smooth01((f - 0.80f) * 12.0f) * 0.80f;
                for (int i = 0; i < 3; i += 1) {
                    base[i] = mixf(base[i], petal[i], k);
                }
            }
        }

        if (type == T_ROAD) {
            const mfloat_t rut = smooth01((fabs(fmod(roadDist(wp[0], wp[2]), 3.4f) - 1.7f) - 0.9f) * 2.4f);
            for (int i = 0; i < 3; i += 1) {
                base[i] *= mixf(0.74f, 1.06f, rut);
            }
        }

        shadow = sunShadow(wp);
        rough = 0.55f;
    } else if (data->kind == KIND_CLIFF) {
        const mfloat_t d = clamp01((groundHeight(wp[0], wp[2]) - wp[1]) / CLIFF_DROP);

        // Bedding planes: the same rock, in bands, because the underside of a
        // world is the one place you get to see what it is made of. They are
        // banded in y and only loosely in x and z, which is what makes them
        // read as layers rather than as marble.
        vec3 stone, band, deep;
        srgb3(0.62f, 0.48f, 0.36f, stone);
        srgb3(0.46f, 0.32f, 0.30f, band);
        srgb3(0.24f, 0.19f, 0.26f, deep);

        const mfloat_t strata = fbm2(wp[1] * 0.34f, (wp[0] + wp[2]) * 0.008f + 3.0f, 4);
        const mfloat_t grit = fbm2(wp[0] * 0.30f, wp[2] * 0.30f + 7.0f, 4);

        for (int i = 0; i < 3; i += 1) {
            const mfloat_t rock = mixf(band[i], stone[i], smooth01((strata - 0.42f) * 3.4f));
            base[i] = mixf(rock, deep[i], clamp01(d * 1.15f)) * (0.78f + 0.44f * grit);
        }

        // the fringe of green that survives just under the lip
        const mfloat_t moss = smooth01((0.055f - d) / 0.055f) * smooth01(grit * 2.4f - 0.7f);
        vec3 green;
        srgb3(0.26f, 0.52f, 0.22f, green);

        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(base[i], green[i], moss * 0.85f);
        }

        shadow = 0.30f + 0.70f * smooth01((0.35f - d) * 2.0f);
        rough = 0.85f;
    } else if (data->kind == KIND_CANOPY) {
        const mfloat_t needle = fbm3(p0[0] * 3.4f + data->seed, p0[1] * 3.4f, p0[2] * 3.4f, 3);
        const mfloat_t up = clamp01(n[1] * 0.5f + 0.5f);

        for (int i = 0; i < 3; i += 1) {
            base[i] *= 0.58f + 0.85f * needle * (0.45f + 0.75f * up);
        }

        shadow = sunShadow(wp) * 0.4f + 0.6f;
        wrap = 0.45f;
        rough = 0.9f;
    } else if (data->kind == KIND_ISLE) {
        struct isle_conf *c = (struct isle_conf *)data->eval_user_data;

        const mfloat_t up = clamp01(n[1]);
        const mfloat_t cap = smooth01((p0[1] / (c->top + 0.001f) - 0.35f) * 2.2f) * smooth01((up - 0.42f) * 3.2f);

        vec3 rock, green;
        srgb3(0.48f, 0.38f, 0.32f, rock);
        srgb3(0.28f, 0.54f, 0.24f, green);

        const mfloat_t strata = fbm2(p0[1] * 0.30f + c->seed, (p0[0] + p0[2]) * 0.05f, 4);

        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(rock[i] * (0.60f + 0.80f * strata), green[i], cap);
        }

        rough = 0.85f;
    } else if (data->kind == KIND_CLOUD) {
        struct cloud_conf *c = (struct cloud_conf *)data->eval_user_data;

        // A cloud is not a diffuse surface, it is a very deep scatterer: light
        // that goes in comes out somewhere else. Wrapped lambert plus a strong
        // lift from below is a two-term stand-in that gets the one thing that
        // matters -- white on top, lilac underneath, never black.
        const mfloat_t nl = glm_vec3_dot(n, sun);
        const mfloat_t lit = clamp01((nl + 0.55f) / 1.55f);

        vec3 top, belly;
        srgb3(1.00f, 0.99f, 0.97f, top);
        srgb3(0.52f, 0.53f, 0.72f, belly);

        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(belly[i], top[i], pow(lit, 0.75f)) * 1.15f;
        }

        // silver lining
        const mfloat_t rim = pow(clamp01(1 - glm_vec3_dot(n, toEye)), 3.0f) * clamp01(nl + 0.30f);
        for (int i = 0; i < 3; i += 1) {
            base[i] += rim * 0.85f;
        }

        applyHaze(base, dist, viewDir, wp[1]);
        tonemap3(base);
        palMap(base, ditherAt(wp, n));

        rgba[0] = base[0]; rgba[1] = base[1]; rgba[2] = base[2]; rgba[3] = 1;
        (void)c;
        return;
    } else if (data->kind == KIND_FARWORLD) {
        struct world_conf *c = (struct world_conf *)data->eval_user_data;

        const mfloat_t up = clamp01(n[1]);
        const mfloat_t cap = smooth01((p0[1] / (c->top + 0.001f) - 0.2f) * 2.0f) * smooth01((up - 0.35f) * 3.0f);

        vec3 rock, green;
        srgb3(0.42f, 0.34f, 0.34f, rock);
        srgb3(0.30f, 0.56f, 0.26f, green);

        const mfloat_t strata = fbm2(p0[1] * 0.006f + c->seed, (p0[0] + p0[2]) * 0.0016f, 4);

        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(rock[i] * (0.62f + 0.75f * strata), green[i], cap);
        }

        rough = 0.9f;
    } else if (data->kind == KIND_ROOF) {
        struct roof_conf *c = (struct roof_conf *)data->eval_user_data;

        // the courses read darker at their lip, which is the shadow the tile
        // above throws on the tile below
        const mfloat_t row = v * c->rings;
        const mfloat_t rf = row - floor(row);

        const mfloat_t ao = 0.62f + 0.55f * smooth01(rf * 3.0f);
        const mfloat_t tile = 0.88f + 0.24f * hash2i((int)(u * 220.0f), (int)row);

        for (int i = 0; i < 3; i += 1) {
            base[i] *= ao * tile;
        }

        rough = 0.35f;
    } else if (data->kind == KIND_STONE || data->kind == KIND_PLASTER) {
        // blockwork, and the weathering that collects at the courses
        const mfloat_t course = fbm2(wp[1] * 2.6f, (wp[0] + wp[2]) * 0.55f + 3.0f, 3);
        const mfloat_t stain = fbm2(wp[0] * 0.22f + 9.0f, wp[2] * 0.22f, 4);

        for (int i = 0; i < 3; i += 1) {
            base[i] *= (0.86f + 0.26f * course) * (0.88f + 0.22f * stain);
        }

        // damp at the foot of a wall
        const mfloat_t foot = smooth01((CASTLE_Y + 3.0f - wp[1]) * 0.5f);
        base[0] *= mixf(1.0f, 0.80f, foot);
        base[1] *= mixf(1.0f, 0.84f, foot);
        base[2] *= mixf(1.0f, 0.92f, foot);

        shadow = sunShadow(wp);
        rough = data->kind == KIND_PLASTER ? 0.8f : 0.7f;
    } else if (data->kind == KIND_GOLD) {
        const mfloat_t nl = clamp01(glm_vec3_dot(n, sun));

        vec3 h;
        glm_vec3_add(sun, toEye, h);
        glm_vec3_normalize(h);

        const mfloat_t sp = pow(clamp01(glm_vec3_dot(h, n)), 45.0f) * 2.6f;

        spec[0] = sp * 1.10f; spec[1] = sp * 0.86f; spec[2] = sp * 0.36f;

        for (int i = 0; i < 3; i += 1) {
            base[i] *= 0.55f + 0.85f * nl;
        }

        rough = 0.25f;
    } else if (data->kind == KIND_CRYSTAL) {
        const mfloat_t nl = clamp01(glm_vec3_dot(n, sun));
        const mfloat_t fres = pow(1 - clamp01(glm_vec3_dot(n, toEye)), 3.0f);

        vec3 h;
        glm_vec3_add(sun, toEye, h);
        glm_vec3_normalize(h);

        const mfloat_t sp = pow(clamp01(glm_vec3_dot(h, n)), 90.0f) * 3.2f;

        for (int i = 0; i < 3; i += 1) {
            base[i] = base[i] * (0.30f + 1.30f * nl) + data->emit[i] * (0.30f + 0.70f * fres);
            spec[i] = sp;
        }

        rough = 0.2f;
    } else if (data->kind == KIND_CLOTH) {
        wrap = 0.30f;
        rough = 0.95f;

        // a device on the flag: a band across the fly
        const mfloat_t band = smooth01((0.16f - fabs(v - 0.5f)) * 9.0f);
        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(base[i], data->emit[i], band);
        }
    } else if (data->kind == KIND_TRUNK || data->kind == KIND_WOOD) {
        const mfloat_t bark = fbm2(u * 22.0f, p0[1] * 2.4f + data->seed, 3);

        for (int i = 0; i < 3; i += 1) {
            base[i] *= 0.66f + 0.62f * bark;
        }

        shadow = sunShadow(wp) * 0.5f + 0.5f;
        rough = 0.95f;
    } else if (data->kind == KIND_WING) {
        // membrane: thin, so it lights from both sides
        wrap = 0.55f;
        rough = 0.9f;

        const mfloat_t vein = smooth01((fbm2(u * 9.0f + data->seed, v * 3.0f, 3) - 0.52f) * 8.0f);
        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(base[i], data->emit[i], vein * 0.6f);
        }
    } else if (data->kind == KIND_FIGURE) {
        wrap = 0.25f;
        rough = 0.9f;
        shadow = sunShadow(wp);
    }

    // ---- the light ----
    //
    // One sun, the sky as a dome and a bounce off whatever is underneath.
    // Nothing here is trying to be physical; it is trying to leave every ramp
    // in the palette somewhere useful.
    const mfloat_t nl_raw = glm_vec3_dot(n, sun);
    const mfloat_t nl = clamp01((nl_raw + wrap) / (1 + wrap));

    const mfloat_t sky_up = clamp01(0.5f + 0.5f * n[1]);
    const mfloat_t bounce = clamp01(0.5f - 0.5f * n[1]);

    vec3 lit = {
        nl * shadow * 2.05f + sky_up * 0.175f + bounce * 0.115f,
        nl * shadow * 2.00f + sky_up * 0.245f + bounce * 0.135f,
        nl * shadow * 1.82f + sky_up * 0.430f + bounce * 0.150f
    };

    for (int i = 0; i < 3; i += 1) {
        base[i] = base[i] * lit[i] * mixf(1.0f, 0.92f, rough) + spec[i] * shadow;
    }

    applyHaze(base, dist, viewDir, wp[1]);
    tonemap3(base);
    palMap(base, ditherAt(wp, n));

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
        fprintf(stderr, "cantrip: out of object slots (%d)\n", FX_MAX_OBJECTS);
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
    it->data->normal_eps = 0.0016f;
    it->data->normal_eps_v = 0.0016f;
    it->data->seed = hash1((mfloat_t)g_item_count * 3.3f) * 30.0f;
    glm_vec3_copy((vec3){ 0.42f, 0.42f, 0.42f }, it->data->albedo);
    glm_vec3_copy((vec3){ 1, 1, 1 }, it->data->emit);
    glm_mat4_identity(it->data->model);

    it->shader = ry_newShader(cantripShader);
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

// Everything in the void and everything in the sky is placed in the camera's
// frame -- so far along the view axis, so far to the side, at this height --
// rather than in world polar coordinates. Standing off the edge, the window
// you can see the underside of the world through is a narrow wedge between
// the keel of the near rim and the bottom of the frame, and placing anything
// in it by angle and radius is guesswork. Placing it by where it lands in the
// picture is not.
static void placeInView(mfloat_t dh, mfloat_t lateral, mfloat_t y, mfloat_t *out) {
    vec3 f = { g_cam_fwd[0], 0, g_cam_fwd[2] };
    glm_vec3_normalize(f);

    out[0] = g_eye[0] + f[0] * dh - f[2] * lateral;
    out[1] = y;
    out[2] = g_eye[2] + f[2] * dh + f[0] * lateral;
}

static void setAlbedo(struct fx_object *o, mfloat_t r, mfloat_t g, mfloat_t b) {
    srgb3(r, g, b, o->data->albedo);
}

static void setEmit(struct fx_object *o, mfloat_t r, mfloat_t g, mfloat_t b) {
    srgb3(r, g, b, o->data->emit);
}

// ---- the ground ----
static void buildGround(void) {
    // Rings graded so the near ones are narrow: the camera sits close to the
    // middle of the disc, so radius and distance are very nearly the same
    // number and grading in one grades the other.
    static const mfloat_t rt[G_RINGS + 1] = {
        0.00f, 0.30f, 0.50f, 0.65f, 0.76f,
        0.85f, 0.91f, 0.955f, 0.982f, 1.00f
    };

    for (int i = 0; i < G_RINGS; i += 1) {
        for (int j = 0; j < G_SECTORS; j += 1) {
            const mfloat_t a0 = (mfloat_t)j / G_SECTORS * (mfloat_t)M_PI * 2;
            const mfloat_t a1 = (mfloat_t)(j + 1) / G_SECTORS * (mfloat_t)M_PI * 2;

            struct ring_conf c;
            c.t0 = rt[i]; c.t1 = rt[i + 1];
            c.a0 = a0; c.a1 = a1;

            // bound it before deciding to keep it
            vec3 lo = { 1e9f, 1e9f, 1e9f }, hi = { -1e9f, -1e9f, -1e9f };
            for (int k = 0; k < 9; k += 1) {
                vec4 p;
                groundEval(&c, p, (mfloat_t)(k % 3) * 0.5f, (mfloat_t)(k / 3) * 0.5f);

                for (int m = 0; m < 3; m += 1) {
                    lo[m] = minf(lo[m], p[m]);
                    hi[m] = maxf(hi[m], p[m]);
                }
            }

            vec3 mid, ext;
            glm_vec3_add(lo, hi, mid);
            glm_vec3_scale(mid, 0.5f, mid);
            glm_vec3_sub(hi, lo, ext);

            if (!inView(mid, glm_vec3_norm(ext) * 0.5f + 12.0f)) {
                continue;
            }

            g_ring[g_ring_count] = c;

            const mint_t dice = (i < 4) ? 420 : ((i < 8) ? 330 : 260);

            addObject(g_scene, groundEval, &g_ring[g_ring_count], KIND_GROUND, NORMAL, 0, 1,
                shade_rate, dice, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);

            g_ring_count += 1;
        }
    }
}

static void buildCliff(void) {
    for (int j = 0; j < G_SECTORS; j += 1) {
        struct rim_conf c;
        c.a0 = (mfloat_t)j / G_SECTORS * (mfloat_t)M_PI * 2;
        c.a1 = (mfloat_t)(j + 1) / G_SECTORS * (mfloat_t)M_PI * 2;

        vec3 lo = { 1e9f, 1e9f, 1e9f }, hi = { -1e9f, -1e9f, -1e9f };
        for (int k = 0; k < 9; k += 1) {
            vec4 p;
            cliffEval(&c, p, (mfloat_t)(k % 3) * 0.5f, (mfloat_t)(k / 3) * 0.5f);

            for (int m = 0; m < 3; m += 1) {
                lo[m] = minf(lo[m], p[m]);
                hi[m] = maxf(hi[m], p[m]);
            }
        }

        vec3 mid, ext;
        glm_vec3_add(lo, hi, mid);
        glm_vec3_scale(mid, 0.5f, mid);
        glm_vec3_sub(hi, lo, ext);

        if (!inView(mid, glm_vec3_norm(ext) * 0.5f + 12.0f)) {
            continue;
        }

        g_rim[g_rim_count] = c;

        addObject(g_scene, cliffEval, &g_rim[g_rim_count], KIND_CLIFF, NORMAL, 0, 1,
            shade_rate * 1.15f, 300, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);

        g_rim_count += 1;
    }
}

// ---- the water, and where it goes ----
static void findFall(void) {
    mfloat_t s = 0;

    for (; s < g_river_total; s += 0.5f) {
        // position at s
        mfloat_t px = 0, pz = 0;

        for (int i = 1; i < RIVER_PTS; i += 1) {
            if (s <= g_river_len[i] || i == RIVER_PTS - 1) {
                const mfloat_t seg = g_river_len[i] - g_river_len[i - 1];
                const mfloat_t t = clamp01((s - g_river_len[i - 1]) / (seg > 1e-4f ? seg : 1));

                px = mixf(river_pt[i - 1][0], river_pt[i][0], t);
                pz = mixf(river_pt[i - 1][1], river_pt[i][1], t);
                break;
            }
        }

        if (discRadius(px, pz) > rimRadius(discAngle(px, pz))) {
            g_fall_s = s;
            glm_vec3_copy((vec3){ px, riverSurfaceY(s), pz }, g_fall_pos);
            break;
        }
    }

    // the tangent it leaves on
    for (int i = 1; i < RIVER_PTS; i += 1) {
        if (g_fall_s <= g_river_len[i] || i == RIVER_PTS - 1) {
            mfloat_t tx = river_pt[i][0] - river_pt[i - 1][0];
            mfloat_t tz = river_pt[i][1] - river_pt[i - 1][1];

            const mfloat_t l = sqrt(tx * tx + tz * tz);

            g_fall_dir[0] = tx / l;
            g_fall_dir[1] = tz / l;
            break;
        }
    }
}

static void buildWater(void) {
    // the river, in segments, so the parts of it that are behind the camera
    // are never built
    const int segs = 8;

    for (int i = 0; i < segs; i += 1) {
        struct ribbon_conf c;
        c.s0 = g_fall_s * (mfloat_t)i / segs;
        c.s1 = g_fall_s * (mfloat_t)(i + 1) / segs;

        vec3 lo = { 1e9f, 1e9f, 1e9f }, hi = { -1e9f, -1e9f, -1e9f };
        for (int k = 0; k < 9; k += 1) {
            vec4 p;
            riverEval(&c, p, (mfloat_t)(k % 3) * 0.5f, (mfloat_t)(k / 3) * 0.5f);

            for (int m = 0; m < 3; m += 1) {
                lo[m] = minf(lo[m], p[m]);
                hi[m] = maxf(hi[m], p[m]);
            }
        }

        vec3 mid, ext;
        glm_vec3_add(lo, hi, mid);
        glm_vec3_scale(mid, 0.5f, mid);
        glm_vec3_sub(hi, lo, ext);

        if (!inView(mid, glm_vec3_norm(ext) * 0.5f + 8.0f)) {
            continue;
        }

        g_ribbon[g_ribbon_count] = c;

        struct fx_object *o = addObject(g_scene, riverEval, &g_ribbon[g_ribbon_count],
            KIND_WATER, NORMAL, 1, 1, shade_rate, 320,
            (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);

        o->shader->alpha_test = 0.004f;
        o->data->normal_eps = 0.004f;
        o->data->normal_eps_v = 0.0016f;

        g_ribbon_count += 1;
    }

    // ---- over the edge ----
    for (int i = 0; i < 3; i += 1) {
        struct fall_conf *c = &g_fall[g_fall_count++];

        c->w = RIVER_W * (0.62f + 0.18f * (mfloat_t)i);
        c->drop = CLIFF_DROP * (3.00f + 0.70f * (mfloat_t)i);
        c->seed = (mfloat_t)i * 7.3f;

        struct fx_object *o = addObject(g_scene, fallEval, c, KIND_FALL, NORMAL, 1, 1,
            shade_rate * 1.4f, 260, g_fall_pos, (vec3){ 1, 1, 1 }, NULL);

        o->shader->alpha_test = 0.006f;
        o->data->normal_eps = 0.004f;
        o->data->normal_eps_v = 0.004f;
        o->data->seed = (mfloat_t)i * 3.7f;
    }

    // the plume. It does not land anywhere -- it just stops being water.
    for (int i = 0; i < 7; i += 1) {
        const mfloat_t t = (mfloat_t)i / 6.0f;
        const mfloat_t drop = 62.0f + t * t * 150.0f;
        const mfloat_t r = 7.0f + t * 19.0f;

        vec3 pos = {
            g_fall_pos[0] + g_fall_dir[0] * (8.0f + t * 16.0f) + (hash1((mfloat_t)i * 2.1f) - 0.5f) * 11.0f,
            g_fall_pos[1] - drop,
            g_fall_pos[2] + g_fall_dir[1] * (8.0f + t * 16.0f) + (hash1((mfloat_t)i * 5.7f) - 0.5f) * 11.0f
        };

        struct fx_object *o = addObject(g_scene, billboardEval, NULL, KIND_MIST, ADDITIVE, 1,
            0.22f - t * 0.15f, 2.4f, 36, pos, (vec3){ r, r, r }, NULL);

        setEmit(o, 0.80f, 0.92f, 1.00f);
        o->data->k0 = 2.2f;
        o->shader->shading = SMOOTH;
        o->shader->alpha_test = 0.003f;
        o->grid->step_u = 1.0f / 10.0f;
        o->grid->step_v = 1.0f / 10.0f;
    }
}

// ---- the castle ----
static struct rySceneNode *g_castle;

static struct fx_object *addSlab(struct rySceneNode *node, mfloat_t x, mfloat_t y, mfloat_t z,
    mfloat_t w, mfloat_t h, mfloat_t d, int kind, mint_t dice, mfloat_t yaw) {
    struct box_conf *b = &g_box[g_box_count++];

    b->w = w; b->h = h; b->d = d;
    b->e1 = 0.10f; b->e2 = 0.10f;

    struct fx_object *o = addObject(node, boxEval, b, kind, NORMAL, 0, 1,
        shade_rate, dice, (vec3){ x, y, z }, (vec3){ 1, 1, 1 }, (vec3){ 0, yaw, 0 });

    o->data->normal_eps = 0.004f;
    o->data->normal_eps_v = 0.004f;

    return o;
}

static struct fx_object *addRoof(struct rySceneNode *node, mfloat_t x, mfloat_t y, mfloat_t z,
    mfloat_t r, mfloat_t h, mfloat_t rings) {
    struct roof_conf *c = &g_roof[g_roof_count++];

    c->r = r; c->h = h; c->rings = rings;

    // ry_conePoint puts the apex at nv = 0 and the base at nv = 1, both
    // measured up from the object origin -- so the origin goes at the top of
    // the tower, not a roof height above it
    struct fx_object *o = addObject(node, roofEval, c, KIND_ROOF, NORMAL, 0, 1,
        shade_rate, 300, (vec3){ x, y, z }, (vec3){ 1, 1, 1 }, NULL);

    o->data->normal_eps = 0.0016f;
    o->data->normal_eps_v = 0.0016f;

    return o;
}

static struct fx_object *addTower(struct rySceneNode *node, mfloat_t x, mfloat_t z,
    mfloat_t r, mfloat_t h) {
    struct roof_conf *c = &g_roof[g_roof_count++];

    c->r = r; c->h = h; c->rings = 0;

    struct fx_object *o = addObject(node, towerEval, c, KIND_STONE, NORMAL, 0, 1,
        shade_rate, 320, (vec3){ x, 0, z }, (vec3){ 1, 1, 1 }, NULL);

    o->data->normal_eps = 0.0016f;
    o->data->normal_eps_v = 0.0016f;
    setAlbedo(o, 0.72f, 0.70f, 0.68f);

    return o;
}

static void addPennant(struct rySceneNode *node, mfloat_t x, mfloat_t y, mfloat_t z,
    mfloat_t len, mfloat_t hgt, mfloat_t yaw, mfloat_t r, mfloat_t g, mfloat_t b) {
    struct box_conf *c = &g_box[g_box_count++];

    c->w = len; c->h = hgt; c->d = 0; c->e1 = 0; c->e2 = 0;

    struct fx_object *o = addObject(node, pennantEval, c, KIND_CLOTH, NORMAL, 0, 1,
        shade_rate, 90, (vec3){ x, y, z }, (vec3){ 1, 1, 1 }, (vec3){ 0, yaw, 0 });

    o->data->normal_eps = 0.006f;
    o->data->normal_eps_v = 0.006f;
    setAlbedo(o, r, g, b);
    setEmit(o, 1.00f, 0.86f, 0.30f);
}

// The wall. Fixed dice, eight columns per merlon -- see wallEval for why the
// adaptive dicer is the wrong tool for a surface with a square wave in it.
static void addWall(struct rySceneNode *node, mfloat_t x, mfloat_t z,
    mfloat_t len, mfloat_t hgt, mfloat_t yaw, int merlons) {
    struct wall_conf *c = &g_wall[g_wall_count++];

    c->len = len; c->hgt = hgt; c->thk = 3.4f;
    c->merlon_h = 2.1f; c->merlons = merlons;

    struct fx_object *o = addObject(node, wallEval, c, KIND_STONE, NORMAL, 0, 1,
        0, 512, (vec3){ x, 0, z }, (vec3){ 1, 1, 1 }, (vec3){ 0, yaw, 0 });

    o->grid->step_u = 1.0f / (mfloat_t)(merlons * 8);
    o->grid->step_v = 1.0f / 72.0f;
    o->data->normal_eps = 1.0f / (mfloat_t)(merlons * 8) * 0.5f;
    o->data->normal_eps_v = 0.004f;

    setAlbedo(o, 0.70f, 0.68f, 0.66f);
}

static void buildCastle(void) {
    g_castle = ry_newSceneNode();
    ry_addSceneNode(g_scene, g_castle);

    glm_mat4_identity(g_castle->transform);
    glm_translate(g_castle->transform, (vec3){ CASTLE_X, CASTLE_Y, CASTLE_Z });
    glm_rotate_y(g_castle->transform, glm_rad(CASTLE_YAW), g_castle->transform);

    const mfloat_t hw = 37.0f, hd = 29.0f;

    // ---- the enceinte ----
    addWall(g_castle, 0, hd, hw * 2, 12.5f, 0, 22);
    addWall(g_castle, 0, -hd, hw * 2, 12.5f, 180.0f, 22);
    addWall(g_castle, -hw, 0, hd * 2, 12.5f, 90.0f, 17);
    addWall(g_castle, hw, 0, hd * 2, 12.5f, 270.0f, 17);

    // ---- towers ----
    static const mfloat_t tw[6][4] = {
        { -37.0f, -29.0f, 6.6f, 21.0f },
        {  37.0f, -29.0f, 6.6f, 21.0f },
        { -37.0f,  29.0f, 6.6f, 23.0f },
        {  37.0f,  29.0f, 6.6f, 23.0f },
        { -10.0f,  30.0f, 5.0f, 18.5f },
        {  10.0f,  30.0f, 5.0f, 18.5f }
    };

    static const mfloat_t roof_col[6][3] = {
        { 0.42f, 0.24f, 0.78f }, { 0.16f, 0.62f, 0.72f },
        { 0.42f, 0.24f, 0.78f }, { 0.16f, 0.62f, 0.72f },
        { 0.78f, 0.20f, 0.30f }, { 0.78f, 0.20f, 0.30f }
    };

    for (int i = 0; i < 6; i += 1) {
        const mfloat_t x = tw[i][0], z = tw[i][1], r = tw[i][2], h = tw[i][3];

        addTower(g_castle, x, z, r, h);

        struct fx_object *rf = addRoof(g_castle, x, h, z, r * 1.22f, r * 2.35f, 7.0f);
        setAlbedo(rf, roof_col[i][0], roof_col[i][1], roof_col[i][2]);

        // the finial, and the flag on it
        struct fx_object *k = addSlab(g_castle, x, h + r * 2.35f + 0.55f, z, 0.42f, 0.55f, 0.42f,
            KIND_GOLD, 60, 0);
        setAlbedo(k, 0.95f, 0.78f, 0.26f);

        addPennant(g_castle, x + 0.2f, h + r * 2.35f + 0.9f, z, 5.6f, 2.0f,
            (mfloat_t)i * 37.0f, roof_col[i][0] * 1.1f, roof_col[i][1] * 1.1f, roof_col[i][2] * 1.1f);

        addCaster(CASTLE_X + x * cos(glm_rad(CASTLE_YAW)) + z * sin(glm_rad(CASTLE_YAW)),
                  CASTLE_Y + h * 0.5f,
                  CASTLE_Z - x * sin(glm_rad(CASTLE_YAW)) + z * cos(glm_rad(CASTLE_YAW)),
                  r * 1.6f);
    }

    // ---- the gate ----
    struct fx_object *gate = addSlab(g_castle, 0, 8.0f, 30.0f, 10.5f, 8.0f, 3.0f, KIND_STONE, 200, 0);
    setAlbedo(gate, 0.66f, 0.63f, 0.60f);

    struct fx_object *arch = addSlab(g_castle, 0, 4.6f, 31.6f, 4.4f, 4.6f, 1.2f, KIND_STONE, 160, 0);
    setAlbedo(arch, 0.10f, 0.08f, 0.11f);

    // ---- the keep ----
    struct fx_object *keep = addSlab(g_castle, -8.0f, 15.0f, -6.0f, 11.0f, 15.0f, 9.5f, KIND_PLASTER, 320, 0);
    setAlbedo(keep, 0.86f, 0.82f, 0.74f);

    struct fx_object *keep_roof = addRoof(g_castle, -8.0f, 30.0f, -6.0f, 14.5f, 20.0f, 9.0f);
    setAlbedo(keep_roof, 0.46f, 0.22f, 0.72f);

    struct fx_object *keep_top = addSlab(g_castle, -8.0f, 50.6f, -6.0f, 0.6f, 0.9f, 0.6f, KIND_GOLD, 60, 0);
    setAlbedo(keep_top, 0.98f, 0.82f, 0.30f);

    addPennant(g_castle, -7.6f, 51.4f, -6.0f, 9.0f, 3.2f, 200.0f, 0.90f, 0.24f, 0.34f);

    addCaster(CASTLE_X - 8.0f * cos(glm_rad(CASTLE_YAW)) - 6.0f * sin(glm_rad(CASTLE_YAW)),
              CASTLE_Y + 16.0f,
              CASTLE_Z + 8.0f * sin(glm_rad(CASTLE_YAW)) - 6.0f * cos(glm_rad(CASTLE_YAW)), 16.0f);

    // ---- the wizard's tower, because there is always one ----
    addTower(g_castle, 20.0f, -12.0f, 4.4f, 42.0f);

    struct fx_object *sp = addRoof(g_castle, 20.0f, 42.0f, -12.0f, 5.6f, 17.0f, 8.0f);
    setAlbedo(sp, 0.14f, 0.58f, 0.70f);

    struct fx_object *orb = addSlab(g_castle, 20.0f, 60.2f, -12.0f, 1.1f, 1.1f, 1.1f, KIND_CRYSTAL, 90, 0);
    setAlbedo(orb, 0.30f, 0.80f, 0.90f);
    setEmit(orb, 0.55f, 0.95f, 1.00f);
    orb->data->k0 = 1.0f;

    struct fx_object *halo = addObject(g_scene, billboardEval, NULL, KIND_GLOW, ADDITIVE, 1, 0.75f,
        2.0f, 30,
        (vec3){ CASTLE_X + 20.0f * cos(glm_rad(CASTLE_YAW)) - 12.0f * sin(glm_rad(CASTLE_YAW)),
                CASTLE_Y + 60.2f,
                CASTLE_Z - 20.0f * sin(glm_rad(CASTLE_YAW)) - 12.0f * cos(glm_rad(CASTLE_YAW)) },
        (vec3){ 7.0f, 7.0f, 7.0f }, NULL);

    setEmit(halo, 0.42f, 0.88f, 1.00f);
    halo->data->k0 = 2.6f;
    halo->shader->shading = SMOOTH;
    halo->shader->alpha_test = 0.003f;
    halo->grid->step_u = 1.0f / 10.0f;
    halo->grid->step_v = 1.0f / 10.0f;

    // ---- buildings inside the bailey ----
    for (int i = 0; i < 5; i += 1) {
        const mfloat_t f = (mfloat_t)i * 4.7f + 2.0f;
        const mfloat_t x = -22.0f + hash1(f) * 46.0f;
        const mfloat_t z = -18.0f + hash1(f * 1.7f) * 30.0f;
        const mfloat_t w = 3.6f + hash1(f * 2.3f) * 2.4f;
        const mfloat_t h = 3.4f + hash1(f * 3.1f) * 1.8f;

        struct fx_object *b = addSlab(g_castle, x, h, z, w, h, w * 0.8f, KIND_PLASTER, 140, 0);
        setAlbedo(b, 0.88f, 0.84f, 0.76f);

        struct box_conf *g = &g_box[g_box_count++];
        g->w = w * 1.15f; g->h = w * 0.95f; g->d = w * 0.95f; g->e1 = 0; g->e2 = 0;

        struct fx_object *gr = addObject(g_castle, gableEval, g, KIND_ROOF, NORMAL, 0, 1,
            shade_rate, 160, (vec3){ x, h * 2, z }, (vec3){ 1, 1, 1 }, NULL);

        gr->data->normal_eps = 0.004f;
        gr->data->normal_eps_v = 0.004f;
        setAlbedo(gr, 0.72f, 0.28f, 0.22f);
    }
}

// ---- the village outside the gate ----
static void buildVillage(void) {
    static const mfloat_t hut[11][3] = {
        { 130.0f,  -90.0f,  28.0f }, { 112.0f,  -66.0f, 200.0f }, { 148.0f, -142.0f, 340.0f },
        { 168.0f, -178.0f,  70.0f }, {  86.0f,  -84.0f, 150.0f }, { 196.0f, -196.0f, 260.0f },
        {  60.0f,  -70.0f,  10.0f }, { 232.0f, -212.0f, 300.0f }, { 118.0f, -122.0f,  40.0f },
        {  32.0f,  -58.0f, 120.0f }, { 262.0f, -244.0f, 220.0f }
    };

    static const mfloat_t hut_roof[4][3] = {
        { 0.76f, 0.26f, 0.22f }, { 0.28f, 0.46f, 0.80f },
        { 0.20f, 0.60f, 0.50f }, { 0.66f, 0.34f, 0.74f }
    };

    for (int i = 0; i < 11; i += 1) {
        const mfloat_t x = hut[i][0], z = hut[i][1], yaw = hut[i][2];
        const mfloat_t y = groundHeight(x, z);

        vec3 c = { x, y + 3.0f, z };
        if (!inView(c, 12.0f)) {
            continue;
        }

        const mfloat_t w = 2.8f + hash1((mfloat_t)i * 3.7f) * 1.6f;
        const mfloat_t h = 2.6f + hash1((mfloat_t)i * 5.1f) * 1.0f;

        struct fx_object *b = addSlab(g_scene, x, y + h, z, w, h, w * 0.85f, KIND_PLASTER, 160, yaw);
        setAlbedo(b, 0.90f, 0.86f, 0.76f);

        struct box_conf *g = &g_box[g_box_count++];
        g->w = w * 1.2f; g->h = w * 1.0f; g->d = w * 1.0f; g->e1 = 0; g->e2 = 0;

        struct fx_object *gr = addObject(g_scene, gableEval, g, KIND_ROOF, NORMAL, 0, 1,
            shade_rate, 180, (vec3){ x, y + h * 2, z }, (vec3){ 1, 1, 1 }, (vec3){ 0, yaw, 0 });

        gr->data->normal_eps = 0.004f;
        gr->data->normal_eps_v = 0.004f;

        const int rc = i % 4;
        setAlbedo(gr, hut_roof[rc][0], hut_roof[rc][1], hut_roof[rc][2]);

        addCaster(x, y + h, z, w * 1.8f);
    }
}

// ---- the woods ----
static void buildForest(void) {
    // Counted first, then thinned to a budget with a hash. Walking the cells
    // and stopping at the cap would put every tree in the corner of the map
    // the loop happened to start in; a keep fraction computed up front thins
    // the whole forest evenly, and the hash makes the choice stable rather
    // than clumped.
    int candidates = 0;

    for (int cj = -34; cj <= 50; cj += 1) {
        for (int ci = -42; ci <= 42; ci += 1) {
            vec4 t;
            if (!treeAt(ci, cj, t)) {
                continue;
            }

            vec3 c = { t[0], t[1] + t[3] * 0.5f, t[2] };
            if (inView(c, t[3] * 0.8f)) {
                candidates += 1;
            }
        }
    }

    const mfloat_t keep = candidates > 0
        ? minf(1.0f, (mfloat_t)MAX_TREES / (mfloat_t)candidates) : 1.0f;

    for (int cj = -34; cj <= 50; cj += 1) {
        for (int ci = -42; ci <= 42; ci += 1) {
            vec4 t;
            if (!treeAt(ci, cj, t)) {
                continue;
            }

            vec3 c = { t[0], t[1] + t[3] * 0.5f, t[2] };
            if (!inView(c, t[3] * 0.8f)) {
                continue;
            }

            vec3 d;
            glm_vec3_sub(c, g_eye, d);
            const mfloat_t dist = glm_vec3_norm(d);

            // the near ones always stand; the far ones take their chances,
            // because out there the forest tile under them is already the
            // right green and a tree is three pixels
            if (dist > 420.0f && hash2i(ci * 7 + 1, cj * 3 + 5) > keep) {
                continue;
            }

            if (g_tree_count >= MAX_TREES) {
                return;
            }

            struct tree_conf *tc = &g_tree[g_tree_count++];

            tc->h = t[3];
            tc->r = t[3] * 0.30f;
            tc->seed = hash2i(ci + 3, cj + 9) * 12.0f;

            const mint_t dice = dist < 420.0f ? 110 : 64;

            struct fx_object *tr = addObject(g_scene, trunkEval, tc, KIND_TRUNK, NORMAL, 0, 1,
                shade_rate, dice, (vec3){ t[0], t[1] - 0.4f, t[2] }, (vec3){ 1, 1, 1 }, NULL);

            tr->data->normal_eps = 0.006f;
            tr->data->normal_eps_v = 0.006f;
            tr->grid->step_u = 1.0f / 10.0f;
            setAlbedo(tr, 0.34f, 0.24f, 0.18f);

            struct fx_object *cn = addObject(g_scene, canopyEval, tc, KIND_CANOPY, NORMAL, 0, 1,
                shade_rate, dice, (vec3){ t[0], t[1] + t[3] * 0.24f, t[2] }, (vec3){ 1, 1, 1 }, NULL);

            cn->data->normal_eps = 0.005f;
            cn->data->normal_eps_v = 0.005f;

            // conifers in the woods, something broader and lighter out of them
            const mfloat_t k = hash2i(ci * 5 + 1, cj * 11 + 4);
            if (k > 0.72f) {
                setAlbedo(cn, 0.30f, 0.56f, 0.20f);
            } else if (k > 0.44f) {
                setAlbedo(cn, 0.16f, 0.42f, 0.20f);
            } else {
                setAlbedo(cn, 0.20f, 0.48f, 0.26f);
            }
        }
    }
}

// ---- what is out there ----
static void buildIsles(void) {
    // { how far down the view, how far to the side, how deep, how big }.
    // They have to clear the keel of the near rim to be seen at all, which
    // means the further one stands the deeper it has to hang.
    // The window under the near keel is only about seven degrees deep, so
    // there is a band of depth at each distance that can be seen at all --
    // very roughly half the distance, below the eye. Note that the depth has
    // to be a DIFFERENT fraction of the distance for each one: a constant
    // fraction is a constant angle, and nine islands at a constant angle come
    // out as nine islands on one line across the picture however far apart
    // they actually are.
    static const mfloat_t isle[ISLES][4] = {
        {  700.0f,  -230.0f,  -260.0f,  24.0f },
        {  950.0f,   330.0f,  -461.0f,  34.0f },
        { 1200.0f,  -520.0f,  -486.0f,  44.0f },
        { 1500.0f,   260.0f,  -750.0f,  54.0f },
        { 1850.0f,  -820.0f,  -780.0f,  66.0f },
        {  820.0f,   480.0f,  -402.0f,  28.0f },
        { 2300.0f,   900.0f, -1060.0f,  88.0f },
        { 1080.0f,   -80.0f,  -499.0f,  30.0f },
        { 2700.0f,  -380.0f, -1220.0f, 104.0f }
    };

    for (int i = 0; i < ISLES; i += 1) {
        vec3 pos;
        placeInView(isle[i][0], isle[i][1], isle[i][2], pos);

        if (!inView(pos, isle[i][3] * 2.4f)) {
            continue;
        }

        struct isle_conf *c = &g_isle[i];

        c->r = isle[i][3];
        c->top = isle[i][3] * 0.20f;
        c->keel = isle[i][3] * 1.55f;
        c->seed = (mfloat_t)i * 5.3f;

        struct fx_object *o = addObject(g_scene, isleEval, c, KIND_ISLE, NORMAL, 0, 1,
            shade_rate * 1.1f, 300, pos, (vec3){ 1, 1, 1 }, NULL);

        o->data->normal_eps = 0.0018f;
        o->data->normal_eps_v = 0.0018f;

        // a few of them are still draining
        if (i == 0 || i == 2 || i == 4) {
            struct fall_conf *f = &g_fall[g_fall_count++];

            f->w = c->r * 0.055f;
            f->drop = c->keel * 1.35f;
            f->seed = (mfloat_t)i * 11.0f;

            vec3 fp = { pos[0] + c->r * 0.62f, pos[1], pos[2] + c->r * 0.30f };

            struct fx_object *fo = addObject(g_scene, fallEval, f, KIND_FALL, NORMAL, 1, 1,
                shade_rate * 1.5f, 180, fp, (vec3){ 1, 1, 1 }, NULL);

            fo->shader->alpha_test = 0.006f;
            fo->data->normal_eps = 0.006f;
            fo->data->normal_eps_v = 0.006f;
        }
    }
}

static void buildClouds(void) {
    for (int i = 0; i < CLOUDS; i += 1) {
        const mfloat_t f = (mfloat_t)i * 2.7f + 1.0f;

        // Two decks. One under the world -- which is most of why the drop
        // reads as a drop -- and one up in the sky behind everything. The
        // lower one has to hang below the line the near keel cuts, or the
        // world it is under is standing in front of it.
        const int under = (i % 3) != 0;

        const mfloat_t dh = under
            ? (1100.0f + hash1(f * 1.9f) * 2100.0f)
            : (1600.0f + hash1(f * 1.9f) * 4200.0f);

        const mfloat_t y = under
            ? (90.0f - dh * (0.465f + hash1(f * 3.3f) * 0.145f))
            : (280.0f + hash1(f * 3.3f) * 460.0f);

        vec3 pos;
        placeInView(dh, (hash1(f * 7.3f) - 0.5f) * dh * 1.15f, y, pos);

        const mfloat_t rad = under
            ? (26.0f + hash1(f * 5.1f) * 58.0f)
            : (44.0f + hash1(f * 5.1f) * 116.0f);

        if (!inView(pos, rad * 2.2f)) {
            continue;
        }

        struct cloud_conf *c = &g_cloud[i];

        c->r = rad;
        c->seed = f * 3.1f;
        c->squash = 0.42f + hash1(f * 7.7f) * 0.22f;

        struct mover *m = &g_drift[i];

        m->node = ry_newSceneNode();
        ry_addSceneNode(g_scene, m->node);
        glm_vec3_copy(pos, m->p0);
        m->speed = 0.6f + hash1(f * 9.3f) * 0.9f;
        m->phase = hash1(f * 11.7f) * 6.283f;
        m->radius = 0;
        m->height = 0;
        m->roll = 0;

        struct fx_object *o = addObject(m->node, cloudEval, c, KIND_CLOUD, NORMAL, 0, 1,
            shade_rate * 1.25f, 220, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);

        o->data->normal_eps = 0.0020f;
        o->data->normal_eps_v = 0.0020f;
    }
}

static void buildFarWorlds(void) {
    // { down the view, to the side, height, size }
    static const mfloat_t w[3][4] = {
        {  6000.0f, -1800.0f, 1250.0f,  900.0f },
        { 10500.0f,  2600.0f, 1100.0f, 1300.0f },
        { 15000.0f, -4200.0f, 2400.0f, 1600.0f }
    };

    for (int i = 0; i < 3; i += 1) {
        vec3 pos;
        placeInView(w[i][0], w[i][1], w[i][2], pos);

        if (!inView(pos, w[i][3] * 2.2f)) {
            continue;
        }

        struct world_conf *c = &g_world[i];

        c->r = w[i][3];
        c->top = w[i][3] * 0.11f;
        c->keel = w[i][3] * 0.90f;
        c->seed = (mfloat_t)i * 9.1f;

        struct fx_object *o = addObject(g_scene, farWorldEval, c, KIND_FARWORLD, NORMAL, 0, 1,
            shade_rate * 1.3f, 260, pos, (vec3){ 1, 1, 1 }, NULL);

        o->data->normal_eps = 0.0018f;
        o->data->normal_eps_v = 0.0018f;
    }
}

static void buildWyverns(void) {
    static const mfloat_t col[WYVERNS][3] = {
        { 0.62f, 0.20f, 0.26f }, { 0.24f, 0.34f, 0.68f },
        { 0.20f, 0.50f, 0.32f }, { 0.58f, 0.36f, 0.14f }
    };

    for (int i = 0; i < WYVERNS; i += 1) {
        const mfloat_t f = (mfloat_t)i * 3.3f + 2.0f;

        struct wing_conf *c = &g_wing[i];

        c->span = 6.5f + hash1(f * 1.7f) * 5.0f;
        c->chord = c->span * 0.42f;
        c->seed = hash1(f * 3.1f) * 30.0f;

        struct mover *m = &g_flock[i];

        m->node = ry_newSceneNode();
        ry_addSceneNode(g_scene, m->node);

        // Circling in the open air between the camera and the rim. Anything
        // further out than the edge and lower than its keel is behind the
        // cliff; in here they are the nearest things in the frame and the
        // only ones with any size to them.
        m->radius = 25.0f + hash1(f * 5.3f) * 35.0f;
        m->height = 42.0f - hash1(f * 7.1f) * 52.0f;
        // Slow. These are the nearest things in the frame, and the shutter is
        // three quarters of a second: at the rate the birds in CORNICE circle
        // they come out as streaks with a wing on each end.
        m->speed = (i & 1) ? -0.045f : 0.036f;
        m->phase = hash1(f * 9.7f) * 6.283f;
        m->roll = (i & 1) ? -0.30f : 0.30f;

        placeInView(175.0f + hash1(f * 11.3f) * 105.0f,
                    (hash1(f * 13.9f) - 0.5f) * 340.0f, 0, m->p0);

        struct fx_object *o = addObject(m->node, wyvernEval, c, KIND_WING, NORMAL, 0, 1,
            shade_rate, 90, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);

        o->data->normal_eps = 0.005f;
        o->data->normal_eps_v = 0.005f;
        setAlbedo(o, col[i][0], col[i][1], col[i][2]);
        setEmit(o, col[i][0] * 1.6f, col[i][1] * 1.7f, col[i][2] * 1.5f);
    }
}

// ---- four of them, at the edge ----
// The nearest land in the frame is the rim, so this is the only place in the
// picture where a person is more than a few pixels tall. Standing them at the
// lip is also the only line the sample needed: whatever else is going on, four
// people are looking over the side of the world.
static void buildParty(void) {
    static const mfloat_t cloak[4][3] = {
        { 0.72f, 0.16f, 0.20f }, { 0.18f, 0.30f, 0.66f },
        { 0.86f, 0.74f, 0.24f }, { 0.34f, 0.20f, 0.56f }
    };

    for (int i = 0; i < 4; i += 1) {
        const mfloat_t t = (mfloat_t)i;

        const mfloat_t x = 249.0f + t * 3.1f + (i & 1 ? 1.6f : -1.4f);
        const mfloat_t z = -300.0f + t * 2.2f;
        const mfloat_t y = groundHeight(x, z);

        vec3 pos = { x, y, z };
        if (!inView(pos, 4.0f)) {
            continue;
        }

        struct tree_conf *c = &g_prop[g_prop_count++];

        c->h = 2.05f + hash1(t * 3.7f) * 0.26f;
        c->r = 0.54f;
        c->seed = t * 1.9f;

        struct fx_object *o = addObject(g_scene, figureEval, c, KIND_FIGURE, NORMAL, 0, 1,
            shade_rate, 90, pos, (vec3){ 1, 1, 1 }, NULL);

        o->data->normal_eps = 0.005f;
        o->data->normal_eps_v = 0.005f;
        setAlbedo(o, cloak[i][0], cloak[i][1], cloak[i][2]);
    }
}

// ---- gems the size of a cart ----
static void buildCrystals(void) {
    static const mfloat_t gem[5][4] = {
        { 300.0f, -268.0f,  6.2f, 0.0f },
        { 311.0f, -258.0f,  4.0f, 1.0f },
        { 292.0f, -256.0f,  3.2f, 2.0f },
        { 214.0f, -298.0f,  5.4f, 1.0f },
        { 205.0f, -288.0f,  3.4f, 0.0f }
    };

    static const mfloat_t hue[3][6] = {
        { 0.30f, 0.85f, 0.95f, 0.45f, 0.95f, 1.00f },
        { 0.85f, 0.30f, 0.85f, 0.95f, 0.45f, 0.95f },
        { 0.95f, 0.70f, 0.25f, 1.00f, 0.85f, 0.40f }
    };

    for (int i = 0; i < 5; i += 1) {
        const mfloat_t x = gem[i][0], z = gem[i][1], h = gem[i][2];
        const mfloat_t y = groundHeight(x, z);

        vec3 pos = { x, y - 0.6f, z };
        if (!inView(pos, h * 2.0f)) {
            continue;
        }

        struct tree_conf *c = &g_prop[g_prop_count++];

        c->h = h;
        c->r = h * 0.24f;
        c->seed = (mfloat_t)i * 2.7f;

        const int k = (int)gem[i][3];

        struct fx_object *o = addObject(g_scene, crystalEval, c, KIND_CRYSTAL, NORMAL, 0, 1,
            shade_rate, 140, pos, (vec3){ 1, 1, 1 }, (vec3){ 0, (mfloat_t)i * 40.0f, 0 });

        o->data->normal_eps = 0.004f;
        o->data->normal_eps_v = 0.004f;
        setAlbedo(o, hue[k][0], hue[k][1], hue[k][2]);
        setEmit(o, hue[k][3] * 0.55f, hue[k][4] * 0.55f, hue[k][5] * 0.55f);

        struct fx_object *gl = addObject(g_scene, billboardEval, NULL, KIND_GLOW, ADDITIVE, 1, 0.55f,
            2.0f, 26, (vec3){ x, y + h * 0.5f, z }, (vec3){ h * 1.6f, h * 1.6f, h * 1.6f }, NULL);

        setEmit(gl, hue[k][3] * 0.60f, hue[k][4] * 0.60f, hue[k][5] * 0.60f);
        gl->data->k0 = 2.8f;
        gl->shader->shading = SMOOTH;
        gl->shader->alpha_test = 0.003f;
        gl->grid->step_u = 1.0f / 10.0f;
        gl->grid->step_v = 1.0f / 10.0f;
    }
}

static void buildScene(void) {
    g_scene = ry_newSceneNode();

    buildCastle();
    buildVillage();
    buildGround();
    buildCliff();
    buildForest();
    buildCrystals();
    buildParty();
    buildIsles();
    buildFarWorlds();
    buildWyverns();
    buildWater();      // transparent
    buildClouds();
}

static void updateScene(mfloat_t t) {
    g_t = t;

    for (int i = 0; i < CLOUDS; i += 1) {
        struct mover *m = &g_drift[i];
        if (!m->node) {
            continue;
        }

        glm_mat4_identity(m->node->transform);
        glm_translate(m->node->transform,
            (vec3){ m->p0[0] + t * m->speed * 3.0f, m->p0[1] + sin(m->phase + t * 0.3f) * 1.5f, m->p0[2] });
    }

    for (int i = 0; i < WYVERNS; i += 1) {
        struct mover *m = &g_flock[i];
        if (!m->node) {
            continue;
        }

        const mfloat_t a = m->phase + t * m->speed;
        const mfloat_t x = m->p0[0] + cos(a) * m->radius;
        const mfloat_t z = m->p0[2] + sin(a) * m->radius;
        const mfloat_t y = m->height + sin(a * 2.1f + m->phase) * 9.0f;

        glm_mat4_identity(m->node->transform);
        glm_translate(m->node->transform, (vec3){ x, y, z });
        glm_rotate_y(m->node->transform, -a + (mfloat_t)M_PI * 0.5f, m->node->transform);
        glm_rotate_z(m->node->transform, m->roll, m->node->transform);
    }

    ry_updSceneNode(g_scene);

    for (int i = 0; i < g_item_count; i += 1) {
        struct fx_object *it = &g_items[i];
        glm_mat4_mul(it->node->world, it->obj->model, it->data->model);
    }
}

// ============================================================================
// camera
// ============================================================================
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

    // The billboards are built from these, and they are the UNJITTERED basis
    // on purpose: turning them with the lens would slide the mist about
    // between accumulation samples.
    glm_vec3_copy(right, g_cam_right);
    glm_vec3_copy(up, g_cam_up);
    glm_vec3_copy(fwd, g_cam_fwd);
    glm_vec3_copy(cam_pos, g_eye);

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
//
// The sky is the one surface with no geometry, so its dither cannot come off
// a normal -- it is indexed by the OUTPUT pixel instead. Not the render pixel:
// at two times supersampling four render pixels land in one output pixel, and
// giving them four different thresholds would average the pattern away in the
// downsample. One threshold per output pixel is the same everywhere, every
// pass, so twelve accumulations leave it exactly where it started.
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
        const int oy = y / ss;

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

            const int ox = x / ss;
            palMap(c, (bayer4[(oy & 3) * 4 + (ox & 3)] + 0.5f) / 16.0f - 0.5f);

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
            passes = 3;
            shade_rate = 3.2f;
        } else if (!strcmp(argv[i], "--passes") && i + 1 < argc) {
            passes = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--width") && i + 1 < argc) {
            out_w = atoi(argv[++i]);
            out_h = (int)(out_w * 0.625f);
        } else if (!strcmp(argv[i], "--truecolor")) {
            use_palette = 0;
        } else if (!strcmp(argv[i], "-o") && i + 1 < argc) {
            out_path = argv[++i];
        } else {
            fprintf(stderr, "usage: %s [--preview] [--passes N] [--width N] [--truecolor] [-o out.png]\n", argv[0]);
            return 1;
        }
    }

    const int rw = out_w * ss, rh = out_h * ss;

    printf("CANTRIP  %dx%d  ss %d (%dx%d)  passes %d  shading rate %.2fpx  %s\n",
        out_w, out_h, ss, rw, rh, passes, shade_rate,
        use_palette ? "palette" : "true colour");

    const clock_t t_bake = clock();

    palBuild();
    tileAlbedoInit();
    riverInit();
    bakeMap();
    findFall();

    printf("  %d colours in %d ramps, %d^3 lut, %dx%d tiles  (%.2fs)\n",
        PAL_SIZE, PAL_RAMPS, PAL_LUT, TILES_N, TILES_N,
        (double)(clock() - t_bake) / CLOCKS_PER_SEC);

    enum RY_RENDERER_OPTIONS options = RY_ENABLE_RENDER_BUFFER | RY_ENABLE_DEPTH_BUFFER | RY_ENABLE_RASTERIZER_BUFFER;
    struct ryRenderer *renderer = ry_newRenderer(rw, rh, options);

    struct ryCamera *camera = ry_newCamera(CAM_FOV, (mfloat_t)rw / (mfloat_t)rh, 2.0f, 90000.0f);

    // the build time culling needs the camera basis before anything is built
    const mfloat_t tanv = tan(CAM_FOV * 0.5f * (mfloat_t)M_PI / 180.0f);
    g_cone = sqrt(tanv * tanv * (1 + camera->aspect * camera->aspect)) * 1.25f;

    setupCamera(camera, 0, 0, 0, 0, rh);

    buildScene();

    printf("  %d objects (%d ground, %d cliff, %d trees, %d casters)\n",
        g_item_count, g_ring_count, g_rim_count, g_tree_count, g_caster_count);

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

        if (((pass + 1) % 3) == 0 || pass + 1 == passes) {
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
    free(g_pal_lut);
    ry_delRenderer(renderer);
    ry_delSceneNode(g_scene);
    ry_delCamera(camera);

    return 0;
}
