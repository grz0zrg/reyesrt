/**
 * PTREYES : an offline render. After "The Road to Point Reyes", 1983.
 *
 * A homage to the image the Lucasfilm Computer Division made in April 1983 to
 * show what their new hidden-surface algorithm could do -- the algorithm this
 * renderer is named after, and which was itself named after the headland up the
 * road from them. It was their first film-resolution frame: 2048 x 2048, put
 * together on a VAX in sixteen 512-square tiles because the framebuffer could
 * not hold more than one at a time, and it took about a month.
 *
 * It was made by Rob Cook, Loren Carpenter, Tom Porter, Bill Reeves, David
 * Salesin and Alvy Ray Smith, and what is striking about the credit list is
 * that it reads as a list of techniques -- each person brought the one thing
 * they had been working on and it all went into a single frame:
 *
 *   Rob Cook          the concept, and the road, hills and fence; the texture
 *                     mapping and appearance software; and a rainbow computed
 *                     from optical theory rather than drawn
 *   Loren Carpenter   the mountains, rock and lake, as fractals; the sky and
 *                     haze; and the hidden-surface program itself
 *   Tom Porter        the procedural textures on the hills, and compositing
 *   Bill Reeves       the grass, as particle systems
 *   Alvy Ray Smith    the flowering plants, as procedural graftals
 *   David Salesin     the ripples on the puddles
 *
 * So this sample is organised the same way. Each of those elements is here,
 * done with whatever this renderer's honest equivalent is, and the parts are
 * marked with whose they were:
 *
 *   - the road runs along the lip of a bluff, with a solid line down each edge
 *     and a broken one down the crown, and it is the paint more than anything
 *     else that says how fast the road is going away from you;
 *   - the hills are a ridged multifractal displaced to the micropolygon, and
 *     shaded procedurally, which is Carpenter's fractals and Porter's textures
 *     doing the same two jobs they did then;
 *   - the headland at the left is the same field taken to the point where its
 *     profile thins as its fluting sharpens, which turns a shoulder of rock
 *     into a row of spires without modelling either;
 *   - the fence is split posts with a chain slung between them, and near the
 *     eye the chain is real interlocking links, every other one turned a
 *     quarter turn;
 *   - the grass is real geometry, thousands of alpha-cut blades scattered on
 *     the terrain -- particle systems are how Reeves put a lawn in a frame in
 *     1983, and instanced geometry is how you would now;
 *   - the flowering plants are built by a small recursive rule rather than
 *     modelled, which is what a graftal is;
 *   - the road is wet, and the standing water carries ripples and reflects the
 *     sky -- and the fence, which is traced in the shader against a handful of
 *     proxy capsules, because a puddle that shows only sky is a puddle nobody
 *     believes;
 *   - and the RAINBOW IS COMPUTED. Not drawn: for thirty wavelengths, the
 *     refractive index of water is taken from Cauchy's formula, the angle of
 *     minimum deviation through a spherical drop is solved for numerically, and
 *     the result is turned into a colour. Everything about the bow -- that it
 *     sits at forty-two degrees, that the secondary is at fifty-one with its
 *     colours reversed, that the sky between them is darker than the sky
 *     outside them -- comes out of that and is not put in by hand. It is the
 *     one part of the original that was explicitly described as theoretical
 *     rather than artistic, and it is the part most worth reproducing.
 *
 * Usage : ptreyes [--preview] [--passes N] [--width N] [-o out.png]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#include "lodepng/lodepng.h"

#include "ry.h"

// ---- quality ----
// 4:3, which is the shape of the plate.
static int out_w = 1280;
static int out_h = 960;
static int ss = 2;
static int passes = 20;
static mfloat_t shade_rate = 1.30f;
static const char *out_path = "ptreyes.png";

// ---- camera ----
// Wide. The plate is a wide-angle frame and it has to be one: the road has to
// fill the bottom of the picture AND the bow's right leg has to come down
// inside the right-hand edge, and those two things cannot both happen through a
// normal lens.
#define CAM_FOV 48.0f
#define APERTURE 0.022f
#define SHUTTER 0.060f

// Filled in at startup from the road itself. The road rises and falls, so a
// camera at a fixed height is either buried in it or floating over it -- the
// first attempt put the eye three metres under the tarmac and rendered the
// hillside upside down across the top of the frame.
static vec3 cam_pos = { 0, 0, 12.0f };
static vec3 cam_look = { 0, 0, -52.0f };

// ---- the light ----
// The sun is BEHIND the viewer, which is not a stylistic choice: a rainbow is
// always centred on the antisolar point, so it can only be seen with the sun at
// your back. Everything about where the bow sits in this frame follows from
// these three numbers.
// The elevation is not free either. The bow is a circle of radius 42 degrees
// about the antisolar point, and the antisolar point is exactly as far BELOW
// the horizon as the sun is above it -- so the top of the arc sits at 42 minus
// the sun's elevation. Put the sun much below 20 degrees and the crown of the
// bow goes out of the top of the frame; put it above 42 and there is no bow at
// all. Twenty-six degrees puts the crown at sixteen, which is in shot.
//
// The AZIMUTH is not free either, and it is what decides whether the bow is an
// arch or an arc. The bow crosses the horizon 34 degrees either side of the
// antisolar point; the frame is 26 degrees either side of the axis. Look
// straight at the antisolar point and both legs fall outside the frame, and
// what is left is a symmetrical arch spanning the full width -- which is what
// this had, and which the plate does not. Swing the sun round to the right
// instead and the antisolar point goes left by the same amount: the left leg
// leaves at the edge of frame, the crown sits about a third of the way across,
// and the RIGHT leg comes down inside the picture, crosses the horizon and
// stands on the land. That is the composition the plate has, and it is
// seventeen degrees of azimuth away from a symmetrical arch.
#define SUN_X 0.2629f
#define SUN_Y 0.4384f
#define SUN_Z 0.8597f

#define ROAD_HALF 3.50f
#define SHOULDER 0.80f

// ---- the paint ----                                              (Rob Cook)
// A state highway is not a strip of grey: it is a strip of grey with a solid
// line down each edge and a broken one down the middle, and those three lines
// are most of what tells the eye how fast the road is going away from it.
#define LINE_HALF 0.075f      // half the width of a painted line
#define LINE_INSET 0.58f      // the edge line sits this far in from the tarmac
#define DASH_PERIOD 9.0f
#define DASH_ON 3.0f

#define G_NEAR 2.2f
#define G_FAR 4600.0f
#define G_SLABS 15
#define G_COLS 7
#define G_HALF 0.86f

// Carpenter did the mountains, the rock and the lake as fractals. The water is
// where the valley floor drops below the water table; the basin is cut into the
// same height function as everything else, so the shoreline is wherever the
// ground happens to cross that level rather than a curve drawn separately.
// It is a long way off and it is big, because in the plate the road is on a
// bluff and what is beyond the bluff is most of a bay.
#define LAKE_X 30.0f
#define LAKE_Z (-820.0f)
#define LAKE_R 480.0f
#define LAKE_Y 0.0f

// ---- the headland ----
// The road is on a bluff fifty-five metres above the water, and the ground dips
// steadily seaward the whole way down. ROAD_Z0 is where the camera stands.
//
// The dip is a straight ramp and not an S-curve, and that is the single number
// this frame is most sensitive to. A ramp is a PLANE: every part of it is
// visible from anywhere on it, and its far edge lands at exactly atan(dip)
// below the horizon -- so the band of water between the shoreline and the
// horizon is the dip angle, and nothing else. Six degrees of dip is six degrees
// of bay, which is what the plate has.
//
// An S-curve -- flat on top of the headland, steepening over the edge -- is the
// intuitive shape and it is fatal here: the lip of it hides everything from
// forty metres out to a kilometre and a half, and the bay comes back as a strip
// two pixels tall however large the bay is made.
#define ROAD_Z0 12.0f
#define BLUFF_X0 34.70f
#define BLUFF_TOP 55.0f
#define BLUFF_SLOPE 0.165f

#define POSTS 44
#define POST_GAP 4.40f
// Close to the tarmac, and that is a reflection decision as much as a
// composition one. A mirror at the viewer's feet shows a post standing h high
// at the fraction eye/(eye + h) of the way to it -- a little over half. Put the
// fence five and a half metres out and every one of its reflections lands on
// the grass beyond the edge line, where there is no water to carry it, and the
// wet road comes back as a blank sheet of sky.
#define FENCE_SIDE (ROAD_HALF + SHOULDER + 0.15f)
#define CHAIN_HEIGHT 0.72f
#define CHAIN_SAG 0.38f
#define LINK_SPANS 9          // spans near enough to be worth real chain links
#define LINKS_MAX (LINK_SPANS * 64)

#define GRASS 24000
#define BLADES 5              // blades to a clump
#define PLANTS 1250
#define ROCKS 34
#define CRAGS 18

#define HAZE_DIST 2200.0f
#define GRAIN_FADE 30.0f

// the bow
#define BOW_BANDS 30

static mfloat_t g_t = 0;
static vec3 g_cam_right = { 1, 0, 0 };
static vec3 g_cam_up = { 0, 1, 0 };
static vec3 g_cam_fwd = { 0, 0, -1 };
static vec3 g_eye = { 0, 0, 0 };

enum { KIND_GROUND = 0, KIND_ROAD, KIND_GRASS, KIND_PLANT, KIND_BLOOM,
       KIND_POST, KIND_WIRE, KIND_ROCK, KIND_CRAG, KIND_WATER };

struct lake_conf { mfloat_t x0, x1, z0, z1; };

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
    struct rySceneNode *node;
};

#define FX_MAX_OBJECTS 34000

struct fan_conf {
    mfloat_t d0, d1, c0, c1;
    int is_road;
};

// a tuft of grass: a few blades off one clump, cut out by the alpha test
struct blade_conf {
    mfloat_t h, wide, lean, bend;
    mfloat_t seed;
};

// a flowering plant, built by a rule rather than modelled -- which is what
// Alvy Ray Smith's graftals were
struct plant_conf {
    mfloat_t h, spread;
    mfloat_t seed;
    int stems;
    int flowers;
    mfloat_t petal;
    vec3 bloom;
};

struct post_conf {
    mfloat_t h, w, lean, seed;
};

struct tube_conf {
    vec3 a, b;
    mfloat_t rad, sag;
};

// One link of the chain slung between two posts. The ring is an oval, and
// every other one is turned a quarter turn, which is the whole of what makes a
// row of rings read as a chain rather than as a row of rings.
struct link_conf {
    vec3 c;                  // where the ring is centred
    vec3 t, w;               // the two in-plane axes; t runs along the chain
    mfloat_t ra, rb, rr;     // ring half-length, half-width, and stock radius
};

struct rock_conf {
    mfloat_t rad, seed;
};

// The headland on the left of the plate: a mass of rock that starts as a
// shoulder and ends as spires.
struct crag_conf {
    mfloat_t rad, height, seed, sharp;
    mfloat_t sx, sz;
};

// ---- reflection proxies ----                              (David Salesin's
//                                                            puddles, again)
// Standing water is a mirror, and a mirror shows what is standing beside it,
// not just the sky. There is no ray tracer here to ask, so the things that
// stand up out of the verge -- the posts, the chain, the flowering plants --
// are also kept as a handful of capsules, and the puddle shader traces the
// reflected ray against those. It is the same trick a RenderMan shader would
// have used in 1983: a proxy for the reflection, not the model.
struct proxy {
    vec3 a, b;
    mfloat_t rad;
    mfloat_t zlo, zhi;
    vec3 col;
};

static struct fx_object g_items[FX_MAX_OBJECTS];
static int g_item_count = 0;

static struct rySceneNode *g_scene;

static struct fan_conf g_fan[G_SLABS * G_COLS * 2];
static int g_fan_count = 0;

static struct blade_conf g_blade[GRASS];
static int g_blade_count = 0;

static struct plant_conf g_plant[PLANTS];
static int g_plant_count = 0;

static struct post_conf g_post[POSTS];
static struct tube_conf g_tube[POSTS * 4];
static int g_tube_count = 0;

static struct link_conf g_link[LINKS_MAX];
static int g_link_count = 0;

static struct rock_conf g_rock[ROCKS];
static int g_rock_count = 0;

static struct crag_conf g_crag[CRAGS];
static int g_crag_count = 0;

#define PROXY_MAX (POSTS * 4 + PLANTS + 64)
static struct proxy g_proxy[PROXY_MAX];
static int g_proxy_count = 0;

#define LAKE_N 10
static struct lake_conf g_lake[LAKE_N * LAKE_N];
static int g_lake_count = 0;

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

// see ORRERY: rasterizer.c casts to unsigned char with no clamp
#define EXPOSURE 0.86f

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

static void sunDir(mfloat_t *out) {
    out[0] = SUN_X; out[1] = SUN_Y; out[2] = SUN_Z;
}

// ============================================================================
// THE RAINBOW                                                       (Rob Cook)
// ============================================================================
//
// Cook's bow was generated from optical theory rather than drawn, and that is
// worth doing properly rather than approximating, because everything the bow
// does falls out of the physics for free.
//
// A ray entering a spherical drop at impact parameter b refracts, reflects off
// the far wall once, and refracts out again. Its total deviation is
//
//     D = 180 deg + 2i - 4r        with  sin i = n sin r
//
// and the angle at which it leaves, measured from the antisolar point, is
// 180 - D = 4r - 2i. That has a MAXIMUM in i, and near a maximum the outgoing
// rays pile up -- rays entering over a wide range of b all leave at nearly the
// same angle. That pile-up is the bow, and its position is that maximum.
//
// n depends on wavelength, so the maximum is at a different angle for every
// colour, and that is the spread. Solve it per wavelength and everything else
// follows: the bow at about 42 degrees, the secondary (two internal
// reflections) at about 51 with its colours the other way round, and Alexander's
// dark band between them, which exists because NO ray can leave in that range.
// None of those three facts is put in anywhere below.
struct bow_band {
    mfloat_t primary;        // radians from the antisolar point
    mfloat_t secondary;
    vec3 rgb;
};

static struct bow_band g_bow[BOW_BANDS];

// Cauchy's two-term formula, fitted to water at 20 degrees: n is 1.3428 at
// 400 nm and 1.3308 at 700. The sign of that difference is the whole rainbow --
// violet is bent MORE than red, which is why violet ends up on the inside of
// the primary bow and on the outside of the secondary.
static mfloat_t waterIndex(mfloat_t nm) {
    return 1.32498f + 2851.0f / (nm * nm);
}

// wavelength to linear RGB, the usual piecewise approximation
static void spectrumRGB(mfloat_t nm, mfloat_t *out) {
    mfloat_t r = 0, g = 0, b = 0;

    if (nm >= 380 && nm < 440)      { r = -(nm - 440) / 60.0f; b = 1; }
    else if (nm >= 440 && nm < 490) { g = (nm - 440) / 50.0f;  b = 1; }
    else if (nm >= 490 && nm < 510) { g = 1; b = -(nm - 510) / 20.0f; }
    else if (nm >= 510 && nm < 580) { r = (nm - 510) / 70.0f;  g = 1; }
    else if (nm >= 580 && nm < 645) { r = 1; g = -(nm - 645) / 65.0f; }
    else if (nm >= 645 && nm <= 780) { r = 1; }

    // the eye's response falls off at both ends of the visible band
    mfloat_t f = 1;
    if (nm < 420)      { f = 0.30f + 0.70f * (nm - 380) / 40.0f; }
    else if (nm > 700) { f = 0.30f + 0.70f * (780 - nm) / 80.0f; }

    out[0] = r * f;
    out[1] = g * f;
    out[2] = b * f;
}

// Solve for the angle of minimum deviation, per wavelength, by walking the
// impact parameter. There is a closed form, but the search is four lines, runs
// once at startup, and says what it is doing.
static void buildBow(void) {
    for (int k = 0; k < BOW_BANDS; k += 1) {
        const mfloat_t nm = 400.0f + (mfloat_t)k * (300.0f / (BOW_BANDS - 1));
        const mfloat_t n = waterIndex(nm);

        mfloat_t best1 = -1e9f, best2 = 1e9f;

        for (int s = 0; s <= 4000; s += 1) {
            const mfloat_t b = (mfloat_t)s / 4000.0f;      // impact parameter
            if (b >= 1) {
                break;
            }

            const mfloat_t i = asin(b);
            const mfloat_t r = asin(b / n);

            // one internal reflection: the bow is where this is greatest
            const mfloat_t a1 = 4 * r - 2 * i;
            if (a1 > best1) {
                best1 = a1;
            }

            // Two internal reflections. The deviation is 2i - 6r + 360, and
            // what is seen is that minus 180 -- so the quantity to minimise is
            // 2i - 6r + 180, not its negative. Minimising the negative finds
            // the trivial b = 0 case and reports the bow at 180 degrees.
            const mfloat_t a2 = 2 * i - 6 * r + (mfloat_t)M_PI;
            if (a2 < best2) {
                best2 = a2;
            }
        }

        g_bow[k].primary = best1;
        g_bow[k].secondary = fabs(best2);

        spectrumRGB(nm, g_bow[k].rgb);
    }
}

// What the bow contributes along a given view direction. The only thing this
// needs to know is the angle from the antisolar point.
static void bowColor(mfloat_t *dir, mfloat_t *out) {
    vec3 sun;
    sunDir(sun);

    // the bow is centred exactly opposite the sun
    mfloat_t ca = -glm_vec3_dot(dir, sun);
    ca = ca < -1 ? -1 : (ca > 1 ? 1 : ca);

    const mfloat_t phi = acos(ca);

    out[0] = out[1] = out[2] = 0;

    // The width of the band. A bow is not a line because the sun is half a
    // degree across and the drops are not all the same size; half a degree of
    // smear is about right and is what stops it looking like a decal.
    const mfloat_t w = 0.0092f;

    mfloat_t inside = 0, outside = 0;

    for (int k = 0; k < BOW_BANDS; k += 1) {
        const mfloat_t d1 = (phi - g_bow[k].primary) / w;
        const mfloat_t d2 = (phi - g_bow[k].secondary) / w;

        // The primary, and the secondary -- which is worth spending brightness
        // on, because it is the thing that says the bow was computed and not
        // drawn. It is broader as well as fainter: the drop is doing two
        // internal reflections instead of one, so every source of spread gets
        // applied twice.
        const mfloat_t e1 = exp(-d1 * d1);
        const mfloat_t e2 = exp(-d2 * d2 * 0.45f) * 0.320f;

        for (int i = 0; i < 3; i += 1) {
            out[i] += g_bow[k].rgb[i] * (e1 + e2);
        }

        if (phi < g_bow[k].primary) { inside += 1; }
        if (phi > g_bow[k].secondary) { outside += 1; }
    }

    // A real bow is faint. It is bright enough to be unmistakable and never
    // bright enough to be a band of paint across the sky, and getting that
    // wrong is the usual way a physically-derived rainbow still looks fake.
    for (int i = 0; i < 3; i += 1) {
        out[i] *= 0.034f;
    }

    // ---- Alexander's dark band ----
    // Between the two bows there is no light at all from single or double
    // reflections, so that strip of sky is measurably darker than the sky
    // either side of it. It is not drawn here either: it is what is left when
    // the scattered light that DOES exist is added inside and outside the bows.
    const mfloat_t in_f = inside / BOW_BANDS;
    const mfloat_t out_f = outside / BOW_BANDS;

    const mfloat_t glow = (in_f * 0.055f + out_f * 0.020f);

    out[0] += glow * 0.92f;
    out[1] += glow * 0.96f;
    out[2] += glow * 1.00f;
}

// ============================================================================
// THE LAND                            (Loren Carpenter's fractals, Tom Porter's
//                                      procedural textures on top of them)
// ============================================================================
//
// The road first, because everything else is placed relative to it. It is a
// function of z rather than a spline: given how far down the valley you are, it
// says where the tarmac is -- so the hills can ask "how far am I from the road"
// and flatten themselves, the grass can ask and not grow there, and the fence
// can ask and follow it.
static mfloat_t roadX(mfloat_t z) {
    // A LEFT-HAND BEND, and a real one. The cosine is phased on ROAD_Z0 so its
    // derivative is zero right under the camera: the near tarmac runs square to
    // the eye, and every metre of the departure is spent in the middle distance
    // where it can be seen. What matters is not the offset but the BEARING: the
    // road's bearing from the eye climbs from nothing to about twenty-four
    // degrees by a hundred and forty metres, and the crag stands at twenty-two,
    // so the tarmac crosses behind it and stops. That is how the road gets to
    // end inside the frame without a crest or a fade or anything else being
    // needed to end it -- and it is why this rate and buildCrag()'s bearing are
    // one number in two places.
    //
    // Two small harmonics on top, and they are small on purpose -- the second
    // one used to be big enough to fight the first, which put an S in the first
    // eighty metres, and a road that leaves the frame the way it came in has no
    // distance in it.
    return 34.0f * cos((z - ROAD_Z0) * 0.0172f)
         +  0.9f * sin(z * 0.0330f - 1.4f)
         +  0.3f * sin(z * 0.0710f + 2.2f);
}

// And how high it is. There is a crest about seventy metres out, which is
// there for a compositional reason and not a geological one: in the plate the
// tarmac ENDS inside the frame -- it goes over a rise and round to the left and
// is simply gone, and what is beyond it is grass and then the bay. A road that
// runs unbroken to the waterline reads as a corridor; a road that stops reads
// as a place.
//
// ---- and the bluff ----
//
// This took three goes to get right and the failures are worth writing down,
// because the frame does not work without it. The plate is shot from a HEADLAND:
// the road runs along the lip of a bluff sixty metres above the water, and
// everything about the composition comes from that. The bay can be seen at all
// only because the land falls away; the far shore sits just under the horizon
// only because the eye is high above the water; and the road can descend out of
// the frame instead of running to the waterline.
//
// The first attempt put the road in a flat valley, which is what the sample had
// before: from a metre and a half up you cannot see over your own flat field,
// so the bay was a grey slot two pixels tall no matter how large it was made.
// The second put a crest in the road to hide the far end of it -- but a crest
// high enough to hide the tarmac is also high enough to hide the water behind
// it, since the crest blocks the whole bearing and not just the road.
//
// What actually works is the real landform. Nothing has to be hidden.
// how far seaward a point is. Mostly ahead, a little to the right, which is the
// bearing the plate looks along.
static mfloat_t seaward(mfloat_t x, mfloat_t z) {
    return (ROAD_Z0 - z) * 0.86f + (x - BLUFF_X0) * 0.51f;
}

static mfloat_t bluffY(mfloat_t x, mfloat_t z) {
    const mfloat_t y = BLUFF_TOP - BLUFF_SLOPE * seaward(x, z);

    // The bed flattens out once it is well under, and it flattens SHALLOW. A
    // deep trough is what puts the far shore two kilometres away in the haze:
    // the ridged field across the water has to climb out of whatever this
    // leaves, so a floor thirty metres down brings the other side of the bay in
    // to eight hundred, which is where a bay's far side belongs -- near enough
    // to still be green and to have headlands you can count.
    return y < -30.0f ? -30.0f + (y + 30.0f) * 0.05f : y;
}

static mfloat_t roadY(mfloat_t z) {
    // the road takes the fall of the land, with a little of its own on top
    return bluffY(roadX(z), z)
         + 1.30f * sin(z * 0.0290f + 0.7f)
         + 0.42f * sin(z * 0.0930f - 1.2f);
}

// how far off the crown of the road a point is
static mfloat_t roadDist(mfloat_t x, mfloat_t z) {
    return fabs(x - roadX(z));
}

// The road stops shaping the terrain once it is too far off to be seen. Without
// this the flattened strip and the tarmac shading run on to the horizon and lay
// a causeway across the bay.
static mfloat_t roadReach(mfloat_t z) {
    return 1 - smooth01(((ROAD_Z0 - z) - 300.0f) / 140.0f);
}

// how far into the basin a point is, 1 at the middle and 0 at the rim
static mfloat_t lakeShape(mfloat_t x, mfloat_t z, mfloat_t rscale) {
    const mfloat_t dx = x - LAKE_X, dz = z - LAKE_Z;

    // the outline wanders, so the shore is a shore and not a circle -- and it
    // wanders at several scales, which is what turns lobes into headlands
    const mfloat_t th = atan2(dz, dx);
    const mfloat_t wob = 1 + 0.20f * sin(th * 2.0f + 0.7f)
                           + 0.13f * sin(th * 3.0f - 1.9f)
                           + 0.09f * sin(th * 5.0f + 0.3f)
                           + 0.05f * sin(th * 8.0f - 2.4f);

    const mfloat_t r = sqrt(dx * dx + dz * dz) / (LAKE_R * wob * rscale);

    return smooth01((1.0f - r) * 1.7f);
}

static mfloat_t lakeMask(mfloat_t x, mfloat_t z) {
    return lakeShape(x, z, 1.0f);
}

// ---- the strait ----
// The bay is not a pond with hills all round it. There is a passage running
// back out of the middle of the frame between two headlands, and the water goes
// through it and keeps going -- which is the difference between a view and a
// backdrop. Without it the far shore closes across the whole width and the
// water reads as a lake with a wall behind it however lumpy the wall is made.
static mfloat_t straitMask(mfloat_t x, mfloat_t z) {
    const mfloat_t ahead = ROAD_Z0 - z;

    // the axis wanders, so the two shores of it are not parallel
    const mfloat_t axis = 8.0f + (z + 600.0f) * 0.030f
                        + 46.0f * sin((z + 600.0f) * 0.0022f);
    const mfloat_t half = 120.0f + ahead * 0.10f;

    return smooth01((1 - fabs(x - axis) / half) * 1.9f)
         * smooth01((ahead - 560.0f) / 220.0f);
}

static mfloat_t groundHeight(mfloat_t x, mfloat_t z) {
    const mfloat_t d = roadDist(x, z);

    const mfloat_t ex = x - g_eye[0], ez = z - g_eye[2];
    const mfloat_t ed = sqrt(ex * ex + ez * ez);

    // ---- the hills ----
    // Ridged rather than plain fbm, so the ridgelines are crests and the
    // hollows are smooth -- which is what makes coastal hills read as hills
    // rather than as a lumpy sheet.
    mfloat_t h = ridge2(x * 0.0062f + 3.0f, z * 0.0062f, 7) * 62.0f;
    h += (fbm2(x * 0.021f, z * 0.021f + 9.0f, 4) - 0.5f) * 9.0f;

    // But not HERE. The headland the road is on is a marine terrace, which is
    // to say it is nearly flat, and the hills belong across the water. Letting
    // the ridged field run at full amplitude beside the road builds two banks a
    // hundred metres apart and turns the frame into a trench.
    h *= 0.085f + 0.300f * smooth01((ed - 500.0f) / 700.0f);

    // ---- the far shore ----
    // The land on the other side of the bay is not the terrace's relief scaled
    // up, it is a different landform at a different scale: half-kilometre ridges
    // a hundred metres high, which is what gives the plate its layers of
    // headland folding back into the haze. Half ridged and half plain, because
    // pure ridged noise at this amplitude comes out alpine, and these are worn
    // coastal hills with rounded backs -- lumpy, but worn lumpy. Weight the
    // ridged half much past a third and the far shore turns alpine, which is a
    // different coast entirely.
    const mfloat_t far_hills = ridge2(x * 0.0034f + 8.0f, z * 0.0034f, 4) * 0.38f
                             + fbm2(x * 0.0042f + 2.0f, z * 0.0042f, 5) * 0.62f;

    // and one more octave under all of it, a mile and a half across, so some
    // stretches of the far shore are mountains and some are a low green line.
    // Without it every headland comes out the same height and the horizon reads
    // as a row of scallops.
    const mfloat_t swell = 0.25f + 1.25f * fbm2(x * 0.00090f + 17.0f, z * 0.00090f, 4);

    h += far_hills * swell * 150.0f * smooth01((ed - 420.0f) / 480.0f);

    // and the passage cut through them
    h = mixf(h, -22.0f, straitMask(x, z) * 0.92f);

    // the shallow swale the road runs along
    h *= 0.42f + 0.58f * smooth01((d - 26.0f) / 90.0f);

    // and the ground opens out where the water is, because a bay in a steep
    // bowl is a bay nobody can see
    h *= 1 - 0.62f * lakeShape(x, z, 1.55f);

    h += bluffY(x, z);

    // and the road itself: a cut and a camber, with the ground brought down to
    // meet it over a few metres either side
    const mfloat_t ry = roadY(z);
    const mfloat_t blend = 1 - (1 - smooth01((d - ROAD_HALF - SHOULDER) / 9.0f))
                             * roadReach(z);

    h = mixf(ry, h, blend);

    // the camber, and the ruts worn along it
    if (d < ROAD_HALF + SHOULDER) {
        const mfloat_t t = d / ROAD_HALF;
        h -= 0.085f * t * t * smooth01((ROAD_HALF + SHOULDER - d) / 1.2f);

        const mfloat_t a = fabs(t) - 0.55f;
        h -= 0.030f * exp(-(a * a) / 0.020f);
    }

    // the finer relief, retired with distance since there is nothing to mipmap
    const mfloat_t lod1 = 1 - smooth01((ed - 140.0f) / 160.0f);
    const mfloat_t lod2 = 1 - smooth01((ed - 40.0f) / 60.0f);

    h += (fbm2(x * 0.28f, z * 0.28f + 5.0f, 4) - 0.5f) * 0.62f
       * smooth01((d - ROAD_HALF) / 4.0f) * lod1;
    h += (fbm2(x * 1.60f, z * 1.60f, 3) - 0.5f) * 0.085f * lod2;

    // and the basin, scooped out of whatever the hills were doing there --
    // except where they were doing something tall enough to survive it, which
    // is how the headlands in the plate come to be standing out in the water
    // without being modelled as headlands
    const mfloat_t lake = lakeMask(x, z);
    if (lake > 0.001f) {
        const mfloat_t hold = smooth01((h - (LAKE_Y + 4.0f)) / 26.0f);
        h = mixf(h, LAKE_Y - 9.0f * lake, smooth01(lake * 1.4f) * (1 - hold));
    }

    return h;
}

// how deep the water is standing on the road here            (David Salesin's
//                                                             puddles)
static mfloat_t puddleDepth(mfloat_t x, mfloat_t z) {
    const mfloat_t sx = x - roadX(z);
    const mfloat_t d = fabs(sx);

    if (d > ROAD_HALF + 0.9f) {
        return 0;
    }

    // The camber sheds to the near shoulder, so that is where the water is
    // standing -- a ribbon of it down the right-hand edge line, which is where
    // it is in the plate, with the rest of the road merely wet.
    const mfloat_t gutter = exp(-pow((sx - (ROAD_HALF - 0.45f)) / 0.62f, 2.0f));
    const mfloat_t rut = exp(-pow((d / ROAD_HALF - 0.55f) / 0.34f, 2.0f));

    // sharper than it was: a road that is uniformly a bit shiny reads as
    // polished concrete, and a road with dark tarmac between bright pools reads
    // as wet
    const mfloat_t hollow = fbm2(x * 0.30f + 21.0f, z * 0.30f, 4);
    const mfloat_t pool = clamp01((hollow - 0.52f) * 6.0f);

    return clamp01(pool * (0.20f + 0.80f * rut) + gutter * (0.60f + 0.40f * pool))
         * smooth01((ROAD_HALF + 0.7f - d) / 0.8f);
}

// ---- the ground fan ----
static void fanEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct fan_conf *c = (struct fan_conf *)user_data;

    const mfloat_t d = c->d0 + (c->d1 - c->d0) * nv;
    const mfloat_t t = c->c0 + (c->c1 - c->c0) * nu;
    const mfloat_t half = G_HALF * d;

    const mfloat_t x = g_eye[0] + g_cam_fwd[0] * d + g_cam_right[0] * half * t;
    const mfloat_t z = g_eye[2] + g_cam_fwd[2] * d + g_cam_right[2] * half * t;

    p[0] = x;
    p[1] = groundHeight(x, z);
    p[2] = z;
    p[3] = 1;
}

// ============================================================================
// THE GRASS                                                     (Bill Reeves)
// ============================================================================
//
// Reeves put grass in the 1983 frame with particle systems, which was the only
// way to get that many primitives into a renderer at the time. The modern
// equivalent is what is here: thousands of small pieces of real geometry, each
// diced and shaded like anything else, with the blade shape cut out of a card
// by the alpha test rather than modelled.
static void bladeEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct blade_conf *c = (struct blade_conf *)user_data;

    // a few blades to a clump, fanned
    const mfloat_t g = nu * (mfloat_t)BLADES;
    const int b = (int)g;
    const mfloat_t w = (g - (mfloat_t)b) * 2 - 1;

    const mfloat_t a = c->seed + (mfloat_t)b * 1.37f;
    const mfloat_t t = nv;

    // It arches over: straight out of the ground, then bending under its own
    // weight. The bend has to be a FRACTION of the blade's height -- as an
    // absolute distance it was throwing a twenty centimetre blade half a metre
    // sideways, and a field of those reads as shards of green glass.
    const mfloat_t bend = c->bend * c->h * t * t;
    const mfloat_t reach = c->lean * c->h * t + bend;

    const mfloat_t wide = c->wide * (1 - t * 0.85f);

    p[0] = cos(a) * reach + w * wide * -sin(a);
    p[1] = t * c->h * (1 - bend * 0.55f);
    p[2] = sin(a) * reach + w * wide * cos(a);
    p[3] = 1;
}

// ============================================================================
// THE FLOWERING PLANTS                                     (Alvy Ray Smith)
// ============================================================================
//
// Smith's were graftals: small recursive grammars that grow a plant out of a
// rule instead of storing one. This is the same idea at the scale that fits
// here -- the eval walks a two-level branching structure, so what is stored per
// plant is six numbers and what comes out is a stem, its branches, and a flower
// on the end of each.
// The stems and the flowers are two objects, not one, and that is the third
// attempt at this. Packing them into a single surface is tempting -- one grid,
// one shader, one draw -- but a stem is parameterised ALONG its length and a
// flower head is parameterised AROUND its rim, and the dicer joins the last
// column of the stems to the first column of the flowers regardless. That seam
// sweeps from a point that moves with v to one that does not, which fans out as
// a cone with its apex in the flower and its base on the ground.
//
// Closing each part on itself fixes the seams WITHIN a group; it cannot fix the
// seam between two groups that do not agree about what v means. Two surfaces
// can, and it costs one more object per plant.
static void plantStemEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct plant_conf *c = (struct plant_conf *)user_data;

    const mfloat_t g = nu * (mfloat_t)c->stems;
    const int part = (int)g;
    const mfloat_t within = g - (mfloat_t)part;

    const mfloat_t t = nv;
    const mfloat_t ang = within * 6.283f;

    const mfloat_t a = c->seed + (mfloat_t)part * (6.283f / c->stems);
    const mfloat_t lean = c->spread * (0.35f + 0.65f * hash1(c->seed + part));

    const mfloat_t r = t * t * lean;
    const mfloat_t thick = c->h * 0.034f * (1 - t * 0.55f);

    p[0] = cos(a) * r + cos(ang) * thick;
    p[1] = t * c->h + sin(ang) * thick * 0.35f;
    p[2] = sin(a) * r + sin(ang) * thick;
    p[3] = 1;
}

static void plantFlowerEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct plant_conf *c = (struct plant_conf *)user_data;

    const mfloat_t g = nu * (mfloat_t)c->flowers;
    const int part = (int)g;
    const mfloat_t within = g - (mfloat_t)part;

    // three heads to a stem rather than one at the tip, which is the difference
    // between a plant with a flower on it and a plant in flower
    static const mfloat_t level[3] = { 1.0f, 0.74f, 0.52f };

    const int st = part / 3;
    const mfloat_t up = level[part % 3];

    const mfloat_t a = c->seed + (mfloat_t)st * (6.283f / c->stems);
    const mfloat_t lean = c->spread * (0.35f + 0.65f * hash1(c->seed + st));

    const mfloat_t bx = cos(a) * up * up * lean, bz = sin(a) * up * up * lean;
    const mfloat_t by = c->h * up;

    // out to the petal tip and back, so every head closes at its own eye and
    // the quad joining one head to the next covers nothing
    const mfloat_t rr = sin(within * (mfloat_t)M_PI);
    const mfloat_t pa = nv * 6.283f;

    // A DOME, not a disc. The first version was a flat six-pointed star lying
    // face up, and a verge full of those does not read as flowers at all -- it
    // reads as confetti. A head that comes to a point and turns its rim down is
    // a head from every direction, which is what an umbel does.
    const mfloat_t lobes = 0.80f + 0.20f * fabs(sin(pa * 5.0f + c->seed));
    const mfloat_t rad = c->petal * lobes * rr * (0.72f + 0.28f * up);

    p[0] = bx + cos(pa) * rad;
    p[1] = by + c->petal * (0.42f * (1 - rr * rr) - 0.30f * rr * rr);
    p[2] = bz + sin(pa) * rad;
    p[3] = 1;
}

// ---- the fence ----                                              (Rob Cook)
static void postEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct post_conf *c = (struct post_conf *)user_data;

    const mfloat_t t = nv;

    // a split cedar post: square-ish, tapering, and not quite straight
    const mfloat_t a = nu * 6.283f;
    const mfloat_t ca = fabs(cos(a)), sa = fabs(sin(a));
    const mfloat_t sq = 1.0f / pow(pow(ca, 8.0f) + pow(sa, 8.0f), 1.0f / 8.0f);

    mfloat_t r = c->w * sq * (1 - t * 0.16f);

    // the grain, and the weathering that has taken the corners off
    r *= 1 + 0.10f * (fbm2(a * 2.0f + c->seed, t * 26.0f, 3) - 0.5f);

    const mfloat_t lean = c->lean * t;

    p[0] = cos(a) * r + lean;
    p[1] = t * c->h;
    p[2] = sin(a) * r + lean * 0.4f;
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

    const mfloat_t a = nu * 6.283f;

    p[0] = pos[0] + (cos(a) * sv[0] + sin(a) * nn[0]) * c->rad;
    p[1] = pos[1] + (cos(a) * sv[1] + sin(a) * nn[1]) * c->rad;
    p[2] = pos[2] + (cos(a) * sv[2] + sin(a) * nn[2]) * c->rad;
    p[3] = 1;
}

// One link of the chain. A torus, but an oval one: the ring is an ellipse in
// the plane spanned by t (along the chain) and w, and the stock is swept round
// it. Both parameters close on themselves, so there is no seam to find.
static void linkEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct link_conf *c = (struct link_conf *)user_data;

    const mfloat_t a = nu * 6.283185f, b = nv * 6.283185f;
    const mfloat_t ca = cos(a), sa = sin(a);

    vec3 ring, nout, k;

    for (int i = 0; i < 3; i += 1) {
        ring[i] = c->t[i] * c->ra * ca + c->w[i] * c->rb * sa;
    }

    // the outward normal of an ellipse is not the position: for x = ra cos a,
    // y = rb sin a the normal goes as (rb cos a, ra sin a), and using the
    // position instead pinches the stock at the ends of every link
    for (int i = 0; i < 3; i += 1) {
        nout[i] = c->t[i] * c->rb * ca + c->w[i] * c->ra * sa;
    }
    glm_vec3_normalize(nout);

    glm_vec3_cross(c->t, c->w, k);
    glm_vec3_normalize(k);

    const mfloat_t cb = cos(b), sb = sin(b);

    for (int i = 0; i < 3; i += 1) {
        p[i] = c->c[i] + ring[i] + c->rr * (cb * nout[i] + sb * k[i]);
    }
    p[3] = 1;
}

// the lake surface: flat, because water is, with the swell the wind puts on it
static void lakeEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct lake_conf *c = (struct lake_conf *)user_data;

    const mfloat_t x = c->x0 + (c->x1 - c->x0) * nu;
    const mfloat_t z = c->z0 + (c->z1 - c->z0) * nv;

    mfloat_t y = LAKE_Y;

    y += 0.055f * sin(x * 0.42f + z * 0.19f + g_t * 1.1f);
    y += 0.028f * sin(x * 0.11f - z * 0.37f - g_t * 0.8f);
    y += 0.012f * sin(x * 1.30f + z * 0.90f + g_t * 2.4f);

    p[0] = x;
    p[1] = y;
    p[2] = z;
    p[3] = 1;
}

// ---- outcrops ----                                    (Carpenter's fractals)
static void rockEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct rock_conf *c = (struct rock_conf *)user_data;

    vec4 s;
    ry_spherePoint(s, nu, nv);

    // bedded, and broken along the bedding
    const mfloat_t bed = 1 + 0.22f * sin(s[1] * 9.0f + c->seed);
    const mfloat_t chew = 1 + 0.34f * (ridge2(s[0] * 2.4f + c->seed, s[2] * 2.4f, 4) - 0.45f);

    p[0] = s[0] * bed * chew;
    p[1] = s[1] * 0.62f * chew;
    p[2] = s[2] * bed * chew;
    p[3] = 1;
}

// ---- the headland crag ----                           (Carpenter's fractals)
//
// The thing standing at the left of the plate is not a boulder scaled up. It
// is a mass whose profile thins as it rises while its fluting SHARPENS, so the
// same field that is a shoulder of rock at the bottom is a row of spires at the
// top. One exponent does that, and it is the only reason this reads as sea
// cliff rather than as a large potato.
static void cragEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct crag_conf *c = (struct crag_conf *)user_data;

    const mfloat_t a = nu * 6.283185f;
    const mfloat_t h = nv;

    // The fluting is sampled on the CIRCLE rather than on the angle, so it
    // meets itself at nu = 1 instead of showing a joint down one face -- and it
    // runs down the mass rather than round it, which is the difference between
    // a cliff and a pineapple.
    const mfloat_t fl = ridge2(cos(a) * 3.4f + c->seed, sin(a) * 3.4f + h * 0.40f, 5);
    const mfloat_t sh = mixf(0.70f, c->sharp, h * h);

    // Every bearing round the mass tops out at its own height, so the SILHOUETTE
    // is broken as well as the surface. Taking one profile and fluting it only
    // gives a smooth cone with grooves in it, which is a circus tent.
    const mfloat_t spire = ridge2(cos(a) * 1.7f + c->seed * 1.6f, sin(a) * 1.7f, 4) * 0.72f
                         + ridge2(cos(a) * 5.5f + c->seed * 3.1f, sin(a) * 5.5f, 3) * 0.28f;

    const mfloat_t top = 0.50f + 0.50f * pow(clamp01(spire), 1.3f);

    // Under a half rather than over one: the radius holds most of the way up
    // and then goes in a hurry, which is a wall with a broken top. Taper it from
    // the ground instead and what stands beside the road is a pyramid, and a
    // pyramid beside a road is a spoil heap.
    const mfloat_t prof = pow(clamp01(1 - h / top), 0.46f);

    mfloat_t r = c->rad * prof * (0.32f + 1.00f * pow(clamp01(fl), sh));

    // and then the rock is broken. Without these two the profile and the
    // fluting between them give a set of smooth sails: rock at this scale is
    // never smooth, and the giveaway is always the silhouette.
    const mfloat_t chip = ridge2(cos(a) * 11.0f + c->seed * 2.0f,
                                 sin(a) * 11.0f + h * 3.2f, 4);
    r *= 1 + 0.14f * (chip - 0.45f);

    // bedded, and broken along the bedding
    r *= 1 + 0.050f * sin(h * 24.0f + a * 3.0f + c->seed)
           + 0.028f * sin(h * 61.0f + c->seed * 3.0f);

    p[0] = cos(a) * r * c->sx;
    p[1] = h * c->height;
    p[2] = sin(a) * r * c->sz;
    p[3] = 1;
}

// ============================================================================
// THE SKY AND HAZE                                          (Loren Carpenter)
// ============================================================================
static void skyColor(mfloat_t *dir, mfloat_t *out) {
    vec3 sun;
    sunDir(sun);

    const mfloat_t up = clamp01(dir[1]);
    const mfloat_t mu = glm_vec3_dot(dir, sun);

    // The sky in the plate is not a blue sky. It is the flat, high, luminous
    // grey-blue of air that is still full of water -- barely darker overhead
    // than it is at the horizon, and with no saturation to speak of anywhere.
    // Getting that flat is most of why the frame reads as "just after rain"
    // rather than as a nice day with a rainbow stuck on it.
    const mfloat_t g = pow(1 - up, 2.1f);

    out[0] = mixf(0.383f, 0.556f, g);
    out[1] = mixf(0.482f, 0.628f, g);
    out[2] = mixf(0.731f, 0.796f, g);

    const mfloat_t glow = pow(clamp01(mu), 6.0f);
    out[0] += glow * 0.180f;
    out[1] += glow * 0.155f;
    out[2] += glow * 0.110f;

    // the last of the shower, still standing off to one side
    const mfloat_t az = atan2(dir[0], -dir[2]);
    const mfloat_t deck = fbm2(az * 2.4f + 3.0f, up * 5.5f, 4);
    const mfloat_t cloud = smooth01((deck - 0.52f) * 3.0f) * smooth01(up * 5.0f);

    vec3 body = { 0.545f, 0.585f, 0.690f };
    const mfloat_t lit = pow(clamp01(mu * 0.5f + 0.5f), 4.0f);

    for (int i = 0; i < 3; i += 1) {
        out[i] = mixf(out[i], body[i] * (0.72f + 0.60f * lit), cloud * 0.62f);
    }

    // ---- and the bow ----
    // Added after the cloud, because a rainbow is in front of whatever is
    // behind it: it is sunlight coming back out of the falling rain, not a
    // property of the sky it happens to be seen against.
    vec3 bow;
    bowColor(dir, bow);

    // It only exists where there is still rain to see it in -- but the rain is
    // a shower standing a mile off, not a ceiling, so the bow does not stop at
    // the horizon. In the plate both legs come down BELOW it and stand on the
    // land, because the drops carrying them are nearer than the hills behind.
    // Nothing extra is needed to draw that: applyHaze() mixes toward this same
    // function, so the aerial perspective standing in front of the far hills
    // carries the bow across them by itself.
    const mfloat_t rain = smooth01((dir[1] + 0.170f) * 5.2f)
                        * (0.65f + 0.35f * (1 - cloud));

    for (int i = 0; i < 3; i += 1) {
        out[i] += bow[i] * rain;
    }
}

static void applyHaze(mfloat_t *color, mfloat_t dist, mfloat_t *view_dir) {
    const mfloat_t f = 1 - exp(-dist / HAZE_DIST);

    vec3 sky;
    skyColor(view_dir, sky);

    for (int i = 0; i < 3; i += 1) {
        color[i] = mixf(color[i], sky[i] * 0.94f, f);
    }
}

// ============================================================================
// WHAT THE STANDING WATER SEES                              (David Salesin)
// ============================================================================
//
// The reflected ray leaves a horizontal puddle going UP, so most of what it
// finds is sky -- which is why a wet road is bright, and why the bow turns up
// in the puddles as well as overhead. But the things that matter are the ones
// standing between the puddle and the sky: the fence, and the plants along it.
// Those are traced against the proxy capsules rather than the real geometry,
// which costs a few dozen ray-capsule tests on the pixels that are actually
// wet and nothing at all anywhere else.
static int rayCapsule(const mfloat_t *o, const mfloat_t *d,
    const struct proxy *pr, mfloat_t *t_hit) {
    vec3 v, w0;

    glm_vec3_sub((mfloat_t *)pr->b, (mfloat_t *)pr->a, v);
    glm_vec3_sub((mfloat_t *)o, (mfloat_t *)pr->a, w0);

    const mfloat_t bb = glm_vec3_dot((mfloat_t *)d, v);
    const mfloat_t cc = glm_vec3_dot(v, v);
    const mfloat_t dd = glm_vec3_dot((mfloat_t *)d, w0);
    const mfloat_t ee = glm_vec3_dot(v, w0);

    const mfloat_t den = cc - bb * bb;

    // Solve for the point on the SEGMENT first, then drop back onto the ray.
    // Clamping the segment parameter and re-projecting is exact at the caps and
    // close enough along the middle, which is all a reflection needs.
    const mfloat_t sp = clamp01(den > 1e-8f ? (ee - bb * dd) / den : 0);

    vec3 q;
    for (int i = 0; i < 3; i += 1) {
        q[i] = pr->a[i] + v[i] * sp;
    }

    vec3 qo;
    glm_vec3_sub(q, (mfloat_t *)o, qo);

    const mfloat_t t = glm_vec3_dot(qo, (mfloat_t *)d);
    if (t <= 0.02f) {
        return 0;
    }

    mfloat_t dist2 = 0;
    for (int i = 0; i < 3; i += 1) {
        const mfloat_t e = qo[i] - (mfloat_t)d[i] * t;
        dist2 += e * e;
    }

    if (dist2 > pr->rad * pr->rad) {
        return 0;
    }

    *t_hit = t;

    return 1;
}

static void reflectEnv(const mfloat_t *o, mfloat_t *dir, mfloat_t *out) {
    skyColor(dir, out);

    const mfloat_t zlo = o[2] - 46.0f, zhi = o[2] + 8.0f;

    mfloat_t best = 1e30f;
    int found = -1;

    for (int i = 0; i < g_proxy_count; i += 1) {
        const struct proxy *pr = &g_proxy[i];

        if (pr->zhi < zlo || pr->zlo > zhi) {
            continue;
        }

        mfloat_t t;
        if (rayCapsule(o, dir, pr, &t) && t < best) {
            best = t;
            found = i;
        }
    }

    if (found < 0) {
        return;
    }

    // These are seen from underneath and against the light, so they come back
    // darker and flatter than the objects themselves do -- which is exactly
    // what a reflection in a puddle looks like.
    const struct proxy *pr = &g_proxy[found];

    for (int i = 0; i < 3; i += 1) {
        out[i] = mixf(out[i], pr->col[i], 0.90f);
    }

    applyHaze(out, best, dir);
}

// ============================================================================
// shading                              (Cook's appearance factors, Porter's
//                                       procedural textures)
// ============================================================================
static void reyesShader(mfloat_t *rgba, struct ryShader *shader, struct ryCamera *camera,
    struct ryShaderParams *params) {
    struct fx_data *data = (struct fx_data *)shader->user_data;

    const mfloat_t u = params->uv[0], v = params->uv[1];

    mfloat_t alpha = shader->transparent ? data->alpha : 1;
    vec4 base = { data->albedo[0], data->albedo[1], data->albedo[2], 1 };

    vec3 sun;
    sunDir(sun);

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

    vec3 spec = { 0, 0, 0 };
    mfloat_t translucent = 0;

    if (data->kind == KIND_GROUND || data->kind == KIND_ROAD) {
        const mfloat_t d = roadDist(p0[0], p0[2]);
        const mfloat_t on = smooth01((ROAD_HALF + 0.35f - d) / 0.7f) * roadReach(p0[2]);

        // ---- the hillside ----
        // Porter's textures were procedural, and so are these: the colour comes
        // out of the same field the shape does, so the dry patches sit on the
        // south slopes and the green stays in the hollows.
        const mfloat_t patch = fbm2(p0[0] * 0.055f + 7.0f, p0[2] * 0.055f, 4);
        const mfloat_t fine = fbm2(p0[0] * 2.30f, p0[2] * 2.30f + 3.0f, 4);
        const mfloat_t up = clamp01(n[1]);

        // California in spring after a wet week: strongly green where the water
        // sits, going over to straw only on the shoulders and the south faces.
        // The verge in the plate is a lawn, not a hayfield, so the green wins
        // near the road and the straw is left to the far hills.
        const mfloat_t south = clamp01(n[2] * 0.5f + 0.5f);
        const mfloat_t near_road = 1 - smooth01((d - 12.0f) / 55.0f);
        const mfloat_t dry = clamp01(patch * 0.80f + south * 0.42f - 0.34f)
                           * (1 - 0.72f * near_road);

        vec3 green = { 0.072f, 0.212f, 0.034f };
        vec3 straw = { 0.290f, 0.288f, 0.118f };

        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(green[i], straw[i], smooth01(dry * 1.4f));
            base[i] *= 0.87f + 0.24f * fine;
        }

        // scree and bare earth where it is too steep to hold anything
        const mfloat_t bare = smooth01((0.74f - up) * 5.0f);
        base[0] = mixf(base[0], 0.235f, bare * 0.75f);
        base[1] = mixf(base[1], 0.190f, bare * 0.75f);
        base[2] = mixf(base[2], 0.148f, bare * 0.75f);

        // ---- the road ----
        if (on > 0.001f) {
            // The aggregate. The finest of it is a centimetre or two across and
            // has to be retired by hand as it goes away, since there is nothing
            // between here and the sampler that knows how to filter a function:
            // left in, it turns the far half of the road into a boiling mess
            // that no number of passes settles down.
            const mfloat_t chip = 1 - smooth01((dist - 14.0f) / 20.0f);

            const mfloat_t grit = fbm2(p0[0] * 3.4f, p0[2] * 3.4f + 11.0f, 4) * 0.48f
                                + fbm2(p0[0] * 14.0f, p0[2] * 14.0f + 4.0f, 3) * 0.30f
                                + fbm2(p0[0] * 62.0f, p0[2] * 62.0f + 7.0f, 2) * 0.22f * chip
                                + 0.11f * (1 - chip);

            vec3 tar = { 0.098f, 0.096f, 0.098f };
            for (int i = 0; i < 3; i += 1) {
                base[i] = mixf(base[i], tar[i] * (0.55f + 0.86f * grit), on);
            }

            // the gravel shoulder where the tarmac gives out
            const mfloat_t edge = smooth01((d - ROAD_HALF + 0.5f) / 0.9f)
                                * smooth01((ROAD_HALF + SHOULDER - d) / 0.8f);
            base[0] = mixf(base[0], 0.235f, edge * 0.7f);
            base[1] = mixf(base[1], 0.212f, edge * 0.7f);
            base[2] = mixf(base[2], 0.186f, edge * 0.7f);

            // ---- THE PAINT ----                                  (Rob Cook)
            // The lines are antialiased HERE, analytically, and not left to the
            // sampler: a line 15 cm wide is a small fraction of a pixel by the
            // time it is fifty metres away, and a hard step at that size flickers
            // no matter how many passes are thrown at it. Widening the edge with
            // distance is the same filter a texture lookup would apply, done to
            // a function instead of to an image.
            const mfloat_t sx = p0[0] - roadX(p0[2]);
            const mfloat_t fw = 0.022f + dist * 0.0022f;

            // the solid line down each edge
            mfloat_t paint = 1 - smooth01(
                (fabs(d - (ROAD_HALF - LINE_INSET)) - LINE_HALF) / fw);

            // and the broken one down the crown
            const mfloat_t along = fract((p0[2] + 400.0f) / DASH_PERIOD) * DASH_PERIOD;
            const mfloat_t dash = 1 - smooth01((along - DASH_ON) / 0.35f);

            paint = maxf(paint, dash * (1 - smooth01((fabs(sx) - LINE_HALF) / fw)));

            // it is old paint: thin over the aggregate, and worn away where the
            // wheels have been over it
            const mfloat_t wear = fbm2(p0[0] * 6.0f + 31.0f, p0[2] * 6.0f, 3);
            paint *= on * clamp01(0.80f + 0.50f * wear);

            if (paint > 0.001f) {
                vec3 white = { 1.020f, 1.005f, 0.955f };
                for (int i = 0; i < 3; i += 1) {
                    base[i] = mixf(base[i], white[i] * (0.86f + 0.22f * grit), paint);
                }
            }

            // the rest of the road is merely wet, which is darker and a little
            // glossy rather than mirrored
            const mfloat_t damp = on * (0.55f + 0.45f * fbm2(p0[0] * 0.9f + 3.0f, p0[2] * 0.9f, 3));
            for (int i = 0; i < 3; i += 1) {
                base[i] *= mixf(1.0f, 0.66f, damp);
            }
        }

        {
            // ---- THE PUDDLES ----                            (David Salesin)
            // Standing water is a mirror with a rippled normal. The ripples are
            // real -- they go into the normal, which is what makes the
            // reflection break up along them instead of sliding over the top.
            //
            // This is deliberately NOT nested inside the tarmac test above. The
            // water gathers along the joint between the tarmac and the gravel
            // and stands a little way out onto the shoulder, and that outer
            // half-metre is where the reflections of the fence actually land --
            // cut the wet band off at the edge line and the posts reflect into
            // dry grass.
            const mfloat_t pud = puddleDepth(p0[0], p0[2]) * roadReach(p0[2]);

            if (pud > 0.002f) {
                // concentric rings from the drops still falling, and a slow chop
                const mfloat_t rx = p0[0] * 34.0f, rz = p0[2] * 34.0f;
                const mfloat_t ring = sin(rx + sin(rz * 0.7f + g_t * 3.0f) * 1.7f + g_t * 5.5f)
                                    * sin(rz * 1.1f - g_t * 4.0f);

                vec3 rn = { n[0] + ring * 0.075f * pud, n[1],
                            n[2] + ring * 0.062f * pud };
                glm_vec3_normalize(rn);

                vec3 r;
                const mfloat_t dd = glm_vec3_dot(viewDir, rn);
                for (int i = 0; i < 3; i += 1) {
                    r[i] = viewDir[i] - 2 * dd * rn[i];
                }
                if (r[1] < 0.006f) {
                    r[1] = 0.006f;
                    glm_vec3_normalize(r);
                }

                // and this is where the reflection stops being sky: the fence
                // and the plants are standing right beside the water, so the
                // reflected ray is traced against them before it is allowed to
                // leave
                vec3 mirror;
                reflectEnv(wp, r, mirror);

                const mfloat_t ndv = clamp01(glm_vec3_dot(rn, toEye));
                const mfloat_t fres = 0.03f + 0.97f * pow(1 - ndv, 4.0f);

                // wet tarmac is darker than dry tarmac before it is anything else
                for (int i = 0; i < 3; i += 1) {
                    base[i] *= mixf(1.0f, 0.38f, pud);
                    base[i] = mixf(base[i], mirror[i], clamp01(fres * pud * 1.80f));
                }

                vec3 h;
                glm_vec3_add(sun, toEye, h);
                glm_vec3_normalize(h);
                const mfloat_t sp = pow(clamp01(glm_vec3_dot(h, rn)), 320.0f) * pud;

                spec[0] += sp * 2.2f; spec[1] += sp * 2.1f; spec[2] += sp * 1.9f;
            }
        }
    } else if (data->kind == KIND_WATER) {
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

        // Deep water over a deep basin. The temptation is to let the Fresnel
        // term have its way -- a line of sight coming in at six degrees is
        // nearly all reflection, and the honest answer is a sheet of sky. But
        // the bay in the plate is NAVY, and it is navy for a real reason: the
        // sky it is reflecting is the far half of the dome behind the shower,
        // which is a good deal darker than the part overhead, and a mile of
        // deep water under it absorbs everything but the blue.
        vec3 body = { 0.020f, 0.040f, 0.150f };

        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(body[i], sky[i] * 0.55f, fres * 0.25f);
        }

        vec3 h;
        glm_vec3_add(sun, toEye, h);
        glm_vec3_normalize(h);
        const mfloat_t sp = pow(clamp01(glm_vec3_dot(h, n)), 700.0f);

        spec[0] = sp * 5.0f; spec[1] = sp * 4.7f; spec[2] = sp * 4.2f;

        // it is lit by itself, not by the ground shading below
        for (int i = 0; i < 3; i += 1) {
            base[i] = base[i] + spec[i];
        }

        // and it takes less than its share of the haze: there is no dust coming
        // off a bay, so a mile of air over water is clearer than a mile of it
        // over land, and the bay stays blue nearly to the far shore
        vec3 hazed;
        glm_vec3_copy(base, hazed);
        applyHaze(hazed, dist, viewDir);

        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(base[i], hazed[i], 0.55f);
        }

        tonemap3(base);

        rgba[0] = base[0]; rgba[1] = base[1];
        rgba[2] = base[2]; rgba[3] = 1;
        return;
    } else if (data->kind == KIND_GRASS) {
        struct blade_conf *c = (struct blade_conf *)data->eval_user_data;

        // the blade shape, cut out of the card
        // and it comes to a POINT. The taper used to run from 1 down to 0.85,
        // which cuts almost nothing off -- so every blade stayed a full width
        // ribbon to its tip and the alpha test may as well not have been there.
        const mfloat_t across = fabs((fract(u * (mfloat_t)BLADES) - 0.5f) * 2);
        const mfloat_t taper = pow(clamp01(1 - v), 0.55f);

        if (across > taper) {
            rgba[0] = rgba[1] = rgba[2] = rgba[3] = 0;
            return;
        }

        const mfloat_t tip = smooth01(v * 1.6f);
        const mfloat_t k = 0.72f + 0.45f * hash1(c->seed * 2.3f);

        // greener at the root and going over at the tip, and no two clumps
        // quite the same colour -- but only a few of them are going over, since
        // the verge in the plate has just had a week of rain on it
        const mfloat_t dry = clamp01(hash1(c->seed * 5.7f) * 1.5f - 0.62f);

        base[0] = mixf(0.038f, mixf(0.145f, 0.360f, dry), tip) * k;
        base[1] = mixf(0.132f, mixf(0.330f, 0.325f, dry), tip) * k;
        base[2] = mixf(0.022f, mixf(0.048f, 0.120f, dry), tip) * k;

        // a blade is thin: as much light comes through it as off it, and that
        // is most of why a lit lawn glows rather than merely being green
        translucent = 0.85f;
    } else if (data->kind == KIND_PLANT) {
        base[0] = 0.118f; base[1] = 0.235f; base[2] = 0.052f;
        translucent = 0.6f;
    } else if (data->kind == KIND_BLOOM) {
        struct plant_conf *c = (struct plant_conf *)data->eval_user_data;

        const mfloat_t g = u * (mfloat_t)c->flowers;
        const mfloat_t rr = sin((g - floor(g)) * (mfloat_t)M_PI);

        // paler towards the edge of every petal, the way they are
        const mfloat_t edge = smooth01((rr - 0.35f) * 2.6f);

        for (int i = 0; i < 3; i += 1) {
            base[i] = c->bloom[i] * (0.80f + 0.55f * edge);
        }

        // and the eye of it
        const mfloat_t eye = smooth01((0.26f - rr) * 5.0f);
        base[0] = mixf(base[0], 0.480f, eye);
        base[1] = mixf(base[1], 0.395f, eye);
        base[2] = mixf(base[2], 0.075f, eye);

        translucent = 0.7f;
    } else if (data->kind == KIND_POST) {
        const mfloat_t grain = fbm2(u * 22.0f + data->seed, p0[1] * 34.0f, 4);
        const mfloat_t weather = fbm2(u * 3.0f, p0[1] * 1.2f + data->seed, 3);

        // split cedar, gone silver on the weather side and still brown in the
        // shakes
        vec3 silver = { 0.455f, 0.335f, 0.195f };
        vec3 brown = { 0.400f, 0.170f, 0.045f };

        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(brown[i], silver[i], smooth01((weather - 0.35f) * 2.2f));
            base[i] *= 0.72f + 0.55f * grain;
        }

        // and the lichen down the shaded side
        const mfloat_t lich = smooth01((fbm2(u * 8.0f + 5.0f, p0[1] * 6.0f, 3) - 0.58f) * 6.0f);
        base[0] = mixf(base[0], 0.235f, lich * 0.6f);
        base[1] = mixf(base[1], 0.255f, lich * 0.6f);
        base[2] = mixf(base[2], 0.155f, lich * 0.6f);
    } else if (data->kind == KIND_WIRE) {
        // chain, and chain that has been out in this weather for years: rust
        // in the pits and a dull sheen left on the crowns of the links
        const mfloat_t rust = fbm2(u * 9.0f + data->seed, v * 5.0f, 3);

        base[0] = mixf(0.088f, 0.205f, rust);
        base[1] = mixf(0.062f, 0.108f, rust);
        base[2] = mixf(0.048f, 0.052f, rust);

        vec3 h;
        glm_vec3_add(sun, toEye, h);
        glm_vec3_normalize(h);
        const mfloat_t sp = pow(clamp01(glm_vec3_dot(h, n)), 22.0f) * 0.55f;
        spec[0] = sp; spec[1] = sp * 0.90f; spec[2] = sp * 0.78f;
    } else if (data->kind == KIND_CRAG) {
        // Bedded sandstone standing on end: the strata run across the face and
        // the fluting runs down it, so the two noises are sampled on different
        // axes and at different rates rather than on one lump of fbm.
        const mfloat_t strata = fbm2(p0[1] * 1.35f + data->seed, (p0[0] + p0[2]) * 0.09f, 4);
        const mfloat_t face = ridge2(p0[0] * 0.55f + data->seed, p0[1] * 0.32f, 5);
        // fast across the face and slow up it, so the fissures run DOWN the
        // rock the way water and frost put them there
        const mfloat_t crack = ridge2((p0[0] + p0[2]) * 3.20f + data->seed,
                                      p0[1] * 0.42f, 4);

        vec3 pale = { 0.300f, 0.265f, 0.238f };
        vec3 dark = { 0.082f, 0.068f, 0.060f };

        for (int i = 0; i < 3; i += 1) {
            base[i] = mixf(dark[i], pale[i], smooth01(strata * 0.55f + face * 0.70f));
            base[i] *= 0.62f + 0.66f * crack;
        }

        // and the scrub that has got a hold on the ledges
        const mfloat_t ledge = clamp01(n[1]) * smooth01((fbm2(p0[0] * 0.9f + 4.0f, p0[2] * 0.9f, 3) - 0.48f) * 4.0f);
        base[0] = mixf(base[0], 0.070f, ledge * 0.70f);
        base[1] = mixf(base[1], 0.165f, ledge * 0.70f);
        base[2] = mixf(base[2], 0.038f, ledge * 0.70f);
    } else if (data->kind == KIND_ROCK) {
        const mfloat_t grain = ridge2(p0[0] * 3.0f + data->seed, p0[1] * 3.0f, 4);
        const mfloat_t moss = smooth01((fbm2(p0[0] * 1.4f + 9.0f, p0[2] * 1.4f, 3) - 0.52f) * 5.0f)
                            * clamp01(n[1]);

        base[0] = 0.230f * (0.66f + 0.62f * grain);
        base[1] = 0.212f * (0.66f + 0.62f * grain);
        base[2] = 0.188f * (0.66f + 0.62f * grain);

        base[0] = mixf(base[0], 0.115f, moss * 0.65f);
        base[1] = mixf(base[1], 0.170f, moss * 0.65f);
        base[2] = mixf(base[2], 0.075f, moss * 0.65f);
    }

    // ---- the light ----
    const mfloat_t nl = clamp01(glm_vec3_dot(n, sun));
    const mfloat_t up = clamp01(0.5f + 0.5f * n[1]);
    const mfloat_t dn = clamp01(0.5f - 0.5f * n[1]);

    vec3 lit = {
        nl * 1.62f + up * 0.135f + dn * 0.062f,
        nl * 1.56f + up * 0.180f + dn * 0.072f,
        nl * 1.40f + up * 0.320f + dn * 0.070f
    };

    // what comes through a leaf, which is warmer than what bounces off it
    if (translucent > 0) {
        const mfloat_t through = clamp01(-glm_vec3_dot(n, sun)) * translucent;

        lit[0] += through * 0.62f;
        lit[1] += through * 0.80f;
        lit[2] += through * 0.28f;
    }

    for (int i = 0; i < 3; i += 1) {
        base[i] = base[i] * lit[i] + spec[i];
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
    int kind, mfloat_t rate, mint_t dice, mfloat_t *pos, mfloat_t *scale, mfloat_t *rot) {
    if (g_item_count >= FX_MAX_OBJECTS) {
        fprintf(stderr, "ptreyes: out of object slots (%d)\n", FX_MAX_OBJECTS);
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
    it->data->alpha = 1;
    it->data->normal_eps = 0.0009f;
    it->data->normal_eps_v = 0.0009f;
    it->data->seed = hash1((mfloat_t)g_item_count * 3.3f) * 30.0f;
    glm_vec3_copy((vec3){ 0.25f, 0.25f, 0.22f }, it->data->albedo);
    glm_mat4_identity(it->data->model);

    it->shader = ry_newShader(reyesShader);
    it->shader->mode = FILL;
    it->shader->side = DOUBLE;
    it->shader->shading = FLAT;
    it->shader->blend = NORMAL;
    it->shader->transparent = 0;
    it->shader->depth_write = 1;
    it->shader->user_data = (void *)it->data;

    it->obj = ry_newObject(pos, scale, rot ? rot : (vec3){ 0, 0, 0 });
    it->obj->grid = it->grid;
    it->obj->shader = it->shader;

    ry_addSceneNodeObject(node, it->obj);

    return it;
}

// ---- what the puddles are allowed to see ----
static void addProxy(const mfloat_t *a, const mfloat_t *b, mfloat_t rad, const mfloat_t *col) {
    if (g_proxy_count >= PROXY_MAX) {
        return;
    }

    struct proxy *p = &g_proxy[g_proxy_count++];

    glm_vec3_copy((mfloat_t *)a, p->a);
    glm_vec3_copy((mfloat_t *)b, p->b);
    p->rad = rad;
    p->zlo = (a[2] < b[2] ? a[2] : b[2]) - rad;
    p->zhi = (a[2] > b[2] ? a[2] : b[2]) + rad;
    glm_vec3_copy((mfloat_t *)col, p->col);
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
            c->is_road = 0;

            const mint_t dice = i < 5 ? 620 : (i < 9 ? 380 : 170);

            struct fx_object *o = addObject(g_scene, fanEval, c, KIND_GROUND,
                shade_rate, dice, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);

            // a fixed metric step, not a fixed uv step: the slabs are graded,
            // so one uv step is a different number of metres in each of them
            const mfloat_t ext_v = c->d1 - c->d0;
            const mfloat_t ext_u = (c->c1 - c->c0) * G_HALF * (c->d0 + c->d1) * 0.5f;

            o->data->normal_eps = 0.055f / (ext_u > 0.001f ? ext_u : 0.001f);
            o->data->normal_eps_v = 0.055f / (ext_v > 0.001f ? ext_v : 0.001f);
        }

        d = d1;
    }
}

// ---- Reeves' grass ----
static void buildGrass(void) {
    int placed = 0;

    for (int i = 0; i < GRASS * 3 && placed < GRASS; i += 1) {
        const mfloat_t f = (mfloat_t)i * 1.371f + 3.0f;

        // scattered along the road, thickest where the eye actually is
        const mfloat_t dz = pow(hash1(f * 1.7f), 2.2f) * 68.0f;
        const mfloat_t z = g_eye[2] - 1.0f - dz;
        const mfloat_t across = (hash1(f * 3.1f) * 2 - 1);

        const mfloat_t x = roadX(z) + across * (ROAD_HALF + 1.2f + dz * 0.38f);

        // not on the tarmac
        const mfloat_t d = roadDist(x, z);
        if (d < ROAD_HALF + 0.30f) {
            continue;
        }

        struct blade_conf *c = &g_blade[g_blade_count++];

        // it is longer at the verge where nothing has been over it
        const mfloat_t lush = smooth01((d - ROAD_HALF) / 2.5f);

        // Bigger than it was. A blade eight centimetres tall is under a pixel
        // at any distance worth having it, and twenty-six thousand sub-pixel
        // blades cost the same as twenty-six thousand visible ones.
        c->h = (0.150f + hash1(f * 5.3f) * 0.190f) * (0.55f + 0.65f * lush);
        c->wide = 0.0030f + hash1(f * 7.1f) * 0.0026f;
        c->lean = 0.03f + hash1(f * 9.7f) * 0.09f;
        c->bend = 0.10f + hash1(f * 11.3f) * 0.26f;
        c->seed = hash1(f * 13.9f) * 6.283f;

        struct fx_object *o = addObject(g_scene, bladeEval, c, KIND_GRASS,
            shade_rate, 30, (vec3){ x, groundHeight(x, z) - 0.01f, z },
            (vec3){ 1, 1, 1 }, NULL);
        o->grid->step_u = 1.0f / (mfloat_t)(BLADES * 3);
        o->grid->step_v = 1.0f / 5.0f;
        o->shader->alpha_test = 0.02f;
        o->data->normal_eps = 0.004f;
        o->data->normal_eps_v = 0.004f;
        o->data->seed = c->seed;

        placed += 1;
    }
}

// ---- Smith's flowering plants ----
static void buildPlants(void) {
    // The colours in the plate are coastal-scrub colours: a lot of yellow, some
    // pink, and almost no red or blue at all.
    static const mfloat_t hues[5][3] = {
        { 0.680f, 0.610f, 0.040f },   // mustard, and a lot of it
        { 0.540f, 0.575f, 0.060f },   // lizard tail, going over
        { 0.620f, 0.235f, 0.300f },   // sea pink
        { 0.610f, 0.660f, 0.075f },   // more mustard; it is a mustard year
        { 0.660f, 0.360f, 0.360f },   // buckwheat, faded
    };

    int placed = 0;

    for (int i = 0; i < PLANTS * 6 && placed < PLANTS; i += 1) {
        const mfloat_t f = (mfloat_t)i * 2.31f + 7.0f;

        const mfloat_t dz = pow(hash1(f * 1.7f), 2.1f) * 52.0f;
        const mfloat_t z = g_eye[2] - 1.4f - dz;

        // They gather along the fence, which is where they are in the plate --
        // it is the strip nothing has been driven or walked over.
        const mfloat_t band = hash1(f * 3.1f);
        const mfloat_t x = roadX(z) + FENCE_SIDE + 0.55f
                         + band * band * (2.6f + dz * 0.22f)
                         + (hash1(f * 23.0f) - 0.5f) * 0.7f;

        if (roadDist(x, z) < ROAD_HALF + 0.65f) {
            continue;
        }

        struct plant_conf *c = &g_plant[g_plant_count++];

        c->h = 0.22f + pow(hash1(f * 5.3f), 1.5f) * 0.38f;
        c->spread = c->h * (0.38f + hash1(f * 7.1f) * 0.40f);
        c->seed = hash1(f * 9.7f) * 6.283f;
        c->stems = 7 + (int)(hash1(f * 11.3f) * 6);
        c->flowers = c->stems * 3;
        c->petal = 0.019f + hash1(f * 13.9f) * 0.019f;

        const int hue = (int)(hash1(f * 17.3f) * 5);
        glm_vec3_copy((mfloat_t *)hues[hue < 0 ? 0 : (hue > 4 ? 4 : hue)], c->bloom);

        const mfloat_t gy = groundHeight(x, z) - 0.008f;

        struct fx_object *st = addObject(g_scene, plantStemEval, c, KIND_PLANT,
            shade_rate, 80, (vec3){ x, gy, z }, (vec3){ 1, 1, 1 }, NULL);
        st->grid->step_u = 1.0f / (mfloat_t)(c->stems * 5);
        st->grid->step_v = 1.0f / 6.0f;
        st->data->normal_eps = 0.004f;
        st->data->normal_eps_v = 0.004f;

        struct fx_object *fl = addObject(g_scene, plantFlowerEval, c, KIND_BLOOM,
            shade_rate, 90, (vec3){ x, gy, z }, (vec3){ 1, 1, 1 }, NULL);
        fl->grid->step_u = 1.0f / (mfloat_t)(c->flowers * 7);
        fl->grid->step_v = 1.0f / 14.0f;
        fl->data->normal_eps = 0.003f;
        fl->data->normal_eps_v = 0.003f;

        // and the near ones stand close enough to the water to be in it
        if (dz < 26.0f) {
            vec3 col = {
                c->bloom[0] * 0.30f + 0.020f,
                c->bloom[1] * 0.32f + 0.038f,
                c->bloom[2] * 0.30f + 0.012f
            };
            addProxy((vec3){ x, gy + c->h * 0.30f, z },
                     (vec3){ x, gy + c->h, z }, c->spread + c->petal * 2.0f, col);
        }

        placed += 1;
    }
}

// ---- Cook's fence ----
//
// In the plate it is a chain fence, on the RIGHT, and it is the nearest thing
// in the frame: split posts with a heavy chain slung between them, sagging most
// of a foot in every span. It is worth building properly because it is what the
// eye measures the road against, and because it is the thing the puddles have
// to reflect.
static void fenceAnchor(int i, mfloat_t *out) {
    const mfloat_t z = g_eye[2] - 3.2f - (mfloat_t)i * POST_GAP;
    const mfloat_t x = roadX(z) + FENCE_SIDE;

    out[0] = x;
    out[1] = groundHeight(x, z) - 0.06f;
    out[2] = z;
}

// derived rather than stored, so a span can ask for the post at its far end
// before that post has been built
static mfloat_t postHeight(int i) {
    return 1.06f + hash1(((mfloat_t)i * 1.93f + 2.0f) * 1.7f) * 0.16f;
}

static void addLink(const mfloat_t *c, const mfloat_t *tan, int odd) {
    if (g_link_count >= LINKS_MAX) {
        return;
    }

    struct link_conf *l = &g_link[g_link_count++];

    glm_vec3_copy((mfloat_t *)c, l->c);
    glm_vec3_copy((mfloat_t *)tan, l->t);
    glm_vec3_normalize(l->t);

    // the two candidate ring planes: one containing the vertical, one across
    vec3 across, upright;
    glm_vec3_cross(l->t, (vec3){ 0, 1, 0 }, across);
    if (glm_vec3_norm2(across) < 1e-8f) {
        glm_vec3_copy((vec3){ 1, 0, 0 }, across);
    }
    glm_vec3_normalize(across);
    glm_vec3_cross(across, l->t, upright);
    glm_vec3_normalize(upright);

    glm_vec3_copy(odd ? across : upright, l->w);

    l->ra = 0.074f;
    l->rb = 0.031f;
    l->rr = 0.0135f;

    struct fx_object *o = addObject(g_scene, linkEval, l, KIND_WIRE,
        shade_rate, 64, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);

    o->grid->step_u = 1.0f / 16.0f;
    o->grid->step_v = 1.0f / 8.0f;
    o->data->normal_eps = 0.0025f;
    o->data->normal_eps_v = 0.0025f;
}

// where the chain hangs between two anchors, as a fraction s along the span
static void chainPoint(const mfloat_t *a, const mfloat_t *b, mfloat_t s, mfloat_t *out) {
    for (int i = 0; i < 3; i += 1) {
        out[i] = a[i] + (b[i] - a[i]) * s;
    }
    out[1] -= CHAIN_SAG * 4 * s * (1 - s);
}

static void buildFence(void) {
    // It follows the road, because that is what a fence beside a road does --
    // and because roadX() already knows where the road is, following it is one
    // line rather than a second curve to keep in step.
    for (int i = 0; i < POSTS; i += 1) {
        const mfloat_t f = (mfloat_t)i * 1.93f + 2.0f;

        vec3 an;
        fenceAnchor(i, an);

        struct post_conf *c = &g_post[i];

        c->h = postHeight(i);
        c->w = 0.076f + hash1(f * 3.1f) * 0.022f;
        c->lean = (hash1(f * 5.3f) - 0.5f) * 0.09f;
        c->seed = hash1(f * 7.1f) * 20.0f;

        struct fx_object *o = addObject(g_scene, postEval, c, KIND_POST,
            shade_rate, 160, an, (vec3){ 1, 1, 1 },
            (vec3){ 0, hash1(f * 9.7f) * 360.0f, 0 });
        o->data->seed = c->seed;
        o->data->normal_eps = 0.0035f;
        o->data->normal_eps_v = 0.0035f;

        if (i + 1 >= POSTS) {
            continue;
        }

        vec3 an2;
        fenceAnchor(i + 1, an2);

        vec3 ca = { an[0], an[1] + c->h * CHAIN_HEIGHT, an[2] };
        vec3 cb = { an2[0], an2[1] + postHeight(i + 1) * CHAIN_HEIGHT, an2[2] };

        // ---- the chain ----
        // Real links near the eye, and a plain sagging rod once a link is under
        // a couple of pixels: forty spans of interlocking toruses is a lot of
        // geometry to spend on something that is a dark line by then.
        if (i < LINK_SPANS) {
            // walk the curve at a fixed ARC step rather than a fixed step in s,
            // or the links bunch up in the middle of the sag where the curve is
            // longest per unit of parameter
            const mfloat_t pitch = 0.098f;

            vec3 prev;
            chainPoint(ca, cb, 0, prev);

            mfloat_t carried = 0;
            int odd = 0;

            const int steps = 400;
            for (int k = 1; k <= steps; k += 1) {
                vec3 cur;
                chainPoint(ca, cb, (mfloat_t)k / steps, cur);

                vec3 seg;
                glm_vec3_sub(cur, prev, seg);
                const mfloat_t len = sqrt(glm_vec3_norm2(seg));

                carried += len;
                if (carried >= pitch) {
                    carried -= pitch;
                    addLink(cur, seg, odd);
                    odd = !odd;
                }

                glm_vec3_copy(cur, prev);
            }
        } else {
            struct tube_conf *t = &g_tube[g_tube_count++];

            glm_vec3_copy(ca, t->a);
            glm_vec3_copy(cb, t->b);
            t->rad = 0.019f;
            t->sag = CHAIN_SAG;

            addObject(g_scene, tubeEval, t, KIND_WIRE,
                shade_rate, 80, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);
        }
    }
}

// ---- the crag ----                                    (Carpenter's fractals)
static void buildCrag(void) {
    // One massif, made of overlapping bodies rather than one, because a single
    // radial field always closes back on itself and reads as a rock; several
    // that intersect read as a headland with a back to it.
    //
    // It is a ROADSIDE cliff, not a rock in a field, and where it goes is
    // decided by BEARING rather than by distance from the road.
    //
    // Laying it out at a fixed offset from the crown was the obvious thing and
    // it is wrong twice over: the road bends left, so a wall that follows the
    // road bends with it and never gets in front of it, and whatever offset is
    // chosen either has the wall standing on the tarmac near the eye or misses
    // the road entirely far from it.
    //
    // A wall laid along a fixed BEARING from the eye does both jobs at once. It
    // sits at one place across the frame and recedes into it, which is what a
    // cliff beside a road looks like. And the road's own bearing starts at zero
    // and climbs past it as the bend takes hold -- so near the eye the tarmac is
    // well to the RIGHT of the cliff with a field of grass between them, and out
    // where the bend has done its work the road crosses that bearing and goes
    // behind it.
    for (int i = 0; i < CRAGS; i += 1) {
        const mfloat_t f = (mfloat_t)i * 2.71f + 5.0f;

        const mfloat_t along = 56.0f + (mfloat_t)i * 6.0f + hash1(f * 1.7f) * 5.0f;
        const mfloat_t z = g_eye[2] - along;

        // tan(22 degrees). The road tops out at about twenty-four, so it
        // crosses this line and goes behind the wall; had the wall been put at
        // twenty-six the road would have run in front of it for ever.
        const mfloat_t out = along * 0.405f + (hash1(f * 3.1f) - 0.40f) * 8.0f;
        const mfloat_t x = g_eye[0] - out;

        struct crag_conf *c = &g_crag[g_crag_count++];

        c->rad = 3.9f + hash1(f * 5.3f) * 4.2f;
        c->height = 15.0f + hash1(f * 7.1f) * 13.0f;
        c->seed = hash1(f * 9.7f) * 24.0f;
        c->sharp = 2.6f + hash1(f * 11.3f) * 1.8f;

        // stretched along the road rather than across it, so what stands beside
        // the tarmac is a face and not a boulder
        c->sx = 0.52f + hash1(f * 13.9f) * 0.24f;
        c->sz = 1.45f + hash1(f * 17.3f) * 0.85f;

        // sunk well in, so the base ring never shows and the ground meets rock
        const mfloat_t gy = groundHeight(x, z) - c->height * 0.16f;

        struct fx_object *o = addObject(g_scene, cragEval, c, KIND_CRAG,
            shade_rate, 460, (vec3){ x, gy, z }, (vec3){ 1, 1, 1 },
            (vec3){ 0, hash1(f * 19.1f) * 360.0f, 0 });

        o->grid->step_u = 1.0f / 48.0f;
        o->grid->step_v = 1.0f / 40.0f;
        o->data->seed = c->seed;
        o->data->normal_eps = 0.0018f;
        o->data->normal_eps_v = 0.0018f;
    }
}

static void buildProxies(void) {
    static const vec3 post_col = { 0.145f, 0.082f, 0.036f };
    static const vec3 chain_col = { 0.048f, 0.034f, 0.024f };

    for (int i = 0; i < POSTS; i += 1) {
        vec3 an;
        fenceAnchor(i, an);

        const mfloat_t h = postHeight(i);

        addProxy(an, (vec3){ an[0], an[1] + h, an[2] }, g_post[i].w * 1.15f, post_col);

        if (i + 1 >= POSTS) {
            continue;
        }

        vec3 an2;
        fenceAnchor(i + 1, an2);

        vec3 ca = { an[0], an[1] + h * CHAIN_HEIGHT, an[2] };
        vec3 cb = { an2[0], an2[1] + postHeight(i + 1) * CHAIN_HEIGHT, an2[2] };

        // the sag needs more than one segment or the reflection of the chain is
        // a straight bar, which is exactly the giveaway to avoid
        vec3 s0, s1;
        for (int k = 0; k < 3; k += 1) {
            chainPoint(ca, cb, (mfloat_t)k / 3.0f, s0);
            chainPoint(ca, cb, (mfloat_t)(k + 1) / 3.0f, s1);
            addProxy(s0, s1, 0.030f, chain_col);
        }
    }
}

static void buildLake(void) {
    // The sheet is much bigger than the basin: sea level is sea level, and any
    // hollow the terrain leaves below it out to the far shore is an inlet. Tie
    // it to the basin instead and every such hollow is a black pit.
    const mfloat_t x0 = -3200.0f, x1 = 3200.0f;
    const mfloat_t z0 = -3800.0f, z1 = -150.0f;

    for (int j = 0; j < LAKE_N; j += 1) {
        for (int i = 0; i < LAKE_N; i += 1) {
            struct lake_conf *c = &g_lake[g_lake_count++];

            c->x0 = x0 + (x1 - x0) * (mfloat_t)i / LAKE_N;
            c->x1 = x0 + (x1 - x0) * (mfloat_t)(i + 1) / LAKE_N;
            c->z0 = z0 + (z1 - z0) * (mfloat_t)j / LAKE_N;
            c->z1 = z0 + (z1 - z0) * (mfloat_t)(j + 1) / LAKE_N;

            struct fx_object *o = addObject(g_scene, lakeEval, c, KIND_WATER,
                shade_rate, 220, (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, NULL);

            o->data->normal_eps = 0.35f / fabs(c->x1 - c->x0);
            o->data->normal_eps_v = 0.35f / fabs(c->z1 - c->z0);
        }
    }
}

static void buildRocks(void) {
    int placed = 0;

    for (int i = 0; i < ROCKS * 8 && placed < ROCKS; i += 1) {
        const mfloat_t f = (mfloat_t)i * 1.61f + 11.0f;

        const mfloat_t dz = hash1(f * 1.7f) * 220.0f;
        const mfloat_t z = g_eye[2] - 18.0f - dz;
        const mfloat_t x = roadX(z) + (hash1(f * 3.1f) * 2 - 1) * (24.0f + dz * 0.55f);

        if (roadDist(x, z) < ROAD_HALF + 3.0f || lakeMask(x, z) > 0.02f) {
            continue;
        }

        struct rock_conf *c = &g_rock[g_rock_count++];

        c->rad = 0.35f + pow(hash1(f * 5.3f), 2.0f) * 2.6f;
        c->seed = hash1(f * 7.1f) * 20.0f;

        struct fx_object *o = addObject(g_scene, rockEval, c, KIND_ROCK,
            shade_rate, 150,
            (vec3){ x, groundHeight(x, z) - c->rad * 0.34f, z },
            (vec3){ c->rad, c->rad, c->rad },
            (vec3){ 0, hash1(f * 9.7f) * 360.0f, 0 });
        o->data->seed = c->seed;
        o->data->normal_eps = 0.0035f;
        o->data->normal_eps_v = 0.0035f;

        placed += 1;
    }
}

static void buildScene(void) {
    g_scene = ry_newSceneNode();
    glm_vec3_copy(cam_pos, g_eye);

    buildGround();
    buildLake();
    buildRocks();
    buildCrag();
    buildFence();
    buildProxies();
    buildPlants();
    buildGrass();
}

static void updateScene(mfloat_t t) {
    g_t = t;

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
            out_w = 640; out_h = 480;
            ss = 1;
            passes = 4;
            shade_rate = 3.2f;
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

    printf("PTREYES  %dx%d  ss %d (%dx%d)  passes %d  shading rate %.2fpx\n",
        out_w, out_h, ss, rw, rh, passes, shade_rate);

    buildBow();

    // Stand on the road in the right-hand lane, looking down it. Low, because
    // the plate is low: the tarmac fills the bottom third and the broken line
    // runs out of the bottom of the frame rather than starting inside it.
    cam_pos[0] = roadX(cam_pos[2]) + 1.45f;
    cam_pos[1] = roadY(cam_pos[2]) + 1.36f;

    // Aimed nearly straight down the near tarmac rather than at the road sixty
    // metres out. Following the road with the camera cancels the bend -- the
    // curve is only visible if the eye keeps looking where the road WAS.
    cam_look[0] = cam_pos[0] - 2.2f;
    cam_look[1] = cam_pos[1] - 1.15f;

    fprintf(stderr, "CAM (%.2f %.2f %.2f) -> (%.2f %.2f %.2f)  ground %.2f\n",
        cam_pos[0], cam_pos[1], cam_pos[2], cam_look[0], cam_look[1], cam_look[2],
        groundHeight(cam_pos[0], cam_pos[2]));

    printf("  the bow, solved: primary %.2f deg (%.0f nm) to %.2f deg (%.0f nm),"
           " secondary %.2f to %.2f\n",
        g_bow[0].primary * 57.2958f, 400.0f,
        g_bow[BOW_BANDS - 1].primary * 57.2958f, 700.0f,
        g_bow[0].secondary * 57.2958f, g_bow[BOW_BANDS - 1].secondary * 57.2958f);

    enum RY_RENDERER_OPTIONS options = RY_ENABLE_RENDER_BUFFER | RY_ENABLE_DEPTH_BUFFER | RY_ENABLE_RASTERIZER_BUFFER;
    struct ryRenderer *renderer = ry_newRenderer(rw, rh, options);

    struct ryCamera *camera = ry_newCamera(CAM_FOV, (mfloat_t)rw / (mfloat_t)rh, 0.08f, 6000.0f);

    setupCamera(camera, 0, 0, 0, 0, rh);
    buildScene();

    printf("  %d objects (%d grass, %d plants, %d posts)\n",
        g_item_count, g_blade_count, g_plant_count, POSTS);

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
