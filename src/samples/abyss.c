/**
 * ABYSS : a drift through a bloom of bioluminescent jellyfish.
 *
 * Everything here is a procedural grid : there is not a single mesh or texture
 * in the scene, only eval functions the renderer dices into micropolygons and
 * a shader stage that colors them.
 *
 * - the BELLS are pulsing surfaces of revolution. The swim cycle is baked into
 *   the eval itself (the bell contracts tall-and-narrow then relaxes
 *   wide-and-flat, with the contraction travelling from the apex down to a
 *   scalloped rim), so the animation IS the geometry : the renderer re-dices
 *   the pulsing surface every frame and the micropolygons follow it exactly.
 *   Shading is a fresnel term against the finite-difference normal, which is
 *   what makes them read as translucent : see-through where the surface faces
 *   you, dense and glowing where it turns away.
 * - the TENTACLES are long thin ribbons, one grid each, undulating with a
 *   per-tentacle phase and a pulse of light running down their length. They
 *   are the anisotropic dicing case : the adaptive rate gives them many cells
 *   along their length and very few across their width, for free.
 * - MARINE SNOW and PLANKTON are point clouds; the drift and the per-point
 *   twinkle live in the eval and the shader, no particle system, no state.
 * - the abyss itself is a backdrop sphere the camera sits inside, with the
 *   light falling off downward, plus a heavy blue depth fog.
 *
 * Keys : SPACE pause the drift, W cycle the bell render mode (the dicing is
 *        worth a look), T tentacles, F fog, D depth preview, ESC quit.
 */
#include <sys/stat.h>
#include <signal.h>
#include <string.h>
#include <time.h>
#if defined(__x86_64__) || defined(__i386__)
#include <x86intrin.h>
#endif

#include "glfw/fbg_glfw.h"
#include "utils.h"

#include "ry.h"

int show_depth_buffer = 0;

struct _fbg *fbg = NULL;
struct _fbg_glfw_context *glfw_context = NULL;

// stuff that must change on window resize
struct _fbg_img *depthbuffer_image = NULL;
mfloat_t *restrict main_depthbuffer = NULL;
struct _fbg_img *renderbuffer_image = NULL;

int keep_running = 1;
void int_handler(int dummy) {
    keep_running = 0;
}

// resources
struct _fbg_font *bbfont = NULL;
struct _fbg_img *bb_font_img = NULL;

struct ryRendererStats stats;

// ---- scene tuning ----
#define JELLY_COUNT 9
#define TENTACLES 5
#define BELL_RATE 7.0f    // adaptive micropolygon target for the bells
#define RIBBON_RATE 5.0f  // and for the tentacle ribbons
#define DRIFT_TOP 2.4f    // the jellies rise, and wrap back under at the top
#define DRIFT_BOTTOM -2.2f
#define FADE_SPAN 0.9f    // dissolve over this much of each end of the column,
                          // so the wrap happens while the jellyfish is invisible
#define SNOW_BOX 8.0f
#define KELP_COUNT 9
#define KELP_ROOT_Y -4.2f

// the water column: dense blue that swallows everything a few units out.
// the output is gamma encoded, so these linear values sit far darker than
// they read here
int fog_enabled = 1;
vec3 fog_color = { 0.0012f, 0.0055f, 0.0110f };
mfloat_t fog_start = 3.0f;
mfloat_t fog_end = 14.0f;

// The abyss has exactly one light in it, carried by the lantern jellyfish.
// Everything else in the scene is its own emission, so this is what gives the
// water depth : the snow lights up as the lantern drifts through it and the
// neighbouring bells catch a glint off it.
struct ryPointLight light;

// shared clock (the evals are pure functions of it)
mfloat_t g_now = 0;
int g_paused = 0;

enum { KIND_ABYSS = 0, KIND_BELL, KIND_TENTACLE, KIND_SNOW, KIND_PLANKTON, KIND_ROCK, KIND_KELP };

struct fx_data {
    void (*eval_geom)(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv);
    void *eval_user_data;
    mat4 model; // object -> world, refreshed each frame for world space shading

    int kind;
    vec3 tint;
    vec3 glow;         // the emissive color the fresnel / travelling pulse rides
    mfloat_t alpha;
    mfloat_t fade;     // 0..1 dissolve, kept apart from alpha so the T toggle
                       // and the drift fade do not overwrite each other
    mfloat_t emission; // multiplier on the bell's own glow; the lantern runs hot
    mfloat_t fog_scale; // stretches fog_end for this surface; the far wall sits
                        // beyond the range the bloom is tuned for
    mfloat_t phase;    // per jellyfish, so the bloom does not pulse in unison
    mfloat_t normal_eps;
};

struct fx_object {
    struct ryObject *obj;
    struct ryGrid *grid;
    struct ryShader *shader;
    struct fx_data *data;
    struct rySceneNode *node;
};

#define FX_MAX_OBJECTS 80

// one tentacle: where it hangs off the rim and how it moves
struct tentacle_conf {
    mfloat_t angle;   // around the bell
    mfloat_t rim;     // radius it attaches at
    mfloat_t length;
    mfloat_t width;
    mfloat_t phase;
    mfloat_t speed;
};

// one kelp blade: where it is rooted and how it twists as it rises
struct kelp_conf {
    vec3 root;
    vec3 world_root;   // refreshed each frame; the view direction across one
                       // blade barely varies, so this stands in for a per vertex
                       // world position and keeps the shader free of eval calls
    mfloat_t height;
    mfloat_t width;
    mfloat_t phase;
    mfloat_t twist;    // radians of twist over the full height
    mfloat_t lean;
};

struct jellyfish {
    struct rySceneNode *node;
    struct fx_object *bell;
    struct fx_object *tentacle[TENTACLES];
    struct tentacle_conf tent[TENTACLES];

    vec3 home;         // x / z station, y is the drift
    mfloat_t y;
    mfloat_t rise;     // how fast it swims up
    mfloat_t phase;    // swim cycle offset
    mfloat_t scale;
    mfloat_t spin;
    mfloat_t lobes;    // rim scallops
};

struct _fragment_user_data {
    struct ryRenderer *renderer;
    struct ryCamera *camera;
    struct rySceneNode *scene;

    struct fx_object items[FX_MAX_OBJECTS];
    int item_count;

    struct jellyfish jelly[JELLY_COUNT];
    int lantern;             // index of the jellyfish carrying the light
    struct fx_object *halo;  // the motes swirling in its pool

    struct kelp_conf kelp[KELP_COUNT];

    double last_time;
    mfloat_t drift;

    struct _fbg *fbg;

    mint_t frame;
};

void updateDepthBufferPreview(struct _fbg *fbg) {
    if (depthbuffer_image) {
        fbg_freeImage(depthbuffer_image);
    }

    if (renderbuffer_image) {
        fbg_freeImage(renderbuffer_image);
    }

    if (main_depthbuffer) {
        free(main_depthbuffer);
    }

    depthbuffer_image = fbg_createImage(fbg, fbg->width, fbg->height);
    renderbuffer_image = fbg_createImage(fbg, fbg->width, fbg->height);
    main_depthbuffer = calloc(1, fbg->width * fbg->height * sizeof(mfloat_t));
}

void loadResources(struct _fbg *fbg) {
    bb_font_img = fbg_loadPNG(fbg, "32px_roboto_mono_bitmap_font.png");
    bbfont = fbg_createFont(fbg, bb_font_img, 24, 24, 33);
    fbg_textFont(fbg, bbfont);
}

void freeResources() {
    fbg_freeFont(bbfont);
    fbg_freeImage(bb_font_img);
}

// stable pseudo-random per grid point
mfloat_t hashUV(mfloat_t u, mfloat_t v, mfloat_t seed) {
    mfloat_t s = sin(u * 127.1 + v * 311.7 + seed) * 43758.5453;
    return s - floor(s);
}

mfloat_t fract(mfloat_t x) {
    return x - floor(x);
}

mfloat_t clamp01(mfloat_t x) {
    return x < 0 ? 0 : (x > 1 ? 1 : x);
}

// ---- the abyss backdrop ----
// a sphere the camera sits inside; the shading is a pure function of v so the
// light falls off downward into the dark
void abyssEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    ry_spherePoint(p, nu, nv);
}

// ---- the far wall ----
// A rock face standing off one side of the column, almost entirely swallowed by
// the fog. It is there for the camera more than for itself : orbiting a radially
// symmetric bloom in an empty void reads as barely any motion at all, and a
// landmark that swings through frame is what makes the drift legible. Curved so
// it reads as a canyon wall rather than a slab, and procedural like everything
// else here, no heightmap.
mfloat_t wallRidges(mfloat_t a, mfloat_t y) {
    mfloat_t d = 0;
    d += sin(a * 2.7f + y * 1.1f) * 0.055f;
    d += sin(a * 6.3f - y * 2.3f) * 0.026f;
    d += sin(a * 13.1f + y * 5.7f) * 0.011f;
    d += sin(a * 27.0f - y * 11.3f) * 0.005f;
    return d;
}

void wallEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    const mfloat_t a = (nu - 0.5f) * 1.6f; // ~92 degrees of sweep, concave inward
    const mfloat_t y = nv * 2 - 1;

    const mfloat_t r = 1.0f + wallRidges(a * 3.0f, y * 3.0f);

    p[0] = sin(a) * r;
    p[1] = y;
    p[2] = -cos(a) * r;
    p[3] = 1;
}

// ---- kelp ----
// Long twisting blades rising out of the dark below the frame. Another
// anisotropic dicing case like the tentacles, but the interesting part is the
// shading : a blade's twist angle is known analytically from the eval, so its
// normal is (-sin a, 0, cos a) for free and how edge on it is costs nothing.
// The bells pay three eval_geom calls per vertex for the same information.
mfloat_t kelpTwist(const struct kelp_conf *c, mfloat_t l) {
    return c->phase + l * c->twist + sin(g_now * 0.45f + c->phase + l * 2.0f) * 0.55f;
}

void kelpEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    const struct kelp_conf *c = (const struct kelp_conf *)user_data;

    const mfloat_t l = nu; // 0 at the holdfast, 1 at the tip
    const mfloat_t t = g_now * 0.33f + c->phase;

    // the whole stipe sways, and the higher up the more it travels
    const mfloat_t sway = sin(t + l * 2.2f) * 0.50f * l * l;
    const mfloat_t swayb = cos(t * 0.8f + l * 1.7f) * 0.34f * l * l;

    // a narrow stipe at the base opening into a blade and tapering at the tip,
    // with a ruffled edge. The width is geometry, never alpha : a soft edge that
    // vanishes at v = 0 and v = 1 disappears entirely the moment the dicer gives
    // a thin surface one cell across, which is exactly what it does here.
    mfloat_t w = c->width * sin(pow(l, 0.62f) * (mfloat_t)M_PI);
    w *= 0.74f + 0.26f * sin(l * 21.0f + c->phase);
    w += 0.010f;

    const mfloat_t a = kelpTwist(c, l);

    p[0] = c->root[0] + sway + c->lean * l + (nv - 0.5f) * w * cos(a);
    p[1] = c->root[1] + l * c->height;
    p[2] = c->root[2] + swayb + (nv - 0.5f) * w * sin(a);
    p[3] = 1;
}

// ---- the bell ----
// A surface of revolution whose profile is the swim cycle. u goes around, v
// runs from the apex (0) to the rim (1). The contraction travels down the bell
// as a ripple, so the whole animation is in the geometry the renderer dices.
void bellPoint(mfloat_t *p, mfloat_t nu, mfloat_t nv, mfloat_t phase, mfloat_t lobes) {
    const mfloat_t a = nu * (mfloat_t)M_PI * 2;
    const mfloat_t t = g_now * 1.15f + phase;

    // -1 relaxed (wide and flat) .. +1 contracted (narrow and tall)
    const mfloat_t pulse = sin(t);
    const mfloat_t squash = 1.0f + pulse * 0.20f;
    const mfloat_t spread = 1.0f - pulse * 0.16f;

    // profile: a dome, the exponent keeps the apex round and the rim flared
    const mfloat_t s = pow(nv, 0.82f);
    mfloat_t radius = sin(s * (mfloat_t)M_PI * 0.5f);
    mfloat_t height = cos(s * (mfloat_t)M_PI * 0.5f);

    // the contraction runs apex -> rim rather than happening all at once
    radius += sin(s * 5.2f - t * 2.0f) * 0.055f * s;

    // scalloped rim, deepening toward the edge
    radius *= 1.0f + cos(a * lobes) * 0.075f * s * s;

    // and the very edge curls back up, the way a bell does mid stroke
    height += pow(nv, 7.0f) * (0.10f + pulse * 0.05f);

    // a little taller than it is wide, so the silhouette reads as a bell rather
    // than a saucer when the camera sits near the rim plane
    p[0] = cos(a) * radius * spread;
    p[1] = height * squash * 1.05f;
    p[2] = sin(a) * radius * spread;
    p[3] = 1;
}

void bellEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    const struct jellyfish *j = (const struct jellyfish *)user_data;
    bellPoint(p, nu, nv, j->phase, j->lobes);
}

// ---- the tentacles ----
// long thin ribbons: u runs the length, v is the (narrow) width. This is the
// anisotropic dicing case, the adaptive rate gives it length cells and almost
// no width cells on its own.
void tentacleEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    const struct tentacle_conf *c = (const struct tentacle_conf *)user_data;
    const mfloat_t t = g_now * c->speed + c->phase;

    const mfloat_t l = nu;         // 0 at the bell, 1 at the free tip
    const mfloat_t l2 = l * l;     // the sway grows toward the tip

    // undulation, two frequencies so it never looks like a sine; strong enough
    // that the ribbon curls rather than hanging as a straight reed
    const mfloat_t sway = sin(l * 4.3f - t * 2.0f) * 0.34f * l2;
    const mfloat_t swayb = cos(l * 2.6f - t * 1.35f) * 0.24f * l2;

    // taper from a wide base to a thread
    const mfloat_t w = (1.0f - l) * c->width + 0.003f;

    const mfloat_t ca = cos(c->angle), sa = sin(c->angle);

    // the ribbon hangs from the rim and trails, splaying outward as it falls
    const mfloat_t r = c->rim + l * 0.30f + sway * 0.5f;

    p[0] = ca * r + swayb;
    p[1] = -l * c->length + sin(l * 3.1f - t * 1.7f) * 0.06f * l2;
    p[2] = sa * r + sway * 0.35f;
    p[3] = 1;

    // the width, across the radial direction so the ribbon faces outward
    p[0] += (nv - 0.5f) * w * -sa;
    p[2] += (nv - 0.5f) * w * ca;
}

// ---- drifting matter ----
// marine snow: slow fall, wrapping through the box
void snowEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    const mfloat_t h1 = hashUV(nu, nv, 1.7f);
    const mfloat_t h2 = hashUV(nu, nv, 3.3f);
    const mfloat_t h3 = hashUV(nu, nv, 5.9f);

    const mfloat_t fall = fract(h3 + g_now * 0.011f * (0.6f + h1));

    p[0] = (h1 - 0.5f) * SNOW_BOX + sin(g_now * 0.3f + h2 * 6.28f) * 0.10f;
    p[1] = (0.5f - fall) * SNOW_BOX;
    p[2] = (h2 - 0.5f) * SNOW_BOX + cos(g_now * 0.26f + h1 * 6.28f) * 0.10f;
    p[3] = 1;
}

// motes caught in the lantern's pool. Parented to the lantern so they travel
// with it; a shell rather than a box so the halo reads round. The global snow is
// far too sparse to show a falloff on its own (2000 motes over the whole column),
// this is what actually draws the light.
void haloEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    const mfloat_t h1 = hashUV(nu, nv, 41.3f);
    const mfloat_t h2 = hashUV(nu, nv, 53.9f);
    const mfloat_t h3 = hashUV(nu, nv, 67.1f);

    const mfloat_t t = g_now * 0.22f;

    const mfloat_t r = 0.55f + h1 * h1 * 2.6f; // biased inward, denser near the light
    const mfloat_t a = h2 * 6.2831853f + t * (0.25f + h1 * 0.35f);
    const mfloat_t e = (h3 - 0.5f) * (mfloat_t)M_PI;

    p[0] = cos(e) * cos(a) * r;
    p[1] = sin(e) * r + sin(t * 1.7f + h1 * 6.2831853f) * 0.18f;
    p[2] = cos(e) * sin(a) * r;
    p[3] = 1;
}

// plankton: hangs in the water and blooms in place
void planktonEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    const mfloat_t h1 = hashUV(nu, nv, 11.3f);
    const mfloat_t h2 = hashUV(nu, nv, 17.1f);
    const mfloat_t h3 = hashUV(nu, nv, 23.7f);

    const mfloat_t t = g_now * 0.15f;

    p[0] = (h1 - 0.5f) * SNOW_BOX * 0.8f + sin(t + h3 * 6.28f) * 0.22f;
    p[1] = (h2 - 0.5f) * SNOW_BOX * 0.7f + cos(t * 0.8f + h1 * 6.28f) * 0.18f;
    p[2] = (h3 - 0.5f) * SNOW_BOX * 0.8f + sin(t * 1.2f + h2 * 6.28f) * 0.22f;
    p[3] = 1;
}

// ---- the lantern ----
// Attenuated contribution of the one light in the scene at a world point. Pass
// a normal for a surface (lambert + blinn specular), or NULL for a point cloud,
// where there is no meaningful orientation and the falloff is all there is.
void applyLantern(mfloat_t *base, mfloat_t *wp, mfloat_t *normal, struct ryCamera *camera,
    mfloat_t diffuse_mul, mfloat_t spec_mul) {
    vec3 lightDir;
    glm_vec3_sub(light.position, wp, lightDir);

    // the softening term keeps the lantern from blowing out whatever it touches
    const mfloat_t att = light.power / (glm_vec3_norm2(lightDir) + 0.9f);
    glm_vec3_normalize(lightDir);

    mfloat_t lambertian = 1;
    mfloat_t specular = 0;

    if (normal) {
        // wrapped diffuse: a translucent body picks up light from past its
        // terminator, which is most of what makes one read as thin
        lambertian = (glm_vec3_dot(lightDir, normal) + 0.4f) / 1.4f;
        lambertian = clamp01(lambertian);

        if (lambertian > 0 && spec_mul > 0) {
            vec3 viewDir;
            glm_vec3_sub(camera->position, wp, viewDir);
            glm_vec3_normalize(viewDir);

            vec3 halfDir;
            glm_vec3_add(lightDir, viewDir, halfDir);
            glm_vec3_normalize(halfDir);

            specular = pow(MFMAX(glm_vec3_dot(halfDir, normal), 0), light.shininess);
        }
    }

    const mfloat_t d = att * lambertian * diffuse_mul;
    const mfloat_t s = att * specular * spec_mul;

    base[0] += light.color[0] * (base[0] * d + s);
    base[1] += light.color[1] * (base[1] * d + s);
    base[2] += light.color[2] * (base[2] * d + s);
}

// ---- the shader stage ----
void abyssShader(mfloat_t *rgba_result, struct ryShader *shader, struct ryCamera *camera, struct ryShaderParams *params) {
    struct fx_data *data = (struct fx_data *)shader->user_data;

    const mfloat_t u = params->uv[0], v = params->uv[1];

    vec3 base = { data->tint[0], data->tint[1], data->tint[2] };
    mfloat_t alpha = data->alpha;

    if (data->kind == KIND_ABYSS) {
        // light filtering down from a surface far above; v = 1 is up. Almost
        // nothing survives to the bottom of the frame, which is what makes the
        // bioluminescence the only real light in the scene
        const mfloat_t k = clamp01(v);
        const mfloat_t lit = pow(k, 4.5f);

        base[0] = 0.0006f + lit * 0.0090f;
        base[1] = 0.0028f + lit * 0.0300f;
        base[2] = 0.0060f + lit * 0.0420f;

        // faint shafts, and a slow swell so the water is never quite still
        const mfloat_t shaft = 0.5f + 0.5f * sin(u * (mfloat_t)M_PI * 2 * 7 + sin(v * 5.0f + g_now * 0.12f) * 1.4f);
        const mfloat_t s = pow(k, 7.0f) * shaft * 0.012f;
        base[0] += s * 0.5f; base[1] += s; base[2] += s;

        alpha = 1;
    } else if (data->kind == KIND_BELL) {
        // the bell body: a violet core at the apex bleeding to cyan at the rim,
        // with the swim cycle brightening the whole thing as it contracts
        const mfloat_t t = g_now * 1.15f + data->phase;
        const mfloat_t pulse = 0.5f + 0.5f * sin(t);

        const mfloat_t rim = pow(v, 1.6f);
        base[0] = data->tint[0] * (1.0f - rim) + data->glow[0] * rim;
        base[1] = data->tint[1] * (1.0f - rim) + data->glow[1] * rim;
        base[2] = data->tint[2] * (1.0f - rim) + data->glow[2] * rim;

        // radial canals running down the bell
        const mfloat_t canal = pow(fabs(cos(u * (mfloat_t)M_PI * 8)), 6.0f) * v * 0.85f;
        base[0] += canal * 0.30f;
        base[1] += canal * 0.55f;
        base[2] += canal * 0.60f;

        // the contraction wave, lighting the bell from the inside
        const mfloat_t wave = clamp01(sin(v * 5.2f - t * 2.0f)) * 0.35f;
        base[0] += wave * 0.10f;
        base[1] += wave * 0.22f;
        base[2] += wave * 0.30f;

        // fresnel: this is what sells the translucency. The finite difference
        // normal of the very eval the grid diced, against the view direction.
        vec4 p0, pu, pv4;
        const mfloat_t eps = data->normal_eps;
        data->eval_geom(data->eval_user_data, p0, u, v);
        data->eval_geom(data->eval_user_data, pu, u + eps, v);
        data->eval_geom(data->eval_user_data, pv4, u, v + eps);

        vec4 wp;
        glm_mat4_mulv(data->model, p0, wp);

        vec3 tu, tv, normal;
        glm_vec3_sub(pu, p0, tu);
        glm_vec3_sub(pv4, p0, tv);
        glm_vec3_cross(tu, tv, normal);
        glm_mat4_mulv3(data->model, normal, 0, normal);

        mfloat_t facing = 0, inside = 1;
        if (glm_vec3_norm2(normal) > 1e-12f) {
            glm_vec3_normalize(normal);

            vec3 toView;
            glm_vec3_sub(camera->position, wp, toView);
            glm_vec3_normalize(toView);

            const mfloat_t d = glm_vec3_dot(normal, toView);
            facing = fabs(d);
            // the tangent cross points outward, so d > 0 is the outer surface;
            // the bell is hollow and looking up into it is dimmer, otherwise the
            // underside reads as a solid bucket
            inside = d > 0 ? 1.0f : 0.38f;
        }

        const mfloat_t fresnel = pow(1.0f - facing, 2.6f);

        // dense and bright at the silhouette, glassy where it faces you; the
        // floor terms keep the dome itself present instead of collapsing the
        // whole bell to a rim outline
        const mfloat_t e = (0.42f + fresnel * 1.5f) * (0.70f + pulse * 0.50f) * inside * data->emission;
        base[0] *= e; base[1] *= e; base[2] *= e;

        // and the lantern on top of that: a wet glint where it reflects, plus a
        // little wrapped diffuse so a bell passing near it is visibly lit by it
        if (glm_vec3_norm2(normal) > 1e-12f) {
            applyLantern(base, wp, normal, camera, 0.9f, 2.2f);
        }

        alpha = data->alpha * (0.28f + fresnel * 0.80f) * (0.55f + inside * 0.45f);
        alpha = alpha > 1 ? 1 : alpha;
    } else if (data->kind == KIND_ROCK) {
        // a fairly bright grey that the fog then crushes almost to nothing; that
        // is how aerial perspective actually works, and a rock painted dark to
        // begin with would simply vanish into the fog color instead of looming
        const mfloat_t a = (u - 0.5f) * 2.6f, y = v * 2 - 1;
        const mfloat_t ridge = wallRidges(a * 3.0f, y * 3.0f);

        // strata banding plus grain, both riding the displacement
        const mfloat_t strata = 0.86f + 0.14f * sin(y * 21.0f + ridge * 9.0f);
        const mfloat_t grain = 0.92f + 0.16f * hashUV(u * 37.0f, v * 29.0f, 7.3f);

        // the ridges catch what little light falls from above
        const mfloat_t k = clamp01(0.55f + ridge * 3.2f) * (0.45f + 0.55f * clamp01(v + 0.25f));

        mfloat_t m = (0.030f + 0.105f * k) * strata * grain;

        // A finite slab has four hard cut edges, and a cut edge is what makes it
        // read as a floating sheet instead of rock receding into water. Fade the
        // albedo to the fog color at its own boundaries: the fog is what the
        // background already is, so the edge simply stops existing.
        const mfloat_t du = u < 0.5f ? u : 1 - u;
        const mfloat_t dv = v < 0.5f ? v : 1 - v;
        const mfloat_t eu = clamp01(du / 0.26f), ev = clamp01(dv / 0.20f);
        const mfloat_t edge = (eu * eu * (3 - 2 * eu)) * (ev * ev * (3 - 2 * ev));

        m *= edge;

        base[0] = m * 0.92f + fog_color[0] * (1 - edge);
        base[1] = m * 0.97f + fog_color[1] * (1 - edge);
        base[2] = m * 1.00f + fog_color[2] * (1 - edge);

        // No lantern term here on purpose : the wall sits ~20 units off, where the
        // inverse square falloff puts the attenuation near 0.015, so lighting it
        // would scale the rock by about 1.02 and nothing could see it. Measured,
        // dropping it changed the frame time by nothing -- this surface is fill
        // bound, not shader bound, because it covers so much of the screen.
        alpha = 1;
    } else if (data->kind == KIND_KELP) {
        const struct kelp_conf *c = (const struct kelp_conf *)data->eval_user_data;

        // dark olive, greener toward the growing tip
        // very dark: there is essentially no light down here, so a blade close to
        // the lens reads as a silhouette rather than as a lit olive slab. The
        // midrib keeps it from being a flat cutout.
        const mfloat_t vein = 0.62f + 0.55f * fabs(v * 2 - 1);

        base[0] = (0.0210f + u * 0.0170f) * vein;
        base[1] = (0.0360f + u * 0.0330f) * vein;
        base[2] = (0.0210f + u * 0.0170f) * vein;

        // the blade's normal falls straight out of the twist angle : the width
        // runs along (cos a, 0, sin a), the length is near vertical, so the
        // normal is (-sin a, 0, cos a). No finite differences, no eval calls.
        const mfloat_t a = kelpTwist(c, u);

        vec3 normal = { -sin(a), 0, cos(a) };
        vec3 toView;
        glm_vec3_sub(camera->position, (mfloat_t *)c->world_root, toView);
        glm_vec3_normalize(toView);

        const mfloat_t facing = fabs(glm_vec3_dot(normal, toView));

        // face on it catches what light there is, edge on it nearly vanishes,
        // so a stand of kelp shimmers as the blades turn through the sway
        const mfloat_t sheen = 0.34f + 0.66f * pow(facing, 1.4f);

        // and light falls from above, so the tips are brighter than the stipes
        const mfloat_t depth = clamp01((c->root[1] + u * c->height + 4.5f) / 7.5f);

        const mfloat_t m = sheen * (0.35f + 0.65f * depth);
        base[0] *= m; base[1] *= m; base[2] *= m;

        // note the near zero specular: that term adds light independent of the
        // base color, so with an albedo this dark it was the entire brightness of
        // a blade near the lantern, and darkening the albedo did nothing to it
        applyLantern(base, (mfloat_t *)c->world_root, normal, camera, 1.1f, 0.04f);

        alpha = 1;
    } else if (data->kind == KIND_TENTACLE) {
        // brightest where it leaves the bell, fading to nothing at the tip,
        // with a pulse of light travelling down the length
        const struct tentacle_conf *c = (const struct tentacle_conf *)data->eval_user_data;
        const mfloat_t t = g_now * c->speed + c->phase;

        const mfloat_t taper = pow(1.0f - u, 1.5f);
        const mfloat_t travel = clamp01(sin(u * 6.0f - t * 2.2f));
        const mfloat_t bead = pow(travel, 8.0f);

        const mfloat_t e = taper * 0.60f + bead * 1.35f * (0.35f + taper);

        base[0] = data->glow[0] * e;
        base[1] = data->glow[1] * e;
        base[2] = data->glow[2] * e;

        // soften the ribbon edges so it reads as a filament, not a strip. Note
        // the 0.55 floor: a ribbon this thin dices to one or two cells across,
        // FLAT shading samples the cell corner, and a bare sin(v * PI) is zero
        // at both v = 0 and v = 1 -- the whole tentacle would come out at alpha 0
        const mfloat_t edge = 0.55f + 0.45f * sin(v * (mfloat_t)M_PI);
        alpha = data->alpha * edge * (0.25f + taper);
    } else if (data->kind == KIND_SNOW) {
        // marine snow: dim, cold, slightly varied per mote
        const mfloat_t h = hashUV(u, v, 2.4f);
        const mfloat_t tw = 0.55f + 0.45f * sin(g_now * 0.9f + h * 6.28f);

        base[0] = 0.030f + h * 0.020f;
        base[1] = 0.055f + h * 0.030f;
        base[2] = 0.075f + h * 0.040f;

        // snow drifting near the lantern catches it; this is what reads as the
        // water having a volume rather than being empty black
        vec4 p0;
        data->eval_geom(data->eval_user_data, p0, u, v);

        vec4 wp;
        glm_mat4_mulv(data->model, p0, wp);

        applyLantern(base, wp, NULL, camera, 1.0f, 0);

        alpha = data->alpha * (0.15f + 0.85f * tw);
    } else if (data->kind == KIND_PLANKTON) {
        // blooms: mostly dark, occasionally a bright bioluminescent flash
        const mfloat_t h = hashUV(u, v, 31.7f);
        const mfloat_t phase = fract(h + g_now * 0.13f);
        const mfloat_t flash = pow(clamp01(sin(phase * (mfloat_t)M_PI)), 3.0f);

        // a couple of species, cyan and a rarer warm one
        if (h > 0.86f) {
            base[0] = 1.0f; base[1] = 0.62f; base[2] = 0.30f;
        } else {
            base[0] = 0.35f; base[1] = 0.95f; base[2] = 0.90f;
        }

        alpha = data->alpha * flash;
    }

    // the drift dissolve, so a jellyfish wrapping from the top of the column
    // back under does not pop in and out of an otherwise continuous scene
    alpha *= data->fade;

    // premultiplied alpha
    rgba_result[0] = base[0] * alpha;
    rgba_result[1] = base[1] * alpha;
    rgba_result[2] = base[2] * alpha;
    rgba_result[3] = alpha;

    // depth fog; the backdrop is the fog, and additive surfaces fade to nothing
    // rather than to the fog color
    if (fog_enabled && data->kind != KIND_ABYSS) {
        const mfloat_t fend = fog_start + (fog_end - fog_start) * data->fog_scale;
        mfloat_t f = (ry_cameraEyeDistance(camera, params->position[2]) - fog_start) / (fend - fog_start);
        f = clamp01(f);

        const int additive = shader->blend == ADDITIVE;
        rgba_result[0] += ((additive ? 0 : fog_color[0] * alpha) - rgba_result[0]) * f;
        rgba_result[1] += ((additive ? 0 : fog_color[1] * alpha) - rgba_result[1]) * f;
        rgba_result[2] += ((additive ? 0 : fog_color[2] * alpha) - rgba_result[2]) * f;
    }
}

// build a grid object + shader + shading data and attach it to a scene node
struct fx_object *addGridObject(struct _fragment_user_data *fud, struct rySceneNode *node,
    void (*eval)(void *, mfloat_t *, mfloat_t, mfloat_t), void *eval_ud,
    mfloat_t step_u, mfloat_t step_v, mfloat_t shading_rate, mint_t max_dice,
    int kind, enum RenderMode mode, enum BlendMode blend, int transparent, mfloat_t alpha,
    mfloat_t *pos, mfloat_t *scale, mfloat_t *rot) {
    struct fx_object *it = &fud->items[fud->item_count++];

    it->node = node;

    it->grid = ry_newGrid(step_u, step_v, RY_GRID_DYNAMIC);
    it->grid->eval_geom = eval;
    it->grid->user_data = eval_ud;
    it->grid->shading_rate = shading_rate;
    it->grid->max_dice = max_dice;

    it->data = (struct fx_data *)calloc(1, sizeof(struct fx_data));
    it->data->eval_geom = eval;
    it->data->eval_user_data = eval_ud;
    it->data->kind = kind;
    it->data->alpha = alpha;
    it->data->fade = 1;
    it->data->emission = 1;
    it->data->fog_scale = 1;
    it->data->normal_eps = 0.004;
    glm_vec3_copy((vec3){ 1, 1, 1 }, it->data->tint);
    glm_vec3_copy((vec3){ 1, 1, 1 }, it->data->glow);
    glm_mat4_identity(it->data->model);

    it->shader = ry_newShader(abyssShader);
    it->shader->mode = mode;
    it->shader->side = DOUBLE;
    it->shader->shading = FLAT;
    it->shader->blend = blend;
    it->shader->transparent = transparent;
    it->shader->depth_write = (transparent || blend != NORMAL) ? 0 : 1;
    it->shader->user_data = (void *)it->data;

    it->obj = ry_newObject(pos, scale, rot);
    it->obj->grid = it->grid;
    it->obj->shader = it->shader;

    ry_addSceneNodeObject(node, it->obj);

    return it;
}

// a jellyfish is a node holding one bell grid and TENTACLES ribbon grids
void buildJellyfish(struct _fragment_user_data *fud, int index) {
    struct jellyfish *j = &fud->jelly[index];

    const mfloat_t f = (mfloat_t)index / JELLY_COUNT;

    j->node = ry_newSceneNode();
    ry_addSceneNode(fud->scene, j->node);

    // scattered around the drift axis at different depths and sizes
    const mfloat_t a = f * 6.2831853f + 0.7f;
    const mfloat_t rad = 1.30f + hashUV(f, 0.5f, 3) * 2.30f;
    glm_vec3_copy((vec3){ cos(a) * rad, 0, sin(a) * rad - 0.6f }, j->home);

    j->y = DRIFT_BOTTOM + (DRIFT_TOP - DRIFT_BOTTOM) * hashUV(f, 1.5f, 9);
    j->rise = 0.085f + hashUV(f, 2.5f, 13) * 0.075f;
    j->phase = hashUV(f, 3.5f, 21) * 6.2831853f;
    j->scale = 0.36f + hashUV(f, 4.5f, 33) * 0.34f;
    j->spin = (hashUV(f, 5.5f, 41) - 0.5f) * 0.25f;
    j->lobes = 8 + (mfloat_t)(int)(hashUV(f, 6.5f, 47) * 5) * 2; // even, so the rim closes

    // the bell. Adaptive dicing: it is a smooth blob, it does not need 256.
    j->bell = addGridObject(fud, j->node, bellEval, j,
        1.0 / 26.0, 1.0 / 20.0, BELL_RATE, 96,
        KIND_BELL, FILL, NORMAL, 1, 0.85f,
        (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, (vec3){ 0, 0, 0 });
    // the bell is a smooth gradient surface diced at a few pixels; FLAT gives
    // every micropolygon one color and the dome visibly facets
    j->bell->shader->shading = SMOOTH;

    // two colorways through the bloom, violet-cored and green-cored
    if (hashUV(f, 7.5f, 53) > 0.55f) {
        glm_vec3_copy((vec3){ 0.55f, 0.16f, 0.72f }, j->bell->data->tint); // apex
        glm_vec3_copy((vec3){ 0.25f, 0.85f, 1.00f }, j->bell->data->glow); // rim
    } else {
        glm_vec3_copy((vec3){ 0.10f, 0.35f, 0.85f }, j->bell->data->tint);
        glm_vec3_copy((vec3){ 0.35f, 1.00f, 0.75f }, j->bell->data->glow);
    }
    j->bell->data->phase = j->phase;

    // the tentacles
    for (int i = 0; i < TENTACLES; i += 1) {
        struct tentacle_conf *c = &j->tent[i];
        const mfloat_t ti = (mfloat_t)i / TENTACLES;

        c->angle = ti * 6.2831853f + hashUV(ti, f, 59) * 0.35f;
        c->rim = 0.60f + hashUV(ti, f, 61) * 0.12f;
        c->length = 1.30f + hashUV(ti, f, 67) * 1.10f;
        c->width = 0.030f + hashUV(ti, f, 71) * 0.035f;
        c->phase = hashUV(ti, f, 73) * 6.2831853f;
        c->speed = 0.85f + hashUV(ti, f, 79) * 0.5f;

        // long and thin: the adaptive rate dices it that way on its own, which
        // is the whole point, but it lands on a single cell across the width.
        // divisor_v rounds that up to two so the cross section has somewhere to
        // be sampled.
        struct fx_object *t = addGridObject(fud, j->node, tentacleEval, c,
            1.0 / 40.0, 1.0 / 3.0, RIBBON_RATE, 128,
            KIND_TENTACLE, FILL, ADDITIVE, 1, 0.48f,
            (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, (vec3){ 0, 0, 0 });
        t->grid->divisor_v = 2;
        glm_vec3_copy(j->bell->data->glow, t->data->glow);
        j->tentacle[i] = t;
    }
}

void *fragmentStart(struct _fbg *fbg) {
    struct _fragment_user_data *fud = calloc(1, sizeof(struct _fragment_user_data));

    fud->fbg = fbg;

    enum RY_RENDERER_OPTIONS options = RY_ENABLE_RENDER_BUFFER | RY_ENABLE_DEPTH_BUFFER | RY_ENABLE_RASTERIZER_BUFFER;
    fud->renderer = ry_newRenderer(fbg->width, fbg->height, options);

    fud->camera = ry_newCamera(48, (mfloat_t)fbg->width / (mfloat_t)fbg->height, 0.01, 1000);
    glm_vec3_copy((vec3){ 0, 0, 4 }, fud->camera->position);
    glm_vec3_copy((vec3){ 0, 0, 0 }, fud->camera->target);
    glm_vec3_copy((vec3){ 0, 1, 0 }, fud->camera->up);
    ry_updCameraLookAt(fud->camera, fud->camera->position, fud->camera->target, fud->camera->up);

    fud->scene = ry_newSceneNode();

    // the lantern; warm against all the cold bioluminescence. Position and power
    // are driven each frame by the jellyfish carrying it. This lives with the
    // scene rather than with the window so anything that builds the scene gets a
    // lit one.
    glm_vec3_copy((vec3){ 0, 0, 0 }, light.position);
    glm_vec3_copy((vec3){ 1.0, 0.72, 0.42 }, light.color);
    glm_vec3_copy((vec3){ 0, 0, 0 }, light.ambientColor);
    glm_vec3_copy((vec3){ 1, 1, 1 }, light.diffuseColor);
    glm_vec3_copy((vec3){ 1, 1, 1 }, light.specularColor);
    light.diffusePower = 1;
    light.shininess = 48;
    light.power = 6.0;

    // the water column the camera sits inside; opaque, so the glow has
    // something to composite against and the A-buffer has a floor
    struct fx_object *backdrop = addGridObject(fud, fud->scene, abyssEval, NULL,
        1.0 / 64.0, 1.0 / 64.0, 0, 256,
        KIND_ABYSS, FILL, NORMAL, 0, 1,
        (vec3){ 0, 0, 0 }, (vec3){ 14, 14, 14 }, (vec3){ 0, 0, 0 });
    backdrop->shader->side = BACK;      // seen from the inside
    backdrop->shader->shading = SMOOTH; // FLAT would band the gradient into quads

    // the far wall, sitting deep enough that the fog keeps it a suggestion.
    // Opaque and coarsely diced on purpose: it never resolves detail through
    // that much fog, and the A-buffer is already carrying nine bells.
//    struct fx_object *wall = addGridObject(fud, fud->scene, wallEval, NULL,
//        1.0 / 56.0, 1.0 / 40.0, 0, 256,
//        KIND_ROCK, FILL, NORMAL, 0, 1,
//        (vec3){ 0, 0, 0 }, (vec3){ 12.0f, 7.0f, 12.0f }, (vec3){ 0, 0, 0 });
    // the tangent cross on this parametrization points inward, at the camera, so
    // the concave face we stand in front of is the FRONT one; DOUBLE keeps it
    // robust if the sweep is ever widened past a half turn
//    wall->shader->side = DOUBLE;
//    wall->shader->shading = SMOOTH; // FLAT bands a surface this coarsely diced
//    wall->data->fog_scale = 1.85f;  // it lives past where the bloom's fog ends

    for (int i = 0; i < JELLY_COUNT; i += 1) {
        buildJellyfish(fud, i);
    }

    // the biggest one carries the light; recolor it warm and run its emission
    // hot so the scene shows you where its own illumination is coming from
    fud->lantern = 0;
    for (int i = 1; i < JELLY_COUNT; i += 1) {
        if (fud->jelly[i].scale > fud->jelly[fud->lantern].scale) {
            fud->lantern = i;
        }
    }

    struct jellyfish *lj = &fud->jelly[fud->lantern];
    glm_vec3_copy((vec3){ 1.00f, 0.42f, 0.16f }, lj->bell->data->tint);
    glm_vec3_copy((vec3){ 1.00f, 0.80f, 0.45f }, lj->bell->data->glow);
    lj->bell->data->emission = 1.5f;
    for (int i = 0; i < TENTACLES; i += 1) {
        glm_vec3_copy(lj->bell->data->glow, lj->tentacle[i]->data->glow);
    }

    // shaded as snow: cold white motes that the warm lantern turns gold, which
    // is the falloff made visible
    fud->halo = addGridObject(fud, lj->node, haloEval, NULL,
        1.0 / 40.0, 1.0 / 40.0, 0, 256,
        KIND_SNOW, POINTS, ADDITIVE, 1, 0.55f,
        (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, (vec3){ 0, 0, 0 });

    // the kelp stand: rooted below the frame so the blades rise out of the dark
    // rather than starting nowhere, and ringed around outside the bloom so the
    // camera drifts among them
    for (int i = 0; i < KELP_COUNT; i += 1) {
        struct kelp_conf *c = &fud->kelp[i];
        const mfloat_t f = (mfloat_t)i / KELP_COUNT;

        const mfloat_t a = f * 6.2831853f + hashUV(f, 0.3f, 91) * 0.55f;
        const mfloat_t rad = 7.0f + hashUV(f, 1.3f, 97) * 5.0f;

        glm_vec3_copy((vec3){ cos(a) * rad, KELP_ROOT_Y, sin(a) * rad }, c->root);
        glm_vec3_copy(c->root, c->world_root);

        c->height = 5.0f + hashUV(f, 2.3f, 101) * 3.2f;
        c->width = 0.55f + hashUV(f, 3.3f, 103) * 0.45f;
        c->phase = hashUV(f, 4.3f, 107) * 6.2831853f;
        c->twist = 1.1f + hashUV(f, 5.3f, 109) * 2.2f;
        c->lean = (hashUV(f, 6.3f, 113) - 0.5f) * 1.5f;

        struct fx_object *k = addGridObject(fud, fud->scene, kelpEval, c,
            1.0 / 34.0, 1.0 / 5.0, RIBBON_RATE * 1.4f, 128,
            KIND_KELP, FILL, NORMAL, 0, 1,
            (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, (vec3){ 0, 0, 0 });
        k->shader->side = DOUBLE;      // a blade is seen from both faces
        k->shader->shading = SMOOTH;   // the sheen runs along the twist
        k->grid->divisor_v = 2;
    }

    // marine snow, then the plankton blooms on top
    addGridObject(fud, fud->scene, snowEval, NULL,
        1.0 / 46.0, 1.0 / 46.0, 0, 256,
        KIND_SNOW, POINTS, ADDITIVE, 1, 0.30f,
        (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, (vec3){ 0, 0, 0 });

    addGridObject(fud, fud->scene, planktonEval, NULL,
        1.0 / 22.0, 1.0 / 22.0, 0, 256,
        KIND_PLANKTON, POINTS, ADDITIVE, 1, 0.85f,
        (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, (vec3){ 0, 0, 0 });

    fud->last_time = 0;
    fud->frame = 0;
    fud->drift = 0;

    return fud;
}

// Rebuild every transform from the current clock. Kept apart from the timing in
// fragment() and driven only by g_now / fud->drift / jelly.y, so the same scene
// can be rendered at an arbitrary instant (an offline frame grab, a still).
void updateScene(struct _fragment_user_data *fud) {
    for (int i = 0; i < JELLY_COUNT; i += 1) {
        struct jellyfish *j = &fud->jelly[i];

        // dissolve into the gloom over the last stretch of the rise and back out
        // of it at the bottom, so the wrap happens at zero opacity
        const mfloat_t in = clamp01((j->y - DRIFT_BOTTOM) / FADE_SPAN);
        const mfloat_t out = clamp01((DRIFT_TOP - j->y) / FADE_SPAN);
        const mfloat_t k = in < out ? in : out;
        const mfloat_t fade = k * k * (3.0f - 2.0f * k); // smoothstep

        j->bell->data->fade = fade;
        for (int t = 0; t < TENTACLES; t += 1) {
            j->tentacle[t]->data->fade = fade;
        }

        // a lazy sway on the way up, and a slow spin
        const mfloat_t sx = sin(g_now * 0.23f + j->phase) * 0.16f;
        const mfloat_t sz = cos(g_now * 0.19f + j->phase * 1.7f) * 0.16f;

        glm_mat4_identity(j->node->transform);
        glm_translate(j->node->transform, (vec3){ j->home[0] + sx, j->y, j->home[2] + sz });
        glm_rotate_y(j->node->transform, g_now * j->spin + j->phase, j->node->transform);
        // it leans into the sway
        glm_rotate_z(j->node->transform, sin(g_now * 0.23f + j->phase) * 0.13f, j->node->transform);
        glm_scale(j->node->transform, (vec3){ j->scale, j->scale, j->scale });

        // the light rides inside the lantern's bell, and dims out with it so a
        // wrap does not swing the whole scene's lighting
        if (i == fud->lantern) {
            glm_vec3_copy((vec3){
                j->home[0] + sx,
                j->y + 0.45f * j->scale,
                j->home[2] + sz }, light.position);
            light.power = 6.0f * fade;
            fud->halo->data->fade = fade;
        }
    }

    // the blades sway in place, so their world root is fixed; refreshed here
    // anyway so the shader never has to know about the transform
    for (int i = 0; i < KELP_COUNT; i += 1) {
        struct kelp_conf *c = &fud->kelp[i];
        glm_vec3_copy((vec3){ c->root[0], c->root[1] + c->height * 0.5f, c->root[2] }, c->world_root);
    }

    // a slow drift around the bloom, held near the rim plane: that is the angle
    // where a bell shows its profile instead of its hollow underside
    const mfloat_t t = fud->drift * 0.075f;
    const mfloat_t cr = 7.8f + sin(fud->drift * 0.11f) * 1.2f;
    glm_vec3_copy((vec3){
        cos(t) * cr,
        0.75f + sin(fud->drift * 0.085f) * 0.45f,
        sin(t) * cr }, fud->camera->position);
    ry_updCameraLookAt(fud->camera, fud->camera->position,
        (vec3){ sin(fud->drift * 0.06f) * 0.30f, -0.45f + sin(fud->drift * 0.05f) * 0.18f, 0 },
        (vec3){ 0, 1, 0 });

    ry_updSceneNode(fud->scene);

    // object -> world for the shading stage (the fresnel is world space)
    for (int i = 0; i < fud->item_count; i += 1) {
        struct fx_object *it = &fud->items[i];
        glm_mat4_mul(it->node->world, it->obj->model, it->data->model);
    }
}

void fragment(struct _fbg *fbg, void *user_data) {
    struct _fragment_user_data *fud = (struct _fragment_user_data *)user_data;

    // frame rate independent
    double now = glfwGetTime();
    mfloat_t dt = fud->last_time > 0 ? (mfloat_t)(now - fud->last_time) : 0.016f;
    dt = dt > 0.1f ? 0.1f : dt;
    fud->last_time = now;

    if (!g_paused) {
        g_now += dt;
        fud->drift += dt;

        // the bloom rises; each jellyfish wraps back under when it tops out
        for (int i = 0; i < JELLY_COUNT; i += 1) {
            struct jellyfish *j = &fud->jelly[i];

            j->y += j->rise * dt;
            if (j->y > DRIFT_TOP) {
                j->y = DRIFT_BOTTOM;
            }
        }
    }

    updateScene(fud);

    ry_clrRendererStats(fud->renderer);

    ry_clrRendererDepthBuffer(fud->renderer);
    ry_clrRendererRenderBuffer(fud->renderer);
    ry_clrRendererAlphaBuffer(fud->renderer);

    ry_render(fud->renderer, fud->camera, fud->scene);

    fud->frame += 1;
}

void fragmentStop(struct _fbg *fbg, void *user_data) {
    struct _fragment_user_data *fud = (struct _fragment_user_data *)user_data;

    for (int i = 0; i < fud->item_count; i += 1) {
        struct fx_object *it = &fud->items[i];
        ry_delGrid(it->grid);
        ry_delShader(it->shader);
        free(it->data);
        ry_delObject(it->obj);
    }

    ry_delRenderer(fud->renderer);
    ry_delSceneNode(fud->scene);
    ry_delCamera(fud->camera);

    free(fud);
}

void onWindowResize(struct _fbg *fbg, unsigned int new_width, unsigned new_height) {
    updateDepthBufferPreview(fbg);

    int i = 0;
    for (i = 0; i < fbg->parallel_tasks; i += 1) {
        struct _fragment_user_data *user_data = (struct _fragment_user_data *)fbg->fragments[i]->user_data;
        if (user_data) {
            if (user_data->renderer) {
                ry_updRendererBuffer(user_data->renderer, new_width, new_height);
            }
            if (user_data->camera) {
                ry_updCameraAspect(user_data->camera, new_width, new_height);
            }
        }
    }
}

void copyDepthBuffer(struct _fbg *fbg, const mfloat_t *input_depth_buffer, const mfloat_t *output_depth_buffer, unsigned char *output_buffer) {
    int di = 0;
    for (int j = 0; j < fbg->size; j += fbg->components) {
        mfloat_t depth = input_depth_buffer[di];

        if (depth > output_depth_buffer[di]) {
            unsigned char c = (unsigned char)(clamp01(depth) * 255);
            output_buffer[j+0] = c;
            output_buffer[j+1] = c;
            output_buffer[j+2] = c;
        }

        di += 1;
    }
}

void fragmentMix(struct _fbg *fbg, unsigned char *buffer, int task_id) {
    const int fragment_index = task_id - 1;

    const struct _fragment_user_data *const fud = (struct _fragment_user_data *)fbg->fragments[fragment_index]->user_data;

    unsigned char *restrict output_buffer = renderbuffer_image->data;
    unsigned char *restrict input_buffer = fud->renderer->renderbuffer;
    mfloat_t *restrict input_depth_buffer = fud->renderer->depthbuffer;
    mfloat_t *restrict output_depth_buffer = main_depthbuffer;

    if (show_depth_buffer) {
        copyDepthBuffer(fbg, input_depth_buffer, output_depth_buffer, depthbuffer_image->data);
    }

    int di = 0;
    for (int j = 0; j < fbg->size; j += fbg->components) {
        mfloat_t depth = input_depth_buffer[di];

        if (depth > output_depth_buffer[di]) {
            output_buffer[j+0] = input_buffer[j+0];
            output_buffer[j+1] = input_buffer[j+1];
            output_buffer[j+2] = input_buffer[j+2];
#if RY_BPP == 4
            output_buffer[j+3] = input_buffer[j+3];
#endif
            output_depth_buffer[di] = depth;
        }

        di += 1;
    }

    stats.tri_count += fud->renderer->stats->tri_count;
    stats.cull_count += fud->renderer->stats->cull_count;
    stats.clip_count += fud->renderer->stats->clip_count;
    stats.skip_count += fud->renderer->stats->skip_count;
}

int main(int argc, char* argv[]) {
    signal(SIGINT, int_handler);

    fbg = fbg_glfwSetup(1024, 640, RY_BPP, "ABYSS", 0, 0, 1);
    if (fbg == NULL) {
        return 0;
    }

    glfw_context = fbg->user_context;

    loadResources(fbg);

    fbg_createFragment(fbg, fragmentStart, fragment, fragmentStop, 1);

    fbg_setResizeCallback(fbg, onWindowResize);
    onWindowResize(fbg, fbg->width, fbg->height);

    int d_was = 0, w_was = 0, f_was = 0, space_was = 0, t_was = 0;
    int tentacles_on = 1;

    do {
        if (glfwGetKey(glfw_context->window, GLFW_KEY_ESCAPE) == GLFW_PRESS) {
            break;
        }

        struct _fragment_user_data *fud0 = (struct _fragment_user_data *)fbg->fragments[0]->user_data;

        int space = glfwGetKey(glfw_context->window, GLFW_KEY_SPACE) == GLFW_PRESS;
        if (space && !space_was) {
            g_paused = !g_paused;
        }
        space_was = space;

        int d_key = glfwGetKey(glfw_context->window, GLFW_KEY_D) == GLFW_PRESS;
        if (d_key && !d_was) {
            show_depth_buffer = !show_depth_buffer;
        }
        d_was = d_key;

        int f_key = glfwGetKey(glfw_context->window, GLFW_KEY_F) == GLFW_PRESS;
        if (f_key && !f_was) {
            fog_enabled = !fog_enabled;
        }
        f_was = f_key;

        // note : shader changes race the worker thread by a frame, fine for a demo
        if (fud0) {
            // the bells are the interesting dicing: cycle how they draw
            int w_key = glfwGetKey(glfw_context->window, GLFW_KEY_W) == GLFW_PRESS;
            if (w_key && !w_was) {
                for (int i = 0; i < JELLY_COUNT; i += 1) {
                    struct ryShader *s = fud0->jelly[i].bell->shader;
                    s->mode = (s->mode == FILL) ? WIREFRAME_SIDE1 : ((s->mode == WIREFRAME_SIDE1) ? POINTS : FILL);
                }
            }
            w_was = w_key;

            int t_key = glfwGetKey(glfw_context->window, GLFW_KEY_T) == GLFW_PRESS;
            if (t_key && !t_was) {
                tentacles_on = !tentacles_on;
                for (int i = 0; i < fud0->item_count; i += 1) {
                    if (fud0->items[i].data->kind == KIND_TENTACLE) {
                        fud0->items[i].data->alpha = tentacles_on ? 0.5f : 0;
                    }
                }
            }
            t_was = t_key;
        }

        fbg_glfwClear();

        fbg_clear(fbg, 0);

        fbg_image(fbg, renderbuffer_image, 0, 0);
        if (show_depth_buffer) {
            fbg_imageScale(fbg, depthbuffer_image, 0, 0, 0.25, 0.25);
        }

        // HUD
        const int gh = fbg->current_font.glyph_height;
        fbg_write(fbg, "ABYSS", 4, 6);
        fbg_writeValue(fbg, 4, 6 + gh, 0, 150, 190, 210, "TRI %li", stats.tri_count);
        fbg_write(fbg, "FPS:", 4, 6 + gh * 2);
        fbg_write(fbg, fbg->fps_char, fbg->current_font.glyph_width * 4 + 4, 6 + gh * 2);
        if (g_paused) {
            fbg_write(fbg, "PAUSED", 4, 6 + gh * 3);
        }
        fbg_write(fbg, "SPACE W T F D", 4, fbg->height - gh - 6);

        memset(&stats, 0, sizeof(struct ryRendererStats));

        if (show_depth_buffer) {
            fbg_drawInto(fbg, depthbuffer_image->data);
            fbg_clear(fbg, 0);
            fbg_drawInto(fbg, NULL);
        }

        fbg_drawInto(fbg, renderbuffer_image->data);
        fbg_clear(fbg, 0);
        fbg_drawInto(fbg, NULL);

        memset(main_depthbuffer, 0, fbg->width * fbg->height * sizeof(mfloat_t));

        fbg_draw(fbg, fragmentMix);
        fbg_flip(fbg);
    } while (keep_running && !fbg_glfwShouldClose(fbg));

    fbg_close(fbg);

    freeResources();

    fbg_freeImage(depthbuffer_image);
}
