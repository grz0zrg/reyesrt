/**
 * SANDSTORM : a first person shooter on a desert planet.
 *
 * Walk the dunes and shoot down the saucers closing in on you before they drain you.
 *
 * - endless desert: the same scrolling trick as FOGRUNNER but scrolling on
 *   BOTH parametric axes, so the world flows in whatever direction you walk
 *   instead of only toward the camera; the heightmap is mirror wrapped and the
 *   offset is snapped to whole grid cells (the fractional cell rides the object
 *   transform) so the flat shaded quads keep a frozen shading while you move
 * - bumped resolution terrain: diced at 1/192 against FOGRUNNER's 1/128, which
 *   is 74k micropolygons a frame and only affordable because sub-pixel
 *   micropolygons no longer collapse in the rasterizer
 * - procedurally shaded sand: bleached crests, wind ripples locked to the
 *   ground in feature space, slip faces that go cool as well as dark. the
 *   ripples are displaced by the geometry AND tilted into the shading normal
 *   analytically, because a finite difference wide enough to be stable across a
 *   heightmap texel cannot see a ripple three times finer than itself
 * - one sun direction for everything: the disc you can see, the glow the dust
 *   throws around it, and the key light are all the same vector, and the key is
 *   DIRECTIONAL -- a point light a few units out lit the near dune and the far
 *   one differently, which flattens a dune field
 * - gradient sky painted straight into the render buffer in place of the flat
 *   clear, with the horizon riding the camera pitch: a sky that costs the pass
 *   the clear already cost, no dome to dice, shade or composite. its horizon
 *   band is exactly the fog color so the dunes dissolve into it with no seam,
 *   and the sun glow painted into it uses the very same two scattering lobes the
 *   haze on the ground does, so sky and sand agree about where the sun is
 * - the haze is not uniform: it gusts, on world-anchored coordinates that blow
 *   through the world rather than following the player around
 * - first person camera: mouse look, the eye rides the very same displacement
 *   function that draws the terrain so it never sinks through a dune
 * - saucers: lens hull + glass dome + additive underglow ring on scene nodes,
 *   spinning as they drift in on the player
 * - shots are hitscan with a visible beam: a thin additive cylinder stretched
 *   from the muzzle to whatever stopped it, and what stops it is either a
 *   saucer or the sand (the terrain is ray marched, then bisected, against the
 *   same height function that displaces it)
 * - every hit answers back: a fast bright flash inside a slower swelling dust
 *   ball, big and warm on a kill, a small sand puff on a miss
 * - additive spheres fade their alpha toward the silhouette in the shader, so
 *   they read as glows rather than flat discs
 * - delta-time simulation (frame rate independent)
 *
 * Keys : WASD move, MOUSE look, SPACE jump, LEFT CLICK fire, R reload,
 *        G terrain render mode, T terrain dice resolution, H flat/smooth
 *        shading, F fog, P depth buffer preview, ENTER restart, ESC quit.
 *
 * Press H to see why the sand is shaded SMOOTH here rather than FLAT, which is
 * the one place this sample steps off the micropolygon path. The dice rate is
 * uniform in PARAMETRIC space and the screen is not: a cell of ground three
 * metres away lands on the screen as a sliver thirty pixels long, while a cell
 * at the horizon is a fifth of a pixel. Hold one flat shading sample across the
 * near one and you get the diamond mosaic H shows you. The REYES answer is to
 * split the plane until every patch is small in SCREEN space and then the flat
 * samples are subpixel and free -- and that is the one thing this renderer does
 * not do yet: its adaptive dicing is per grid, and a single dice rate cannot
 * serve a plane that runs from your boots to the horizon. Until it can, T dices
 * finer (and the sand gets finer with it, see rippleLod) and H interpolates the
 * corners instead, for three shader evaluations per triangle rather than one.
 */#include <sys/stat.h>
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
struct _fbg_img *heightmap = NULL;

// the dune field, generated at startup; see the block above terrainHeight
static mfloat_t *g_dune;
static void buildDuneField(void);

struct ryPointLight light;

// ---- the sun ----
// ONE direction. the disc you can see, the glow around it and the vector the
// shading is lit from are all this, which they were not before : the light sat
// at one bearing and the disc at another, so nothing on the dunes ever pointed
// at the thing lighting them
#define SUN_AZIMUTH   (-0.44f) // bearing in radians, 0 = straight down -Z
#define SUN_ELEVATION (0.20f)  // about 11 degrees up; a low sun in dust
#define SUN_DIST      40.0f    // where the disc hangs, far past the haze
// tangent of its angular RADIUS. the real thing is 0.0047 (half a degree wide);
// this is about five times that, which is as big as a sun can be drawn before it
// stops reading as a sun and starts reading as a moon
#define SUN_ANGULAR   0.0230f

vec3 sun_dir;                            // ground -> sun, normalized
mfloat_t sun_power = 1.15;               // key light intensity (no distance falloff)
vec3 sun_bounce = { 0.30, 0.19, 0.09 };  // warm ambient coming back UP off the sand

// dust haze; applied in the shading stage (per vertex like everything else).
// fog_end is deliberately shorter than the terrain half-extent so the plane is
// fully hazed before its edge : that is what hides the end of the world at eye
// level, and it is why the storm is the setting rather than a clear desert
int fog_enabled = 1;
vec3 fog_color = { 0.40, 0.265, 0.150 }; // linear, warm sand haze
mfloat_t fog_start = 0.45, fog_end = 2.35; // eye-space distances

// The glow the dust throws around the sun, as two scattering lobes: a small hot
// core and a broad wash out to about twenty degrees. Both the sky and the haze
// on the ground add exactly these, so the horizon under the sun comes out the
// same colour on both sides of itself -- which is the whole trick that lets a
// painted gradient stand in for a sky.
#define SUN_LOBE_IN  0.070f // tan of the inner lobe half angle (~4 deg)
#define SUN_LOBE_OUT 0.404f // and of the outer (~22 deg)
#define SUN_GAIN_IN  0.60f
#define SUN_GAIN_OUT 0.26f
vec3 sun_glow = { 1.00, 0.62, 0.30 };

// the sky gradient. the horizon band MUST stay equal to fog_color : that is what
// makes the dunes dissolve into it without a seam. it is painted straight into the
// render buffer in place of the flat clear, so a gradient sky costs the same pass
// the clear already cost and there is no sky geometry to dice, shade or composite
vec3 sky_mid    = { 0.230, 0.170, 0.140 }; // linear, the dust ceiling
vec3 sky_zenith = { 0.070, 0.062, 0.135 }; // linear, cold violet high up
#define SKY_MID_AT 0.30f // where the middle stop sits on the horizon -> zenith ramp

// linear -> byte with the gamma already in it. the sky is painted a pixel at a
// time now (the sun glow is radial, it cannot be a per row constant), and three
// pow() per pixel is most of a millisecond a frame for nothing
#define SKY_LUT_N 2048
static unsigned char sky_lut[SKY_LUT_N];

struct ryRendererStats stats;

// ---- game tuning ----
#define TERRAIN_SCALE 2.4f
#define TERRAIN_Y -0.25f
#define TERRAIN_HEIGHT 0.35f // dune amplitude; low enough to see over most crests
// how much of the heightmap fits in the plane. small = the features stretch out, which
// is what puts the player at a human size against the dunes instead of a giant's
#define TERRAIN_FEATURE 0.5f
#define TERRAIN_DEFAULT_STEP (1.0 / 192.0)

// The ripples. One set of numbers, used three times: displaced by the geometry,
// tilted into the shading normal, and painted as albedo -- so the bump, the
// light on it and the colour of it are the same ripple instead of three
// unrelated patterns at the same frequency. They run ACROSS the wind, like the
// dunes they sit on, and the phase is pushed about so they are not a grating.
//
// The frequencies are picked AGAINST THE DICE RATE, which is the constraint that
// really decides them, not what a ripple measures in a photograph. At the
// default 1/256 the coarse train gets about twenty five micropolygons a cycle
// and reads as a wave; the fine one gets ten, which is not enough, so it is
// switched off until you press T (see rippleLod). Choosing them the other way
// round -- pick a ripple you like, then dice whatever you dice -- is what put a
// diamond mosaic across the near sand: the lattice caught the wave at a
// different phase every quad and the flat shading held each one for 30 pixels.
#define RIPPLE_A1 0.0090f
#define RIPPLE_F1 64.0f
#define RIPPLE_W1 12.0f
#define RIPPLE_A2 0.0036f
#define RIPPLE_F2 160.0f
#define RIPPLE_W2 32.0f
// and where they give up against the screen rather than against the dice lattice
#define RIPPLE_FADE_START 0.9f
#define RIPPLE_FADE_END 2.0f
// The finite differences for the normals span an EVEN number of heightmap texels,
// whatever the dice rate. Two reasons, and the second one is the interesting one:
// below a texel the interpolated gradient snaps as the sample crosses a texel
// boundary while you walk, and the flat shaded quads blink -- and an even span
// has exactly zero response at the texel Nyquist frequency, so whatever noise the
// field carries at its own resolution cannot come back multiplied by 1/eps in the
// normal. An odd or fractional span passes it at nearly full gain.
#define TERRAIN_NORMAL_EPS (2.0 / (DUNE_N * TERRAIN_FEATURE))
#define EYE_HEIGHT 0.10f
#define WALK_SPEED 0.20f
#define STRAFE_SPEED 0.15f
#define MOUSE_SENS 0.0022f
#define PITCH_LIMIT 1.30f
#define JUMP_SPEED 0.42f
#define GRAVITY 1.35f

#define DRONE_COUNT 4
#define BURST_COUNT 4
#define BEAM_COUNT 3
#define BEAM_LIFE 0.09f
#define DRONE_HOVER 0.13f
#define DRONE_SPEED 0.10f
#define DRONE_SPAWN_DIST 0.42f // heightmap space
#define DRONE_HIT_CONE 0.985f  // dot() aim tolerance
#define DRONE_HIT_RANGE 2.0f
#define DRONE_TOUCH 0.16f      // world distance at which it drains you
#define DRONE_DPS 15.0f

#define MAG_SIZE 12
#define RELOAD_TIME 1.1f
#define FIRE_COOLDOWN 0.14f
#define START_HEALTH 100.0f
//

// inputs / hud state shared between the main loop and the worker (benign demo races)
int g_move_f = 0; // -1 / 0 / 1
int g_move_r = 0; // -1 / 0 / 1
int g_fire = 0;   // edge triggered, consumed by the worker
int g_reload = 0;
int g_jump = 0;   // edge triggered, consumed by the worker
int g_restart = 0;
mfloat_t g_yaw = 0, g_pitch = 0;

int g_score = 0;
int g_ammo = MAG_SIZE;
mfloat_t g_health = START_HEALTH;
mfloat_t g_reload_left = 0;
mfloat_t g_hitmark = 0; // hud hit marker timer
int g_game_over = 0;

// terrain scrolling offsets, in heightmap space; these are the player position
mfloat_t g_scroll_u = 0, g_scroll_v = 0;
mfloat_t g_time = 0;      // seconds since start, for anything that moves on its own
// snapped to whole grid cells; only cell aligned offsets ever reach the eval
mfloat_t g_scroll_u_snap = 0, g_scroll_v_snap = 0;

mfloat_t g_terrain_step = TERRAIN_DEFAULT_STEP;


// per-object shading data for the shared shader
struct game_shader_data {
    // surface eval function to differentiate for the normals (NULL = unlit-only paths)
    void (*eval_geom)(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv);
    void *eval_user_data;
    mat4 model; // object -> world (updated each frame)

    vec3 tint;
    int emissive;  // skip lighting
    int sand;      // procedural desert shading
    int water;     // fresnel sky mix on top of the base color
    int flip_normal; // two sided surface: turn the normal toward the eye
    int no_fog;    // the sun sits past the haze
    mfloat_t wrap; // how far light crawls past the terminator (powders, leaves)
    int glow;      // fade the alpha toward the silhouette so an additive sphere
    mfloat_t glow_falloff; // reads as a soft glow instead of a flat disc
    mfloat_t normal_sign; // orientation of the eval-derived normal (surface dependent)
    mfloat_t normal_eps;  // finite differences step for the normals
    mfloat_t specular;    // specular multiplier
    mfloat_t spec_power;  // and its exponent (0 = the light's own shininess)
    mfloat_t shade_offset; // shade half a cell in, at the micropolygon CENTER
    mfloat_t alpha;       // premultiplied output alpha when the shader is transparent
};

struct game_object {
    struct ryObject *obj;
    struct ryGrid *grid;
    struct ryShader *shader;
    struct game_shader_data *data;
    struct rySceneNode *node; // the node the object is attached to
};

#define GAME_MAX_OBJECTS 96

// sort-last split, the same idea as the main sample's fragmentMix : each renderer owns
// a slice of the SCENE, renders it into its own color + depth buffer, and the mix keeps
// the nearest pixel. task 1 paints the sky and everything that is not a saucer, task 2
// draws the saucers.
//
// left at 1 for now, which puts every object in the single renderer. measured on this
// scene the split is 70k triangles / the whole screen for task 1 against 1.8k triangles
// / ~1k pixels for task 2, so it buys about 2% and costs a synchronisation problem :
// fbg_draw() releases each fragment as soon as it has mixed it, so there is no window
// in which the world can be advanced without a fragment already reading it, and the
// obvious fix (a barrier inside the fragment) can hang on quit because
// fbg_terminateFragments() lets one fragment leave while another still waits.
// everything below is written so raising this to 2 only needs the world to be advanced
// under a sync the library can support
#define TASK_WORLD 1
#define TASK_SAUCERS 2
#define TASK_COUNT 1

// with a single renderer that renderer owns everything
#define TASK_OWNS(task, who) ((TASK_COUNT) == 1 || (task) == (who))

// the world is simulated ONCE, on the main thread, into these globals. every render
// fragment then only reads them and poses its own copy of the objects it owns, so the
// two renderers can never drift into two different worlds (each fragment gets its own
// renderer / camera / scene, so anything left per-fragment would be simulated twice)
struct drone_state {
    mfloat_t hu, hv;  // heightmap space (sticks to the terrain features)
    mfloat_t alt;     // world height
    mfloat_t phase;   // bob / weave
    mfloat_t spin;
    int alive;
};

struct burst_state {
    vec3 pos;
    mfloat_t life; // seconds remaining, <= 0 inactive
    mfloat_t dur;
    mfloat_t size;
    vec3 ftint, dtint;
};

struct beam_state {
    vec3 from;
    vec3 dir;
    mfloat_t len;
    mfloat_t radius;
    mfloat_t life;
    vec3 tint;
};

// the visuals each renderer owns (NULL when this renderer does not draw them)
struct drone {
    struct game_object *hull;
    struct game_object *dome;
    struct game_object *ring;  // additive underglow
    struct rySceneNode *node;
};

// two expanding additive shells (a fast bright flash and a slower dust ball) rather
// than a POINTS cloud : far fewer A-buffer fragments and it actually reads at distance
struct burst {
    struct game_object *flash;
    struct game_object *dust;
};

// a shot: the beam is stretched from the muzzle to whatever it hit
struct beam {
    struct game_object *vis;
    struct rySceneNode *node;
};

// ---- the one simulated world (main thread writes, render fragments read) ----
struct drone_state g_drones[DRONE_COUNT];
struct burst_state g_bursts[BURST_COUNT];
struct beam_state g_beams[BEAM_COUNT];

vec3 g_eye = { 0, 0, 0 };
vec3 g_aim = { 0, 0, -1 };
vec3 g_forward = { 0, 0, -1 };
vec3 g_right = { 1, 0, 0 };
mfloat_t g_eye_y = 0;
mfloat_t g_vel_y = 0;
int g_airborne = 0;
mfloat_t g_bob = 0;
mfloat_t g_fire_cool = 0;
mfloat_t g_flash = 0;
mfloat_t g_frac_u = 0, g_frac_v = 0; // the sub-cell part of the scroll
int g_world_ready = 0;

// Two oases are kept built and moved to wherever the nearest two actually are.
// The desert is endless and the field tiles, so the sites repeat -- but there
// is never any point having more than a couple in the air at once, and building
// them once and posing them is what keeps this a realtime sample.
struct palm_conf {
    mfloat_t h, rad, lean, seed;
};

#define OASIS_SLOTS 2
#define OASIS_PALMS 4
#define OASIS_ROCKS 3

struct oasis {
    struct rySceneNode *node;
    struct game_object *pool;
    struct game_object *trunk[OASIS_PALMS];
    struct game_object *crown[OASIS_PALMS];
    struct game_object *rock[OASIS_ROCKS];

    struct palm_conf palm[OASIS_PALMS];
    mfloat_t rock_seed[OASIS_ROCKS];
    mfloat_t rad;
};

struct _fragment_user_data {
    struct ryRenderer *renderer;
    struct ryCamera *camera;
    struct rySceneNode *scene;

    struct game_object items[GAME_MAX_OBJECTS];
    int item_count;

    struct game_object *terrain;
    struct game_object *sun;
    struct game_object *muzzle;

    struct oasis oases[OASIS_SLOTS];

    struct drone drones[DRONE_COUNT];
    struct burst bursts[BURST_COUNT];
    struct beam beams[BEAM_COUNT];

    mfloat_t eye_y;     // smoothed eye height
    mfloat_t vel_y;     // vertical velocity while airborne
    int airborne;
    mfloat_t bob;       // walk bob phase
    mfloat_t fire_cool;
    mfloat_t flash;     // muzzle flash timer

    double last_time;

    struct _fbg *fbg;

    int task; // which slice of the scene this renderer owns
    int paints_sky;

    mint_t frame;
};

// the sky is painted, not rendered, so nothing writes a depth for it. fragmentMix only
// copies a pixel to the screen when its depth beats the accumulator, so without this the
// sky would never reach the display. seed it just above the cleared 0 : every piece of
// real geometry still beats it (at far = 1000 the smallest real depth is ~1e-5)
#define SKY_DEPTH RY_MPRECISE(0.0000001)

// the two scattering lobes, from the SQUARED tangent of the angle off the sun.
// squared because that is the form both callers can reach cheaply: the sky has a
// pixel offset and a focal length, the shader has a dot product
static inline mfloat_t sunLobes(mfloat_t tan2) {
    const mfloat_t gi = (SUN_LOBE_IN * SUN_LOBE_IN) / (SUN_LOBE_IN * SUN_LOBE_IN + tan2);
    const mfloat_t go = (SUN_LOBE_OUT * SUN_LOBE_OUT) / (SUN_LOBE_OUT * SUN_LOBE_OUT + tan2);

    return SUN_GAIN_IN * gi * gi * gi + SUN_GAIN_OUT * go * go;
}

// paint the sky gradient into the render buffer and seed its depth (replaces both
// ry_clrRendererRenderBuffer and ry_clrRendererDepthBuffer).
// the horizon rides the camera pitch so looking up actually shows more sky, and
// the sun burns a glow into it wherever it happens to be pointing
void clearSky(struct ryRenderer *r, mfloat_t pitch, mfloat_t fov_y_deg) {
    const int W = (int)r->width, H = (int)r->height;

    // focal length in pixels: the one number that turns a screen offset into an
    // angle, which is what both the horizon and the sun glow are really about
    const mfloat_t focal = (mfloat_t)H * 0.5f / tan(glm_rad(fov_y_deg) * 0.5f);
    const mfloat_t horizon = (mfloat_t)H * 0.5f + tan(pitch) * focal;

    // where the sun lands on screen. the camera basis is the one the simulation
    // already keeps : g_aim looks, g_right is horizontal, up is their cross
    vec3 cam_up;
    glm_vec3_cross(g_right, g_aim, cam_up);

    const mfloat_t front = glm_vec3_dot(sun_dir, g_aim);
    const int sun_on_screen = front > 0.02f;
    const mfloat_t sun_x = (mfloat_t)W * 0.5f + glm_vec3_dot(sun_dir, g_right) / front * focal;
    const mfloat_t sun_y = (mfloat_t)H * 0.5f - glm_vec3_dot(sun_dir, cam_up) / front * focal;

    const mfloat_t inv_focal2 = 1.0f / (focal * focal);

    for (int y = 0; y < H; y += 1) {
        // row 0 is the top of the frame (the projection flips y, see ry_updCamera)
        mfloat_t t = (horizon - (mfloat_t)y) / ((mfloat_t)H * 0.95f);
        t = t < 0 ? 0 : (t > 1 ? 1 : t);

        // three stops: the haze band at the horizon, the dust ceiling, then the
        // cold top of the sky. a single ramp from haze to violet spends the whole
        // frame halfway between two colours and reads as neither
        vec3 base;
        if (t < SKY_MID_AT) {
            const mfloat_t k = t / SKY_MID_AT;
            const mfloat_t s = k * k * (3.0f - 2.0f * k);
            for (int i = 0; i < 3; i += 1) {
                base[i] = fog_color[i] + (sky_mid[i] - fog_color[i]) * s;
            }
        } else {
            const mfloat_t k = (t - SKY_MID_AT) / (1.0f - SKY_MID_AT);
            const mfloat_t s = k * k * (3.0f - 2.0f * k);
            for (int i = 0; i < 3; i += 1) {
                base[i] = sky_mid[i] + (sky_zenith[i] - sky_mid[i]) * s;
            }
        }

        unsigned char flat[3];
        for (int i = 0; i < 3; i += 1) {
            const mfloat_t v = base[i] < 0 ? 0 : (base[i] > 1 ? 1 : base[i]);
            flat[i] = sky_lut[(int)(v * (SKY_LUT_N - 1))];
        }

        const mfloat_t dy = (mfloat_t)y - sun_y;
        const mfloat_t dy2 = dy * dy;

        unsigned char *row = r->renderbuffer + (size_t)y * (size_t)W * r->components;
        mfloat_t *drow = r->depthbuffer ? r->depthbuffer + (size_t)y * (size_t)W : NULL;

        for (int x = 0; x < W; x += 1) {
            if (sun_on_screen) {
                const mfloat_t dx = (mfloat_t)x - sun_x;
                const mfloat_t g = sunLobes((dx * dx + dy2) * inv_focal2);

                for (int i = 0; i < 3; i += 1) {
                    mfloat_t v = base[i] + sun_glow[i] * g;
                    v = v < 0 ? 0 : (v > 1 ? 1 : v);
                    row[i] = sky_lut[(int)(v * (SKY_LUT_N - 1))];
                }
            } else {
                row[0] = flat[0];
                row[1] = flat[1];
                row[2] = flat[2];
            }

            row += r->components;

            if (drow) {
                drow[x] = SKY_DEPTH;
            }
        }
    }
}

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

// the sun direction, the key light and the sky LUT. all of it has to exist before
// the render fragments come up, because the first thing fragmentStart() does is
// paint a sky with it
void setupLighting(void) {
    glm_vec3_copy((vec3){
        sin(SUN_AZIMUTH) * cos(SUN_ELEVATION),
        sin(SUN_ELEVATION),
        -cos(SUN_AZIMUTH) * cos(SUN_ELEVATION)
    }, sun_dir);

    glm_vec3_copy((vec3){ 1, 0.85, 0.62 }, light.color);
    glm_vec3_copy((vec3){ 0.24, 0.21, 0.23 }, light.ambientColor); // the dust dome, from above
    glm_vec3_copy((vec3){ 1, 0.88, 0.7 }, light.diffuseColor);
    glm_vec3_copy((vec3){ 1, 0.95, 0.85 }, light.specularColor);
    light.diffusePower = 0.5;
    light.shininess = 200;
    light.power = sun_power;

    for (int i = 0; i < SKY_LUT_N; i += 1) {
        mfloat_t v = (mfloat_t)i / (SKY_LUT_N - 1);
#ifdef RY_GAMMA_CORRECTED
        v = RY_MPOW(v, 1.0 / 2.2);
#endif
        v *= 255;
        sky_lut[i] = (unsigned char)(v > 255 ? 255 : v);
    }
}

void loadResources(struct _fbg *fbg) {
    bb_font_img = fbg_loadPNG(fbg, "32px_roboto_mono_bitmap_font.png");
    bbfont = fbg_createFont(fbg, bb_font_img, 24, 24, 33);
    fbg_textFont(fbg, bbfont);

    setupLighting();
    buildDuneField();
}

void freeResources() {
    fbg_freeFont(bbfont);
    fbg_freeImage(bb_font_img);

    free(g_dune);
}

// ============================================================================
// The desert.
// ============================================================================
//
// This used to sample an eight bit PNG, mirror wrapped. Both halves of that
// were doing damage. Eight bits over a gently sloping dune quantises into
// visible terraces -- there is a comment further down apologising for it and a
// ripple added to hide it -- and mirror wrapping puts a line of symmetry
// through the world every time it folds, which the eye finds immediately.
//
// So the field is built at startup instead: a proper dune train, in floats, on
// a lattice that WRAPS rather than mirrors. It costs a few milliseconds once
// and nothing at all per frame -- the runtime lookup is the same bilinear fetch
// it always was, which matters because terrainHeight is called about three
// quarters of a million times a frame and this has to stay a realtime sample.
//
// Generating it rather than sampling it also means the shapes can be right.
// Dunes are not lumps: they have a long windward ramp and a short slip face at
// the angle of repose, and it is that asymmetry, not the amplitude, that says
// "sand" -- which is most of why the old terrain read as hills with a desert
// palette on them.
#define DUNE_N 512               // the field is DUNE_N square and tiles

// Where the water is. Three of them in the tile, at hashed positions, which
// with the field repeating every ten world units or so puts one within a
// minute's walk in any direction without ever putting two together.
#define OASES 3

static void oasisSite(int i, mfloat_t *u, mfloat_t *v, mfloat_t *rad) {
    static const mfloat_t su[OASES] = { 0.185f, 0.640f, 0.480f };
    static const mfloat_t sv[OASES] = { 0.720f, 0.235f, 0.845f };
    static const mfloat_t sr[OASES] = { 0.062f, 0.048f, 0.055f };

    *u = su[i]; *v = sv[i]; *rad = sr[i];
}

// The wind, as a whole number of dune periods in each axis so the field tiles,
// and the bearing that implies -- which the ripples and the shading both use,
// so geometry and paint agree about which way the sand lies.
#define WIND_M 6.0f
#define WIND_N 4.0f
#define WIND_A 0.588f

static mfloat_t duneHash(int x, int y) {
    unsigned int h = (unsigned int)(x & 1023) * 374761393u
                   + (unsigned int)(y & 1023) * 668265263u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= h >> 16;

    return (mfloat_t)(h & 0xFFFFFFu) / (mfloat_t)0xFFFFFFu;
}

// Clamped, and that matters: it is used both on interpolants that are already
// in range and on falloffs that are not. A smoothstep fed x = -10 returns 2300,
// and three oases each multiplying the height by one of those took the field to
// five times ten to the ninth.
static mfloat_t duneSmooth(mfloat_t x) {
    x = x < 0 ? 0 : (x > 1 ? 1 : x);
    return x * x * (3.0f - 2.0f * x);
}

// value noise on a lattice that wraps at `period`, so every octave tiles
static mfloat_t duneNoise(mfloat_t x, mfloat_t y, int period) {
    const mfloat_t fx = floor(x), fy = floor(y);
    const int ix = (int)fx, iy = (int)fy;
    const mfloat_t tx = duneSmooth(x - fx), ty = duneSmooth(y - fy);

    const int x0 = ((ix % period) + period) % period;
    const int y0 = ((iy % period) + period) % period;
    const int x1 = (x0 + 1) % period;
    const int y1 = (y0 + 1) % period;

    const mfloat_t a = duneHash(x0, y0), b = duneHash(x1, y0);
    const mfloat_t c = duneHash(x0, y1), d = duneHash(x1, y1);

    return (a + (b - a) * tx) + ((c + (d - c) * tx) - (a + (b - a) * tx)) * ty;
}

static mfloat_t duneFbm(mfloat_t x, mfloat_t y, int period, int octaves) {
    mfloat_t sum = 0, amp = 0.5f, norm = 0;
    int per = period;

    for (int i = 0; i < octaves; i += 1) {
        sum += duneNoise(x, y, per) * amp;
        norm += amp;
        amp *= 0.5f;
        x *= 2; y *= 2; per *= 2;
    }

    return sum / norm;
}

// Build the field once. Everything expensive lives in here.
static void buildDuneField(void) {
    g_dune = (mfloat_t *)malloc(sizeof(mfloat_t) * DUNE_N * DUNE_N);

    // The wind, which is what a dune field is a record of -- and it cannot be
    // any angle you like. The field has to tile, and it only tiles if the dune
    // train completes a whole number of periods across it in BOTH axes. So the
    // direction is chosen as an integer pair instead: six periods along u and
    // four along v, which is a wind bearing of about thirty four degrees and
    // wraps exactly. Picking the angle first and hoping is what leaves a seam
    // down one edge of the world.

    for (int j = 0; j < DUNE_N; j += 1) {
        for (int i = 0; i < DUNE_N; i += 1) {
            const mfloat_t u = (mfloat_t)i / DUNE_N;
            const mfloat_t v = (mfloat_t)j / DUNE_N;

            // along the wind, and across it, in whole periods
            const mfloat_t a = u * WIND_M + v * WIND_N;

            // The dune train. The crests wander across the wind rather than
            // running dead straight, so the phase is pushed about by a slow
            // noise -- straight crests read as corrugated iron. The noise is
            // sampled in u and v, not in a and b, because only the former wrap.
            const mfloat_t wander = duneFbm(u * 3.0f, v * 3.0f, 3, 3) - 0.5f;
            const mfloat_t phase = a + wander * 1.45f;

            mfloat_t t = phase - floor(phase);

            // The profile: a long windward ramp to the crest at 0.74, then the
            // slip face dropping in the remaining quarter. Sand cannot stand
            // steeper than about thirty four degrees, and that one number is
            // the whole silhouette of a desert.
            mfloat_t prof;
            if (t < 0.74f) {
                const mfloat_t r = t / 0.74f;
                prof = r * r * (3.0f - 2.0f * r);            // eased ramp
                prof = prof * 0.88f + r * 0.12f;
            } else {
                const mfloat_t r = (t - 0.74f) / 0.26f;
                prof = 1 - (r * r * (3.0f - 2.0f * r));      // the slip face
            }

            // where the dunes are big, where they die away to interdune flats
            const mfloat_t amp = duneFbm(u * 2.0f, v * 2.0f, 2, 3);
            const mfloat_t field = duneSmooth((amp - 0.30f) * 1.9f);

            // and the ground the whole train is lying on
            const mfloat_t base = duneFbm(u * 4.0f + 3.0f, v * 4.0f, 4, 4);

            mfloat_t h = prof * (0.22f + 0.78f * field) * 0.72f + base * 0.34f;

            // a second, finer train riding on the flanks of the first, at three
            // times the frequency, which is still a whole number of periods
            const mfloat_t p2 = a * 3.0f + (duneFbm(u * 8.0f, v * 8.0f, 8, 2) - 0.5f) * 3.4f;
            mfloat_t t2 = p2 - floor(p2);
            const mfloat_t small = (t2 < 0.70f)
                ? (t2 / 0.70f) : (1 - (t2 - 0.70f) / 0.30f);

            h += small * 0.055f * field;

            // ---- the oases ----
            // A basin scooped out of the dune train, with a rim of sand piled
            // round it. It goes into the FIELD rather than being drawn on top,
            // which means it costs nothing at all per frame and, more usefully,
            // that the ground under the palms and the water is really lower --
            // the player walks down into it, and the dunes stand over it.
            for (int k = 0; k < OASES; k += 1) {
                mfloat_t ou, ov, orad;
                oasisSite(k, &ou, &ov, &orad);

                // the field wraps, so the distance has to as well
                mfloat_t du = u - ou, dv = v - ov;
                if (du > 0.5f) { du -= 1; } if (du < -0.5f) { du += 1; }
                if (dv > 0.5f) { dv -= 1; } if (dv < -0.5f) { dv += 1; }

                // and the pool is not a circle: the outline wanders, which is
                // most of the difference between an oasis and a crater
                const mfloat_t th = atan2(dv, du);
                const mfloat_t wob = 1 + 0.085f * sin(th * 3.0f + (mfloat_t)k * 2.1f)
                                       + 0.045f * sin(th * 5.0f - (mfloat_t)k * 1.3f);

                const mfloat_t r = sqrt(du * du + dv * dv) / (orad * wob);

                // dug out in the middle, banked up round the lip
                const mfloat_t dig = duneSmooth(1 - r) * 0.62f;
                const mfloat_t rim = duneSmooth(1 - fabs(r - 1.15f) * 3.4f) * 0.16f;

                h = h * (1 - duneSmooth(1.25f - r) * 0.85f) - dig * 0.32f + rim;
            }

            g_dune[j * DUNE_N + i] = h;
        }
    }
}

// ---- terrain ----
// the field tiles, so this is a plain wrap: no mirror, and therefore no line of
// symmetry folded through the world every other tile
mfloat_t mirrorWrap(mfloat_t x) {
    x = fmod(x, 1.0);
    return x < 0 ? x + 1.0 : x;
}

// displacement height in plane-local space (before the terrain object transform).
//
// The interpolation is smoothstepped rather than straight bilinear, and that is
// not a cosmetic choice: bilinear is only C0. Its gradient is constant inside a
// texel and jumps at every texel edge, so the SLOPE of the terrain -- which is
// the entire thing the lighting sees -- comes out as a field of little constant
// plateaus. At the default dice rate one texel is about one micropolygon, so
// every quad got its own flat normal and the dunes read as a mosaic. Easing the
// interpolants makes the surface C1 and the plateaus become a smooth ramp for
// the cost of two multiply-adds.
mfloat_t terrainHeight(mfloat_t hu, mfloat_t hv) {
    const mfloat_t u = mirrorWrap(hu * TERRAIN_FEATURE) * DUNE_N;
    const mfloat_t v = mirrorWrap(hv * TERRAIN_FEATURE) * DUNE_N;

    const int x0 = (int)u, y0 = (int)v;
    const mfloat_t fx = u - (mfloat_t)x0, fy = v - (mfloat_t)y0;

    const mfloat_t tx = fx * fx * (3.0f - 2.0f * fx);
    const mfloat_t ty = fy * fy * (3.0f - 2.0f * fy);

    const int xa = x0 & (DUNE_N - 1), ya = y0 & (DUNE_N - 1);
    const int xb = (x0 + 1) & (DUNE_N - 1), yb = (y0 + 1) & (DUNE_N - 1);

    const mfloat_t a = g_dune[ya * DUNE_N + xa], b = g_dune[ya * DUNE_N + xb];
    const mfloat_t c = g_dune[yb * DUNE_N + xa], d = g_dune[yb * DUNE_N + xb];

    const mfloat_t top = a + (b - a) * tx;
    const mfloat_t bot = c + (d - c) * tx;

    return (top + (bot - top) * ty) * TERRAIN_HEIGHT;
}

// ---- the ripples ----
//
// How much of each octave the dice lattice can still carry. A micropolygon is
// shaded ONCE, flat, so the finest thing the sand can say is a feature about
// four micropolygons across. Ask for anything faster and the lattice catches it
// at a different phase every quad: that is not a ripple any more, it is the
// diamond mosaic you get when a REYES shader is asked for detail the dice rate
// cannot hold. Fading each octave out as it comes up on that limit is the shader
// filtering itself -- the price of shading before you know what a pixel is --
// and it is what makes the T key change how the sand LOOKS and not just what the
// triangle counter says.
mfloat_t g_ripple_lod[2] = { 1, 0 };
int g_shading_smooth = 1; // the terrain shading mode (H), which the lod depends on

// The thresholds are measured, not derived. Nyquist says three samples a cycle
// is enough; on flat shaded micropolygons in perspective it is nowhere near,
// because the quad nearest the camera is thirty pixels of ONE value and the eye
// finds a regular alternation of those instantly. Twelve micropolygons a cycle
// is where it stops reading as a mosaic and twenty two is where it stops being
// visible at all.
static mfloat_t rippleLod(mfloat_t freq, mfloat_t step) {
    const mfloat_t samples = (mfloat_t)(2 * M_PI) / (freq * step); // per cycle
    const mfloat_t k = (samples - 12.0f) / 10.0f;

    return k < 0 ? 0 : (k > 1 ? 1 : k);
}

static inline mfloat_t rippleHeight(mfloat_t al, mfloat_t ac) {
    mfloat_t h = g_ripple_lod[0] * RIPPLE_A1 * sin(al * RIPPLE_F1 + sin(ac * RIPPLE_W1) * 2.2f);

    if (g_ripple_lod[1] > 0) {
        h += g_ripple_lod[1] * RIPPLE_A2 * sin(al * RIPPLE_F2 + sin(ac * RIPPLE_W2) * 1.5f);
    }

    return h;
}

// and its slope, in the same (along the wind, across it) frame. This is the part
// the finite differences cannot get: the ripple period is 0.03 of a parametric
// unit and the normal step has to stay wide enough to average a heightmap texel,
// which is most of that -- so it samples the ripple at three unrelated points
// and returns noise. Differentiating it in closed form instead costs two cosines
// and lands the light exactly on the bump the geometry displaced.
//
// Note the frequency in the derivative: the fine octave is a third of the
// amplitude of the coarse one but three times the frequency, so it contributes
// just as much SLOPE -- which is why it has to be band limited even though you
// can barely see it in the displacement.
static inline void rippleSlope(mfloat_t al, mfloat_t ac, mfloat_t *d_al, mfloat_t *d_ac) {
    const mfloat_t a1 = ac * RIPPLE_W1;
    const mfloat_t g1 = g_ripple_lod[0] * RIPPLE_A1 * cos(al * RIPPLE_F1 + sin(a1) * 2.2f);

    *d_al = g1 * RIPPLE_F1;
    *d_ac = g1 * 2.2f * RIPPLE_W1 * cos(a1);

    // the fine octave is off at the default dice rate, and four transcendentals
    // per micropolygon is not a thing to compute and multiply by zero
    if (g_ripple_lod[1] > 0) {
        const mfloat_t a2 = ac * RIPPLE_W2;
        const mfloat_t g2 = g_ripple_lod[1] * RIPPLE_A2 * cos(al * RIPPLE_F2 + sin(a2) * 1.5f);

        *d_al += g2 * RIPPLE_F2;
        *d_ac += g2 * 1.5f * RIPPLE_W2 * cos(a2);
    }
}

// endless desert: both parametric axes scroll through the heightmap, so the world
// flows in whatever direction the player walks.
//
// This is the DUNES only. It is what the shading normal is differentiated from,
// and it is deliberately the smooth version: see rippleSlope above for why the
// ripples are added to the surface but never to the finite differences.
void terrainEvalDunes(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    ry_planePoint(p, nu, nv);

    p[1] += terrainHeight(nu + g_scroll_u_snap, nv + g_scroll_v_snap);
}

// and the surface the rasterizer actually dices, ripples and all
void terrainEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    ry_planePoint(p, nu, nv);

    const mfloat_t hu = nu + g_scroll_u_snap;
    const mfloat_t hv = nv + g_scroll_v_snap;

    const mfloat_t cw = cos(WIND_A), sw = sin(WIND_A);
    const mfloat_t al = hu * cw + hv * sw;
    const mfloat_t ac = -hu * sw + hv * cw;

    p[1] += terrainHeight(hu, hv) + rippleHeight(al, ac);
}

// world position of a point standing on the terrain, from its heightmap coordinates
void terrainWorld(mfloat_t hu, mfloat_t hv, mfloat_t *out) {
    out[0] = ((hu - g_scroll_u) * 2 - 1) * TERRAIN_SCALE;
    out[1] = TERRAIN_Y + terrainHeight(hu, hv);
    out[2] = ((hv - g_scroll_v) * 2 - 1) * TERRAIN_SCALE;
}

// the player always stands at the middle of the grid; this is where that lands in heightmap space
mfloat_t playerU(void) { return g_scroll_u + 0.5f; }
mfloat_t playerV(void) { return g_scroll_v + 0.5f; }

// world (x, z) back to the heightmap coordinates terrainWorld() maps from
void worldToHeightmap(mfloat_t x, mfloat_t z, mfloat_t *hu, mfloat_t *hv) {
    *hu = g_scroll_u + (x / TERRAIN_SCALE + 1) * 0.5f;
    *hv = g_scroll_v + (z / TERRAIN_SCALE + 1) * 0.5f;
}

// ground height under a world position
mfloat_t groundAt(mfloat_t x, mfloat_t z) {
    mfloat_t hu, hv;
    worldToHeightmap(x, z, &hu, &hv);
    return TERRAIN_Y + terrainHeight(hu, hv);
}

// march the aim ray until it goes under the sand; returns 0 if it never does.
// the terrain is a heightfield so a fixed march plus a short bisection is plenty
int raycastTerrain(const mfloat_t *origin, const mfloat_t *dir, mfloat_t max_dist, mfloat_t *hit) {
    const mfloat_t step = 0.04f;

    mfloat_t t = step;
    vec3 prev;
    glm_vec3_copy((mfloat_t *)origin, prev);

    while (t < max_dist) {
        vec3 p = {
            origin[0] + dir[0] * t,
            origin[1] + dir[1] * t,
            origin[2] + dir[2] * t
        };

        if (p[1] <= groundAt(p[0], p[2])) {
            // bisect between the last point above and this one below
            mfloat_t lo = t - step, hi = t;
            for (int i = 0; i < 8; i += 1) {
                mfloat_t mid = (lo + hi) * 0.5f;
                vec3 m = {
                    origin[0] + dir[0] * mid,
                    origin[1] + dir[1] * mid,
                    origin[2] + dir[2] * mid
                };
                if (m[1] <= groundAt(m[0], m[2])) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }

            hit[0] = origin[0] + dir[0] * hi;
            hit[1] = origin[1] + dir[1] * hi;
            hit[2] = origin[2] + dir[2] * hi;

            return 1;
        }

        glm_vec3_copy(p, prev);
        t += step;
    }

    return 0;
}

// ---- oasis props ----
// A palm trunk: a lathe with the scar rings the old frond bases leave, and a
// lean, because a palm that stands straight up reads as a lamp post.
void palmTrunkEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct palm_conf *c = (struct palm_conf *)user_data;

    const mfloat_t a = nu * (mfloat_t)M_PI * 2;
    const mfloat_t t = nv;

    // tapering, with a swelling at the foot
    mfloat_t r = c->rad * (1.0f - 0.34f * t) * (1.0f + 0.55f * (1 - t) * (1 - t) * (1 - t));

    // the ring scars, which is the whole texture of a palm trunk
    r *= 1.0f + 0.075f * sin(t * 54.0f + c->seed) * (t > 0.10f ? 1.0f : 0.0f);

    // and the lean, curving rather than tilting
    const mfloat_t bend = c->lean * t * t;

    p[0] = cos(a) * r + bend;
    p[1] = t * c->h;
    p[2] = sin(a) * r + bend * 0.5f;
    p[3] = 1;
}

// The crown. One surface, nine fronds: u picks the frond and runs across its
// width, v runs out along it. Getting a whole palm head out of a single object
// is what makes this affordable in a realtime sample -- nine separate ribbons
// would be nine grids, nine shaders and nine draws.
#define PALM_FRONDS 9

void palmCrownEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    struct palm_conf *c = (struct palm_conf *)user_data;

    const mfloat_t g = nu * PALM_FRONDS;
    const int f = (int)g;
    const mfloat_t w = (g - (mfloat_t)f) * 2 - 1;      // across the frond

    const mfloat_t seed = c->seed + (mfloat_t)f * 1.7f;
    const mfloat_t ang = ((mfloat_t)f / PALM_FRONDS) * (mfloat_t)M_PI * 2
                       + sin(seed) * 0.22f;

    const mfloat_t t = nv;                             // out along the frond
    const mfloat_t len = c->h * (0.42f + 0.16f * sin(seed * 2.1f));

    // the arch: up out of the crown, then over and down under its own weight
    const mfloat_t droop = 0.55f + 0.35f * sin(seed * 3.3f);
    const mfloat_t rise = sin(t * 1.9f) * 0.42f - droop * t * t * 1.15f;

    // the blade narrows to a point and the leaflets make it ragged
    const mfloat_t wide = c->rad * 1.15f * (1 - t * 0.75f)
                        * (0.62f + 0.38f * fabs(sin(t * 34.0f)));

    const mfloat_t rad = t * len;

    p[0] = cos(ang) * rad + c->lean + w * wide * -sin(ang);
    // A frond is not a paddle: it is a V, keeled along the midrib with the
    // leaflets hanging off both sides, and it flattens out as it goes. Without
    // the fold every point on a frond shares one normal, so the whole thing
    // shades as a single flat green shape however finely it is diced.
    p[1] = c->h + rise * len - fabs(w) * wide * (0.85f - 0.45f * t);
    p[2] = sin(ang) * rad + c->lean * 0.5f + w * wide * cos(ang);
    p[3] = 1;
}

// The water: a disc, with a chop on it.
//
// The waves run in X and Z, NOT in the radius. A wave in the radius is a
// bullseye -- concentric rings centred on the middle of the pond, which is not a
// thing water does and reads immediately as a texture drawn on a disc. Two
// crossing trains at an angle to each other is what wind actually leaves.
//
// The amplitudes look tiny because the object scale is (r, 1, r): the disc is
// widened to the pond radius but the height is NOT, so a thousandth here is a
// slope of a thousandth over 0.24 -- about ten degrees, which on a mirror is the
// difference between reflecting the sun and reflecting the dune behind it.
void poolEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    const mfloat_t a = nu * (mfloat_t)M_PI * 2;
    const mfloat_t r = nv;

    const mfloat_t x = cos(a) * r, z = sin(a) * r;

    const mfloat_t chop = sin(x * 21.0f + z * 7.0f + g_time * 1.9f) * 0.0016f
                        + sin(x * 9.0f - z * 15.0f - g_time * 1.3f) * 0.0021f
                        + sin(x * 46.0f + z * 31.0f + g_time * 3.1f) * 0.0006f;

    p[0] = x;
    // calmer in the lee of the bank, choppier out in the middle
    p[1] = chop * (0.35f + 0.65f * r);
    p[2] = z;
    p[3] = 1;
}

// a boulder, half buried
void rockEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    const mfloat_t seed = *(mfloat_t *)user_data;

    ry_spherePoint(p, nu, nv);

    const mfloat_t lump = 1.0f
        + 0.24f * sin(p[0] * 5.1f + seed) * sin(p[2] * 4.3f - seed)
        + 0.13f * sin(p[1] * 8.7f + seed * 2.0f);

    p[0] *= lump;
    p[1] = p[1] * lump * 0.62f;
    p[2] *= lump;
}

// ---- saucer / prop surface evals ----
// the hull is a lens with a defined rim : a superellipsoid pinched on the vertical
void saucerHullEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    ry_superellipsoidPoint(p, nu, nv, 1.55, 0.85);
}

void saucerDomeEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    // top half of a sphere only, so the dome sits on the hull instead of through it
    ry_spherePoint(p, nu, 0.5 + nv * 0.5);
}

void saucerRingEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    ry_torusPoint(p, nu, nv, 1.0, 0.30);
}

// a beam runs along local +Y from y = 1 down to y = 0 (see ry_cylinderPoint)
void beamEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    ry_cylinderPoint(p, nu, nv, 1.0, 1.0);
}

void sphereEvalW(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    ry_spherePoint(p, nu, nv);
}

// blinn-phong on a linear base color (in place), lit by a DIRECTIONAL sun.
//
// The old point light sat a few units in front of the eye with a 1/d^2 falloff,
// which meant the near face of a dune and the far face of the same dune were lit
// by different amounts of light -- and a dune field is nothing but the same
// shape at twenty distances, so that flattened the whole thing into a wash. The
// sun is at infinity: one vector, one intensity, everywhere.
//
// The ambient is a hemisphere rather than a constant: cold dust dome above, warm
// sand bounce below. In a desert the bounce is genuinely strong, and having the
// shadowed side of a crest go COOL while the lit side goes warm is most of what
// makes sand look like sand and not like orange plastic.
void applyLighting(mfloat_t *base, mfloat_t *wp, mfloat_t *normal, struct ryCamera *camera,
    mfloat_t spec_mul, mfloat_t spec_power, mfloat_t wrap) {
    glm_vec3_normalize(normal);

    vec3 viewDir;
    glm_vec3_sub(camera->position, wp, viewDir);
    glm_vec3_normalize(viewDir);

    const mfloat_t ndl = glm_vec3_dot(sun_dir, normal);

    // wrapped diffuse: sand is a powder and fronds are thin, so the light does
    // not stop dead at the terminator. it also keeps a low sun from leaving half
    // the field on pure ambient
    mfloat_t lambertian = (ndl + wrap) / (1 + wrap);
    lambertian = lambertian < 0 ? 0 : lambertian;

    mfloat_t specular = 0;
    if (ndl > 0) {
        vec3 halfDir;
        glm_vec3_add(sun_dir, viewDir, halfDir);
        glm_vec3_normalize(halfDir);

        // A tight highlight on a coarsely diced surface is a sparkle machine: the
        // exponent is so steep that one micropolygon lands inside the lobe and
        // its neighbour does not, and you get a white square sitting on a dune.
        // Sand is rough -- it wants a wide, weak sheen, not a chrome dot.
        mfloat_t specAngle = fmax(glm_vec3_dot(halfDir, normal), 0);
        specular = pow(specAngle, spec_power > 0 ? spec_power : light.shininess);
    }

    const mfloat_t up = normal[1] * 0.5f + 0.5f;

    for (int i = 0; i < 3; i += 1) {
        const mfloat_t ambient = sun_bounce[i] + (light.ambientColor[i] - sun_bounce[i]) * up;
        const mfloat_t diffuse = light.color[i] * light.diffuseColor[i] * lambertian * light.power;
        const mfloat_t spec = light.specularColor[i] * specular * spec_mul * light.power;

        base[i] = fmin(base[i] * (ambient + diffuse) + spec, 1);
    }
}

// procedural desert : dune ramp + wind ripples locked to the ground + slope darkening.
// hu / hv are feature space so the pattern stays nailed to the sand while you walk
// The sand.
//
// Everything here is a function of the wind, because a dune field is a record
// of the wind and nothing else. The wind direction is the same one the field
// was generated along, so the ripples run across the crests instead of at some
// unrelated angle to them -- which is the difference between sand and a bumpy
// orange surface with stripes on it.
//
// It runs once per micropolygon, a quarter of a million times a frame, so it is
// all sines and no lookups.
void sandColor(mfloat_t *base, mfloat_t height, mfloat_t hu, mfloat_t hv, mfloat_t *normal, int has_normal,
    mfloat_t detail) {
    mfloat_t hn = height / TERRAIN_HEIGHT;
    hn = hn < 0 ? 0 : (hn > 1 ? 1 : hn);

    const mfloat_t cw = cos(WIND_A), sw = sin(WIND_A);
    const mfloat_t along = hu * cw + hv * sw;
    const mfloat_t across = -hu * sw + hv * cw;

    // ---- colour ----
    // The crests are bleached: the wind takes the fine dark grains off the top
    // and drops them in the troughs, so height and colour are linked. Real
    // dunes are much less orange at the crest than the postcards suggest.
    vec3 trough = { 0.300f, 0.180f, 0.098f };
    vec3 crest  = { 0.700f, 0.575f, 0.405f };

    const mfloat_t bleach = hn * hn * (3.0f - 2.0f * hn);

    for (int i = 0; i < 3; i += 1) {
        base[i] = trough[i] + (crest[i] - trough[i]) * bleach;
    }

    // A slow drift of mineral colour across the field, so it is not one flat
    // hue, and the wind streaks: sand sorted by grain size lies in long tongues
    // that run WITH the wind, pale where the fines are being carried and dark
    // where they have dropped -- so the pattern has to vary fast ACROSS the wind
    // and slowly along it. That anisotropy is the difference between a desert
    // and a noise field. Both share sin(along * 2.3): this runs a few hundred
    // thousand times a frame and a sine here is worth more than a sine anywhere
    // else in the sample.
    const mfloat_t sa = sin(along * 2.3f);

    const mfloat_t drift = 0.5f + 0.5f * sin(along * 3.1f + 1.4f) * sin(across * 2.3f);
    base[0] *= 0.94f + 0.13f * drift;
    base[1] *= 0.96f + 0.08f * drift;
    base[2] *= 1.02f - 0.09f * drift;

    const mfloat_t streak = sin(across * 15.0f + sa * 2.0f) * sin(across * 6.1f - 0.7f);
    const mfloat_t sk = 1.0f + 0.075f * streak;
    base[0] *= sk; base[1] *= sk * 0.995f; base[2] *= sk * 0.985f;

    if (has_normal) {
        // ---- the ripples, as a normal ----
        // The albedo below and the tilt here are the same ripple, and it is the
        // same one the geometry displaced. Sand ripples are mostly a LIGHTING
        // effect -- a couple of centimetres of relief that the sun rakes across
        // -- so putting them in the normal is not a shortcut for the bump, it is
        // the more important half of it.
        mfloat_t d_al, d_ac;
        rippleSlope(along, across, &d_al, &d_ac);

        // parametric slope -> world slope; one parametric unit spans the plane
        const mfloat_t inv = detail / (2.0f * TERRAIN_SCALE);
        const mfloat_t dhu = (d_al * cw - d_ac * sw) * inv;
        const mfloat_t dhv = (d_al * sw + d_ac * cw) * inv;

        // a heightfield normal is (-dh/dx, 1, -dh/dz); the dune normal is already
        // in there, so the ripple only has to lean it over
        const mfloat_t ny = fabs(normal[1]) > 1e-6f ? fabs(normal[1]) : 1e-6f;
        normal[0] -= dhu * ny;
        normal[2] -= dhv * ny;

        vec3 n;
        glm_vec3_copy(normal, n);
        glm_vec3_normalize(n);

        // ---- the slip face ----
        // A dune's steep side faces away from the wind and sits in its own
        // shadow most of the day. It is darker AND cooler, because what is
        // lighting it is sky rather than sun -- and that colour shift is worth
        // more than the value change on its own.
        const mfloat_t slope = fabs(n[1]);
        const mfloat_t lee = -(n[0] * cw + n[2] * sw);
        const mfloat_t slip = (1 - slope) * (lee * 0.5f + 0.5f);

        const mfloat_t s = 0.80f + 0.20f * slope;
        base[0] *= s * (1 - slip * 0.22f);
        base[1] *= s * (1 - slip * 0.13f);
        base[2] *= s * (1 + slip * 0.18f);

        // the crest line itself, where the sand goes over: a thin bright edge
        // where the surface is turning fastest
        const mfloat_t edge = (1 - slope) * (1 - (lee * 0.5f + 0.5f));
        const mfloat_t sheen = edge * edge * 0.30f;

        base[0] += sheen * 0.30f;
        base[1] += sheen * 0.26f;
        base[2] += sheen * 0.18f;
    }

    // ---- the ripples, as albedo ----
    // Asymmetric, two scales, and in phase with the tilt above: the steep side
    // is scoured and pale, the shallow side collects the dark fines. It is a
    // gentler multiplier than it used to be because the normal now carries most
    // of the ripple and doubling it up turns the sand to corduroy.
    const mfloat_t ph = along * RIPPLE_F1 + sin(across * RIPPLE_W1) * 2.2f;
    mfloat_t t = ph - floor(ph);

    const mfloat_t face = (t < 0.68f) ? (t / 0.68f) : (1 - (t - 0.68f) / 0.32f);
    mfloat_t rip = g_ripple_lod[0] * face * face;

    // and a finer set riding on them
    if (g_ripple_lod[1] > 0) {
        const mfloat_t ph2 = along * RIPPLE_F2 + sin(across * RIPPLE_W2) * 1.5f;
        const mfloat_t t2 = ph2 - floor(ph2);
        rip += g_ripple_lod[1] * 0.35f * ((t2 < 0.66f) ? (t2 / 0.66f) : (1 - (t2 - 0.66f) / 0.34f));
    }

    const mfloat_t k = 1.0f + 0.13f * detail * (rip - 0.7f);
    base[0] *= k; base[1] *= k; base[2] *= k;
}

// shared shader; base color then lighting then haze
void gameShader(mfloat_t *rgba_result, struct ryShader *shader, struct ryCamera *camera, struct ryShaderParams *params) {
    struct game_shader_data *data = (struct game_shader_data *)shader->user_data;

    vec4 base = { 1, 1, 1, 1 };

    // normal from finite differences of the surface eval (displacement aware)
    vec4 p0, pu, pv, wp;
    vec3 normal = { 0, 1, 0 };
    int has_normal = 0;

    // A FLAT shaded triangle is handed the uv of its FIRST VERTEX, and both
    // triangles of a quad share it -- so the whole micropolygon is shaded from
    // its upper left corner. Half a cell in is the middle of the thing actually
    // being coloured, and on a surface as big on screen as the near sand that
    // half cell is the difference between the shading sitting on the geometry
    // and sitting half a ripple off it.
    const mfloat_t su = params->uv[0] + data->shade_offset;
    const mfloat_t sv = params->uv[1] + data->shade_offset;

    if (data->eval_geom) {
        const mfloat_t eps = data->normal_eps;
        data->eval_geom(data->eval_user_data, p0, su, sv);
        data->eval_geom(data->eval_user_data, pu, su + eps, sv);
        data->eval_geom(data->eval_user_data, pv, su, sv + eps);

        // world space position and normal (tangents cross product)
        glm_mat4_mulv(data->model, p0, wp);

        // Divide the differences by the step. It is the difference between a
        // finite difference and a DERIVATIVE, and it matters for a reason that
        // has nothing to do with direction: the cross product of two undivided
        // differences is proportional to eps squared, so on a palm frond a few
        // centimetres across it came out around 1e-8 and squared to 1e-16 --
        // under the degenerate normal threshold below. Every small prop in the
        // oasis was quietly failing that test and being drawn unlit, which is
        // why the palms were flat green cutouts.
        const mfloat_t inv_eps = 1 / eps;

        vec3 tu, tv;
        glm_vec3_sub(pu, p0, tu);
        glm_vec3_sub(pv, p0, tv);
        glm_vec3_scale(tu, inv_eps, tu);
        glm_vec3_scale(tv, inv_eps, tv);
        glm_vec3_cross(tu, tv, normal);
        glm_mat4_mulv3(data->model, normal, 0, normal);
        glm_vec3_scale(normal, data->normal_sign, normal);

        // poles / degenerate tangents give a null normal; skip lighting there
        has_normal = glm_vec3_norm2(normal) > 1e-12;
    }

    // A one-sided normal on a two-sided surface is why the palm crowns used to
    // read as green cutouts: half the fronds are seen from their underside, the
    // eval derived normal still points up out of the blade, and they all shade
    // the same flat value. Flip it toward the eye and the crown gets a lit side
    // and a shaded side like the physical object it is standing in for.
    if (has_normal && shader->side == DOUBLE && data->flip_normal) {
        vec3 to_eye;
        glm_vec3_sub(camera->position, wp, to_eye);

        if (glm_vec3_dot(normal, to_eye) < 0) {
            glm_vec3_negate(normal);
        }
    }

    // the eye ray, which the water and the haze both want
    vec3 eye_ray = { 0, 0, -1 };
    if (data->eval_geom) {
        glm_vec3_sub(wp, camera->position, eye_ray);
        glm_vec3_normalize(eye_ray);
    }

    // position is the NDC post-divide position, so z is reversed-Z depth
    const mfloat_t eye_dist = ry_cameraEyeDistance(camera, params->position[2]);

    if (data->sand) {
        // the second half of the ripple band limit: out there a pixel covers
        // several micropolygons, so the lattice stops being the thing doing the
        // undersampling and the screen starts. the haze is arriving at the same
        // time, so nothing is really lost by letting the ripples go with it
        mfloat_t detail = (RIPPLE_FADE_END - eye_dist) / (RIPPLE_FADE_END - RIPPLE_FADE_START);
        detail = detail < 0 ? 0 : (detail > 1 ? 1 : detail);

        sandColor(base, p0[1], su + g_scroll_u_snap, sv + g_scroll_v_snap,
            normal, has_normal, detail);
    } else {
        base[0] = data->tint[0];
        base[1] = data->tint[1];
        base[2] = data->tint[2];
    }

    // water is dark stuff with a mirror on it. at the grazing angles you get
    // standing on the rim of a pool that mirror is nearly everything you see, so
    // the pool takes the colour of the sky it is reflecting -- which in a
    // sandstorm is the one cool thing for miles
    if (data->water && has_normal) {
        vec3 n;
        glm_vec3_copy(normal, n);
        glm_vec3_normalize(n);

        mfloat_t f = 1 + glm_vec3_dot(eye_ray, n); // 1 - cos(incidence)
        f = f < 0 ? 0 : (f > 1 ? 1 : f);
        f = 0.03f + 0.97f * (f * f) * (f * f) * f; // schlick

        for (int i = 0; i < 3; i += 1) {
            base[i] += (sky_mid[i] * 1.15f - base[i]) * f;
        }
    }

    if (!data->emissive && has_normal) {
        applyLighting(base, wp, normal, camera, data->specular, data->spec_power, data->wrap);
    }

    // premultiplied alpha (additive cores / bursts / sun)
    mfloat_t alpha = shader->transparent ? data->alpha : 1;

    // a uniform additive sphere rasterizes as a hard disc; fading the alpha off
    // toward the limb (where the normal turns away from the eye) turns it into a
    // glow, and it hides the silhouette of a coarsely diced sphere for free
    if (data->glow) {
        // the glow surfaces are spheres, so the outward direction is the one from the
        // object center; the eval-derived normal degenerates at the poles and leaves a
        // bright speck there
        vec3 center = { data->model[3][0], data->model[3][1], data->model[3][2] };
        vec3 vd, n;
        glm_vec3_sub(camera->position, wp, vd);
        glm_vec3_normalize(vd);
        glm_vec3_sub(wp, center, n);
        glm_vec3_normalize(n);

        mfloat_t facing = glm_vec3_dot(n, vd);
        facing = facing < 0 ? 0 : facing;
        alpha *= pow(facing, data->glow_falloff);
    }
    rgba_result[0] = base[0] * alpha;
    rgba_result[1] = base[1] * alpha;
    rgba_result[2] = base[2] * alpha;
    rgba_result[3] = alpha;

    // dust haze; position is the NDC post-divide position so z is reversed-Z depth
    // (additive surfaces fade to nothing instead of to the haze color)
    if (fog_enabled && !data->no_fog) {
        mfloat_t f = (eye_dist - fog_start) / (fog_end - fog_start);
        f = f < 0 ? 0 : (f > 1 ? 1 : f);
        f = f * f * (3.0f - 2.0f * f); // eased, so near dunes keep their contrast

        // Gusts. Dust does not hang in an even sheet, it rolls through in
        // curtains, and a haze with no structure in it is the single thing that
        // says "fog function" loudest. The coordinates are the player's absolute
        // position in the world plus the wp offset, NOT wp on its own : the
        // player never leaves the origin here, so eye-relative gusts would
        // follow them around instead of blowing past them.
        //
        // It goes in as f + g * f * (1 - f), which leaves both ends of the ramp
        // exactly where they were. That matters more than it looks: the far end
        // of the ramp is what hides the edge of the terrain plane, and a gust
        // that thinned the haze out there by even a tenth would show the player
        // the end of the world.
        if (data->eval_geom) {
            const mfloat_t gu = wp[0] / (2 * TERRAIN_SCALE) + g_scroll_u;
            const mfloat_t gv = wp[2] / (2 * TERRAIN_SCALE) + g_scroll_v;

            const mfloat_t cw = cos(WIND_A), sw = sin(WIND_A);
            const mfloat_t al = gu * cw + gv * sw - g_time * 0.055f;
            const mfloat_t ac = -gu * sw + gv * cw;

            const mfloat_t gust = 0.55f * sin(al * 5.3f) * sin(ac * 3.1f + 0.8f)
                                + 0.25f * sin(al * 11.7f + 2.0f);

            f += gust * f * (1 - f);
        }

        // and the haze is not one colour either: it is lit by the sun like
        // everything else, so it glows where you are looking into it. same two
        // lobes the sky is painted with, off the same dot product
        vec3 haze;
        glm_vec3_copy(fog_color, haze);

        const mfloat_t s = glm_vec3_dot(eye_ray, sun_dir); // both point away from the eye
        if (s > 0.001f) {
            const mfloat_t s2 = s * s;
            const mfloat_t g = sunLobes((1 - s2) / s2);

            glm_vec3_muladds(sun_glow, g, haze);
        }

        const int additive = shader->blend == ADDITIVE;
        rgba_result[0] += ((additive ? 0 : haze[0] * alpha) - rgba_result[0]) * f;
        rgba_result[1] += ((additive ? 0 : haze[1] * alpha) - rgba_result[1]) * f;
        rgba_result[2] += ((additive ? 0 : haze[2] * alpha) - rgba_result[2]) * f;
    }
}

// build a grid object + shader + shading data and attach it to a scene node
struct game_object *addGridObject(struct _fragment_user_data *fud, struct rySceneNode *node,
    void (*eval)(void *, mfloat_t *, mfloat_t, mfloat_t), void *eval_ud,
    mfloat_t step, mfloat_t shading_rate,
    mfloat_t tr, mfloat_t tg, mfloat_t tb, int emissive,
    enum RenderMode mode, enum BlendMode blend, int transparent, mfloat_t alpha,
    mfloat_t *pos, mfloat_t *scale, mfloat_t *rot) {
    struct game_object *it = &fud->items[fud->item_count++];

    it->node = node;

    it->grid = ry_newGrid(step, step, RY_GRID_DYNAMIC);
    it->grid->eval_geom = eval;
    it->grid->user_data = eval_ud;
    it->grid->shading_rate = shading_rate;

    // adaptive dicing keeps the LAST rate it computed when a grid straddles the
    // eye (it cannot project what is behind the camera), so a palm you walked
    // past can leave a 256 x 256 dice standing on a thing that is now four
    // pixels tall. these are props: cap them well under the terrain's rate
    if (shading_rate > 0) {
        it->grid->max_dice = 48;
    }

    it->data = (struct game_shader_data *)calloc(1, sizeof(struct game_shader_data));
    it->data->eval_geom = eval;
    it->data->eval_user_data = eval_ud;
    it->data->tint[0] = tr; it->data->tint[1] = tg; it->data->tint[2] = tb;
    it->data->emissive = emissive;
    it->data->normal_sign = 1;
    it->data->normal_eps = 0.001;
    it->data->specular = 1;
    it->data->alpha = alpha;
    glm_mat4_identity(it->data->model);

    it->shader = ry_newShader(gameShader);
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

mfloat_t randf(mfloat_t a, mfloat_t b) {
    return a + (b - a) * ((mfloat_t)rand() / (mfloat_t)RAND_MAX);
}

// drop a drone somewhere on the ring around the player
void spawnDrone(struct drone_state *d) {
    mfloat_t a = randf(0, (mfloat_t)M_PI * 2);
    mfloat_t r = randf(DRONE_SPAWN_DIST, DRONE_SPAWN_DIST * 1.6f);

    d->hu = playerU() + cos(a) * r;
    d->hv = playerV() + sin(a) * r;
    d->alt = TERRAIN_Y + terrainHeight(d->hu, d->hv) + DRONE_HOVER;
    d->phase = randf(0, (mfloat_t)M_PI * 2);
    d->alive = 1;
}

// light an impact: bright flash inside a dust ball, sized and tinted by what was hit
void spawnBurst(const mfloat_t *pos, mfloat_t size, mfloat_t dur,
    mfloat_t fr, mfloat_t fg, mfloat_t fb, mfloat_t dr, mfloat_t dg, mfloat_t db) {
    for (int i = 0; i < BURST_COUNT; i += 1) {
        struct burst_state *b = &g_bursts[i];
        if (b->life > 0) {
            continue;
        }

        b->life = dur;
        b->dur = dur;
        b->size = size;
        glm_vec3_copy((mfloat_t *)pos, b->pos);
        b->pos[1] += size * 0.45f; // sit it on the surface instead of half inside it
        glm_vec3_copy((vec3){ fr, fg, fb }, b->ftint);
        glm_vec3_copy((vec3){ dr, dg, db }, b->dtint);
        return;
    }
}

// stretch a beam from the muzzle to the impact point
void spawnBeam(const mfloat_t *from, const mfloat_t *to,
    mfloat_t radius, mfloat_t r, mfloat_t g, mfloat_t bl) {
    struct beam_state *beam = NULL;
    for (int i = 0; i < BEAM_COUNT; i += 1) {
        if (g_beams[i].life <= 0) {
            beam = &g_beams[i];
            break;
        }
    }
    if (!beam) {
        beam = &g_beams[0]; // recycle the oldest slot rather than drop the shot
    }

    vec3 dir;
    glm_vec3_sub((mfloat_t *)to, (mfloat_t *)from, dir);
    mfloat_t len = glm_vec3_norm(dir);
    if (len < 1e-5) {
        return;
    }
    glm_vec3_divs(dir, len, dir);

    glm_vec3_copy((mfloat_t *)from, beam->from);
    glm_vec3_copy(dir, beam->dir);
    beam->len = len;
    beam->radius = radius;
    glm_vec3_copy((vec3){ r, g, bl }, beam->tint);
    beam->life = BEAM_LIFE;
}

void resetGame(void) {
    g_score = 0;
    g_health = START_HEALTH;
    g_ammo = MAG_SIZE;
    g_reload_left = 0;
    g_game_over = 0;
    g_hitmark = 0;

    g_scroll_u = g_scroll_v = 0;
    g_yaw = 0;
    g_pitch = 0;

    g_eye_y = TERRAIN_Y + terrainHeight(playerU(), playerV()) + EYE_HEIGHT;
    g_vel_y = 0;
    g_airborne = 0;
    g_fire_cool = 0;
    g_flash = 0;
    g_bob = 0;

    for (int i = 0; i < DRONE_COUNT; i += 1) {
        spawnDrone(&g_drones[i]);
        // push the opening wave out in a staggered ring so they trickle in
        mfloat_t back = 1.0f + (mfloat_t)i * 0.55f;
        g_drones[i].hu = playerU() + (g_drones[i].hu - playerU()) * back;
        g_drones[i].hv = playerV() + (g_drones[i].hv - playerV()) * back;
        g_drones[i].alt = TERRAIN_Y + terrainHeight(g_drones[i].hu, g_drones[i].hv) + DRONE_HOVER;
    }

    for (int i = 0; i < BURST_COUNT; i += 1) {
        g_bursts[i].life = 0;
    }

    for (int i = 0; i < BEAM_COUNT; i += 1) {
        g_beams[i].life = 0;
    }

    g_world_ready = 1;
}

void *fragmentStart(struct _fbg *fbg) {
    struct _fragment_user_data *fud = calloc(1, sizeof(struct _fragment_user_data));

    fud->fbg = fbg;

    srand((unsigned int)time(NULL));

    enum RY_RENDERER_OPTIONS options = RY_ENABLE_RENDER_BUFFER | RY_ENABLE_DEPTH_BUFFER | RY_ENABLE_RASTERIZER_BUFFER;
    fud->renderer = ry_newRenderer(fbg->width, fbg->height, options);

    clearSky(fud->renderer, 0, 65);

    fud->camera = ry_newCamera(65, (mfloat_t)fbg->width / (mfloat_t)fbg->height, 0.01, 1000);
    glm_vec3_copy((vec3){ 0, 0, 0 }, fud->camera->position);
    glm_vec3_copy((vec3){ 0, 0, -1 }, fud->camera->target);
    glm_vec3_copy((vec3){ 0, 1, 0 }, fud->camera->up);
    ry_updCameraLookAt(fud->camera, fud->camera->position, fud->camera->target, fud->camera->up);

    fud->scene = ry_newSceneNode();

    fud->task = fbg->task_id;
    fud->paints_sky = TASK_OWNS(fud->task, TASK_WORLD);

    if (TASK_OWNS(fud->task, TASK_WORLD)) {
    // the desert (realtime, bumped resolution; G cycles its render mode)
    fud->terrain = addGridObject(fud, fud->scene, terrainEval, NULL,
        g_terrain_step, 0,
        1, 1, 1, 0,
        FILL, NORMAL, 0, 1,
        (vec3){ 0, TERRAIN_Y, 0 }, (vec3){ TERRAIN_SCALE, 1, TERRAIN_SCALE }, (vec3){ 0, 0, 0 });
    fud->terrain->shader->side = BACK;
    fud->terrain->data->normal_sign = -1; // plane tangents cross points down
    fud->terrain->data->sand = 1;
    fud->terrain->data->normal_eps = TERRAIN_NORMAL_EPS;
    fud->terrain->data->specular = 0.11;  // wide and weak: a sheen, not a highlight
    fud->terrain->data->spec_power = 20;
    // A powder scatters light a long way round its own terminator, and here that
    // is worth more than realism: the sand meets the shadow line at a grazing
    // angle over most of the frame, so a hard terminator lands ON the dice
    // lattice -- one quad lit, its neighbour clamped to zero -- and the near sand
    // facets. Wrapping it wide spreads that transition over a dozen quads.
    fud->terrain->data->wrap = 0.55;
    // interpolated shading on the sand by default: a micropolygon of ground seen
    // at a grazing angle is a sliver thirty pixels long, and one flat value held
    // across it is the faceting you can see on the near sand. H switches back
    fud->terrain->shader->shading = SMOOTH;
    fud->terrain->data->shade_offset = 0;
    // the geometry keeps the ripples, the normal is differentiated from the dunes
    // alone and gets its ripples analytically instead (see rippleSlope)
    fud->terrain->data->eval_geom = terrainEvalDunes;
    fud->terrain->data->eval_user_data = NULL;

    // The sun. It used to be fourteen degrees across -- twenty eight times the
    // real thing -- which is why it read as a hot air balloon parked over the
    // desert. This one is about two and a half degrees, hung forty units out so
    // it is unambiguously part of the sky, and the SIZE it used to have is now
    // the glow painted around it in clearSky(). A small hard disc in a big soft
    // glow is what a sun in dust actually looks like.
    const mfloat_t sun_r = SUN_DIST * SUN_ANGULAR;

    fud->sun = addGridObject(fud, fud->scene, sphereEvalW, NULL,
        1.0 / 16.0, 0,
        1.0, 0.93, 0.80, 1,
        FILL, ADDITIVE, 1, 0.95,
        (vec3){ 0, 0, 0 }, (vec3){ sun_r, sun_r, sun_r }, (vec3){ 0, 0, 0 });
    fud->sun->data->no_fog = 1;
    fud->sun->data->glow = 1;
    fud->sun->data->glow_falloff = 0.22; // a disc, only softened right at the limb
    fud->sun->shader->shading = SMOOTH;  // interpolate the limb falloff, FLAT bands it
    // ---- the oases ----
    for (int o = 0; o < OASIS_SLOTS; o += 1) {
        struct oasis *oa = &fud->oases[o];

        oa->node = ry_newSceneNode();
        ry_addSceneNode(fud->scene, oa->node);
        oa->rad = 0.30f;

        // the water: dark, flat, and the only specular thing for a mile. the
        // fresnel mix in the shader turns the far side of it into a mirror of
        // the sky, which is the whole reason a pool reads as wet
        // the base colour is the BOTTOM: an oasis pool is a hand deep over sand,
        // so what you see looking straight down is wet sand, not black water. a
        // dark blue disc in a desert reads as a hole in the ground
        oa->pool = addGridObject(fud, oa->node, poolEval, NULL,
            1.0 / 40.0, 4,
            0.085, 0.078, 0.052, 0,
            FILL, NORMAL, 0, 1,
            (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, (vec3){ 0, 0, 0 });
        // tight and strong: on a flat mirror a broad lobe is one enormous ellipse
        // sitting in the middle of the pond, but on a chop it breaks into glints
        oa->pool->data->specular = 3.0;
        oa->pool->data->spec_power = 900;
        oa->pool->data->water = 1;
        oa->pool->data->normal_eps = 1.0 / 300.0; // wide enough to sit on the chop

        for (int i = 0; i < OASIS_PALMS; i += 1) {
            struct palm_conf *pc = &oa->palm[i];
            const mfloat_t f = (mfloat_t)(o * 7 + i) * 1.7f + 2.0f;

            pc->h = 0.145f + duneHash(o * 31 + i, 5) * 0.085f;
            pc->rad = 0.0075f + duneHash(o * 17 + i, 9) * 0.0030f;
            pc->lean = (duneHash(o * 13 + i, 3) - 0.5f) * 0.055f;
            pc->seed = f;

            oa->trunk[i] = addGridObject(fud, oa->node, palmTrunkEval, pc,
                1.0 / 10.0, 5,
                0.235, 0.170, 0.105, 0,
                FILL, NORMAL, 0, 1,
                (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, (vec3){ 0, 0, 0 });
            oa->trunk[i]->data->specular = 0.25;

            oa->crown[i] = addGridObject(fud, oa->node, palmCrownEval, pc,
                1.0 / 26.0, 5,
                0.075, 0.125, 0.042, 0,
                FILL, NORMAL, 0, 1,
                (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, (vec3){ 0, 0, 0 });
            oa->crown[i]->data->specular = 0.6;
            // a frond is one cell thick: light goes through it, and a backlit
            // palm against a low sun is most of what an oasis looks like
            oa->crown[i]->data->wrap = 0.45;
            oa->crown[i]->data->flip_normal = 1;
            oa->crown[i]->shader->side = DOUBLE;
        }

        for (int i = 0; i < OASIS_ROCKS; i += 1) {
            oa->rock_seed[i] = duneHash(o * 23 + i, 11) * 12.0f;

            oa->rock[i] = addGridObject(fud, oa->node, rockEval, &oa->rock_seed[i],
                1.0 / 10.0, 6,
                0.255, 0.205, 0.150, 0,
                FILL, NORMAL, 0, 1,
                (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, (vec3){ 0, 0, 0 });
            oa->rock[i]->data->specular = 0.35;
        }
    }
    } // TASK_WORLD

    // saucers : lens hull + glass dome + additive underglow ring, each on its own node
    if (TASK_OWNS(fud->task, TASK_SAUCERS))
    for (int i = 0; i < DRONE_COUNT; i += 1) {
        struct drone *d = &fud->drones[i];

        d->node = ry_newSceneNode();
        ry_addSceneNode(fud->scene, d->node);

        d->hull = addGridObject(fud, d->node, saucerHullEval, NULL,
            1.0 / 18.0, 4,
            0.46, 0.48, 0.52, 0,
            FILL, NORMAL, 0, 1,
            (vec3){ 0, 0, 0 }, (vec3){ 0.050, 0.012, 0.050 }, (vec3){ 0, 0, 0 });
        d->hull->data->specular = 2.2; // polished metal rim catches the sun

        d->dome = addGridObject(fud, d->node, saucerDomeEval, NULL,
            1.0 / 14.0, 5,
            0.55, 0.75, 0.80, 0,
            FILL, NORMAL, 0, 1,
            (vec3){ 0, 0.005, 0 }, (vec3){ 0.022, 0.018, 0.022 }, (vec3){ 0, 0, 0 });
        d->dome->data->specular = 3.0;

        d->ring = addGridObject(fud, d->node, saucerRingEval, NULL,
            1.0 / 16.0, 5,
            1.0, 0.45, 0.20, 1,
            FILL, ADDITIVE, 1, 0.8,
            (vec3){ 0, -0.010, 0 }, (vec3){ 0.036, 0.007, 0.036 }, (vec3){ 0, 0, 0 });
        d->ring->shader->shading = SMOOTH;
    }

    // shot beams : thin additive cylinders stretched from the muzzle to the impact
    if (TASK_OWNS(fud->task, TASK_WORLD))
    for (int i = 0; i < BEAM_COUNT; i += 1) {
        struct beam *b = &fud->beams[i];

        b->node = ry_newSceneNode();
        ry_addSceneNode(fud->scene, b->node);

        b->vis = addGridObject(fud, b->node, beamEval, NULL,
            1.0 / 8.0, 0,
            1.0, 0.35, 0.30, 1,
            FILL, ADDITIVE, 1, 0,
            (vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, (vec3){ 0, 0, 0 });
        b->vis->grid->step_v = 1.0 / 2.0; // two segments along the length is plenty
        b->vis->shader->shading = SMOOTH;
    }

    // impacts : a fast bright flash inside a slower dust ball
    if (TASK_OWNS(fud->task, TASK_WORLD))
    for (int i = 0; i < BURST_COUNT; i += 1) {
        fud->bursts[i].flash = addGridObject(fud, fud->scene, sphereEvalW, NULL,
            1.0 / 10.0, 4,
            1.0, 0.72, 0.35, 1,
            FILL, ADDITIVE, 1, 0,
            (vec3){ 0, -10, 0 }, (vec3){ 0.001, 0.001, 0.001 }, (vec3){ 0, 0, 0 });
        fud->bursts[i].flash->data->glow = 1;
        fud->bursts[i].flash->data->glow_falloff = 0.55;
        fud->bursts[i].flash->shader->shading = SMOOTH;

        fud->bursts[i].dust = addGridObject(fud, fud->scene, sphereEvalW, NULL,
            1.0 / 10.0, 4,
            0.60, 0.42, 0.24, 1,
            FILL, ADDITIVE, 1, 0,
            (vec3){ 0, -10, 0 }, (vec3){ 0.001, 0.001, 0.001 }, (vec3){ 0, 0, 0 });
        fud->bursts[i].dust->data->glow = 1;
        fud->bursts[i].dust->data->glow_falloff = 1.6;
        fud->bursts[i].dust->shader->shading = SMOOTH;
    }

    // muzzle flash: a small additive puff hung in front of the eye
    if (TASK_OWNS(fud->task, TASK_WORLD))
    fud->muzzle = addGridObject(fud, fud->scene, sphereEvalW, NULL,
        1.0 / 8.0, 6,
        1.0, 0.8, 0.45, 1,
        FILL, ADDITIVE, 1, 0,
        (vec3){ 0, -10, 0 }, (vec3){ 0.02, 0.02, 0.02 }, (vec3){ 0, 0, 0 });
    if (fud->muzzle) {
        fud->muzzle->data->glow = 1;
        fud->muzzle->data->glow_falloff = 0.7;
        fud->muzzle->shader->shading = SMOOTH;
    }

    // the world is simulated on the main thread; the first renderer to come up seeds it
    if (!g_world_ready) {
        resetGame();
    }

    fud->last_time = 0;
    fud->frame = 0;

    return fud;
}

// ---- simulation : runs ONCE per frame on the main thread, before the render
// fragments are released, so every renderer sees one identical, stable world ----
void simulate(mfloat_t dt) {
    if (g_restart) {
        g_restart = 0;
        resetGame();
    }

    if (!g_world_ready) {
        return;
    }

    // the player never leaves the world origin; the desert scrolls underneath instead
    const mfloat_t cy = cos(g_yaw), sy = sin(g_yaw);
    glm_vec3_copy((vec3){ sy, 0, -cy }, g_forward);
    glm_vec3_copy((vec3){ cy, 0, sy }, g_right);

    if (!g_game_over) {
        vec3 step = { 0, 0, 0 };
        glm_vec3_muladds(g_forward, (mfloat_t)g_move_f * WALK_SPEED * dt, step);
        glm_vec3_muladds(g_right, (mfloat_t)g_move_r * STRAFE_SPEED * dt, step);

        // world units -> heightmap units (one unit of u spans 2 * TERRAIN_SCALE world units)
        g_scroll_u += step[0] / (2 * TERRAIN_SCALE);
        g_scroll_v += step[2] / (2 * TERRAIN_SCALE);

        if (g_move_f || g_move_r) {
            g_bob += dt * 9.0f;
        }
    }

    // What the current dice rate can carry (T changes it under us). Interpolated
    // shading reconstructs between the samples instead of holding each one flat,
    // which buys about a factor of two in usable frequency -- so H does not just
    // smooth the sand, it also lets the sand say more.
    const mfloat_t carry = g_shading_smooth ? g_terrain_step * 0.5f : g_terrain_step;

    g_ripple_lod[0] = rippleLod(RIPPLE_F1, carry);
    g_ripple_lod[1] = rippleLod(RIPPLE_F2, carry);

    // grid-snapped scrolling: whole cells go into the eval offset, the fractional
    // cell translates the terrain object (world position stays exactly continuous)
    g_scroll_u_snap = floor(g_scroll_u / g_terrain_step) * g_terrain_step;
    g_scroll_v_snap = floor(g_scroll_v / g_terrain_step) * g_terrain_step;
    g_frac_u = g_scroll_u - g_scroll_u_snap;
    g_frac_v = g_scroll_v - g_scroll_v_snap;

    // the eye rides the very same displacement function that draws the sand
    mfloat_t ground = TERRAIN_Y + terrainHeight(playerU(), playerV());
    mfloat_t stand = ground + EYE_HEIGHT;

    if (g_jump) {
        g_jump = 0;
        if (!g_airborne && !g_game_over) {
            g_vel_y = JUMP_SPEED;
            g_airborne = 1;
        }
    }

    if (g_airborne) {
        g_vel_y -= GRAVITY * dt;
        g_eye_y += g_vel_y * dt;

        if (g_eye_y <= stand) {
            g_eye_y = stand;
            g_vel_y = 0;
            g_airborne = 0;
        }
    } else {
        mfloat_t want_eye = stand + 0.006f * sin(g_bob);
        g_eye_y += (want_eye - g_eye_y) * fmin(14.0f * dt, 1);

        // stepping off a crest drops you rather than gliding down
        if (g_eye_y - stand > EYE_HEIGHT * 0.9f) {
            g_airborne = 1;
            g_vel_y = 0;
        }
    }

    glm_vec3_copy((vec3){ 0, g_eye_y, 0 }, g_eye);
    glm_vec3_copy((vec3){
        g_forward[0] * cos(g_pitch),
        sin(g_pitch),
        g_forward[2] * cos(g_pitch)
    }, g_aim);
    glm_vec3_normalize(g_aim);

    // ---- weapon ----
    if (g_fire_cool > 0) {
        g_fire_cool -= dt;
    }

    if (g_reload_left > 0) {
        g_reload_left -= dt;
        if (g_reload_left <= 0) {
            g_reload_left = 0;
            g_ammo = MAG_SIZE;
        }
    }

    if (g_reload && g_reload_left <= 0 && g_ammo < MAG_SIZE) {
        g_reload_left = RELOAD_TIME;
    }
    g_reload = 0;

    int fired = 0;
    if (g_fire) {
        g_fire = 0;

        if (!g_game_over && g_fire_cool <= 0 && g_reload_left <= 0) {
            if (g_ammo > 0) {
                g_ammo -= 1;
                g_fire_cool = FIRE_COOLDOWN;
                g_flash = 0.06f;
                fired = 1;

                if (g_ammo == 0) {
                    g_reload_left = RELOAD_TIME; // auto reload on empty
                }
            } else {
                g_reload_left = RELOAD_TIME;
            }
        }
    }

    // ---- saucers ----
    for (int i = 0; i < DRONE_COUNT; i += 1) {
        struct drone_state *d = &g_drones[i];

        if (!d->alive) {
            continue;
        }

        d->phase += dt * 2.2f;
        d->spin += dt * 95.0f;

        if (!g_game_over) {
            // drift in on the player, weaving as they come
            mfloat_t du = playerU() - d->hu;
            mfloat_t dv = playerV() - d->hv;
            mfloat_t len = sqrt(du * du + dv * dv);
            if (len > 1e-5) {
                du /= len;
                dv /= len;
            }

            mfloat_t weave = sin(d->phase) * 0.55f;
            mfloat_t sp = DRONE_SPEED * (1.0f + (mfloat_t)g_score * 0.03f) / (2 * TERRAIN_SCALE) * dt;
            d->hu += (du - dv * weave) * sp;
            d->hv += (dv + du * weave) * sp;
        }

        mfloat_t want_alt = TERRAIN_Y + terrainHeight(d->hu, d->hv) + DRONE_HOVER + 0.03f * sin(d->phase * 1.7f);
        d->alt += (want_alt - d->alt) * fmin(6.0f * dt, 1);

        if (g_game_over) {
            continue;
        }

        vec3 pos, to;
        terrainWorld(d->hu, d->hv, pos);
        pos[1] = d->alt;
        glm_vec3_sub(pos, g_eye, to);

        if (glm_vec3_norm(to) < DRONE_TOUCH) {
            g_health -= DRONE_DPS * dt;
            if (g_health <= 0) {
                g_health = 0;
                g_game_over = 1;
            }
        }
    }

    // hitscan: the closest saucer inside the aim cone goes down, otherwise the shot
    // lands in the sand; either way the beam is drawn to whatever stopped it
    if (fired) {
        // the beam leaves a little below and to the right of the eye, like a held weapon
        vec3 muzzle = {
            g_eye[0] + g_aim[0] * 0.30f + g_right[0] * 0.045f,
            g_eye[1] + g_aim[1] * 0.30f - 0.030f,
            g_eye[2] + g_aim[2] * 0.30f + g_right[2] * 0.045f
        };

        int best = -1;
        mfloat_t best_dist = DRONE_HIT_RANGE;

        for (int i = 0; i < DRONE_COUNT; i += 1) {
            struct drone_state *d = &g_drones[i];
            if (!d->alive) {
                continue;
            }

            vec3 pos, to;
            terrainWorld(d->hu, d->hv, pos);
            pos[1] = d->alt;
            glm_vec3_sub(pos, g_eye, to);

            mfloat_t dist = glm_vec3_norm(to);
            if (dist > best_dist || dist < 1e-4) {
                continue;
            }

            glm_vec3_divs(to, dist, to);
            if (glm_vec3_dot(to, g_aim) < DRONE_HIT_CONE) {
                continue;
            }

            best = i;
            best_dist = dist;
        }

        if (best >= 0) {
            struct drone_state *d = &g_drones[best];

            vec3 pos;
            terrainWorld(d->hu, d->hv, pos);
            pos[1] = d->alt;

            spawnBeam(muzzle, pos, 0.0016f, 1.0f, 0.30f, 0.16f);
            spawnBurst(pos, 0.155f, 0.50f, 1.0f, 0.92f, 0.70f, 1.0f, 0.45f, 0.16f);

            g_score += 1;
            g_hitmark = 0.14f;

            spawnDrone(d); // a fresh one drifts in from the haze
        } else {
            vec3 hit;
            if (raycastTerrain(g_eye, g_aim, DRONE_HIT_RANGE, hit)) {
                spawnBeam(muzzle, hit, 0.0013f, 1.0f, 0.26f, 0.14f);
                spawnBurst(hit, 0.060f, 0.40f, 1.0f, 0.66f, 0.32f, 0.62f, 0.44f, 0.26f);
            } else {
                vec3 far_end = {
                    g_eye[0] + g_aim[0] * DRONE_HIT_RANGE,
                    g_eye[1] + g_aim[1] * DRONE_HIT_RANGE,
                    g_eye[2] + g_aim[2] * DRONE_HIT_RANGE
                };
                spawnBeam(muzzle, far_end, 0.0013f, 1.0f, 0.26f, 0.14f);
            }
        }
    }

    if (g_hitmark > 0) {
        g_hitmark -= dt;
    }

    for (int i = 0; i < BURST_COUNT; i += 1) {
        if (g_bursts[i].life > 0) {
            g_bursts[i].life -= dt;
        }
    }

    for (int i = 0; i < BEAM_COUNT; i += 1) {
        if (g_beams[i].life > 0) {
            g_beams[i].life -= dt;
        }
    }

    if (g_flash > 0) {
        g_flash -= dt;
    }

    // the sun is directional (see applyLighting) so there is no position to
    // carry; the muzzle flash just leans on the whole key for a frame or two
    light.power = sun_power + (g_flash > 0 ? 0.35f : 0);
}

// ---- pose this renderer's own objects from the shared world, then draw ----
void fragment(struct _fbg *fbg, void *user_data) {
    struct _fragment_user_data *fud = (struct _fragment_user_data *)user_data;

    if (!g_world_ready) {
        return;
    }

    // the world is advanced here, by the fragment that owns it, so nothing reads it
    // while it changes (see the TASK_COUNT note : the main thread has no safe window)
    if (fud->task == TASK_WORLD) {
        double now = glfwGetTime();
        mfloat_t dt = fud->last_time > 0 ? (mfloat_t)(now - fud->last_time) : 0.016f;
        dt = dt > 0.1f ? 0.1f : dt;
        fud->last_time = now;

        g_time += dt;
        simulate(dt);
    }

    // camera (every renderer needs it, they must agree exactly)
    vec3 look = { g_eye[0] + g_aim[0], g_eye[1] + g_aim[1], g_eye[2] + g_aim[2] };
    glm_vec3_copy(g_eye, fud->camera->position);
    ry_updCameraLookAt(fud->camera, g_eye, look, (vec3){ 0, 1, 0 });

    // ---- put the oases where the oases are ----
    // The field tiles, so a site at (ou, ov) exists at every tile offset. Walk
    // the nine tiles around the player, take the nearest few, and pose the two
    // built groups on them. Nothing is created or destroyed while the game runs.
    if (fud->oases[0].node) {
        const mfloat_t pu = playerU(), pv = playerV();
        const mfloat_t period = 1.0f / TERRAIN_FEATURE;

        mfloat_t bu[OASIS_SLOTS], bv[OASIS_SLOTS], bd[OASIS_SLOTS];
        for (int k = 0; k < OASIS_SLOTS; k += 1) {
            bd[k] = 1e9f;
            bu[k] = bv[k] = 0;
        }

        // Each site is offered ONCE. There used to be a nine tile loop around
        // this, which was not just redundant -- rounding to the nearest copy
        // already lands on the same point whichever tile you start from -- it was
        // wrong: the same site was inserted nine times, so it took the first slot
        // and then, on the next identical distance, the second one as well. Both
        // oases were posed on the same place, and everything in them was drawn
        // twice: two ponds in the same hole, two of every palm.
        for (int k = 0; k < OASES; k += 1) {
            mfloat_t ou, ov, orad;
            oasisSite(k, &ou, &ov, &orad);

            // the field tiles, so take the copy of the site nearest the player
            const mfloat_t su = ou * period, sv = ov * period;
            const mfloat_t cu = su + floor((pu - su) / period + 0.5f) * period;
            const mfloat_t cv = sv + floor((pv - sv) / period + 0.5f) * period;

            const mfloat_t du = cu - pu, dv = cv - pv;
            const mfloat_t d2 = du * du + dv * dv;

            for (int sl = 0; sl < OASIS_SLOTS; sl += 1) {
                if (d2 < bd[sl]) {
                    for (int m = OASIS_SLOTS - 1; m > sl; m -= 1) {
                        bd[m] = bd[m - 1]; bu[m] = bu[m - 1]; bv[m] = bv[m - 1];
                    }
                    bd[sl] = d2; bu[sl] = cu; bv[sl] = cv;
                    break;
                }
            }
        }

        for (int sl = 0; sl < OASIS_SLOTS; sl += 1) {
            struct oasis *oa = &fud->oases[sl];
            if (!oa->node) {
                continue;
            }

            vec3 c;
            terrainWorld(bu[sl], bv[sl], c);

            glm_mat4_identity(oa->node->transform);
            glm_translate(oa->node->transform, (vec3){ c[0], 0, c[2] });

            // The water sits at the bottom of the basin, and is flat, which is
            // the one honest way to say "this is a liquid" in a desert. Its level
            // is the LOWEST ground anywhere on its own rim, sampled at the radius
            // the disc actually has -- sample it closer in and the disc reaches
            // out past where you measured, drives itself into the rising sand and
            // leaves a hard elliptical cut across the basin wall.
            const mfloat_t pool_r = 0.24f;

            mfloat_t low = 1e9f;
            for (int k = 0; k < 12; k += 1) {
                const mfloat_t a = (mfloat_t)k / 12.0f * 6.2832f;
                const mfloat_t g = groundAt(c[0] + cos(a) * pool_r, c[2] + sin(a) * pool_r);
                if (g < low) { low = g; }
            }

            const mfloat_t water = low - 0.002f;

            glm_vec3_copy((vec3){ 0, water, 0 }, oa->pool->obj->position);
            glm_vec3_copy((vec3){ pool_r, 1, pool_r }, oa->pool->obj->scale);
            ry_updateObject(oa->pool->obj, oa->pool->obj->position,
                oa->pool->obj->scale, oa->pool->obj->rotation);

            // the palms stand round the rim, out of the water
            for (int i = 0; i < OASIS_PALMS; i += 1) {
                const mfloat_t a = ((mfloat_t)i / OASIS_PALMS) * 6.2832f
                                 + duneHash(sl * 5 + i, 7) * 1.1f;
                const mfloat_t r = 0.30f + duneHash(sl * 9 + i, 13) * 0.14f;

                const mfloat_t px = cos(a) * r, pz = sin(a) * r;
                const mfloat_t py = groundAt(c[0] + px, c[2] + pz) - 0.004f;

                glm_vec3_copy((vec3){ px, py, pz }, oa->trunk[i]->obj->position);
                ry_updateObject(oa->trunk[i]->obj, oa->trunk[i]->obj->position,
                    oa->trunk[i]->obj->scale, oa->trunk[i]->obj->rotation);

                glm_vec3_copy((vec3){ px, py, pz }, oa->crown[i]->obj->position);
                ry_updateObject(oa->crown[i]->obj, oa->crown[i]->obj->position,
                    oa->crown[i]->obj->scale, oa->crown[i]->obj->rotation);
            }

            for (int i = 0; i < OASIS_ROCKS; i += 1) {
                const mfloat_t a = duneHash(sl * 3 + i, 17) * 6.2832f;
                const mfloat_t r = 0.22f + duneHash(sl * 11 + i, 19) * 0.26f;
                const mfloat_t sc = 0.016f + duneHash(sl * 7 + i, 23) * 0.020f;

                const mfloat_t px = cos(a) * r, pz = sin(a) * r;
                const mfloat_t py = groundAt(c[0] + px, c[2] + pz) - sc * 0.35f;

                glm_vec3_copy((vec3){ px, py, pz }, oa->rock[i]->obj->position);
                glm_vec3_copy((vec3){ sc, sc, sc }, oa->rock[i]->obj->scale);
                ry_updateObject(oa->rock[i]->obj, oa->rock[i]->obj->position,
                    oa->rock[i]->obj->scale, oa->rock[i]->obj->rotation);
            }
        }
    }

    if (fud->terrain) {
        // the dice rate can be cycled at runtime (T)
        if (fud->terrain->grid->step_u != g_terrain_step) {
            fud->terrain->grid->step_u = g_terrain_step;
            fud->terrain->grid->step_v = g_terrain_step;
            fud->terrain->data->shade_offset =
                g_shading_smooth ? 0 : g_terrain_step * 0.5f;
        }

        ry_updateObject(fud->terrain->obj,
            (vec3){ -g_frac_u * 2 * TERRAIN_SCALE, TERRAIN_Y, -g_frac_v * 2 * TERRAIN_SCALE }, NULL, NULL);
    }

    // the sun rides with the eye at a fixed bearing, which is what being forty
    // units out instead of a hundred and fifty million kilometres costs you
    if (fud->sun) {
        vec3 sp = {
            g_eye[0] + sun_dir[0] * SUN_DIST,
            g_eye[1] + sun_dir[1] * SUN_DIST,
            g_eye[2] + sun_dir[2] * SUN_DIST
        };
        ry_updateObject(fud->sun->obj, sp, NULL, NULL);
    }

    // saucers
    for (int i = 0; i < DRONE_COUNT; i += 1) {
        struct drone *vis = &fud->drones[i];
        if (!vis->node) {
            continue;
        }

        const struct drone_state *d = &g_drones[i];

        vec3 pos;
        terrainWorld(d->hu, d->hv, pos);
        pos[1] = d->alt;

        mfloat_t yaw = atan2(-pos[0], -pos[2]); // face the player

        glm_mat4_identity(vis->node->transform);
        glm_translate(vis->node->transform, pos);
        glm_rotate_y(vis->node->transform, yaw, vis->node->transform);
        glm_rotate_z(vis->node->transform, sin(d->phase * 1.3f) * 0.16f, vis->node->transform);
        glm_rotate_x(vis->node->transform, cos(d->phase * 1.1f) * 0.12f, vis->node->transform);

        ry_updateObject(vis->hull->obj, NULL, NULL, (vec3){ 0, d->spin, 0 });
        vis->ring->data->alpha = 0.55f + 0.30f * sin(d->phase * 4.0f);
    }

    // impacts: the flash snaps out fast and small, the dust keeps swelling behind it
    for (int i = 0; i < BURST_COUNT; i += 1) {
        struct burst *vis = &fud->bursts[i];
        if (!vis->flash) {
            continue;
        }

        const struct burst_state *b = &g_bursts[i];

        if (b->life > 0) {
            mfloat_t k = 1.0f - b->life / b->dur; // 0 -> 1
            k = k < 0 ? 0 : (k > 1 ? 1 : k);

            glm_vec3_copy((mfloat_t *)b->ftint, vis->flash->data->tint);
            glm_vec3_copy((mfloat_t *)b->dtint, vis->dust->data->tint);

            // flash: over in the first third, shrinking as it dies
            mfloat_t fk = k / 0.34f;
            fk = fk > 1 ? 1 : fk;
            mfloat_t fs = b->size * (0.55f + 0.55f * fk);
            vis->flash->data->alpha = 0.95f * (1.0f - fk) * (1.0f - fk);
            ry_updateObject(vis->flash->obj, (mfloat_t *)b->pos, (vec3){ fs, fs, fs }, NULL);

            // dust: swells the whole way out and thins as it goes
            mfloat_t ds = b->size * (0.35f + 0.95f * k);
            vis->dust->data->alpha = 0.70f * (1.0f - k);
            ry_updateObject(vis->dust->obj, (mfloat_t *)b->pos, (vec3){ ds, ds, ds }, NULL);
        } else {
            // alpha 0 is discarded by the alpha test before rasterization
            vis->flash->data->alpha = 0;
            vis->dust->data->alpha = 0;
            ry_updateObject(vis->flash->obj, NULL, (vec3){ 0.001f, 0.001f, 0.001f }, NULL);
            ry_updateObject(vis->dust->obj, NULL, (vec3){ 0.001f, 0.001f, 0.001f }, NULL);
        }
    }

    // beams: a short bright streak that fades out where it landed
    for (int i = 0; i < BEAM_COUNT; i += 1) {
        struct beam *vis = &fud->beams[i];
        if (!vis->vis) {
            continue;
        }

        const struct beam_state *b = &g_beams[i];

        if (b->life > 0) {
            // an orthonormal basis whose +Y is the beam direction (beamEval runs along +Y)
            vec3 ref = { 0, 1, 0 };
            if (fabs(b->dir[1]) > 0.9) {
                glm_vec3_copy((vec3){ 1, 0, 0 }, ref);
            }
            vec3 bx, bz;
            glm_vec3_cross(ref, (mfloat_t *)b->dir, bx);
            glm_vec3_normalize(bx);
            glm_vec3_cross((mfloat_t *)b->dir, bx, bz);

            glm_mat4_identity(vis->node->transform);
            glm_vec3_copy(bx, vis->node->transform[0]);
            glm_vec3_copy((mfloat_t *)b->dir, vis->node->transform[1]);
            glm_vec3_copy(bz, vis->node->transform[2]);
            glm_vec3_copy((mfloat_t *)b->from, vis->node->transform[3]);

            // the cylinder spans y = 1 -> 0, so scaling y by the length reaches the impact
            ry_updateObject(vis->vis->obj, NULL, (vec3){ b->radius, b->len, b->radius }, NULL);
            glm_vec3_copy((mfloat_t *)b->tint, vis->vis->data->tint);
            vis->vis->data->alpha = 0.9f * (b->life / BEAM_LIFE);
        } else {
            vis->vis->data->alpha = 0;
        }
    }

    // muzzle flash: a puff just off the barrel
    if (fud->muzzle) {
        if (g_flash > 0) {
            mfloat_t k = fmax(g_flash / 0.06f, 0);
            mfloat_t sz = 0.012f + 0.03f * k;
            vec3 mp = {
                g_eye[0] + g_aim[0] * 0.16f + g_right[0] * 0.05f,
                g_eye[1] + g_aim[1] * 0.16f - 0.045f,
                g_eye[2] + g_aim[2] * 0.16f + g_right[2] * 0.05f
            };
            fud->muzzle->data->alpha = 0.9f * k;
            ry_updateObject(fud->muzzle->obj, mp, (vec3){ sz, sz, sz }, NULL);
        } else {
            fud->muzzle->data->alpha = 0;
            ry_updateObject(fud->muzzle->obj, (vec3){ 0, -10, 0 }, NULL, NULL);
        }
    }

    ry_updSceneNode(fud->scene);

    // object -> world matrices for the shading stage (world space lighting)
    for (int i = 0; i < fud->item_count; i += 1) {
        struct game_object *it = &fud->items[i];
        glm_mat4_mul(it->node->world, it->obj->model, it->data->model);
    }

    ry_clrRendererStats(fud->renderer);

    if (fud->paints_sky) {
        clearSky(fud->renderer, g_pitch, fud->camera->fov);
    } else {
        // this renderer only contributes the objects it owns : anywhere it draws
        // nothing it must leave depth 0 so the mix keeps the other renderer's pixel
        ry_clrRendererDepthBuffer(fud->renderer);
        ry_clrRendererRenderBuffer(fud->renderer);
    }
    ry_clrRendererAlphaBuffer(fud->renderer);

    ry_render(fud->renderer, fud->camera, fud->scene);

    fud->frame += 1;
}

void fragmentStop(struct _fbg *fbg, void *user_data) {
    struct _fragment_user_data *fud = (struct _fragment_user_data *)user_data;

    for (int i = 0; i < fud->item_count; i += 1) {
        struct game_object *it = &fud->items[i];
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

// just like _mm256_shuffle_epi8 but shuffle across lanes
// source : https://github.com/clausecker/24puzzle/blob/master/transposition.c#L111C1-L124C2
#if (defined(__x86_64__) || defined(__i386__)) && defined(__AVX2__) && defined(RY_SINGLE_FLOATING_POINT) && defined(RY_OPTIMIZED) && RY_BPP == 3
static __m256i avxShuffle(__m256i p, __m256i q) {
	__m256i fifteen = _mm256_set1_epi8(15), sixteen = _mm256_set1_epi8(16);
	__m256i plo, phi, qlo, qhi;

	plo = _mm256_permute2x128_si256(p, p, 0x00);
	phi = _mm256_permute2x128_si256(p, p, 0x11);

	qlo = _mm256_or_si256(q, _mm256_cmpgt_epi8(q, fifteen));
	qhi = _mm256_sub_epi8(q, sixteen);

	return _mm256_or_si256(_mm256_shuffle_epi8(plo, qlo), _mm256_shuffle_epi8(phi, qhi));
}
#endif

void copyDepthBuffer(struct _fbg *fbg, const mfloat_t *input_depth_buffer, const mfloat_t *output_depth_buffer, unsigned char *output_buffer) {
    mfloat_t min_depth = 1.0f;
    mfloat_t max_depth = 0.0f;
    for (int i = 0; i < fbg->width * fbg->height; i += 1) {
        mfloat_t depth = input_depth_buffer[i];
        if (depth > 0.0f) {
            if (depth < min_depth) min_depth = depth;
            if (depth > max_depth) max_depth = depth;
        }
    }
    mfloat_t depth_range = max_depth - min_depth;

    int di = 0;
    for (int j = 0; j < fbg->size; j += fbg->components) {
        mfloat_t depth = input_depth_buffer[di];

        if (depth > output_depth_buffer[di]) {
            mfloat_t normalized = (depth_range > 0.0f) ? (depth - min_depth) / depth_range : 1.0f;
            unsigned char d = min(255, normalized * 255.0f);
            output_buffer[j+0] = d;
            output_buffer[j+1] = d;
            output_buffer[j+2] = d;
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

#if (defined(__x86_64__) || defined(__i386__)) && defined(__AVX2__) && defined(RY_SINGLE_FLOATING_POINT) && defined(RY_OPTIMIZED)
    const mint_t float_type = sizeof(mfloat_t) / 4;
    const mint_t vec_step = (3 - float_type) * 4;
    const mint_t loop_step = fbg->components * vec_step;
    const mint_t loop_rest = fbg->size % loop_step;
    const mint_t loop_len = fbg->size - loop_rest;
#if RY_BPP == 3
    const __m256i mask_24bpp = _mm256_set_epi8(-1, -1, -1, -1, -1, -1, -1, -1, 28, 28, 28, 24, 24, 24, 20, 20, 20, 16, 16, 16, 12, 12, 12, 8, 8, 8, 4, 4, 4, 0, 0, 0);
#endif
    for (mint_t i = 0; i < loop_len; i += loop_step) {
        // compare z value
        __m256 ymm0 = _mm256_loadu_ps((const mfloat_t *)input_depth_buffer);
        __m256 ymm1 = _mm256_loadu_ps((const mfloat_t *)output_depth_buffer);
        __m256 ymm2 = _mm256_cmp_ps(ymm0, ymm1, _CMP_GT_OS);
#if RY_BPP == 4
        // copy render buffer following mask value
        __m256i ymm3 = _mm256_loadu_si256((const __m256i_u *)input_buffer);
        _mm256_maskstore_epi32((int *)output_buffer, _mm256_castps_si256(ymm2), ymm3);
#else
        __m256i ymm11 = avxShuffle(_mm256_castps_si256(ymm2), mask_24bpp);

        // copy render buffer following mask value
        __m256i ymm3 = _mm256_loadu_si256((const __m256i_u *)input_buffer);
        __m256i ymm12 = _mm256_loadu_si256((const __m256i_u *)output_buffer);
        __m256i ymm13 = _mm256_blendv_epi8(ymm12, ymm3, ymm11);
        _mm256_storeu_si256((__m256i_u *)output_buffer, ymm13);
#endif
        // copy depth
        _mm256_maskstore_ps(output_depth_buffer, _mm256_castps_si256(ymm2), ymm0);

        input_depth_buffer += vec_step;
        output_depth_buffer += vec_step;

        input_buffer += loop_step;
        output_buffer += loop_step;
    }

    // handle arbitrary buffers length; copy rest in case length is not divisible by 24 or 32
    int di = 0;
    for (mint_t i = 0; i < loop_rest; i += fbg->components) {
        mfloat_t depth = input_depth_buffer[di];

        if (depth > output_depth_buffer[di]) {
            output_buffer[i+0] = input_buffer[i+0];
            output_buffer[i+1] = input_buffer[i+1];
            output_buffer[i+2] = input_buffer[i+2];
#if RY_BPP == 4
            output_buffer[i+3] = input_buffer[i+3];
#endif

            output_depth_buffer[di] = depth;
        }

        di += 1;
    }
#else
    int di = 0;
    for (int j = 0; j < fbg->size; j += fbg->components) {
        mfloat_t depth = input_depth_buffer[di];

        if (depth > output_depth_buffer[di]) {
            output_buffer[j+0] = input_buffer[j+0];
            output_buffer[j+1] = input_buffer[j+1];
            output_buffer[j+2] = input_buffer[j+2];

            output_depth_buffer[di] = depth;
        }

        di += 1;
    }
#endif

    stats.tri_count += fud->renderer->stats->tri_count;
    stats.cull_count += fud->renderer->stats->cull_count;
    stats.clip_count += fud->renderer->stats->clip_count;
    stats.skip_count += fud->renderer->stats->skip_count;
}

// ---- hud ----
void drawCrosshair(struct _fbg *fbg) {
    const int cx = fbg->width / 2;
    const int cy = fbg->height / 2;
    const int gap = 5, len = 9;

    unsigned char r = 230, g = 230, b = 210;
    if (g_hitmark > 0) {
        r = 255; g = 90; b = 60;
    }

    fbg_hline(fbg, cx - gap - len, cy, len, r, g, b);
    fbg_hline(fbg, cx + gap, cy, len, r, g, b);
    fbg_vline(fbg, cx, cy - gap - len, len, r, g, b);
    fbg_vline(fbg, cx, cy + gap, len, r, g, b);
    fbg_pixel(fbg, cx, cy, r, g, b);
}

void drawHealthBar(struct _fbg *fbg) {
    const int w = 180, h = 10;
    const int x = 8, y = fbg->height - h - 10;

    fbg_rect(fbg, x - 1, y - 1, w + 2, h + 2, 40, 30, 24);

    const int fill = (int)((g_health / START_HEALTH) * (mfloat_t)w);
    unsigned char r = 210, g = 160, b = 70;
    if (g_health < 35) {
        r = 220; g = 60; b = 40;
    }
    if (fill > 0) {
        fbg_rect(fbg, x, y, fill, h, r, g, b);
    }
}

int main(int argc, char* argv[]) {
    signal(SIGINT, int_handler);

    fbg = fbg_glfwSetup(800, 600, RY_BPP, "SANDSTORM", 0, 0, 1);
    if (fbg == NULL) {
        return 0;
    }

    glfw_context = fbg->user_context;

    // grab the pointer for mouse look
    glfwSetInputMode(glfw_context->window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);

    loadResources(fbg);

    fbg_createFragment(fbg, fragmentStart, fragment, fragmentStop, TASK_COUNT);

    fbg_setResizeCallback(fbg, onWindowResize);
    onWindowResize(fbg, fbg->width, fbg->height);

    // (the light and the sun direction are set up in loadResources, before the
    // render fragments come up : the first thing they do is paint a sky with it)

    int p_key_was = 0, g_key_was = 0, f_key_was = 0, t_key_was = 0, h_key_was = 0;
    int enter_was = 0, space_was = 0, mouse_was = 0, r_key_was = 0;

    double last_x = 0, last_y = 0;
    int mouse_init = 0;

    do {
        int escapeKey = glfwGetKey(glfw_context->window, GLFW_KEY_ESCAPE);
        if (escapeKey == GLFW_PRESS) {
            break;
        }

        // ---- mouse look ----
        // grabbing the pointer makes the compositor warp it, which arrives as one
        // enormous delta a frame or two in and throws the camera at the sky
        // before the player has touched anything. drop the first few frames, and
        // never accept a jump bigger than a person can make in 16ms
        double mx = 0, my = 0;
        glfwGetCursorPos(glfw_context->window, &mx, &my);
        if (mouse_init < 3) {
            last_x = mx;
            last_y = my;
            mouse_init += 1;
        }

        double dx = mx - last_x, dy = my - last_y;
        const double jump = (double)fbg->width * 0.5;
        if (dx > jump || dx < -jump || dy > jump || dy < -jump) {
            dx = 0;
            dy = 0;
        }

        g_yaw += (mfloat_t)dx * MOUSE_SENS;
        g_pitch -= (mfloat_t)dy * MOUSE_SENS;
        g_pitch = g_pitch < -PITCH_LIMIT ? -PITCH_LIMIT : (g_pitch > PITCH_LIMIT ? PITCH_LIMIT : g_pitch);
        last_x = mx;
        last_y = my;

        // ---- movement ----
        int w = glfwGetKey(glfw_context->window, GLFW_KEY_W) == GLFW_PRESS;
        int s = glfwGetKey(glfw_context->window, GLFW_KEY_S) == GLFW_PRESS;
        int a = glfwGetKey(glfw_context->window, GLFW_KEY_A) == GLFW_PRESS;
        int d = glfwGetKey(glfw_context->window, GLFW_KEY_D) == GLFW_PRESS;
        g_move_f = w - s;
        g_move_r = d - a;

        // ---- fire ----
        int mouse = glfwGetMouseButton(glfw_context->window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS;
        if (mouse && !mouse_was) {
            g_fire = 1;
        }
        mouse_was = mouse;

        int space = glfwGetKey(glfw_context->window, GLFW_KEY_SPACE) == GLFW_PRESS;
        if (space && !space_was) {
            g_jump = 1;
        }
        space_was = space;

        int r_key = glfwGetKey(glfw_context->window, GLFW_KEY_R) == GLFW_PRESS;
        if (r_key && !r_key_was) {
            g_reload = 1;
        }
        r_key_was = r_key;

        int enter = glfwGetKey(glfw_context->window, GLFW_KEY_ENTER) == GLFW_PRESS;
        if (enter && !enter_was && g_game_over) {
            g_restart = 1;
        }
        enter_was = enter;

        // toggles; note : shader changes race the worker thread by a frame which is fine for a demo
        // (D is strafe here, so the depth preview moved to P)
        int p_key = glfwGetKey(glfw_context->window, GLFW_KEY_P) == GLFW_PRESS;
        if (p_key && !p_key_was) {
            show_depth_buffer = !show_depth_buffer;
        }
        p_key_was = p_key;

        int f_key = glfwGetKey(glfw_context->window, GLFW_KEY_F) == GLFW_PRESS;
        if (f_key && !f_key_was) {
            fog_enabled = !fog_enabled;
        }
        f_key_was = f_key;

        // cycle the terrain dice resolution
        int t_key = glfwGetKey(glfw_context->window, GLFW_KEY_T) == GLFW_PRESS;
        if (t_key && !t_key_was) {
            if (g_terrain_step > 1.0 / 128.0 - 1e-9) {
                g_terrain_step = 1.0 / 192.0;
            } else if (g_terrain_step > 1.0 / 192.0 - 1e-9) {
                g_terrain_step = 1.0 / 256.0;
            } else if (g_terrain_step > 1.0 / 256.0 - 1e-9) {
                g_terrain_step = 1.0 / 384.0;
            } else if (g_terrain_step > 1.0 / 384.0 - 1e-9) {
                g_terrain_step = 1.0 / 512.0;
            } else {
                g_terrain_step = 1.0 / 128.0;
            }
        }
        t_key_was = t_key;

        struct _fragment_user_data *fud0 = (struct _fragment_user_data *)fbg->fragments[0]->user_data;
        if (fud0) {
            // FLAT vs SMOOTH on the sand, which is the honest answer to "why is
            // the near ground faceted". It is faceted because that is what a
            // micropolygon IS: one shading sample, held flat, and at a grazing
            // angle a quad of the ground plane lands on the screen as a sliver
            // thirty pixels long. SMOOTH interpolates the corners instead and the
            // facets vanish -- for three shader evaluations per triangle rather
            // than one, which is most of the frame rate. Dicing finer (T) fixes
            // it the REYES way; this key shows you the other way.
            int h_key = glfwGetKey(glfw_context->window, GLFW_KEY_H) == GLFW_PRESS;
            if (h_key && !h_key_was) {
                struct ryShader *ts = fud0->terrain->shader;
                ts->shading = (ts->shading == FLAT) ? SMOOTH : FLAT;
                g_shading_smooth = ts->shading == SMOOTH;

                // shading at the cell CENTER is a flat shading fix; with SMOOTH
                // the corners are the samples and they have to sit on the corners
                fud0->terrain->data->shade_offset =
                    g_shading_smooth ? 0 : g_terrain_step * 0.5f;
            }
            h_key_was = h_key;

            // cycle the terrain render mode (the quad wireframe is depth tested now)
            int g_key = glfwGetKey(glfw_context->window, GLFW_KEY_G) == GLFW_PRESS;
            if (g_key && !g_key_was) {
                struct ryShader *ts = fud0->terrain->shader;
                if (ts->mode == FILL) {
                    ts->mode = WIREFRAME_SIDE1;
                } else if (ts->mode == WIREFRAME_SIDE1) {
                    ts->mode = ALL;
                } else if (ts->mode == ALL) {
                    ts->mode = POINTS;
                } else {
                    ts->mode = FILL;
                }
            }
            g_key_was = g_key;
        }

        fbg_glfwClear();

        fbg_clear(fbg, 0);

        fbg_image(fbg, renderbuffer_image, 0, 0);
        if (show_depth_buffer) {
            fbg_imageScale(fbg, depthbuffer_image, 0, 0, 0.25, 0.25);
        }

        // HUD
        if (!g_game_over) {
            drawCrosshair(fbg);
        }
        drawHealthBar(fbg);

        fbg_writeValue(fbg, 4, 6, 0, 255, 255, 255, "KILLS %i", g_score);
        if (g_reload_left > 0) {
            fbg_write(fbg, "RELOADING", 4, 6 + fbg->current_font.glyph_height);
        } else {
            fbg_writeValue(fbg, 4, 6 + fbg->current_font.glyph_height, 0, 255, 255, 255, "AMMO %i/%i", g_ammo, MAG_SIZE);
        }
        fbg_write(fbg, "FPS:", 4, 6 + fbg->current_font.glyph_height * 2);
        fbg_write(fbg, fbg->fps_char, fbg->current_font.glyph_width * 4 + 4, 6 + fbg->current_font.glyph_height * 2);
        fbg_writeValue(fbg, 4, 6 + fbg->current_font.glyph_height * 3, 0, 255, 255, 255, "TRI %li", stats.tri_count);
        fbg_writeValue(fbg, 4, 6 + fbg->current_font.glyph_height * 4, 0, 255, 255, 255, "DICE 1/%i %s",
            (int)(1.0 / g_terrain_step + 0.5),
            (fud0 && fud0->terrain->shader->shading == SMOOTH) ? "SMOOTH" : "FLAT");

        if (g_game_over) {
            fbg_writeValue(fbg, 0, fbg->height / 2 - fbg->current_font.glyph_height, 2, 255, 255, 255, "OVERRUN - KILLS %i", g_score);
            fbg_writeValue(fbg, 0, fbg->height / 2 + 4, 2, 255, 255, 255, "ENTER TO RESTART");
        }

        memset(&stats, 0, sizeof(struct ryRendererStats)); // reset stats

        if (show_depth_buffer) {
            // clear depthbuffer preview
            fbg_drawInto(fbg, depthbuffer_image->data);
            fbg_clear(fbg, 0);
            fbg_drawInto(fbg, NULL);
        }

        // clear renderbuffer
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
