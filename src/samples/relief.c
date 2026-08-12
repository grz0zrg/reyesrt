/**
 * RELIEF : an MPEG played as geometry.
 *
 * The video is not a texture here. Every frame it decodes, its luminance is
 * fed straight into a realtime grid's eval function as displacement, and the
 * renderer dices the resulting surface into micropolygons from scratch. What
 * you are looking at is the picture as relief -- carved, with real silhouette,
 * real occlusion, and a raking light that has to climb over the bright parts.
 *
 * This is the one thing a REYES pipeline does that nothing else does for free.
 * A displacement map on a GPU is a vertex program running over a mesh somebody
 * chose the density of in advance; here there is no mesh. The dice rate is
 * derived from the projected size of the patch every frame, the surface is
 * built at that rate every frame, and the geometry has no existence between
 * frames at all. The video changes fifty times a second and the model is
 * rebuilt fifty times a second, and neither the renderer nor the sample has to
 * do anything special about that.
 *
 * The same decoded frame does three jobs, which is the pattern the offline
 * samples kept arriving at as well:
 *
 *   1. its luma DISPLACES the grid, in the eval;
 *   2. its colour SHADES the result, in the shader stage;
 *   3. and the shader takes its NORMAL from a finite difference of the very
 *      same eval, so the lighting is of the carved surface rather than of the
 *      flat one underneath it. Nothing here is a bump map.
 *
 * Three ways to look at it, on M : a PLATE seen three-quarters on, a DRUM with
 * the frame wrapped round it, and a FIELD you fly low across, where the picture
 * becomes landscape and the bright parts become hills.
 *
 * Decoding runs on the main thread into a small ring of buffers and the render
 * worker latches one for the duration of its frame, so a decode landing mid
 * render cannot tear the picture in half.
 *
 * Keys : M mode, P palette, W render mode (the dicing is the point, look at it
 *        in wireframe), UP / DOWN relief depth, LEFT / RIGHT dice rate,
 *        I invert the carve (bright-is-high or dark-is-high),
 *        SPACE pause, S skip forward, D depth preview, ESC quit.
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

#define PL_MPEG_IMPLEMENTATION
#include "pl_mpeg.h"

#include "ry.h"

int show_depth_buffer = 0;

struct _fbg *fbg = NULL;
struct _fbg_glfw_context *glfw_context = NULL;

struct _fbg_img *depthbuffer_image = NULL;
mfloat_t *restrict main_depthbuffer = NULL;
struct _fbg_img *renderbuffer_image = NULL;

int keep_running = 1;
void int_handler(int dummy) {
    keep_running = 0;
}

struct _fbg_font *bbfont = NULL;
struct _fbg_img *bb_font_img = NULL;

struct ryRendererStats stats;

// ---- the video ----
// A ring of three. The decoder runs on the main thread and publishes into it;
// the render worker latches whichever buffer is current at the top of its frame
// and holds that pointer until it is done. Two would be enough most of the
// time, which is exactly the problem -- three means the decoder is never
// writing into the one being read, without any locking to get wrong.
#define VBUFS 3

static plm_t *g_plm = NULL;
static unsigned char *g_vbuf[VBUFS] = { NULL, NULL, NULL };
static int g_vw = 0, g_vh = 0;
static volatile int g_vfront = 0;
static int g_vwrite = 1;
static volatile int g_vready = 0;
static double g_vtime = 0;

// latched by the worker for the duration of one render
static unsigned char *g_vframe = NULL;

#define VID_ASPECT (16.0f / 9.0f)

// ---- controls ----
enum { MODE_PLATE = 0, MODE_DRUM, MODE_FIELD, MODE_COUNT };
enum { PAL_VIDEO = 0, PAL_STONE, PAL_HEAT, PAL_COUNT };

static const char *mode_name[MODE_COUNT] = { "PLATE", "DRUM", "FIELD" };
static const char *pal_name[PAL_COUNT] = { "VIDEO", "STONE", "HEAT" };

static int g_mode = MODE_PLATE;
static int g_palette = PAL_VIDEO;
static int g_paused = 0;
static mfloat_t g_amp = 0.20f;      // relief depth
static mfloat_t g_rate = 4.6f;      // adaptive dice target, in pixels
static mfloat_t g_now = 0;

// Which way the picture is carved. Bright-is-high is the usual heightfield
// convention, but it is only a convention, and which one reads better depends
// entirely on the footage: on a clip that is mostly lit background the
// convention raises the background and sinks the subject, which is backwards
// from what the eye expects.
static int g_invert = 0;

struct light_src {
    vec3 dir;
    vec3 color;
    mfloat_t power;
};

#define LIGHTS 2
static struct light_src g_light[LIGHTS];

struct fx_data {
    void (*eval_geom)(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv);
    mat4 model;
    int kind;
    mfloat_t normal_eps;
};

struct fx_object {
    struct ryObject *obj;
    struct ryGrid *grid;
    struct ryShader *shader;
    struct fx_data *data;
    struct rySceneNode *node;
};

enum { KIND_PLATE = 0, KIND_DRUM };

#define FX_MAX_OBJECTS 4

struct _fragment_user_data {
    struct ryRenderer *renderer;
    struct ryCamera *camera;
    struct rySceneNode *scene;

    struct fx_object items[FX_MAX_OBJECTS];
    int item_count;

    struct fx_object *plate;
    struct fx_object *drum;

    double last_time;
    mfloat_t spin;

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

// ---- decode ----
static void onVideoDecode(plm_t *mpeg, plm_frame_t *frame, void *user) {
    if (!g_vbuf[g_vwrite]) {
        return;
    }

    plm_frame_to_rgb(frame, g_vbuf[g_vwrite], g_vw * 3);
    g_vready = 1;
}

static int openVideo(const char *path) {
    g_plm = plm_create_with_filename(path);
    if (!g_plm) {
        return 0;
    }

    plm_set_audio_enabled(g_plm, 0);
    plm_set_loop(g_plm, 1);

    g_vw = plm_get_width(g_plm);
    g_vh = plm_get_height(g_plm);

    for (int i = 0; i < VBUFS; i += 1) {
        g_vbuf[i] = (unsigned char *)calloc(1, (size_t)g_vw * g_vh * 3);
    }

    plm_set_video_decode_callback(g_plm, onVideoDecode, NULL);

    return 1;
}

// publish whatever the decoder just produced, and move the write cursor onto a
// buffer the worker cannot be holding
static void publishVideo(void) {
    if (!g_vready) {
        return;
    }

    g_vfront = g_vwrite;
    g_vwrite = (g_vwrite + 1) % VBUFS;
    if (g_vwrite == g_vfront) {
        g_vwrite = (g_vwrite + 1) % VBUFS;
    }

    g_vready = 0;
}

// ---- sampling ----
static mfloat_t clamp01(mfloat_t x) { return x < 0 ? 0 : (x > 1 ? 1 : x); }

static void sampleVideo(mfloat_t u, mfloat_t v, mfloat_t *rgba) {
    if (!g_vframe) {
        rgba[0] = rgba[1] = rgba[2] = 0;
        rgba[3] = 1;
        return;
    }

    ry_sampleBilinear(g_vframe, g_vw, g_vh, 3, clamp01(u), clamp01(v), rgba);
}

static mfloat_t sampleLuma(mfloat_t u, mfloat_t v) {
    vec4 c;
    sampleVideo(u, v, c);

    return 0.299f * c[0] + 0.587f * c[1] + 0.114f * c[2];
}

// the displacement, which is the luma or its complement
static mfloat_t sampleHeight(mfloat_t u, mfloat_t v) {
    const mfloat_t l = sampleLuma(u, v);

    return g_invert ? (1.0f - l) : l;
}

// ---- the geometry ----
// Both of these are the picture. Neither of them is a mesh: the renderer calls
// them at whatever density it decided this frame, and that density changes as
// the camera moves.
static void plateEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    p[0] = (nu * 2 - 1) * VID_ASPECT;
    p[1] = sampleHeight(nu, nv) * g_amp;
    p[2] = (nv * 2 - 1);
    p[3] = 1;
}

#define DRUM_H 1.90f

static void drumEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    const mfloat_t a = nu * (mfloat_t)M_PI * 2;
    const mfloat_t r = 1.0f + sampleHeight(nu, nv) * g_amp;

    p[0] = sin(a) * r;
    p[1] = (0.5f - nv) * DRUM_H;
    p[2] = cos(a) * r;
    p[3] = 1;
}

// ---- shading ----
static void reliefShader(mfloat_t *rgba, struct ryShader *shader, struct ryCamera *camera,
    struct ryShaderParams *params) {
    struct fx_data *data = (struct fx_data *)shader->user_data;

    const mfloat_t u = params->uv[0], v = params->uv[1];

    // the normal comes off the displaced surface, not the flat one under it
    const mfloat_t eps = data->normal_eps;

    vec4 p0, pu, pv;
    data->eval_geom(NULL, p0, u, v);
    data->eval_geom(NULL, pu, u + eps, v);
    data->eval_geom(NULL, pv, u, v + eps);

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

    vec3 toEye;
    glm_vec3_sub(camera->position, wp, toEye);
    glm_vec3_normalize(toEye);
    if (glm_vec3_dot(n, toEye) < 0) {
        glm_vec3_negate(n);
    }

    vec4 c;
    sampleVideo(u, v, c);
    const mfloat_t l = 0.299f * c[0] + 0.587f * c[1] + 0.114f * c[2];

    vec3 base;

    if (g_palette == PAL_VIDEO) {
        // a floor under the blacks: this footage is mostly unlit, and without
        // it the plate disappears into the background wherever the picture is
        base[0] = 0.040f + c[0] * 0.960f;
        base[1] = 0.042f + c[1] * 0.958f;
        base[2] = 0.050f + c[2] * 0.950f;
    } else if (g_palette == PAL_STONE) {
        // plaster: the picture only survives as shape, which is the honest test
        // of whether the displacement is doing anything
        glm_vec3_copy((vec3){ 0.62f, 0.60f, 0.575f }, base);
    } else {
        // by height, so the relief is legible as a contour
        base[0] = clamp01(l * 2.1f);
        base[1] = clamp01(l * 1.35f - 0.18f);
        base[2] = clamp01(l * 0.75f - 0.42f) + 0.05f;
    }

    vec3 acc = { 0.085f, 0.092f, 0.115f };
    vec3 add = { 0, 0, 0 };

    for (int i = 0; i < LIGHTS; i += 1) {
        vec3 ld;
        glm_vec3_copy(g_light[i].dir, ld);
        glm_vec3_normalize(ld);

        const mfloat_t lam = clamp01(glm_vec3_dot(ld, n));
        if (lam <= 0) {
            continue;
        }

        acc[0] += g_light[i].color[0] * lam * g_light[i].power;
        acc[1] += g_light[i].color[1] * lam * g_light[i].power;
        acc[2] += g_light[i].color[2] * lam * g_light[i].power;

        vec3 h;
        glm_vec3_add(ld, toEye, h);
        glm_vec3_normalize(h);

        const mfloat_t sp = pow(clamp01(glm_vec3_dot(h, n)), 48.0f) * 0.35f * g_light[i].power;
        add[0] += g_light[i].color[0] * sp;
        add[1] += g_light[i].color[1] * sp;
        add[2] += g_light[i].color[2] * sp;
    }

    // a little of the picture's own brightness survives the lighting, so a lit
    // frame does not go black wherever the key cannot reach
    const mfloat_t emit = (g_palette == PAL_STONE) ? 0.0f : 0.30f;

    rgba[0] = clamp01(base[0] * (acc[0] + emit * l) + add[0]);
    rgba[1] = clamp01(base[1] * (acc[1] + emit * l) + add[1]);
    rgba[2] = clamp01(base[2] * (acc[2] + emit * l) + add[2]);
    rgba[3] = 1;
}

static struct fx_object *addObject(struct _fragment_user_data *fud, struct rySceneNode *node,
    void (*eval)(void *, mfloat_t *, mfloat_t, mfloat_t), int kind,
    mfloat_t step_u, mfloat_t step_v, mint_t dice) {
    struct fx_object *it = &fud->items[fud->item_count++];

    it->node = node;

    it->grid = ry_newGrid(step_u, step_v, RY_GRID_DYNAMIC);
    it->grid->eval_geom = eval;
    it->grid->user_data = NULL;
    it->grid->shading_rate = g_rate;
    it->grid->max_dice = dice;

    it->data = (struct fx_data *)calloc(1, sizeof(struct fx_data));
    it->data->eval_geom = eval;
    it->data->kind = kind;
    it->data->normal_eps = 0.0016f;
    glm_mat4_identity(it->data->model);

    it->shader = ry_newShader(reliefShader);
    it->shader->mode = FILL;
    it->shader->side = DOUBLE;
    it->shader->shading = FLAT;
    it->shader->blend = NORMAL;
    it->shader->transparent = 0;
    it->shader->depth_write = 1;
    it->shader->user_data = (void *)it->data;

    it->obj = ry_newObject((vec3){ 0, 0, 0 }, (vec3){ 1, 1, 1 }, (vec3){ 0, 0, 0 });
    it->obj->grid = it->grid;
    it->obj->shader = it->shader;

    ry_addSceneNodeObject(node, it->obj);

    return it;
}

void *fragmentStart(struct _fbg *fbg) {
    struct _fragment_user_data *fud = calloc(1, sizeof(struct _fragment_user_data));

    fud->fbg = fbg;

    enum RY_RENDERER_OPTIONS options = RY_ENABLE_RENDER_BUFFER | RY_ENABLE_DEPTH_BUFFER | RY_ENABLE_RASTERIZER_BUFFER;
    fud->renderer = ry_newRenderer(fbg->width, fbg->height, options);

    fud->camera = ry_newCamera(45, (mfloat_t)fbg->width / (mfloat_t)fbg->height, 0.02, 200);

    fud->scene = ry_newSceneNode();

    // the video is 960 x 540, so past about 540 cells down there is no more
    // picture to find; the cap is set from the source, not guessed
    fud->plate = addObject(fud, fud->scene, plateEval, KIND_PLATE, 1.0f / 64.0f, 1.0f / 64.0f, 620);
    fud->drum = addObject(fud, fud->scene, drumEval, KIND_DRUM, 1.0f / 64.0f, 1.0f / 64.0f, 620);

    fud->last_time = 0;
    fud->frame = 0;

    return fud;
}

void fragment(struct _fbg *fbg, void *user_data) {
    struct _fragment_user_data *fud = (struct _fragment_user_data *)user_data;

    double now = glfwGetTime();
    mfloat_t dt = fud->last_time > 0 ? (mfloat_t)(now - fud->last_time) : 0.016f;
    dt = dt > 0.1f ? 0.1f : dt;
    fud->last_time = now;

    if (!g_paused) {
        g_now += dt;
        fud->spin += dt * 0.22f;
    }

    // latch the frame for the whole of this render
    g_vframe = g_vbuf[g_vfront];

    // only the geometry the current mode uses gets drawn; the `visible` flag
    // makes that one assignment instead of rebuilding the scene
    fud->plate->obj->visible = (g_mode != MODE_DRUM);
    fud->drum->obj->visible = (g_mode == MODE_DRUM);

    for (int i = 0; i < fud->item_count; i += 1) {
        fud->items[i].grid->shading_rate = g_rate;
    }

    vec3 eye, target;

    if (g_mode == MODE_PLATE) {
        // Well above it, looking down.
        //
        // The first version orbited at eye height, and at that angle a relief
        // is unreadable: the raised parts stand between you and everything
        // behind them, so all you see is the sides of things and the picture
        // itself never resolves. A relief is meant to be read close to face on,
        // with the light raking rather than the eye.
        const mfloat_t a = fud->spin * 0.26f;
        const mfloat_t el = 66.0f * (mfloat_t)M_PI / 180.0f;
        const mfloat_t R = 4.35f;

        glm_vec3_copy((vec3){ sin(a) * R * cos(el), R * sin(el), cos(a) * R * cos(el) }, eye);
        glm_vec3_copy((vec3){ 0, g_amp * 0.35f, 0 }, target);
    } else if (g_mode == MODE_DRUM) {
        glm_vec3_copy((vec3){ 0, 1.35f, 3.75f }, eye);
        glm_vec3_copy((vec3){ 0, 0, 0 }, target);

        glm_mat4_identity(fud->drum->node->transform);
    } else {
        // down among it: the picture as landscape
        const mfloat_t t = fud->spin * 0.30f;
        const mfloat_t px = sin(t) * 0.55f;
        const mfloat_t pz = cos(t * 0.7f) * 0.55f;

        glm_vec3_copy((vec3){ px, g_amp * 1.05f + 0.10f, pz + 1.55f }, eye);
        glm_vec3_copy((vec3){ px * 0.2f, g_amp * 0.55f, pz - 1.1f }, target);
    }

    glm_vec3_copy(eye, fud->camera->position);
    glm_vec3_copy(target, fud->camera->target);
    ry_updCameraLookAt(fud->camera, eye, target, (vec3){ 0, 1, 0 });

    // the drum turns; the plate does not
    glm_mat4_identity(fud->scene->transform);
    if (g_mode == MODE_DRUM) {
        glm_rotate_y(fud->scene->transform, fud->spin * 1.15f, fud->scene->transform);
    }

    ry_updSceneNode(fud->scene);

    for (int i = 0; i < fud->item_count; i += 1) {
        struct fx_object *it = &fud->items[i];
        glm_mat4_mul(it->node->world, it->obj->model, it->data->model);
    }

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

    for (int i = 0; i < fbg->parallel_tasks; i += 1) {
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
    mfloat_t min_depth = 1.0f, max_depth = 0.0f;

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
            unsigned char d = (unsigned char)(clamp01(normalized) * 255.0f);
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

    const char *path = "video.mpg";
    double start_at = 26.0;   // the opening of this clip is almost entirely black

    for (int i = 1; i < argc; i += 1) {
        if (!strcmp(argv[i], "--mode") && i + 1 < argc) {
            g_mode = atoi(argv[++i]) % MODE_COUNT;
        } else if (!strcmp(argv[i], "--palette") && i + 1 < argc) {
            g_palette = atoi(argv[++i]) % PAL_COUNT;
        } else if (!strcmp(argv[i], "--seek") && i + 1 < argc) {
            start_at = atof(argv[++i]);
        } else if (!strcmp(argv[i], "--depth") && i + 1 < argc) {
            g_amp = (mfloat_t)atof(argv[++i]);
        } else if (!strcmp(argv[i], "--invert")) {
            g_invert = 1;
        } else if (!strcmp(argv[i], "--rate") && i + 1 < argc) {
            g_rate = (mfloat_t)atof(argv[++i]);
        } else {
            path = argv[i];
        }
    }

    fbg = fbg_glfwSetup(1024, 640, RY_BPP, "RELIEF", 0, 0, 1);
    if (fbg == NULL) {
        return 0;
    }

    glfw_context = fbg->user_context;

    loadResources(fbg);

    if (!openVideo(path)) {
        fprintf(stderr, "could not open %s\n", path);
        fbg_close(fbg);
        return 1;
    }

    printf("RELIEF  %s  %dx%d  %.2f fps\n", path, g_vw, g_vh, plm_get_framerate(g_plm));

    // get a first frame up before anything tries to displace by it
    if (start_at > 0) {
        plm_seek(g_plm, start_at, 0);
        g_vtime = start_at;
    }
    plm_decode(g_plm, 1.0 / 30.0);
    publishVideo();

    fbg_createFragment(fbg, fragmentStart, fragment, fragmentStop, 1);

    fbg_setResizeCallback(fbg, onWindowResize);
    onWindowResize(fbg, fbg->width, fbg->height);

    // a hard raking key, which is the whole reason the relief is legible, and a
    // cool fill from the other side so the troughs are not solid black
    glm_vec3_copy((vec3){ -0.62f, 0.30f, 0.72f }, g_light[0].dir);
    glm_vec3_copy((vec3){ 1.00f, 0.94f, 0.86f }, g_light[0].color);
    g_light[0].power = 1.15f;

    glm_vec3_copy((vec3){ 0.70f, 0.55f, -0.45f }, g_light[1].dir);
    glm_vec3_copy((vec3){ 0.34f, 0.42f, 0.62f }, g_light[1].color);
    g_light[1].power = 0.55f;

    int m_was = 0, p_was = 0, w_was = 0, d_was = 0, space_was = 0, s_was = 0, i_was = 0;
    double last = glfwGetTime();

    do {
        if (glfwGetKey(glfw_context->window, GLFW_KEY_ESCAPE) == GLFW_PRESS) {
            break;
        }

        const double now = glfwGetTime();
        double dt = now - last;
        last = now;
        if (dt > 0.1) {
            dt = 0.1;
        }

        // decode on the main thread; the worker only ever reads a published buffer
        if (!g_paused) {
            plm_decode(g_plm, dt);
            publishVideo();
            g_vtime += dt;
        }

        struct _fragment_user_data *fud0 = (struct _fragment_user_data *)fbg->fragments[0]->user_data;

        int m_key = glfwGetKey(glfw_context->window, GLFW_KEY_M) == GLFW_PRESS;
        if (m_key && !m_was) {
            g_mode = (g_mode + 1) % MODE_COUNT;
        }
        m_was = m_key;

        int i_key = glfwGetKey(glfw_context->window, GLFW_KEY_I) == GLFW_PRESS;
        if (i_key && !i_was) {
            g_invert = !g_invert;
        }
        i_was = i_key;

        int p_key = glfwGetKey(glfw_context->window, GLFW_KEY_P) == GLFW_PRESS;
        if (p_key && !p_was) {
            g_palette = (g_palette + 1) % PAL_COUNT;
        }
        p_was = p_key;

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

        int s_key = glfwGetKey(glfw_context->window, GLFW_KEY_S) == GLFW_PRESS;
        if (s_key && !s_was) {
            g_vtime += 20.0;
            plm_seek(g_plm, g_vtime, 0);
        }
        s_was = s_key;

        if (glfwGetKey(glfw_context->window, GLFW_KEY_UP) == GLFW_PRESS) {
            g_amp += (mfloat_t)dt * 0.45f;
            if (g_amp > 1.60f) g_amp = 1.60f;
        }
        if (glfwGetKey(glfw_context->window, GLFW_KEY_DOWN) == GLFW_PRESS) {
            g_amp -= (mfloat_t)dt * 0.45f;
            if (g_amp < 0.0f) g_amp = 0.0f;
        }
        if (glfwGetKey(glfw_context->window, GLFW_KEY_RIGHT) == GLFW_PRESS) {
            g_rate += (mfloat_t)dt * 4.0f;
            if (g_rate > 24.0f) g_rate = 24.0f;
        }
        if (glfwGetKey(glfw_context->window, GLFW_KEY_LEFT) == GLFW_PRESS) {
            g_rate -= (mfloat_t)dt * 4.0f;
            if (g_rate < 0.9f) g_rate = 0.9f;
        }

        // note : these race the worker by a frame, which is fine for a demo
        if (fud0) {
            int w_key = glfwGetKey(glfw_context->window, GLFW_KEY_W) == GLFW_PRESS;
            if (w_key && !w_was) {
                for (int i = 0; i < fud0->item_count; i += 1) {
                    struct ryShader *s = fud0->items[i].shader;
                    s->mode = (s->mode == FILL) ? WIREFRAME_SIDE1 : ((s->mode == WIREFRAME_SIDE1) ? POINTS : FILL);
                }
            }
            w_was = w_key;
        }

        fbg_glfwClear();
        fbg_clear(fbg, 0);

        fbg_image(fbg, renderbuffer_image, 0, 0);
        if (show_depth_buffer) {
            fbg_imageScale(fbg, depthbuffer_image, 0, 0, 0.25, 0.25);
        }

        const int gh = fbg->current_font.glyph_height;
        fbg_write(fbg, "RELIEF", 4, 6);
        fbg_writeValue(fbg, 4, 6 + gh, 0, 180, 195, 215, "%s / %s%s", mode_name[g_mode], pal_name[g_palette], g_invert ? " / INV" : "");
        fbg_writeValue(fbg, 4, 6 + gh * 2, 0, 180, 195, 215, "DEPTH %.2f  RATE %.1fpx", g_amp, g_rate);
        fbg_writeValue(fbg, 4, 6 + gh * 3, 0, 180, 195, 215, "TRI %li", stats.tri_count);
        fbg_write(fbg, "FPS:", 4, 6 + gh * 4);
        fbg_write(fbg, fbg->fps_char, fbg->current_font.glyph_width * 4 + 4, 6 + gh * 4);
        if (g_paused) {
            fbg_write(fbg, "PAUSED", 4, 6 + gh * 5);
        }
        fbg_write(fbg, "M P I W UP/DN L/R S SPACE D", 4, fbg->height - gh - 6);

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

    if (g_plm) {
        plm_destroy(g_plm);
    }
    for (int i = 0; i < VBUFS; i += 1) {
        free(g_vbuf[i]);
    }

    fbg_freeImage(depthbuffer_image);

    return 0;
}
