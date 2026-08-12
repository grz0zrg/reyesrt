/**
 * Main sample.
 *
 * A displaced plane (static grid, heightmap driven) plus a suzanne mesh orbiting
 * on a child scene node (mesh path, SMOOTH shading), rendered by N worker threads
 * whose render / depth buffers are z-merged in fragmentMix.
 *
 * Keys: D depth buffer preview, F depth fog, W plane render mode, T suzanne
 *       transparency (A-buffer OIT path), ESC quit.
 */
#include <signal.h>
#include <string.h>
#if defined(__x86_64__) || defined(__i386__)
#include <x86intrin.h>
#endif

#include "glfw/fbg_glfw.h"
#include "utils.h"

#include "cwobj.h"

#include "ry.h"

// per worker thread state
struct _fragment_user_data {
    struct ryRenderer *renderer;
    struct ryCamera *camera;
    struct ryObject *obj;
    struct rySceneNode *scene;
    struct ryShader *shader;

    // orbiting suzanne (mesh on a child scene node)
    struct ryObject *obj2;
    struct rySceneNode *node2;
    struct ryShader *shader2;
    struct ryMesh *mesh2;

    struct _fbg *fbg;

    struct ryGrid *grid;

    mint_t frame;
};

struct _fbg *fbg = NULL;
// will store glfw context (so we can use events)
struct _fbg_glfw_context *glfw_context = NULL;

// stuff that must change on window resize
struct _fbg_img *depthbuffer_image = NULL;
mfloat_t *restrict main_depthbuffer = NULL;
struct _fbg_img *renderbuffer_image = NULL;

struct ryRendererStats stats;

int show_depth_buffer = 1;

int keep_running = 1;
void int_handler(int dummy) {
    keep_running = 0;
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

// resources
struct _fbg_font *bbfont = NULL;
struct _fbg_img *bb_font_img = NULL;
struct _fbg_img *colormap = NULL;
struct _fbg_img *heightmap = NULL;

void loadResources(struct _fbg *fbg) {
    bb_font_img = fbg_loadPNG(fbg, "32px_roboto_mono_bitmap_font.png");
    bbfont = fbg_createFont(fbg, bb_font_img, 24, 24, 33);
    fbg_textFont(fbg, bbfont);

    colormap = fbg_loadImage(fbg, "colormap.png");
    heightmap = fbg_loadImage(fbg, "heightmap.png");
}

void freeResources() {
    fbg_freeFont(bbfont);
    fbg_freeImage(bb_font_img);

    fbg_freeImage(colormap);
    fbg_freeImage(heightmap);
}

// geometry / surface evaluation function
void displacedPlane(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    ry_planePoint(p, nu, nv);

    // get displacement factor (bilinear so the displacement is smooth in-between texels)
    struct _fragment_user_data *fud = (struct _fragment_user_data *)user_data;
    vec4 h;
    ry_sampleBilinear(heightmap->data, heightmap->width, heightmap->height, fud->fbg->components, nu, nv, h);

    // displace
    mfloat_t factor = 0.5;
    p[1] += factor * h[0];
}

struct ryPointLight light;

// depth fog; applied in the shading stage (per vertex like everything else)
int fog_enabled = 1;
vec3 fog_color = { 0, 0, 0 }; // linear
mfloat_t fog_start = 1.5, fog_end = 4.5; // eye-space distances

struct shader1_data {
    // lighting: surface eval function to differentiate for the normals (NULL = mesh,
    // the vertex normal attribute is used instead) + object -> world matrix
    void (*eval_geom)(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv);
    void *eval_user_data;
    mat4 model;

    struct _fbg_img *texture; // sampled with the uv attribute; NULL = flat tint
    vec3 tint; // multiplies the texel

    int two_sided; // sheets (the plane) light whichever side faces the viewer
};

// basic shader (texturing)
void shader1(mfloat_t *rgba_result, struct ryShader *shader, struct ryCamera *camera, struct ryShaderParams *params) {
    struct shader1_data *user_data = (struct shader1_data *)shader->user_data;

    // fetch texel (bilinear) or take the flat tint
    vec4 texel = { 1, 1, 1, 1 };
    if (user_data->texture) {
        struct _fbg_img *texture = user_data->texture;
        ry_sampleBilinear(texture->data, texture->width, texture->height, fbg->components, params->uv[0], params->uv[1], texel);
    }
    glm_vec3_mul(texel, user_data->tint, texel);

    // blinn-phong lighting; world space position and normal
    vec4 wp = { 0, 0, 0, 1 };
    vec3 normal = { 0, 0, 0 };
    int lit = 0;

    if (user_data->eval_geom) {
        // grid path; the normal is rebuilt from the surface eval function
        // (finite differences around uv) so displacement is correctly lit
        const mfloat_t eps = 0.015625 / 6;
        vec4 p0, pu, pv;
        user_data->eval_geom(user_data->eval_user_data, p0, params->uv[0], params->uv[1]);
        user_data->eval_geom(user_data->eval_user_data, pu, params->uv[0] + eps, params->uv[1]);
        user_data->eval_geom(user_data->eval_user_data, pv, params->uv[0], params->uv[1] + eps);

        glm_mat4_mulv(user_data->model, p0, wp);

        vec3 tu, tv;
        glm_vec3_sub(pu, p0, tu);
        glm_vec3_sub(pv, p0, tv);
        glm_vec3_cross(tu, tv, normal);
        glm_mat4_mulv3(user_data->model, normal, 0, normal);

        // poles / degenerate tangents give a null normal; skip lighting there
        lit = glm_vec3_norm2(normal) > 1e-12;
    } else if (params->vertice_normal) {
        // mesh path; the vertex normal attribute is interpolated by SMOOTH shading.
        // no world position is available here so the object origin stands in for it;
        // attenuation is then constant over the mesh, which is fine for a small object
        glm_mat4_mulv3(user_data->model, params->vertice_normal, 0, normal);
        glm_vec3_copy(user_data->model[3], wp);

        lit = glm_vec3_norm2(normal) > 1e-12;
    }

    if (lit) {
        glm_vec3_normalize(normal);

        vec3 viewDir;
        glm_vec3_sub(camera->position, wp, viewDir);
        glm_vec3_normalize(viewDir);

        // two-sided shading: orient the normal toward the viewer
        if (user_data->two_sided && glm_vec3_dot(normal, viewDir) < 0) {
            glm_vec3_negate(normal);
        }

        vec3 lightDir;
        glm_vec3_sub(light.position, wp, lightDir);
        mfloat_t distance2 = glm_vec3_norm2(lightDir);
        glm_vec3_normalize(lightDir);

        mfloat_t lambertian = fmax(glm_vec3_dot(lightDir, normal), 0);
        mfloat_t specular = 0;

        if (lambertian > 0) {
            vec3 halfDir;
            glm_vec3_add(lightDir, viewDir, halfDir);
            glm_vec3_normalize(halfDir);

            mfloat_t specAngle = fmax(glm_vec3_dot(halfDir, normal), 0);
            specular = pow(specAngle, light.shininess);
        }

        vec3 rdif;
        glm_vec3_scale(light.diffuseColor, lambertian, rdif);
        glm_vec3_mul(light.color, rdif, rdif);
        glm_vec3_scale(rdif, light.power, rdif);
        glm_vec3_divs(rdif, distance2, rdif);
        glm_vec3_add(light.ambientColor, rdif, rdif);

        vec3 rspe;
        glm_vec3_scale(light.specularColor, specular, rspe);
        glm_vec3_mul(light.color, rspe, rspe);
        glm_vec3_scale(rspe, light.power, rspe);
        glm_vec3_divs(rspe, distance2, rspe);

        texel[0] = fmin(texel[0] * rdif[0] + rspe[0], 1);
        texel[1] = fmin(texel[1] * rdif[1] + rspe[1], 1);
        texel[2] = fmin(texel[2] * rdif[2] + rspe[2], 1);
    }

    // premultiplied alpha (see the transparency toggle in the main loop)
    mfloat_t alpha = shader->transparent ? 0.5f : 1;
    rgba_result[0] = texel[0] * alpha;
    rgba_result[1] = texel[1] * alpha;
    rgba_result[2] = texel[2] * alpha;
    rgba_result[3] = alpha;

    // depth fog; position is the NDC post-divide position so z is reversed-Z depth
    if (fog_enabled) {
        mfloat_t f = (ry_cameraEyeDistance(camera, params->position[2]) - fog_start) / (fog_end - fog_start);
        f = f < 0 ? 0 : (f > 1 ? 1 : f);
        // premultiplied: fade toward fog_color * alpha
        rgba_result[0] += (fog_color[0] * alpha - rgba_result[0]) * f;
        rgba_result[1] += (fog_color[1] * alpha - rgba_result[1]) * f;
        rgba_result[2] += (fog_color[2] * alpha - rgba_result[2]) * f;
    }
}

void *fragmentStart(struct _fbg *fbg) {
    struct _fragment_user_data *fud = calloc(1, sizeof(struct _fragment_user_data));

    fud->fbg = fbg;
    fud->frame = 0;

    // RENDERER
    enum RY_RENDERER_OPTIONS options = RY_ENABLE_RENDER_BUFFER | RY_ENABLE_DEPTH_BUFFER | RY_ENABLE_RASTERIZER_BUFFER;
    fud->renderer = ry_newRenderer(fbg->width, fbg->height, options);

    // CAMERA
    fud->camera = ry_newCamera(50, (mfloat_t) fbg->width / (mfloat_t) fbg->height, 0.01, 1000);
    glm_vec3_copy((vec3){ 0, 0, 2.0 }, fud->camera->position);
    glm_vec3_copy((vec3){ 0.0, 0, 0.0 }, fud->camera->target);
    glm_vec3_copy((vec3){ 0.0, 1.0, 0.0 }, fud->camera->up);
    ry_updCameraLookAt(fud->camera, fud->camera->position, fud->camera->target, fud->camera->up);

    // SCENE NODE
    fud->scene = ry_newSceneNode();

    // SHADER
    fud->shader = ry_newShader(shader1);
    fud->shader->mode = FILL;
    fud->shader->side = BACK;
    fud->shader->depth_write = 1;
    fud->shader->shading = FLAT;
    fud->shader->transparent = 0;
    fud->shader->blend = NORMAL;
    // lighting inputs (see the model matrix update in the fragment function)
    struct shader1_data *data = (struct shader1_data *)calloc(1, sizeof(struct shader1_data));
    data->eval_geom = displacedPlane;
    data->eval_user_data = fud;
    data->texture = colormap;
    glm_vec3_copy((vec3){ 1, 1, 1 }, data->tint);
    data->two_sided = 1;
    glm_mat4_identity(data->model);
    fud->shader->user_data = (void *)data;

    // GRID setup (parametric patch)
    fud->grid = ry_newGrid(0.015625 / 6, 0.015625 / 6, RY_GRID_STATIC);
    fud->grid->user_data = fud;
    fud->grid->eval_geom = displacedPlane;
    // setup the extent of U/V this grid will compute
    // here we just divide the work on the horizontal parts of each grids
    mint_t start_u = fbg->task_id - 1;
    mint_t divisor_u = fbg->parallel_tasks;
    fud->grid->start_u = start_u;
    fud->grid->divisor_u = divisor_u;
    ry_computeGrid(fud->grid, start_u, 0, divisor_u, 1);

    // 3d object setup
    fud->obj = ry_newObject(
        (vec3){ 0, 0, 0 },
        (vec3){ 1, 1, 1 },
        (vec3){ 45, 45, 0 });

    // add grid to object
    fud->obj->grid = fud->grid;

    // mandatory for all objects to be rendered
    fud->obj->shader = fud->shader;

    // add to scene
    ry_addSceneNodeObject(fud->scene, fud->obj);

    // ORBITING SUZANNE (mesh path on a child scene node)
    // note : each worker builds its own scene so every thread renders the whole
    // mesh; only the plane grid is split by U between the tasks
    cwobj *suzanne = cwobj_load("suzanne.obj", NULL);
    if (suzanne && suzanne->geometry &&
        suzanne->geometry->vertice_n && suzanne->geometry->indice_n &&
        suzanne->geometry->color_n && suzanne->geometry->normal_n && suzanne->geometry->texcoord_n) {
        fud->mesh2 = ry_newMesh();
        ry_loadMesh(fud->mesh2,
                    &suzanne->geometry->vertice[0], suzanne->geometry->vertice_n,
                    &suzanne->geometry->color[0], suzanne->geometry->color_n,
                    &suzanne->geometry->normal[0], suzanne->geometry->normal_n,
                    &suzanne->geometry->texcoord[0], suzanne->geometry->texcoord_n,
                    &suzanne->geometry->indice[0], suzanne->geometry->indice_n, sizeof(CWOBJ_INDICE_TYPE));

        fud->shader2 = ry_newShader(shader1);
        fud->shader2->mode = FILL;
        // closed mesh + depth test: DOUBLE renders like correct front-face culling
        // whatever the winding convention of the obj is, back faces lose the depth test
        fud->shader2->side = DOUBLE;
        // interpolate the vertex normals across each triangle
        fud->shader2->shading = SMOOTH;
        // no eval_geom: the shader lights the mesh vertex normal attribute
        struct shader1_data *data2 = (struct shader1_data *)calloc(1, sizeof(struct shader1_data));
        data2->texture = NULL; // flat tint; the obj uv set is not made for the colormap
        glm_vec3_copy((vec3){ 0.85, 0.45, 0.25 }, data2->tint);
        glm_mat4_identity(data2->model);
        fud->shader2->user_data = (void *)data2;

        fud->obj2 = ry_newObject(
            (vec3){ 0, 0, 0 },
            (vec3){ 0.25, 0.25, 0.25 },
            (vec3){ 0, 0, 0 });
        fud->obj2->mesh = fud->mesh2;
        fud->obj2->shader = fud->shader2;

        fud->node2 = ry_newSceneNode();
        ry_addSceneNode(fud->scene, fud->node2);
        ry_addSceneNodeObject(fud->node2, fud->obj2);
    }
    if (suzanne) {
        cwobj_free(suzanne);
    }

    return fud;
}

// mouse position; drives the plane rotation
double xpos = 0, ypos = 0;

void fragment(struct _fbg *fbg, void *user_data) {
    struct _fragment_user_data *fud = (struct _fragment_user_data *)user_data;

    ry_updateObject(fud->obj, NULL, NULL, (vec3){ ypos, 0, xpos });

    // orbit the suzanne node around the scene origin (hierarchical transform)
    if (fud->node2) {
        mfloat_t angle = (mfloat_t)fud->frame * 0.02f;
        glm_mat4_identity(fud->node2->transform);
        glm_rotate_y(fud->node2->transform, angle, fud->node2->transform);
        glm_translate(fud->node2->transform, (vec3){ 0.9f, 0.35f, 0 });
    }
    ry_updSceneNode(fud->scene);

    // object -> world matrices for the shading stage (world space lighting)
    struct shader1_data *sdata = (struct shader1_data *)fud->shader->user_data;
    glm_mat4_copy(fud->obj->model, sdata->model);
    if (fud->node2) {
        struct shader1_data *sdata2 = (struct shader1_data *)fud->shader2->user_data;
        glm_mat4_mul(fud->node2->world, fud->obj2->model, sdata2->model);
    }

    // reset stats
    ry_clrRendererStats(fud->renderer);

    // clear renderer buffers
    ry_clrRendererDepthBuffer(fud->renderer);
    ry_clrRendererRenderBuffer(fud->renderer);
    ry_clrRendererAlphaBuffer(fud->renderer);

    ry_render(fud->renderer, fud->camera, fud->scene);

    fud->frame += 1;
}

void fragmentStop(struct _fbg *fbg, void *user_data) {
    struct _fragment_user_data *fud = (struct _fragment_user_data *)user_data;

    free(fud->shader->user_data);
    ry_delGrid(fud->grid);
    ry_delShader(fud->shader);
    ry_delObject(fud->obj);

    if (fud->mesh2) {
        free(fud->shader2->user_data);
        ry_delMesh(fud->mesh2);
        ry_delShader(fud->shader2);
        ry_delObject(fud->obj2);
    }

    ry_delRenderer(fud->renderer);
    ry_delSceneNode(fud->scene);
    ry_delCamera(fud->camera);

    free(fud);
}

void onWindowResize(struct _fbg *fbg, unsigned int new_width, unsigned new_height) {
    updateDepthBufferPreview(fbg);

    // update renderer stuff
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

// depth buffer preview eye-space window; near is white, far is black.
// this range is fixed on purpose: normalizing on the min / max of each buffer
// would rescale the grays per task and per frame, so the preview would pulse
// with the scene content instead of showing distances
mfloat_t depth_preview_near = 0.5, depth_preview_far = 3.5;

void copyDepthBuffer(struct _fbg *fbg, const struct ryCamera *camera, const mfloat_t *input_depth_buffer, const mfloat_t *output_depth_buffer, unsigned char *output_buffer) {
    const mfloat_t inv_range = 1.0f / (depth_preview_far - depth_preview_near);

    int di = 0;
    for (int j = 0; j < fbg->size; j += fbg->components) {
        mfloat_t depth = input_depth_buffer[di];

        // depth == 0 is the cleared background; it never wins this test
        if (depth > output_depth_buffer[di]) {
            mfloat_t normalized = 1.0f - (ry_cameraEyeDistance(camera, depth) - depth_preview_near) * inv_range;
            normalized = normalized < 0 ? 0 : (normalized > 1 ? 1 : normalized);
            unsigned char d = normalized * 255.0f;
            output_buffer[j+0] = d;
            output_buffer[j+1] = d;
            output_buffer[j+2] = d;
        }

        di += 1;
    }
}

// z-merge of one worker render buffer into the shared one
void fragmentMix(struct _fbg *fbg, unsigned char *buffer, int task_id) {
    const int fragment_index = task_id - 1;

    const struct _fragment_user_data *const fud = (struct _fragment_user_data *)fbg->fragments[fragment_index]->user_data;

    unsigned char *restrict output_buffer = renderbuffer_image->data;
    unsigned char *restrict input_buffer = fud->renderer->renderbuffer;
    mfloat_t *restrict input_depth_buffer = fud->renderer->depthbuffer;
    mfloat_t *restrict output_depth_buffer = main_depthbuffer;

    if (show_depth_buffer) {
        copyDepthBuffer(fbg, fud->camera, input_depth_buffer, output_depth_buffer, depthbuffer_image->data);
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

int main(int argc, char* argv[]) {
    signal(SIGINT, int_handler);

    fbg = fbg_glfwSetup(800, 600, RY_BPP, "REYES RT", 0, 0, 1);
    if (fbg == NULL) {
        return 0;
    }

    glfw_context = fbg->user_context;

    loadResources(fbg);

    fbg_createFragment(fbg, fragmentStart, fragment, fragmentStop, 4);

    fbg_setResizeCallback(fbg, onWindowResize);
    onWindowResize(fbg, fbg->width, fbg->height);

    glm_vec3_copy((vec3){ 1, 1, 1 }, light.color);
    glm_vec3_copy((vec3){ 0.2, 0.2, 0.2 }, light.ambientColor);
    glm_vec3_copy((vec3){ 1, 1, 1 }, light.diffuseColor);
    glm_vec3_copy((vec3){ 1, 1, 1 }, light.specularColor);
    light.shininess = 200;
    light.power = 5; // distance squared attenuation, scene is ~2 units away

    // light animation phase
    mfloat_t xm = 0.0f;

    int d_key_was = 0, w_key_was = 0, t_key_was = 0, f_key_was = 0;

    do {
        glfwGetCursorPos(glfw_context->window, &xpos, &ypos);

        if (glfwGetKey(glfw_context->window, GLFW_KEY_ESCAPE) == GLFW_PRESS) {
            break;
        }

        // toggles; note : shader changes race the worker thread by a frame which is fine for a demo
        // toggle depth buffer preview
        int d_key = glfwGetKey(glfw_context->window, GLFW_KEY_D) == GLFW_PRESS;
        if (d_key && !d_key_was) {
            show_depth_buffer = !show_depth_buffer;
        }
        d_key_was = d_key;

        // toggle depth fog
        int f_key = glfwGetKey(glfw_context->window, GLFW_KEY_F) == GLFW_PRESS;
        if (f_key && !f_key_was) {
            fog_enabled = !fog_enabled;
        }
        f_key_was = f_key;

        struct _fragment_user_data *fud0 = (struct _fragment_user_data *)fbg->fragments[0]->user_data;
        if (fud0) {
            // cycle the plane render mode
            int w_key = glfwGetKey(glfw_context->window, GLFW_KEY_W) == GLFW_PRESS;
            if (w_key && !w_key_was) {
                if (fud0->shader->mode == FILL) {
                    fud0->shader->mode = WIREFRAME_SIDE1; // quad wireframe
                } else if (fud0->shader->mode == WIREFRAME_SIDE1) {
                    fud0->shader->mode = ALL;
                } else if (fud0->shader->mode == ALL) {
                    fud0->shader->mode = POINTS;
                } else {
                    fud0->shader->mode = FILL;
                }
            }
            w_key_was = w_key;

            // toggle suzanne transparency (A-buffer OIT path)
            int t_key = glfwGetKey(glfw_context->window, GLFW_KEY_T) == GLFW_PRESS;
            if (t_key && fud0->shader2 && !t_key_was) {
                if (fud0->shader2->transparent) {
                    fud0->shader2->transparent = 0;
                    fud0->shader2->depth_write = 1;
                } else {
                    fud0->shader2->transparent = 1;
                    fud0->shader2->depth_write = 0;
                }
            }
            t_key_was = t_key;
        }

        // orbit the light
        glm_vec3_copy((vec3){ sin(xm)/2, cos(xm)/2, 2 }, light.position);
        xm += 0.002f;

        fbg_glfwClear();

        fbg_clear(fbg, 0);

        // draw the previous frame result to screen
        fbg_image(fbg, renderbuffer_image, 0, 0);
        if (show_depth_buffer) {
            fbg_imageScale(fbg, depthbuffer_image, 0, 0, 0.25, 0.25);
        }

        // per task framerate
        fbg_write(fbg, "FPS:", 4, 6);
        fbg_write(fbg, fbg->fps_char, fbg->current_font.glyph_width * 4 + 4, 6);
        fbg_write(fbg, "#0:\n#1:\n#2:\n#3:\n#4:\n#5:\n#6:", 4, 6 + fbg->current_font.glyph_height);
        for (int i = 1; i <= fbg->parallel_tasks; i += 1) {
            fbg_drawFramerate(fbg, bbfont, i, 4 + fbg->current_font.glyph_width * 3, 6 + fbg->current_font.glyph_height * i, 255, 255, 255);
        }

        // renderer stats
        fbg_writeValue(fbg, -4, 6, 1, 255, 255, 255, "Triangles: %li", stats.tri_count);
        fbg_writeValue(fbg, -4, 6 + fbg->current_font.glyph_width * 1, 1, 255, 255, 255, "Culled: %li", stats.cull_count);
        fbg_writeValue(fbg, -4, 6 + fbg->current_font.glyph_width * 2, 1, 255, 255, 255, "Clipped: %li", stats.clip_count);
        fbg_writeValue(fbg, -4, 6 + fbg->current_font.glyph_width * 3, 1, 255, 255, 255, "Skipped: %li", stats.skip_count);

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
    fbg_freeImage(renderbuffer_image);
    free(main_depthbuffer);
}
