REYES RT
=====

Toy "[REYES](https://en.wikipedia.org/wiki/Reyes_rendering)" 3D software renderer without bound / split stage, done as experiment / learning.

A software renderer with micropolygons as sole focus; flat shaded triangles.

REYES always fascinated me, it powered a good chunk of the early CGI stuff with an elegant process which adapt well to parallelization / vectorization / pipelining.

Always wanted to do a real-time software rasterizer (usable beyond simple stuff) but there is a very high number of them so i decided to combine parts of both (offline / real-time) for fun without much focus on RAM / speed, it is likely RAM hungry / slow but depends on used features.

The REYES part is crude (and it may be confusing): it does not have a bound / split stage, it is mainly about uniform subdivision (fixed step) of primitives in UV space, there is a way to dice the surfaces to find optimal step / do LODs but that is it, it has a shading stage operated per-vertex, it is akin to a regular software renderer with some REYES ideas i guess...

There is two type of objects, mesh and grid, the grid object generate quads (made of two triangles) by evaluating a function at grid point. The grid object can be used to render parametric patches through the eval function. The grid step do vary to obtain better speed and different quantization effects, retro looking 3D / textured bumpy surfaces is easy with very small steps.

The mesh object is just a standard mesh with attributes (position, normal, color, uv) and interpolated colors, there is no subdivision on this type of object, it does not render textured triangles. (see below)

This renderer is slow and not practical for anything real-time although today CPUs are able to do it with simple scenes, it is perhaps good enough for demos or have fun with displacement etc.

Anti-aliasing is provided by my 2D library through naive supersampling (see `fbg_glfwSetup` last parameter is the antialias amount).

There is comparisons screenshots between the rasterizer and blender.

Main sample renders a parallel displaced textured plane (rotated by moving the mouse) and a mesh. (mesh isn't optimized for parallel rendering though) Keys : `D` toggle the depth buffer preview, `W` cycle the plane render mode for a slice (fill / quad wireframe / fill + wireframe / points), `T` toggle sphere transparency (A-buffer OIT), `F` toggle depth fog, `ESC` quit.

Features
========
* Two type of objects : mesh (the example load .obj meshes) and subdivided grid
* Displacement (grid object)
* Screen-space adaptive dicing for realtime grids (`shading_rate` capped by `max_dice`) with bound / dice heuristic without the split stage
* Grid objects: plane, sphere, cylinder, torus, cone, Möbius strip, superellipsoid, bézier patches (degree 3; ported from [hugo-reyes](https://github.com/sdao/hugo-reyes); pluggable through `ry_bezierPatchEval` with control points as grid user data)
* Vertex shader
* Flat or smooth render modes (+ wireframe with either triangles or quads with `WIREFRAME_SIDE1` + `POINTS` mode) with gamma corrected output
* A-buffer support (fancy name for pixel struct output which carry additional infos per outputted pixel; a good way to do a quick deferred renderer later on as well)
* Alpha blending support (order-independent transparency + alpha discard) with the A-buffer (slow and RAM hungry; pixels are sorted by Z with insertion sort in a separate compositing stage after render, it allocate a lot), 4 blend mode (over, additive, subtractive, multiply)
* Scene graph with hierarchical transforms
* Standard optimizations (culling front / back, view frustrum culling (note : simple clipping, triangles fully outside the view or touching / crossing the near plane are dropped), [reversed Z](https://developer.nvidia.com/content/depth-precision-visualized) depth buffer, iterative triangle fill for fixed point...)
* SSAA provided by my [fbg](https://github.com/grz0zrg/fbg) lib (render at 2x or more the display resolution and scale back with gpu acceleration)
* Parallel rendering of primitives using my [Lightweight C 2D graphics API](https://github.com/grz0zrg/fbg) and optimized with AVX2
* Video example feature video decoding (MPEG1) with [pl_mpeg](https://github.com/phoboslab/pl_mpeg)

There is no culling on object level yet but it is fairly easy to implement by computing the bounding box of the object prior rendering, this however need some major restructuring to lessen redundant code. (right now anything outside the view will still be 'rendered' although it will be culled at micropolygons level)

Meshes textures should be backed into vertex (SMOOTH shade model) or face colors (FLAT shade model) because this engine don't render textured polygon (and will never do) as it is focused on micropolygons so extremely high polys models + vertex / face colors is the way.

Note that vertex colors works with SMOOTH shade model (will probably render incorrectly if used with FLAT shade model unless the vertex data is duplicated), note also that the engine is designed to work exclusively with high number of polys and a FLAT shade model for the pigment details (= fastest !), the SMOOTH shade model is just there as a cheap addition to show low polygons models with interpolation bits.

Note that the .obj loader in the sample expect vertex colors, may crash otherwise but you can also use [tinyobjloader](https://github.com/syoyo/tinyobjloader-c) which may works better.

The engine expect counter clockwise order for the vertices.

Note : Engine was handcrafted (except cleaning pass), samples are untouched output from Claude Fable / Opus 5.0, `main.c` is a cleanup up handcrafted sample.

Defines
========
* `RY_ACCURATE` : enable accurate algorithms, frustrum culling will be performed with bbox instead of view box / vertex intersection
* `RY_OPTIMIZED` : enable AVX2 optimizations (only used by the main sample to mix render buffers)
* `RY_FIXED` : use fixed point rasterizer
* `RY_BPP` : render buffer bpp, either 3 or 4 (when 4 an alpha buffer is allocated and the renderbuffer is 4 bpp)
* `RY_GAMMA_CORRECTED` : color output will be converted from linear sRGB to sRGB (so makes sure to do the correct linear sRGB conversion in the shader)
* `RY_SINGLE_FLOATING_POINT` and `RY_DOUBLE_PRECISION` : use float instead of double (note : some dependencies may still be float only)

## Backing texture to vertex colors in Blender >= 3.4.x

Textures or other stuff can be backed into the vertex colors with Blender, here is a quick tutorial with Suzanne mesh (the process is roughly the same for any other objects) :

* add Suzanne mesh from the 3D viewport pane menu : Add -> Mesh -> Monkey
* add color attribute from the Properties pane and Object Data Properties tab : Attributes -> + -> Select Vertex and Byte Color
* add a texture (procedural or from a file) into base Color of a new material (there is plenty guides that show how to add a texture)
* switch to Cycles render engine instead of Eevee by going into the Render Properties tab
* in the same tab : Bake -> change Bake Type to Diffuse and select "Color" only in "Influence" / "Contribution", select "Active Color Attribute" target in Output
* Click on Bake
* Export as Wavefront (*.obj), check that UV Coordinates, Normals, Colors and Tringulated Mesh options are checked and export

The vertex colors can be previewed in Blender by changing the viewport shading mode to solid mode and in viewport shading options select "Flat" and "Attribute".

Alternatively the vertex painting tool can do the job as well.

## Transparent shaders

Disable depth write and disable face culling (double mode) for correctness.

The renderer expect pre-multiplied alpha which should be done in the shader; multiply all colors value by the alpha value.

## Story

This started from 2019 experiments done by intuition and a melting pot of sources, Wikipedia and various 3D docs, REYES history (note: see my computer graphics processing sketches for the crude first iterations), refinements were slowly added along the years, one of the goal was minimalism with limited dependencies, there is no built in stuff for lights etc.

First sample was a video shown (as a heightfield) on a subdivided grid (not too far off `relief` sample), i switched to a terrain and then added a Suzanne mesh to check against Blender output.

Intented initial goal was achieved in 2023 but i lose interest in doing stuff with it, highly doubt i will ever touch this again so i decided to release the code in 2026 with the idea of using the renderer as a test bed for LLMs (Claude Code 5.0 / Fable) since i had plenty free credits, first step was to do a bugfix pass (found few leaks, wrote the grid dice function for realtime stuff and bilinear helper), final step was to let it write some samples (engine untouched) showing various features / small games.

Even though i am not that hyped about LLMs (handcrafting remains the goal; yes for the tech, no for companies / direction) it is still impressive to see the LLM autonomously produce nice samples in (most of the time) one go... tools use and direct feedback integration is (especially) incredible to witness. (benchmarking / visual tests / cropping / zooming to improve samples / launching background process with logs while doing something else...)

Samples are satisfying with offline rendering (most prefer low res / failed ones; post processing / camera work DO help a lot... 90s CGI vibe somehow), real time result is poor but could be used as some quickstart, abyss scene is still okay, it had a hard time writing decent parallel code with multiple renderer though so this feature mostly only work in `main.c`.

The heavy procgen / shader like aspect of the engine / offline samples may be easy to work with for LLMs due to lots of shaders training data + about no constraints...

## Sample screenshots

### offline

Most samples render in few minutes on i7, ~45m for the heaviest one, most of that time is spent on rendering passes.

#### nocturne

<img src="./screenshots/nocturne.png" width="600">

#### switchback

<img src="./screenshots/switchback_wet.png" width="600">

<img src="./screenshots/switchback.png" width="600">

#### benthos

<img src="./screenshots/benthos.png" width="600">

#### cantrip

<img src="./screenshots/cantrip.png" width="600">

#### pall

<img src="./screenshots/pall.png" width="600">

#### clerestory

<img src="./screenshots/clerestory.png" width="600">

#### tideline

<img src="./screenshots/tideline.png" width="600">

#### orrery

<img src="./screenshots/orrery.png" width="600">

#### cinder

<img src="./screenshots/cinder.png" width="600">

#### cogito

<img src="./screenshots/cogito.png" width="600">


#### low res / intermediate

Like the grittiness of the low res / intermediate output :

<img src="./screenshots/sw.png" width="600">

<img src="./screenshots/tideline_lowres.png" width="600">

<img src="./screenshots/noct_p2.png" width="600">

#### ptreyes

A try at rendering the iconic 1983 scene "The Road To Point Reyes", first is from a short description (+ browsing for sources), second is an iteration but with the reference image and progressive hints, biggest issue apparently was the road curve behind the rock...

<img src="./screenshots/ptreyes.png" width="600">

<img src="./screenshots/ptreyes1.png" width="600">

### realtime

Some of those are games. ~20 fps on i7 640x480, could probably be smooth by using threads.

#### abyss

<img src="./screenshots/abyss.png" width="600">

#### glade

<img src="./screenshots/glade.png" width="600">

#### showcase

<img src="./screenshots/showcase.png" width="600">

#### relief

<img src="./screenshots/relief.png" width="600">

#### fogrunner

<img src="./screenshots/fogrunner.png" width="600">

#### sandstorm

<img src="./screenshots/sandstorm.png" width="600">

#### lander

<img src="./screenshots/lander.png" width="600">

## Credits

Helpful sources :

* [The Reyes Image Rendering Architecture](https://graphics.pixar.com/library/Reyes/paper.pdf)
* [Optimizing Software Occlusion Culling (has nice rasterization / optimization article)](https://fgiesen.wordpress.com/2013/02/17/optimizing-sw-occlusion-culling-index/)
* [Rasterization: a Practical Implementation](https://www.scratchapixel.com/lessons/3d-basic-rendering/rasterization-practical-implementation)
* [Advanced rasterizer (optimized implementation down to tiled rendering and SIMD code)](https://web.archive.org/web/20120220025947/http://devmaster.net/forums/topic/1145-advanced-rasterization/)

More can be found [here](https://www.onirom.fr/wiki/links/). (scattered)

[ThreeJS](https://threejs.org) and Blender served as reference point to compare the rendering result.
