CC=gcc-11
STANDARD_FLAGS=-std=c11 -pedantic -D_GNU_SOURCE -D_POSIX_SOURCE -Wall
DEBUG_FLAGS=-DDEBUG -g -msse4.2 -mavx2 -mfpmath=sse -march=native
RELEASE_FLAGS=-O2 -msse4.2 -mavx2 -mfpmath=sse -march=native -flto
SRC_FBG=lib/lodepng/lodepng.c lib/nanojpeg/nanojpeg.c lib/fbg/fbgraphics.c
SRC_GLFW=lib/fbg/glfw/fbg_glfw.c
SMP=src/samples
# only engine; no windowing, links headless
SRC_RY=src/3dmath.c src/line.c src/rasterizer.c src/rasterizer_data.c src/shader.c src/camera.c src/3dobject.c src/scenenode.c src/renderer.c src/geom.c src/sampler.c src/grid.c src/mesh.c
SRC_CORE=$(SRC_FBG) $(SRC_GLFW) src/utils.c src/3dmath.c src/line.c src/rasterizer.c src/rasterizer_data.c src/shader.c src/camera.c src/3dobject.c src/scenenode.c src/renderer.c src/geom.c src/sampler.c src/grid.c src/mesh.c
SRC=$(SRC_CORE) src/main.c
SRC_SHOWCASE=$(SRC_CORE) $(SMP)/showcase.c
SRC_GAME=$(SRC_CORE) $(SMP)/fogrunner.c
SRC_LANDER=$(SRC_CORE) $(SMP)/lander.c
SRC_FPS=$(SRC_CORE) $(SMP)/sandstorm.c
SRC_ABYSS=$(SRC_CORE) $(SMP)/abyss.c
SRC_GLADE=$(SRC_CORE) $(SMP)/glade.c
SRC_ORRERY=lib/lodepng/lodepng.c $(SRC_RY) $(SMP)/orrery.c
SRC_TIDELINE=lib/lodepng/lodepng.c $(SRC_RY) $(SMP)/tideline.c
SRC_COGITO=lib/lodepng/lodepng.c $(SRC_RY) $(SMP)/cogito.c
SRC_CINDER=lib/lodepng/lodepng.c $(SRC_RY) $(SMP)/cinder.c
SRC_SWITCHBACK=lib/lodepng/lodepng.c $(SRC_RY) $(SMP)/switchback.c
SRC_RELIEF=$(SRC_CORE) $(SMP)/relief.c
SRC_NOCTURNE=lib/lodepng/lodepng.c $(SRC_RY) $(SMP)/nocturne.c
SRC_ORISON=lib/lodepng/lodepng.c $(SRC_RY) $(SMP)/orison.c
SRC_PALL=lib/lodepng/lodepng.c $(SRC_RY) $(SMP)/pall.c
SRC_PTREYES=lib/lodepng/lodepng.c $(SRC_RY) $(SMP)/ptreyes.c
SRC_BENTHOS=lib/lodepng/lodepng.c $(SRC_RY) $(SMP)/benthos.c
SRC_CANTRIP=lib/lodepng/lodepng.c $(SRC_RY) $(SMP)/cantrip.c
SRC_CLERESTORY=lib/lodepng/lodepng.c $(SRC_RY) $(SMP)/clerestory.c
OUT=reyesrt
LIBS= -lm -lpthread `pkg-config --static --libs glfw3` `pkg-config --libs glu` `pkg-config --libs glew`
INCS=-I ./src/ -I lib/ -I lib/fbg `pkg-config --cflags glfw3 glu`
DEFS=-DCGLM_ALL_UNALIGNED -DRY_SINGLE_FLOATING_POINT -DFBG_PARALLEL -DWITHOUT_STB_IMAGE -DWITHOUT_JPEG -DRY_ACCURATE -DRY_OPTIMIZED -DRY_GAMMA_CORRECTED
BPP=-DRY_BPP=4

all:
	$(CC) $(SRC) $(INCS) $(DEFS) $(BPP) $(STANDARD_FLAGS) $(RELEASE_FLAGS) $(LIBS) -o bin/$(OUT)

showcase:
	$(CC) $(SRC_SHOWCASE) $(INCS) $(DEFS) $(BPP) $(STANDARD_FLAGS) $(RELEASE_FLAGS) $(LIBS) -o bin/showcase

game:
	$(CC) $(SRC_GAME) $(INCS) $(DEFS) $(BPP) $(STANDARD_FLAGS) $(RELEASE_FLAGS) $(LIBS) -o bin/fogrunner

lander:
	$(CC) $(SRC_LANDER) $(INCS) $(DEFS) $(BPP) $(STANDARD_FLAGS) $(RELEASE_FLAGS) $(LIBS) -o bin/lander

fps:
	$(CC) $(SRC_FPS) $(INCS) $(DEFS) $(BPP) $(STANDARD_FLAGS) $(RELEASE_FLAGS) $(LIBS) -o bin/sandstorm

abyss:
	$(CC) $(SRC_ABYSS) $(INCS) $(DEFS) $(BPP) $(STANDARD_FLAGS) $(RELEASE_FLAGS) $(LIBS) -o bin/abyss

glade:
	$(CC) $(SRC_GLADE) $(INCS) $(DEFS) $(BPP) $(STANDARD_FLAGS) $(RELEASE_FLAGS) $(LIBS) -o bin/glade

# offline, max quality; writes a PNG
orrery:
	$(CC) $(SRC_ORRERY) -I ./src/ -I lib/ $(DEFS) $(BPP) $(STANDARD_FLAGS) $(RELEASE_FLAGS) -lm -o bin/orrery

tideline:
	$(CC) $(SRC_TIDELINE) -I ./src/ -I lib/ $(DEFS) $(BPP) $(STANDARD_FLAGS) $(RELEASE_FLAGS) -lm -o bin/tideline

cogito:
	$(CC) $(SRC_COGITO) -I ./src/ -I lib/ $(DEFS) $(BPP) $(STANDARD_FLAGS) $(RELEASE_FLAGS) -lm -o bin/cogito

cinder:
	$(CC) $(SRC_CINDER) -I ./src/ -I lib/ $(DEFS) $(BPP) $(STANDARD_FLAGS) $(RELEASE_FLAGS) -lm -o bin/cinder

switchback:
	$(CC) $(SRC_SWITCHBACK) -I ./src/ -I lib/ $(DEFS) $(BPP) $(STANDARD_FLAGS) $(RELEASE_FLAGS) -lm -o bin/switchback

nocturne:
	$(CC) $(SRC_NOCTURNE) -I ./src/ -I lib/ $(DEFS) $(BPP) $(STANDARD_FLAGS) $(RELEASE_FLAGS) -lm -o bin/nocturne

orison:
	$(CC) $(SRC_ORISON) -I ./src/ -I lib/ $(DEFS) $(BPP) $(STANDARD_FLAGS) $(RELEASE_FLAGS) -lm -o bin/orison

pall:
	$(CC) $(SRC_PALL) -I ./src/ -I lib/ $(DEFS) $(BPP) $(STANDARD_FLAGS) $(RELEASE_FLAGS) -lm -o bin/pall

ptreyes:
	$(CC) $(SRC_PTREYES) -I ./src/ -I lib/ $(DEFS) $(BPP) $(STANDARD_FLAGS) $(RELEASE_FLAGS) -lm -o bin/ptreyes

benthos:
	$(CC) $(SRC_BENTHOS) -I ./src/ -I lib/ $(DEFS) $(BPP) $(STANDARD_FLAGS) $(RELEASE_FLAGS) -lm -o bin/benthos

cantrip:
	$(CC) $(SRC_CANTRIP) -I ./src/ -I lib/ $(DEFS) $(BPP) $(STANDARD_FLAGS) $(RELEASE_FLAGS) -lm -o bin/cantrip

clerestory:
	$(CC) $(SRC_CLERESTORY) -I ./src/ -I lib/ $(DEFS) $(BPP) $(STANDARD_FLAGS) $(RELEASE_FLAGS) -lm -o bin/clerestory

relief:
	$(CC) $(SRC_RELIEF) $(INCS) $(DEFS) $(BPP) $(STANDARD_FLAGS) $(RELEASE_FLAGS) $(LIBS) -o bin/relief

release_fixed:
	$(CC) $(SRC) $(INCS) $(DEFS) $(BPP) $(STANDARD_FLAGS) $(RELEASE_FLAGS) -DRY_FIXED $(LIBS) -o bin/$(OUT)

debug:
	$(CC) $(SRC) $(INCS) $(DEFS) $(BPP) $(STANDARD_FLAGS) $(DEBUG_FLAGS) $(LIBS) -o bin/$(OUT)

debug2:
	$(CC) $(SRC) $(INCS) $(DEFS) $(BPP) $(STANDARD_FLAGS) $(DEBUG_FLAGS) -fsanitize=address -fsanitize=undefined $(LIBS) -o bin/$(OUT)
