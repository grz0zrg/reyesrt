#ifndef RY_GEOM_H
#define RY_GEOM_H

    #include "common.h"

    // note : all points are vec4!
    extern void ry_planePoint(mfloat_t *p, mfloat_t nu, mfloat_t nv);
    extern void ry_spherePoint(mfloat_t *p, mfloat_t nu, mfloat_t nv);
    extern void ry_cylinderPoint(mfloat_t *p, mfloat_t nu, mfloat_t nv, mfloat_t nr, mfloat_t h);
    extern void ry_torusPoint(mfloat_t *p, mfloat_t nu, mfloat_t nv, mfloat_t radius, mfloat_t tube);
    extern void ry_conePoint(mfloat_t *p, mfloat_t nu, mfloat_t nv, mfloat_t nr, mfloat_t h);
    extern void ry_mobiusPoint(mfloat_t *p, mfloat_t nu, mfloat_t nv, mfloat_t radius, mfloat_t width);
    extern void ry_superellipsoidPoint(mfloat_t *p, mfloat_t nu, mfloat_t nv, mfloat_t e1, mfloat_t e2);
    // signed power (superellipsoid building block; handy for custom cross-sections)
    extern mfloat_t ry_sgnPow(mfloat_t x, mfloat_t m);
    extern int ry_bezierPathIndex(int i, int j);
    extern void ry_bezierPatchPoint(mfloat_t *p, mfloat_t c[][3], mfloat_t nu, mfloat_t nv);
    // ryGrid.eval_geom adapter; pass the 16 control points (mfloat_t[16][3]) as the grid user_data
    extern void ry_bezierPatchEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv);

#endif