#include <stdarg.h>
#include <string.h>
#include <stdio.h>

#include "fbgraphics.h"

void fbg_writeValue(struct _fbg *fbg, int x, int y, int xalign, int r, int g, int b, char *fmt, ...) {
    static char text_buffer[40]; // 40 is based on 8px glyph width with 320px wide display

    va_list args;
    va_start(args, fmt);
    vsnprintf(text_buffer, sizeof(text_buffer), fmt, args);
    va_end(args);

    if (xalign == 1) {
        fbg_text(fbg, &fbg->current_font, text_buffer, x - strlen(text_buffer) * fbg->current_font.glyph_width, y, r, g, b);
    } else if (xalign == 2) {
        fbg_text(fbg, &fbg->current_font, text_buffer, fbg->width / 2 - (strlen(text_buffer) * fbg->current_font.glyph_width / 2), y, r, g, b);
    } else {
        fbg_text(fbg, &fbg->current_font, text_buffer, x, y, r, g, b);
    }
}