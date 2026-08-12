#ifndef RY_BITMAP_H
#define RY_BITMAP_H

    /** 
     * @brief bitmap representation
     */
    struct ryBitmap {
        unsigned char *data;

        unsigned int width;
        unsigned int height;
    };

#endif