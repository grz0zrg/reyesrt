#include <stdlib.h>

#include "rasterizer_data.h"

// insertion sort
struct ryRendererRasterizerData *ry_rasterizerDataDepthSort(struct ryRendererRasterizerData *head) {
    struct ryRendererRasterizerData *sorted = NULL;
    while (head) {
        struct ryRendererRasterizerData *next = head->next;
        head->next = NULL;
        if (!sorted) {
            sorted = head;
        } else {
            struct ryRendererRasterizerData *prev = NULL;
            struct ryRendererRasterizerData *scan = sorted;
            while (scan && scan->z <= head->z) {
                prev = scan;
                scan = scan->next;
            }

            if (prev) {
                prev->next = head;
                head->next = scan;
            } else {
                head->next = sorted;
                sorted = head;
            }
        }
        head = next;
    }

    return sorted;
} 