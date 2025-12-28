#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>     // For directory scanning
#include <sys/stat.h>   // For mkdir on Linux/Windows
#include <math.h>
#include <time.h>
#include <omp.h>

// ===========================================================
//                 KIRSCH MASKS (8 DIRECTIONS)
// ===========================================================
int kirsch_masks[8][3][3] = {
    {   // M0 – East
        {-3, -3,  5},
        {-3,  0,  5},
        {-3, -3,  5}
    },
    {   // M1 – Northeast
        {-3,  5,  5},
        {-3,  0,  5},
        {-3, -3, -3}
    },
    {   // M2 – North
        { 5,  5,  5},
        {-3,  0, -3},
        {-3, -3, -3}
    },
    {   // M3 – Northwest
        { 5,  5, -3},
        { 5,  0, -3},
        {-3, -3, -3}
    },
    {   // M4 – West
        { 5, -3, -3},
        { 5,  0, -3},
        { 5, -3, -3}
    },
    {   // M5 – Southwest
        {-3, -3, -3},
        { 5,  0, -3},
        { 5,  5, -3}
    },
    {   // M6 – South
        {-3, -3, -3},
        {-3,  0, -3},
        { 5,  5,  5}
    },
    {   // M7 – Southeast
        {-3, -3, -3},
        {-3,  0,  5},
        {-3,  5,  5}
    }
};


// ===========================================================
//                    READ PGM (P5) IMAGE
// ===========================================================
unsigned char* read_pgm(const char* filename, int* width, int* height) {
    FILE* f = fopen(filename, "rb");
    if (!f) { printf("Error opening file: %s\n", filename); return NULL; }

    char magic[3];
    fscanf(f, "%2s", magic);  // Read magic number ("P5")
    
    if (strcmp(magic, "P5") != 0) {
        printf("Not a P5 PGM file: %s\n", filename);
        fclose(f);
        return NULL;
    }

    fscanf(f, "%d %d", width, height);   // Read width & height
    int maxval;
    fscanf(f, "%d", &maxval);            // Read max value (normally 255)
    fgetc(f);                            // Consume one whitespace char

    int size = (*width) * (*height);
    unsigned char* data = (unsigned char*)malloc(size);

    fread(data, 1, size, f);  // Read pixel data
    fclose(f);
    return data;
}


// ===========================================================
//                   WRITE PGM OUTPUT IMAGE
// ===========================================================
void write_pgm(const char* filename, unsigned char* data, int width, int height) {
    FILE* f = fopen(filename, "wb");
    if (!f) { printf("Error writing file: %s\n", filename); return; }

    // Write PGM header (P5)
    fprintf(f, "P5\n%d %d\n255\n", width, height);

    // Write pixel data
    fwrite(data, 1, width * height, f);
    fclose(f);
}


// ===========================================================
//             APPLY KIRSCH OPERATOR (SEQUENTIAL)
// ===========================================================
unsigned char* apply_kirsch_omp(unsigned char* img, int width, int height, int num_threads) {
    unsigned char* output = (unsigned char*)malloc(width * height);
    memset(output, 0, width * height);

    // Tell OpenMP how many threads to use
    omp_set_num_threads(num_threads);

    // Parallelize the 2D loops
    #pragma omp parallel for collapse(2)
    for (int y = 1; y < height - 1; y++) {
        for (int x = 1; x < width - 1; x++) {

            int max_response = -999999;

            // Apply all 8 masks
            for (int k = 0; k < 8; k++) {
                int response = 0;

                for (int i = -1; i <= 1; i++) {
                    for (int j = -1; j <= 1; j++) {
                        int pixel = img[(y + i) * width + (x + j)];
                        int weight = kirsch_masks[k][i + 1][j + 1];
                        response += pixel * weight;
                    }
                }

                if (response > max_response)
                    max_response = response;
            }

            // Clamp and store
            if (max_response < 0) max_response = 0;
            if (max_response > 255) max_response = 255;
            output[y * width + x] = (unsigned char)max_response;
        }
    }

    return output;
}


// ===========================================================
//                MAIN PROGRAM — PROCESS ALL FILES
// ===========================================================
int main() {
    char input_folder[] = "Grayscale";      
    char output_folder[] = "kirschOpenMP_output";
    int num_threads = 8;

    mkdir(output_folder
    #ifdef _WIN32
    );
    #else
    , 0777);
    #endif

    DIR* dir = opendir(input_folder);
    if (!dir) { 
        printf("Cannot open input folder.\n"); 
        return 1; 
    }

    struct dirent* entry;

    int image_count = 0;

    // ============================
    // START TIMING
    // ============================
    clock_t start = clock();

    while ((entry = readdir(dir)) != NULL) {

        if (entry->d_name[0] == '.') continue;  // skip . and ..

        char input_path[256];
        sprintf(input_path, "%s/%s", input_folder, entry->d_name);

        int width, height;
        unsigned char* img = read_pgm(input_path, &width, &height);
        if (!img) continue;

        image_count++;

        printf("Processing %s (%dx%d)\n", entry->d_name, width, height);

        unsigned char* output = apply_kirsch_omp(img, width, height, num_threads);

        char output_path[256];
        sprintf(output_path, "%s/%s", output_folder, entry->d_name);

        write_pgm(output_path, output, width, height);

        free(img);
        free(output);
    }

    closedir(dir);

    // ============================
    // END TIMING
    // ============================
    clock_t end = clock();

    // CONVERT CLOCK TICKS → SECONDS
    double total_time = (double)(end - start) / CLOCKS_PER_SEC;
    double avg_time = total_time / image_count;
    double throughput = image_count / total_time;

    printf("\n================ PERFORMANCE ================\n");
    printf("OpenMP implementation\n");
    printf("Total images processed: %d\n", image_count);
    printf("Total execution time: %.6f seconds\n", total_time);
    printf("Average time per image: %.6f seconds\n", avg_time);
    printf("Throughput: %.2f images/second\n", throughput);
    printf("============================================\n");

    return 0;
}