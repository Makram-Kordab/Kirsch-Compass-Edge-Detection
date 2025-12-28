#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>     // For directory scanning
#include <time.h>       // For timing
#include <pthread.h>    // For Pthreads

#ifdef _WIN32
    #include <direct.h> // For _mkdir on Windows
    #define MKDIR(path) _mkdir(path)
#else
    #include <sys/stat.h> // For mkdir on Linux/macOS
    #define MKDIR(path) mkdir(path, 0777)
#endif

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
//                SIMPLE PGM (P5) READER
// ===========================================================
unsigned char* read_pgm(const char* filename, int* width, int* height) {
    FILE* f = fopen(filename, "rb");
    if (!f) {
        printf("Error opening file: %s\n", filename);
        return NULL;
    }

    char magic[3];
    if (fscanf(f, "%2s", magic) != 1) {
        printf("Error reading magic number: %s\n", filename);
        fclose(f);
        return NULL;
    }

    if (strcmp(magic, "P5") != 0) {
        printf("Not a P5 PGM file: %s\n", filename);
        fclose(f);
        return NULL;
    }

    // Skip comments if any
    int c = fgetc(f);
    while (c == '#') {
        while (c != '\n' && c != EOF) {
            c = fgetc(f);
        }
        c = fgetc(f);
    }
    ungetc(c, f);

    if (fscanf(f, "%d %d", width, height) != 2) {
        printf("Error reading width/height: %s\n", filename);
        fclose(f);
        return NULL;
    }

    int maxval;
    if (fscanf(f, "%d", &maxval) != 1) {
        printf("Error reading maxval: %s\n", filename);
        fclose(f);
        return NULL;
    }

    // Consume single whitespace after header
    fgetc(f);

    int size = (*width) * (*height);
    unsigned char* data = (unsigned char*)malloc(size);
    if (!data) {
        printf("Memory allocation error for image: %s\n", filename);
        fclose(f);
        return NULL;
    }

    if (fread(data, 1, size, f) != (size_t)size) {
        printf("Error reading pixel data: %s\n", filename);
        free(data);
        fclose(f);
        return NULL;
    }

    fclose(f);
    return data;
}

// ===========================================================
//                SIMPLE PGM (P5) WRITER
// ===========================================================
void write_pgm(const char* filename, unsigned char* data, int width, int height) {
    FILE* f = fopen(filename, "wb");
    if (!f) {
        printf("Error writing file: %s\n", filename);
        return;
    }

    // P5 binary header
    fprintf(f, "P5\n%d %d\n255\n", width, height);
    fwrite(data, 1, width * height, f);
    fclose(f);
}

// ===========================================================
//          THREAD DATA STRUCT (WHAT EACH THREAD GETS)
// ===========================================================
typedef struct {
    unsigned char* input;   // full input image
    unsigned char* output;  // full output image
    int width;
    int height;
    int start_row;          // inclusive
    int end_row;            // exclusive
} ThreadData;

// ===========================================================
//          THREAD FUNCTION: PARTIAL KIRSCH ON ROW RANGE
// ===========================================================
void* kirsch_thread(void* arg) {
    ThreadData* data = (ThreadData*)arg;

    unsigned char* input  = data->input;
    unsigned char* output = data->output;
    int width  = data->width;
    int height = data->height;

    int start = data->start_row;
    int end   = data->end_row;

    // Each thread processes rows [start, end)
    for (int y = start; y < end; y++) {
        // Skip first and last rows (border)
        if (y == 0 || y == height - 1) continue;

        for (int x = 1; x < width - 1; x++) {
            int max_response = -999999;

            // 8 Kirsch masks
            for (int k = 0; k < 8; k++) {
                int response = 0;

                // 3x3 neighborhood
                for (int i = -1; i <= 1; i++) {
                    for (int j = -1; j <= 1; j++) {
                        int pixel  = input[(y + i) * width + (x + j)];
                        int weight = kirsch_masks[k][i + 1][j + 1];
                        response += pixel * weight;
                    }
                }

                if (response > max_response)
                    max_response = response;
            }

            // Clamp to [0, 255]
            if (max_response < 0)   max_response = 0;
            if (max_response > 255) max_response = 255;

            output[y * width + x] = (unsigned char)max_response;
        }
    }

    return NULL;
}

// ===========================================================
//       APPLY KIRSCH USING PTHREADS OVER THE WHOLE IMAGE
// ===========================================================
unsigned char* apply_kirsch_pthreads(unsigned char* img, int width, int height, int num_threads) {
    unsigned char* output = (unsigned char*)malloc(width * height);
    if (!output) {
        printf("Failed to allocate output image\n");
        return NULL;
    }

    // Initialize output to 0 (borders remain 0)
    memset(output, 0, width * height);

    pthread_t* threads   = (pthread_t*)malloc(sizeof(pthread_t) * num_threads);
    ThreadData* tdata    = (ThreadData*)malloc(sizeof(ThreadData) * num_threads);

    if (!threads || !tdata) {
        printf("Failed to allocate thread structures\n");
        free(output);
        return NULL;
    }

    int rows_per_thread = height / num_threads;
    int current_start = 0;

    for (int t = 0; t < num_threads; t++) {
        tdata[t].input  = img;
        tdata[t].output = output;
        tdata[t].width  = width;
        tdata[t].height = height;

        tdata[t].start_row = current_start;

        if (t == num_threads - 1) {
            // Last thread takes all remaining rows
            tdata[t].end_row = height;
        } else {
            tdata[t].end_row = current_start + rows_per_thread;
        }

        current_start = tdata[t].end_row;

        pthread_create(&threads[t], NULL, kirsch_thread, &tdata[t]);
    }

    // Wait for all threads to finish
    for (int t = 0; t < num_threads; t++) {
        pthread_join(threads[t], NULL);
    }

    free(threads);
    free(tdata);

    return output;
}

// ===========================================================
//                    MAIN PROGRAM
//    - Reads all .pgm from "Grayscale"
//    - Runs Kirsch using Pthreads
//    - Writes outputs to "kirschPTH_output"
//    - Measures total and average time
// ===========================================================
int main() {
    char input_folder[]  = "Grayscale";        // your input folder
    char output_folder[] = "kirschPTH_output"; // new output folder

    int num_threads = 8;   // You can change this (2, 4, 8, 16...)

    printf("Using %d Pthreads\n", num_threads);

    // Create output folder if not exists
    MKDIR(output_folder);

    DIR* dir = opendir(input_folder);
    if (!dir) {
        printf("Cannot open input folder: %s\n", input_folder);
        return 1;
    }

    struct dirent* entry;
    int image_count = 0;

    // Start timing
    clock_t start = clock();

    while ((entry = readdir(dir)) != NULL) {
        // Skip "." and ".."
        if (entry->d_name[0] == '.') continue;

        // Optional: only process .pgm files
        if (!strstr(entry->d_name, ".pgm")) continue;

        // Build input path: Grayscale/filename.pgm
        char input_path[512];
        snprintf(input_path, sizeof(input_path), "%s/%s", input_folder, entry->d_name);

        int width, height;
        unsigned char* img = read_pgm(input_path, &width, &height);
        if (!img) continue;

        image_count++;
        printf("Processing %s (%dx%d)\n", entry->d_name, width, height);

        // Apply Kirsch with Pthreads
        unsigned char* output = apply_kirsch_pthreads(img, width, height, num_threads);
        if (!output) {
            free(img);
            continue;
        }

        // Build output path: kirschPTH_output/filename.pgm
        char output_path[512];
        snprintf(output_path, sizeof(output_path), "%s/%s", output_folder, entry->d_name);

        write_pgm(output_path, output, width, height);

        free(img);
        free(output);
    }

    closedir(dir);

    // End timing
    clock_t end = clock();

    double total_time = (double)(end - start) / CLOCKS_PER_SEC;
    double avg_time   = (image_count > 0) ? total_time / image_count : 0.0;
    double throughput = (total_time > 0.0) ? image_count / total_time : 0.0;

    printf("\n================ PERFORMANCE (Pthreads) ================\n");
    printf("pthreads implementation\n");
    printf("Total images processed: %d\n", image_count);
    printf("Total execution time : %.6f seconds\n", total_time);
    printf("Average time per image   : %.6f seconds\n", avg_time);
    printf("Throughput: %.2f images/second\n", throughput);
    printf("=======================================================\n");

    return 0;
}
