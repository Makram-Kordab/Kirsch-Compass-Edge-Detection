#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <time.h>
#include <cuda_runtime.h>

#ifdef _WIN32
    #include <direct.h>
    #define MKDIR(path) _mkdir(path)
#else
    #include <sys/stat.h>
    #define MKDIR(path) mkdir(path, 0777)
#endif


// ===========================================================
//                     CUDA Kirsch Masks
// ===========================================================
// Stored in constant memory for fast access by all threads
__constant__ int d_kirsch_masks[8][3][3] = {
    { {-3, -3,  5}, {-3,  0,  5}, {-3, -3,  5} },     // East
    { {-3,  5,  5}, {-3,  0,  5}, {-3, -3, -3} },     // Northeast
    { { 5,  5,  5}, {-3,  0, -3}, {-3, -3, -3} },     // North
    { { 5,  5, -3}, { 5,  0, -3}, {-3, -3, -3} },     // Northwest
    { { 5, -3, -3}, { 5,  0, -3}, { 5, -3, -3} },     // West
    { {-3, -3, -3}, { 5,  0, -3}, { 5,  5, -3} },     // Southwest
    { {-3, -3, -3}, {-3,  0, -3}, { 5,  5,  5} },     // South
    { {-3, -3, -3}, {-3,  0,  5}, {-3,  5,  5} }      // Southeast
};


// ===========================================================
//                     CUDA KERNEL
// ===========================================================
__global__
void kirsch_kernel(const unsigned char* input,
                   unsigned char* output,
                   int width,
                   int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x; // column
    int y = blockIdx.y * blockDim.y + threadIdx.y; // row

    // Skip threads outside bounds
    if (x >= width || y >= height) return;

    // Skip borders
    if (x == 0 || x == width-1 || y == 0 || y == height-1) {
        output[y * width + x] = 0;
        return;
    }

    int max_response = -999999;

    // 8 Kirsch masks
    for (int k = 0; k < 8; k++) {
        int response = 0;

        // 3x3 region
        for (int i = -1; i <= 1; i++) {
            for (int j = -1; j <= 1; j++) {
                int pixel  = input[(y + i) * width + (x + j)];
                int weight = d_kirsch_masks[k][i + 1][j + 1];
                response += pixel * weight;
            }
        }

        if (response > max_response)
            max_response = response;
    }

    // Clamp
    if (max_response < 0) max_response = 0;
    if (max_response > 255) max_response = 255;

    output[y * width + x] = (unsigned char)max_response;
}


// ===========================================================
//                  READ PGM (same as sequential)
// ===========================================================
unsigned char* read_pgm(const char* filename, int* width, int* height) {
    FILE* f = fopen(filename, "rb");
    if (!f) return NULL;

    char magic[3];
    fscanf(f, "%2s", magic);
    if (strcmp(magic, "P5") != 0) return NULL;

    fscanf(f, "%d %d", width, height);
    int maxval;
    fscanf(f, "%d", &maxval);
    fgetc(f);

    int size = (*width) * (*height);
    unsigned char* data = (unsigned char*)malloc(size);
    fread(data, 1, size, f);
    fclose(f);
    return data;
}


// ===========================================================
//                  WRITE PGM (same as sequential)
// ===========================================================
void write_pgm(const char* filename, unsigned char* data, int width, int height) {
    FILE* f = fopen(filename, "wb");
    fprintf(f, "P5\n%d %d\n255\n", width, height);
    fwrite(data, 1, width * height, f);
    fclose(f);
}


// ===========================================================
//                      MAIN CUDA PROGRAM
// ===========================================================
int main() {
    char input_folder[]  = "Grayscale";
    char output_folder[] = "kirschCUDA_output";

    MKDIR(output_folder);

    DIR* dir = opendir(input_folder);
    if (!dir) {
        printf("Error opening Grayscale folder.\n");
        return 1;
    }

    struct dirent* entry;
    int image_count = 0;

    // CPU timer for total work
    clock_t total_start = clock();

    printf("Running CUDA Kirsch...\n");

    while ((entry = readdir(dir))) {
        if (entry->d_name[0] == '.') continue;
        if (!strstr(entry->d_name, ".pgm")) continue;

        // Build path names
        char input_path[256];
        sprintf(input_path, "%s/%s", input_folder, entry->d_name);

        char output_path[256];
        sprintf(output_path, "%s/%s", output_folder, entry->d_name);

        int width, height;
        unsigned char* h_input = read_pgm(input_path, &width, &height);
        if (!h_input) continue;

        image_count++;

        size_t pixels = width * height;

        unsigned char *d_input, *d_output;
        cudaMalloc(&d_input,  pixels);
        cudaMalloc(&d_output, pixels);

        cudaMemcpy(d_input, h_input, pixels, cudaMemcpyHostToDevice);

        // Thread block size
        dim3 block(16, 16);
        dim3 grid((width  + block.x - 1) / block.x,
                  (height + block.y - 1) / block.y);

        // Run kernel
        kirsch_kernel<<<grid, block>>>(d_input, d_output, width, height);

        // Copy result back
        unsigned char* h_output = (unsigned char*)malloc(pixels);
        cudaMemcpy(h_output, d_output, pixels, cudaMemcpyDeviceToHost);

        // Save output
        write_pgm(output_path, h_output, width, height);

        free(h_input);
        free(h_output);
        cudaFree(d_input);
        cudaFree(d_output);

        printf("Processed %s (%dx%d)\n", entry->d_name, width, height);
    }

    closedir(dir);

    // Stop timing
    clock_t total_end = clock();
    double total_time = (double)(total_end - total_start) / CLOCKS_PER_SEC;

    printf("\n=============== CUDA PERFORMANCE ===============\n");
    printf("Images processed : %d\n", image_count);
    printf("Total time       : %.6f seconds\n", total_time);
    printf("Avg per image    : %.6f seconds\n", total_time / image_count);
    printf("Throughput       : %.2f images/sec\n", image_count / total_time);
    printf("================================================\n");

    return 0;
}
