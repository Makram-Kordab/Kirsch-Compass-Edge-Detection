#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <mpi.h>

#ifdef _WIN32
    #include <direct.h>
    #define MKDIR(path) _mkdir(path)
#else
    #include <sys/stat.h>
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
//                 SIMPLE PGM (P5) READER
// ===========================================================
unsigned char* read_pgm(const char* filename, int* width, int* height) {
    FILE* f = fopen(filename, "rb");
    if (!f) {
        printf("Error opening file: %s\n", filename);
        return NULL;
    }

    char magic[3];
    if (fscanf(f, "%2s", magic) != 1) {
        printf("Error reading magic from: %s\n", filename);
        fclose(f);
        return NULL;
    }
    if (strcmp(magic, "P5") != 0) {
        printf("Not a P5 PGM file: %s\n", filename);
        fclose(f);
        return NULL;
    }

    int c = fgetc(f);
    while (c == '#') { // skip comment lines
        while (c != '\n' && c != EOF) {
            c = fgetc(f);
        }
        c = fgetc(f);
    }
    ungetc(c, f);

    if (fscanf(f, "%d %d", width, height) != 2) {
        printf("Error reading width/height from: %s\n", filename);
        fclose(f);
        return NULL;
    }

    int maxval;
    if (fscanf(f, "%d", &maxval) != 1) {
        printf("Error reading maxval from: %s\n", filename);
        fclose(f);
        return NULL;
    }

    fgetc(f); // consume single whitespace

    int size = (*width) * (*height);
    unsigned char* data = (unsigned char*)malloc(size);
    if (!data) {
        printf("Memory allocation error for image: %s\n", filename);
        fclose(f);
        return NULL;
    }

    if (fread(data, 1, size, f) != (size_t)size) {
        printf("Error reading pixel data from: %s\n", filename);
        free(data);
        fclose(f);
        return NULL;
    }

    fclose(f);
    return data;
}

// ===========================================================
//                 SIMPLE PGM (P5) WRITER
// ===========================================================
void write_pgm(const char* filename, unsigned char* data, int width, int height) {
    FILE* f = fopen(filename, "wb");
    if (!f) {
        printf("Error writing file: %s\n", filename);
        return;
    }
    fprintf(f, "P5\n%d %d\n255\n", width, height);
    fwrite(data, 1, width * height, f);
    fclose(f);
}

// ===========================================================
//           SEQUENTIAL KIRSCH (USED INSIDE MPI RANKS)
// ===========================================================
unsigned char* apply_kirsch_seq(unsigned char* img, int width, int height) {
    unsigned char* output = (unsigned char*)malloc(width * height);
    if (!output) {
        printf("Failed to allocate output.\n");
        return NULL;
    }
    memset(output, 0, width * height);

    for (int y = 1; y < height - 1; y++) {
        for (int x = 1; x < width - 1; x++) {

            int max_response = -999999;

            for (int k = 0; k < 8; k++) {
                int response = 0;

                for (int i = -1; i <= 1; i++) {
                    for (int j = -1; j <= 1; j++) {
                        int pixel  = img[(y + i) * width + (x + j)];
                        int weight = kirsch_masks[k][i + 1][j + 1];
                        response += pixel * weight;
                    }
                }

                if (response > max_response)
                    max_response = response;
            }

            if (max_response < 0)   max_response = 0;
            if (max_response > 255) max_response = 255;
            output[y * width + x] = (unsigned char)max_response;
        }
    }

    return output;
}

// ===========================================================
//         HELPER: LOAD ALL .PGM FILENAMES FROM A FOLDER
// ===========================================================

// Small strdup replacement (for portability)
char* my_strdup(const char* s) {
    size_t len = strlen(s) + 1;
    char* copy = (char*)malloc(len);
    if (copy) {
        memcpy(copy, s, len);
    }
    return copy;
}

// Comparator for qsort (sort filenames alphabetically)
int cmp_strings(const void* a, const void* b) {
    char* const* sa = (char* const*)a;
    char* const* sb = (char* const*)b;
    return strcmp(*sa, *sb);
}

// Loads all ".pgm" filenames from 'folder' into a dynamic array
// Returns the number of files, and sets *out_list to point to the array
int load_filenames(const char* folder, char*** out_list) {
    DIR* dir = opendir(folder);
    if (!dir) {
        printf("Cannot open folder: %s\n", folder);
        *out_list = NULL;
        return 0;
    }

    struct dirent* entry;
    char** list = NULL;
    int count = 0;
    int capacity = 0;

    while ((entry = readdir(dir)) != NULL) {
        // skip hidden and non-pgm
        if (entry->d_name[0] == '.') continue;
        if (!strstr(entry->d_name, ".pgm")) continue;

        if (count == capacity) {
            capacity = (capacity == 0) ? 64 : capacity * 2;
            list = (char**)realloc(list, capacity * sizeof(char*));
        }
        list[count] = my_strdup(entry->d_name);
        count++;
    }
    closedir(dir);

    // Sort the filenames so all ranks have the same order
    qsort(list, count, sizeof(char*), cmp_strings);

    *out_list = list;
    return count;
}

// Free filenames array
void free_filenames(char** list, int count) {
    for (int i = 0; i < count; i++) {
        free(list[i]);
    }
    free(list);
}

// ===========================================================
//                          MAIN (MPI)
// ===========================================================
int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);  // which process am I?
    MPI_Comm_size(MPI_COMM_WORLD, &size);  // how many processes total?

    char input_folder[]  = "Grayscale";
    char output_folder[] = "kirschMPI_output";

    if (rank == 0) {
        MKDIR(output_folder);
    }
    // Make sure all ranks wait until folder is (hopefully) created
    MPI_Barrier(MPI_COMM_WORLD);

    // Each rank loads the same list of filenames
    char** filenames = NULL;
    int total_images = load_filenames(input_folder, &filenames);

    if (total_images == 0) {
        if (rank == 0) {
            printf("No .pgm files found in %s\n", input_folder);
        }
        MPI_Finalize();
        return 0;
    }

    if (rank == 0) {
        printf("MPI Kirsch with %d process(es).\n", size);
        printf("Total images found: %d\n", total_images);
    }

    // Compute start/end indices for each rank (block distribution)
    int base = total_images / size;
    int rem  = total_images % size;

    int start, end;
    if (rank < rem) {
        start = rank * (base + 1);
        end   = start + (base + 1);
    } else {
        start = rank * base + rem;
        end   = start + base;
    }

    // Measure local time for this rank
    double t_start = MPI_Wtime();

    int local_count = 0;

   
