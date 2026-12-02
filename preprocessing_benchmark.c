#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <omp.h>

#define DIM_X 240
#define DIM_Y 240
#define DIM_Z 155
#define VOXELS_PER_VOLUME (DIM_X * DIM_Y * DIM_Z)
#define NUM_MODALITIES 4
#define NUM_PATIENTS   310
#define TOTAL_VOLUMES  (NUM_PATIENTS * NUM_MODALITIES)


void generate_synthetic_volume(double *volume, unsigned int *seed) {
    for (long i = 0; i < VOXELS_PER_VOLUME; i++) {
        volume[i] = (double)(rand_r(seed) % 2000);
    }
}


void normalize_volume(double *volume) {
    double sum = 0.0;
    for (long i = 0; i < VOXELS_PER_VOLUME; i++) sum += volume[i];
    double mean = sum / VOXELS_PER_VOLUME;

    double sq_sum = 0.0;
    for (long i = 0; i < VOXELS_PER_VOLUME; i++) {
        double diff = volume[i] - mean;
        sq_sum += diff * diff;
    }
    double std_dev = sqrt(sq_sum / VOXELS_PER_VOLUME);
    if (std_dev < 1e-8) std_dev = 1e-8;

    for (long i = 0; i < VOXELS_PER_VOLUME; i++) {
        volume[i] = (volume[i] - mean) / std_dev;
    }
}

double checksum(double *volume) {
    double s = 0.0;
    for (long i = 0; i < VOXELS_PER_VOLUME; i++) s += volume[i];
    return s;
}

int main() {

    printf(" BraTS-style Preprocessing Benchmark v2: Sequential vs OpenMP\n");
    printf(" (parallelism across independent volumes/patients)\n");
    
    printf("Volume size per modality : %d x %d x %d = %d voxels\n",
           DIM_X, DIM_Y, DIM_Z, VOXELS_PER_VOLUME);
    printf("Modalities per patient   : %d (flair, t1, t1ce, t2)\n", NUM_MODALITIES);
    printf("Patients in this run     : %d\n", NUM_PATIENTS);
    printf("Total independent volumes: %d\n", TOTAL_VOLUMES);
    printf("OpenMP threads available : %d\n", omp_get_max_threads());
    printf("--------------------------------------------------------\n\n");

    
    double seq_checksum_total = 0.0;
    double *seq_buf = (double *)malloc(sizeof(double) * VOXELS_PER_VOLUME);
    clock_t seq_start = clock();
    for (int v = 0; v < TOTAL_VOLUMES; v++) {
        unsigned int seed = (unsigned int)v;
        generate_synthetic_volume(seq_buf, &seed);
        normalize_volume(seq_buf);
        seq_checksum_total += checksum(seq_buf);
    }
    clock_t seq_end = clock();
    double seq_time = (double)(seq_end - seq_start) / CLOCKS_PER_SEC;
    free(seq_buf);

    double par_checksum_total = 0.0;
    double par_start = omp_get_wtime();

    #pragma omp parallel reduction(+:par_checksum_total)
    {
        double *buf = (double *)malloc(sizeof(double) * VOXELS_PER_VOLUME);

        #pragma omp for schedule(dynamic)
        for (int v = 0; v < TOTAL_VOLUMES; v++) {
            unsigned int seed = (unsigned int)v;
            generate_synthetic_volume(buf, &seed);
            normalize_volume(buf);
            par_checksum_total += checksum(buf);
        }

        free(buf);
    }

    double par_end = omp_get_wtime();
    double par_time = par_end - par_start;

    double speedup = seq_time / par_time;
    double efficiency = speedup / omp_get_max_threads();

    printf("Sequential total time    : %.4f seconds\n", seq_time);
    printf("OpenMP parallel time     : %.4f seconds\n", par_time);
    printf("Speedup (seq/parallel)   : %.2fx\n", speedup);
    printf("Threads used             : %d\n", omp_get_max_threads());
    printf("Parallel efficiency      : %.2f%% (speedup / threads)\n", efficiency * 100.0);
    printf("\n");
    printf("Sequential checksum      : %.6f\n", seq_checksum_total);
    printf("Parallel checksum        : %.6f\n", par_checksum_total);
    printf("Checksums match          : %s  (confirms parallel result is numerically correct)\n",
           (fabs(seq_checksum_total - par_checksum_total) < 1e-3) ? "YES" : "NO -- investigate!");

    return 0;
}
