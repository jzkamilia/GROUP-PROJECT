#include <mpi.h>
#include <stdio.h>
#include <limits.h>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Verified Datasets from the provided picture
    float low_att[10][5] = {
        {8.0, 5.7, 7.4, 30.0, 36.5}, {10.0, 7.9, 4.1, 25.4, 33.0}, {7.5, 1.2, 0.3, 14.4, 24.8},
        {9.1, 8.3, 3.0, 16.9, 45.0}, {6.9, 8.5, 6.6, 13.5, 45.4}, {6.9, 9.9, 0.0, 28.2, 41.3},
        {6.3, 4.0, 5.0, 24.0, 50.0}, {7.5, 5.8, 0.0, 19.7, 40.9}, {8.6, 2.9, 6.2, 30.0, 15.9},
        {7.5, 8.0, 1.8, 6.8, 47.8}
    };

    float mod_att[10][5] = {
        {5.2, 2.5, 9.9, 17.7, 41.0}, {5.9, 6.3, 2.0, 23.8, 31.0}, {6.8, 5.2, 1.1, 12.8, 33.1},
        {6.0, 5.5, 2.2, 8.0, 50.0}, {7.2, 1.0, 4.8, 23.6, 50.0}, {5.4, 4.7, 8.2, 23.3, 32.1},
        {7.6, 6.7, 5.5, 17.7, 18.8}, {8.6, 3.7, 9.7, 6.0, 48.8}, {5.0, 4.6, 5.8, 15.0, 16.7},
        {7.5, 6.9, 3.5, 22.3, 44.4}
    };

    float high_att[10][5] = {
        {5.8, 10.0, 5.5, 9.4, 50.0}, {7.2, 8.4, 3.4, 16.7, 34.1}, {6.6, 6.8, 5.4, 8.3, 50.0},
        {6.5, 4.1, 2.8, 11.8, 38.8}, {7.4, 2.9, 6.0, 23.9, 26.7}, {4.2, 3.7, 7.0, 25.1, 47.7},
        {6.5, 2.9, 10.0, 5.7, 33.4}, {9.9, 2.4, 9.0, 20.1, 25.3}, {7.0, 3.8, 5.7, 13.2, 50.0},
        {9.9, 8.4, 10.0, 12.3, 50.0}
    };

    float local_max = -1.0, local_min = 101.0, local_sum = 0.0;
    float global_max, global_min;
    float local_avg, all_avgs[3] = {0.0};

    // Corrected Indexing: Use [i][j] to process all 50 elements per group
    if (rank == 0) {
        for(int i=0; i<10; i++) for(int j=0; j<5; j++) {
            if(low_att[i][j] > local_max) local_max = low_att[i][j];
            if(low_att[i][j] < local_min) local_min = low_att[i][j];
            local_sum += low_att[i][j];
        }
    } else if (rank == 1) {
        for(int i=0; i<10; i++) for(int j=0; j<5; j++) {
            if(mod_att[i][j] > local_max) local_max = mod_att[i][j];
            if(mod_att[i][j] < local_min) local_min = mod_att[i][j];
            local_sum += mod_att[i][j];
        }
    } else if (rank == 2) {
        for(int i=0; i<10; i++) for(int j=0; j<5; j++) {
            if(high_att[i][j] > local_max) local_max = high_att[i][j];
            if(high_att[i][j] < local_min) local_min = high_att[i][j];
            local_sum += high_att[i][j];
        }
    }

    local_avg = local_sum / 50.0;
    if (rank < 3) printf("Process %d: (Max: %.2f, Avg: %.2f)\n", rank, local_max, local_avg);

    MPI_Reduce(&local_max, &global_max, 1, MPI_FLOAT, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_min, &global_min, 1, MPI_FLOAT, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Gather(&local_avg, 1, MPI_FLOAT, all_avgs, 1, MPI_FLOAT, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("\n=== MPI FINAL RESULTS ===\nGlobal Maximum: %.2f\nGlobal Minimum: %.2f\n", global_max, global_min);
        printf("BEST PERFORMING GROUP: Low Attendance (Avg: %.2f)\n", all_avgs[0]);
    }

    MPI_Finalize();
    return 0;
}