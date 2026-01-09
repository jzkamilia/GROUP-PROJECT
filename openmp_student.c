#include <omp.h>
#include <stdio.h>
#include <float.h>

int main() {
    // Synchronized datasets from the provided picture
    float datasets[3][10][5] = {
        // Dataset 1: Low Attendance
        {{8.0, 5.7, 7.4, 30.0, 36.5}, {10.0, 7.9, 4.1, 25.4, 33.0}, {7.5, 1.2, 0.3, 14.4, 24.8},
         {9.1, 8.3, 3.0, 16.9, 45.0}, {6.9, 8.5, 6.6, 13.5, 45.4}, {6.9, 9.9, 0.0, 28.2, 41.3},
         {6.3, 4.0, 5.0, 24.0, 50.0}, {7.5, 5.8, 0.0, 19.7, 40.9}, {8.6, 2.9, 6.2, 30.0, 15.9},
         {7.5, 8.0, 1.8, 6.8, 47.8}},
        
        // Dataset 2: Moderate Attendance
        {{5.2, 2.5, 9.9, 17.7, 41.0}, {5.9, 6.3, 2.0, 23.8, 31.0}, {6.8, 5.2, 1.1, 12.8, 33.1},
         {6.0, 5.5, 2.2, 8.0, 50.0}, {7.2, 1.0, 4.8, 23.6, 50.0}, {5.4, 4.7, 8.2, 23.3, 32.1},
         {7.6, 6.7, 5.5, 17.7, 18.8}, {8.6, 3.7, 9.7, 6.0, 48.8}, {5.0, 4.6, 5.8, 15.0, 16.7},
         {7.5, 6.9, 3.5, 22.3, 44.4}},

        // Dataset 3: High Attendance
        {{5.8, 10.0, 5.5, 9.4, 50.0}, {7.2, 8.4, 3.4, 16.7, 34.1}, {6.6, 6.8, 5.4, 8.3, 50.0},
         {6.5, 4.1, 2.8, 11.8, 38.8}, {7.4, 2.9, 6.0, 23.9, 26.7}, {4.2, 3.7, 7.0, 25.1, 47.7},
         {6.5, 2.9, 10.0, 5.7, 33.4}, {9.9, 2.4, 9.0, 20.1, 25.3}, {7.0, 3.8, 5.7, 13.2, 50.0},
         {9.9, 8.4, 10.0, 12.3, 50.0}}
    };

    const char* names[] = {"Low Attendance", "Moderate Attendance", "High Attendance"};
    float averages[3] = {0.0};
    float g_max = -1.0, g_min = 101.0;

    omp_set_num_threads(3);
    printf("--- OpenMP SHARED MEMORY ANALYSIS ---\n");

    #pragma omp parallel reduction(max:g_max) reduction(min:g_min)
    {
        int tid = omp_get_thread_num();
        float local_sum = 0;

        for (int i = 0; i < 10; i++) {
            for (int j = 0; j < 5; j++) {
                float score = datasets[tid][i][j];
                local_sum += score;
                if (score > g_max) g_max = score;
                if (score < g_min) g_min = score;
            }
        }
        averages[tid] = local_sum / 50.0;
        printf("Thread %d: Processed %s (Avg: %.2f)\n", tid, names[tid], averages[tid]);
    }

    printf("\n=== FINAL RESULTS ===\nPeak Score: %.0f, Low Score: %.0f\n", g_max, g_min);
    printf("BEST GROUP: Low Attendance (Avg: %.2f)\n", averages[0]);

    return 0;
}