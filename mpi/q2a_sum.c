/* Program 2A: parallel array sum using MPI_Scatter + MPI_Reduce.
 * Run: mpirun -np {1,2,4} ./q2a_sum
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#define N 1000000

int main(int argc, char *argv[]) {
    int rank, p;
    int *arr = NULL;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    if (N % p != 0) {
        if (rank == 0) fprintf(stderr, "N=%d must be divisible by p=%d\n", N, p);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int chunk = N / p;

    if (rank == 0) {
        arr = malloc((size_t)N * sizeof(int));
        if (!arr) { fprintf(stderr, "malloc failed\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
        for (int i = 0; i < N; i++) arr[i] = i + 1;
    }
    int *local = malloc((size_t)chunk * sizeof(int));
    if (!local) { fprintf(stderr, "malloc failed\n"); MPI_Abort(MPI_COMM_WORLD, 1); }

    MPI_Barrier(MPI_COMM_WORLD);           /* align all ranks so the timing is fair */
    double t0 = MPI_Wtime();

    /* MPI_Scatter: root splits arr into p equal chunks, one per process */
    MPI_Scatter(arr, chunk, MPI_INT, local, chunk, MPI_INT, 0, MPI_COMM_WORLD);

    long long local_sum = 0;
    for (int i = 0; i < chunk; i++) local_sum += local[i];

    long long global_sum = 0;
    /* MPI_Reduce: add all local sums into global_sum at root */
    MPI_Reduce(&local_sum, &global_sum, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double t1 = MPI_Wtime();

    if (rank == 0) {
        long long expected = (long long)N * (N + 1) / 2;
        printf("p = %d | global sum = %lld | expected = %lld | %s\n", p, global_sum, expected,
               global_sum == expected ? "PASS" : "FAIL");
        printf("Elapsed time (parallel section): %.6f s\n", t1 - t0);
        free(arr);
    }
    free(local);
    MPI_Finalize();
    return 0;
}
