/* Program 2B: distributed prime counter with MPI_Bcast + MPI_Gather.
 * Usage: mpirun -np 4 ./q2b_primes 2 100000
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

static int is_prime(long n) {
    if (n < 2) return 0;
    if (n < 4) return 1;
    if (n % 2 == 0) return 0;
    for (long d = 3; d * d <= n; d += 2) if (n % d == 0) return 0;
    return 1;
}

int main(int argc, char *argv[]) {
    int rank, p;
    long range[2] = {0, 0};                 /* range[0] = a, range[1] = b */

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    if (rank == 0) {
        if (argc != 3) { fprintf(stderr, "Usage: %s a b\n", argv[0]); MPI_Abort(MPI_COMM_WORLD, 1); }
        range[0] = atol(argv[1]);
        range[1] = atol(argv[2]);
        if (range[0] > range[1]) { fprintf(stderr, "a must be <= b\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
    }
    /* MPI_Bcast: ONE call sends the packed {a, b} array from root to everyone */
    MPI_Bcast(range, 2, MPI_LONG, 0, MPI_COMM_WORLD);
    long a = range[0], b = range[1];

    long total_len = b - a + 1;
    long chunk = (total_len + p - 1) / p;   /* ceil so the whole range is covered */
    long lo = a + (long)rank * chunk;
    long hi = a + (long)(rank + 1) * chunk - 1;
    if (hi > b) hi = b;

    int local_count = 0;
    for (long n = lo; n <= hi; n++) local_count += is_prime(n);

    int *counts = NULL;
    if (rank == 0) counts = malloc(p * sizeof(int));
    /* MPI_Gather: collect each process's local count into counts[] at root */
    MPI_Gather(&local_count, 1, MPI_INT, counts, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        long total = 0;
        for (int r = 0; r < p; r++) {
            long rlo = a + (long)r * chunk, rhi = a + (long)(r + 1) * chunk - 1;
            if (rhi > b) rhi = b;
            printf("Process %d: range [%ld, %ld] -> %d primes\n", r, rlo, rhi, counts[r]);
            total += counts[r];
        }
        printf("Total primes between %ld and %ld: %ld\n", a, b, total);
        free(counts);
    }
    MPI_Finalize();
    return 0;
}
