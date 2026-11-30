/* Program 2C: parallel y = A*x using MPI_Bcast, MPI_Scatter, MPI_Gather (M = 8).
 * Run: mpirun -np 2 ./q2c_matvec ; mpirun -np 4 ./q2c_matvec
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#define M 8

int main(int argc, char *argv[]) {
    int rank, p;
    int A[M * M], x[M], y[M], y_serial[M];

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    if (M % p != 0) {
        if (rank == 0) fprintf(stderr, "M=%d must be divisible by p=%d\n", M, p);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int rows = M / p;

    if (rank == 0) {
        for (int i = 0; i < M; i++) {
            x[i] = i + 1;
            for (int j = 0; j < M; j++) A[i * M + j] = i + j;
        }
    }

    /* MPI_Bcast: every process needs the whole vector x */
    MPI_Bcast(x, M, MPI_INT, 0, MPI_COMM_WORLD);

    int *local_A = malloc(rows * M * sizeof(int));
    int *local_y = malloc(rows * sizeof(int));
    /* MPI_Scatter: give each process M/p consecutive rows of A */
    MPI_Scatter(A, rows * M, MPI_INT, local_A, rows * M, MPI_INT, 0, MPI_COMM_WORLD);

    for (int r = 0; r < rows; r++) {          /* local multiply */
        int s = 0;
        for (int j = 0; j < M; j++) s += local_A[r * M + j] * x[j];
        local_y[r] = s;
    }

    /* MPI_Gather: collect local result pieces into y at root, in rank order */
    MPI_Gather(local_y, rows, MPI_INT, y, rows, MPI_INT, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        for (int i = 0; i < M; i++) {         /* serial reference */
            y_serial[i] = 0;
            for (int j = 0; j < M; j++) y_serial[i] += A[i * M + j] * x[j];
        }
        int ok = 1;
        printf("p = %d | y = [", p);
        for (int i = 0; i < M; i++) {
            printf("%d%s", y[i], i < M - 1 ? ", " : "");
            if (y[i] != y_serial[i]) ok = 0;
        }
        printf("]\nSerial check: %s\n", ok ? "MATCH" : "MISMATCH");
    }
    free(local_A); free(local_y);
    MPI_Finalize();
    return 0;
}
