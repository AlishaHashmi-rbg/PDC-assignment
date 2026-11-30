/* Program 1C: all-to-all exchange using only MPI_Send / MPI_Recv.
 * local_data[i] = rank*10 + i ; process r sends local_data[j] to process j
 * and stores what it receives from j in recv_buf[j].  Expected: recv_buf[i] on process j = i*10 + j.
 *
 * Deadlock-free strategy: every pair (i,j), i<j, is handled in one global lexicographic
 * order (0,1),(0,2)...(1,2)... by ALL processes. In a pair, the lower rank sends then receives,
 * the higher rank receives then sends. Since all processes walk the same global order, the
 * earliest unfinished pair always has both partners ready, so no circular wait can form,
 * even if MPI_Send blocks until the receive is posted.
 * Run: mpirun -np 3 ./q1c_alltoall
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char *argv[]) {
    int rank, p;
    MPI_Status status;

    /* MPI_Init: start MPI */
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) { fprintf(stderr, "MPI_Init failed\n"); return EXIT_FAILURE; }
    /* MPI_Comm_rank / MPI_Comm_size */
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    int *local_data = malloc(p * sizeof(int));
    int *recv_buf = malloc(p * sizeof(int));
    if (!local_data || !recv_buf) { fprintf(stderr, "malloc failed\n"); MPI_Abort(MPI_COMM_WORLD, 1); }

    for (int i = 0; i < p; i++) local_data[i] = rank * 10 + i;
    recv_buf[rank] = local_data[rank];            /* own element: no message needed */

    for (int i = 0; i < p; i++) {
        for (int j = i + 1; j < p; j++) {
            if (rank == i) {
                /* MPI_Send: lower rank sends local_data[j] to j first */
                MPI_Send(&local_data[j], 1, MPI_INT, j, 7, MPI_COMM_WORLD);
                /* MPI_Recv: then receives j's element for me into recv_buf[j] */
                MPI_Recv(&recv_buf[j], 1, MPI_INT, j, 7, MPI_COMM_WORLD, &status);
            } else if (rank == j) {
                /* MPI_Recv: higher rank receives first from i */
                MPI_Recv(&recv_buf[i], 1, MPI_INT, i, 7, MPI_COMM_WORLD, &status);
                /* MPI_Send: then sends local_data[i] to i */
                MPI_Send(&local_data[i], 1, MPI_INT, i, 7, MPI_COMM_WORLD);
            }
        }
    }

    /* verify recv_buf[i] == i*10 + rank, and print */
    int ok = 1;
    char line[512]; int off = 0;
    off += snprintf(line + off, sizeof line - off, "Process %d recv_buf = [", rank);
    for (int i = 0; i < p; i++) {
        off += snprintf(line + off, sizeof line - off, "%d%s", recv_buf[i], i < p - 1 ? ", " : "");
        if (recv_buf[i] != i * 10 + rank) ok = 0;
    }
    snprintf(line + off, sizeof line - off, "]  -> %s", ok ? "VERIFIED" : "MISMATCH");
    puts(line);

    free(local_data); free(recv_buf);
    /* MPI_Finalize: shut down MPI */
    MPI_Finalize();
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
