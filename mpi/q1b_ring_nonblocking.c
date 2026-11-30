/* Program 1B, Version 2: ring with non-blocking MPI_Isend / MPI_Irecv + MPI_Waitall.
 * Run: mpirun -np 4 ./q1b_ring_nonblocking
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char *argv[]) {
    int rank, p, sent, val;
    MPI_Request reqs[2];
    MPI_Status stats[2];

    /* MPI_Init: start MPI */
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) { fprintf(stderr, "MPI_Init failed\n"); return EXIT_FAILURE; }
    /* MPI_Comm_rank / MPI_Comm_size */
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    int next = (rank + 1) % p;
    int prev = (rank - 1 + p) % p;
    sent = rank;

    /* MPI_Irecv: post the receive first; returns immediately with a request handle */
    MPI_Irecv(&val, 1, MPI_INT, prev, 0, MPI_COMM_WORLD, &reqs[0]);
    /* MPI_Isend: start sending my rank to next; also returns immediately */
    MPI_Isend(&sent, 1, MPI_INT, next, 0, MPI_COMM_WORLD, &reqs[1]);
    /* MPI_Waitall: block until both operations complete (buffers are safe to use afterwards) */
    if (MPI_Waitall(2, reqs, stats) != MPI_SUCCESS) {
        fprintf(stderr, "Process %d: MPI_Waitall failed\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    printf("Process %d: sent %d to P%d, received %d from P%d\n", rank, sent, next, val, prev);

    /* MPI_Finalize: shut down MPI */
    MPI_Finalize();
    return EXIT_SUCCESS;
}
