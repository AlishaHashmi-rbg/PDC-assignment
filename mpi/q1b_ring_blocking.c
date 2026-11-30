/* Program 1B, Version 1: ring with blocking MPI_Send / MPI_Recv, deadlock-free ordering.
 * Even ranks send first and then receive; odd ranks receive first and then send.
 * If p is odd, the last rank (which is even) would send to rank 0 (also even) and both
 * would try to send first, so the last rank receives first instead. This breaks the
 * circular wait for any p, even when messages are too large for eager buffering.
 * Run: mpirun -np 4 ./q1b_ring_blocking
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char *argv[]) {
    int rank, p, sent, val;
    MPI_Status status;

    /* MPI_Init: start MPI */
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) { fprintf(stderr, "MPI_Init failed\n"); return EXIT_FAILURE; }
    /* MPI_Comm_rank / MPI_Comm_size: identify this process and the group size */
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    int next = (rank + 1) % p;           /* destination in the ring */
    int prev = (rank - 1 + p) % p;       /* source in the ring */
    sent = rank;

    int send_first = (rank % 2 == 0);
    if (p % 2 == 1 && rank == p - 1) send_first = 0;   /* odd p: break even-even pair (p-1 -> 0) */

    if (send_first) {
        /* MPI_Send: blocking send of my rank to next */
        MPI_Send(&sent, 1, MPI_INT, next, 0, MPI_COMM_WORLD);
        /* MPI_Recv: blocking receive from prev */
        MPI_Recv(&val, 1, MPI_INT, prev, 0, MPI_COMM_WORLD, &status);
    } else {
        /* MPI_Recv first so that the matching sender is never blocked forever */
        MPI_Recv(&val, 1, MPI_INT, prev, 0, MPI_COMM_WORLD, &status);
        /* MPI_Send: now forward my own rank */
        MPI_Send(&sent, 1, MPI_INT, next, 0, MPI_COMM_WORLD);
    }

    printf("Process %d: sent %d to P%d, received %d from P%d\n", rank, sent, next, val, prev);

    /* MPI_Finalize: shut down MPI */
    MPI_Finalize();
    return EXIT_SUCCESS;
}
