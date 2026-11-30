/* Program 1A: Point-to-point message chain  42 -> 84 -> 94 -> printed by P3
 * Run: mpirun -np 4 ./q1a_chain
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#define TAG_0_TO_1 10
#define TAG_1_TO_2 11
#define TAG_2_TO_3 12

int main(int argc, char *argv[]) {
    int rank, size, x;
    MPI_Status status;

    /* MPI_Init: start the MPI runtime; must be the first MPI call */
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        fprintf(stderr, "MPI_Init failed\n");
        return EXIT_FAILURE;
    }
    /* MPI_Comm_rank: get this process's id inside MPI_COMM_WORLD */
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    /* MPI_Comm_size: get the total number of processes */
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size != 4) {                       /* program is defined for exactly 4 processes */
        if (rank == 0) fprintf(stderr, "Error: run with exactly 4 processes (got %d)\n", size);
        MPI_Abort(MPI_COMM_WORLD, 1);      /* MPI_Abort: terminate all processes on error */
    }

    if (rank == 0) {
        x = 42;
        printf("P0: initialised x = %d, sending %d to P1\n", x, x);
        /* MPI_Send: blocking send of 1 int to rank 1 with tag TAG_0_TO_1 */
        MPI_Send(&x, 1, MPI_INT, 1, TAG_0_TO_1, MPI_COMM_WORLD);
    } else if (rank == 1) {
        /* MPI_Recv: blocking receive of 1 int from rank 0 with matching tag */
        MPI_Recv(&x, 1, MPI_INT, 0, TAG_0_TO_1, MPI_COMM_WORLD, &status);
        int recv = x;
        x *= 2;
        printf("P1: received %d, multiplied by 2, sending %d to P2\n", recv, x);
        /* MPI_Send: forward result to rank 2 */
        MPI_Send(&x, 1, MPI_INT, 2, TAG_1_TO_2, MPI_COMM_WORLD);
    } else if (rank == 2) {
        /* MPI_Recv: receive value from rank 1 */
        MPI_Recv(&x, 1, MPI_INT, 1, TAG_1_TO_2, MPI_COMM_WORLD, &status);
        int recv = x;
        x += 10;
        printf("P2: received %d, added 10, sending %d to P3\n", recv, x);
        /* MPI_Send: forward result to rank 3 */
        MPI_Send(&x, 1, MPI_INT, 3, TAG_2_TO_3, MPI_COMM_WORLD);
    } else {
        /* MPI_Recv: receive final value from rank 2 */
        MPI_Recv(&x, 1, MPI_INT, 2, TAG_2_TO_3, MPI_COMM_WORLD, &status);
        printf("P3: received %d. Final value = %d (chain 42 -> 84 -> 94)\n", x, x);
    }

    /* MPI_Finalize: shut down the MPI runtime; last MPI call */
    MPI_Finalize();
    return EXIT_SUCCESS;
}
