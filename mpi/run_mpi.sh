#!/usr/bin/env bash
# Compiles and runs every MPI program, saving outputs to mpi/outputs/ (screenshot these).
set -e
cd "$(dirname "$0")"
mkdir -p bin outputs
RUN="mpirun"
if mpirun --version 2>&1 | grep -qi "open mpi"; then RUN="mpirun --oversubscribe"; fi

for f in q1a_chain q1b_ring_blocking q1b_ring_nonblocking q1c_alltoall q2a_sum q2b_primes q2c_matvec; do
  mpicc -O2 -Wall -o bin/$f $f.c
done

run() { name=$1; shift; echo "=== $name ===" | tee -a outputs/$name.txt; "$@" 2>&1 | tee -a outputs/$name.txt; }
rm -f outputs/*.txt
run q1a_p4          $RUN -np 4 bin/q1a_chain
for p in 4 6; do
  run q1b_blocking_p$p     $RUN -np $p bin/q1b_ring_blocking
  run q1b_nonblocking_p$p  $RUN -np $p bin/q1b_ring_nonblocking
done
run q1c_p3          $RUN -np 3 bin/q1c_alltoall
for p in 1 2 4; do run q2a_p$p $RUN -np $p bin/q2a_sum; done
run q2b_p4          $RUN -np 4 bin/q2b_primes 2 100000
for p in 2 4; do run q2c_p$p $RUN -np $p bin/q2c_matvec; done
