#!/usr/bin/env bash
set -euo pipefail
mkdir -p build benchmarks

g++ -O3 -march=native -std=c++20 src/seg_wheel30.cpp -o build/seg_wheel30.exe
g++ -O3 -march=native -std=c++20 src/triangulador_v2.cpp -o build/triangulador_v2.exe
g++ -O3 -march=native -std=c++20 src/bench_logfact.cpp -o build/bench_logfact.exe

echo "=== seg_wheel30 ==="
./build/seg_wheel30.exe | tee benchmarks/seg_wheel30.txt

echo "=== triangulador_v2 ==="
./build/triangulador_v2.exe | tee benchmarks/triangulador_v2.txt

echo "=== bench_logfact ==="
./build/bench_logfact.exe | tee benchmarks/bench_logfact.txt

if g++ -O3 -march=native -fopenmp -std=c++20 src/jijuprimos_v7.cpp -lmpfr -lgmp -o build/jijuprimos_v7.exe 2>/dev/null; then
  for th in 1 4 8; do
    echo "=== jijuprimos_v7 OMP_NUM_THREADS=$th ==="
    OMP_NUM_THREADS=$th ./build/jijuprimos_v7.exe | tee "benchmarks/jijuprimos_v7_t${th}.txt"
  done
else
  echo "Saltando jijuprimos_v7 (revisar boost/mpfr/gmp en MSYS2)"
fi
