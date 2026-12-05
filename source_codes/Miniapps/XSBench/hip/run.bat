module load rocm/6.4.1
hipcc -std=c++14 -O3 Main.cpp -o XSBench -lm
./XSBench -m event -l 1700000000
