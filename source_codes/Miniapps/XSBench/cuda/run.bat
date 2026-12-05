nvcc  -Xcompiler -Wall -Xcompiler -O3 -arch=sm_80 -std=c++14 -O3 Main.cu -o XSBench -lm
./XSBench -m event -l 1700000000
