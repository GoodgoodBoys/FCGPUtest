#ifndef __MAT_H__
#define __MAT_H__

#include <cuda.h>
#include <base_task.h>

class MatrixMul : public BaseTask {
public:
	MatrixMul(unsigned int blocks = 256, int wA = 16, int hA = 16, int wB = 16, int hB = 16);
	~MatrixMul(){};

	void taskInit();
	std::pair<float, float> taskCallback() override;
	void taskFinish();

private:
	cudaStream_t stream;
	cudaEvent_t start, stop;

	std::chrono::time_point<std::chrono::high_resolution_clock> start_time;

	unsigned int _blocks;
	int _wA;
	int _hA;
	int _wB;
	int _hB;

	float *d_A, *d_B, *d_C, *output;
	float *h_A, *h_B;
	unsigned int mem_size_A, mem_size_B, mem_size_C;

	dim3 dimsA;
	dim3 dimsB;

	dim3 threads;
    dim3 grid;
	
};


#endif // !__MAT_H__