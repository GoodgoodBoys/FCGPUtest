#ifdef _WIN32
#include <io.h>
#include <windows.h>
#else
#include <unistd.h>
#endif
#include <stdio.h>
#include <assert.h>
#include <fcntl.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <chrono>

#include "hist.h"
#include <common/include/support.h>
#include "helper_cuda.h"
#include <helper_functions.h>

#define BLOCK_SIZE 512

__global__ void histogram_kernel(unsigned int* input, unsigned int* bins, unsigned int num_elements, unsigned int num_bins) {
	for (unsigned int i = 0; i < 10; i++) {
		unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
		int stride = blockDim.x * gridDim.x;
		for (unsigned int j = tid; j < num_elements; j += stride) {
			// by default, the randomly generated value should be in range (0, 4095)
			int position = input[j];
			if (position >= 0 && position <= num_bins - 1) {
				atomicAdd(&(bins[position]), 1);
			}
		}
	}
}

Hist::Hist(unsigned int n_elements, unsigned int n_bins) {
	num_elements = n_elements;
	num_bins = n_bins;
}

void Hist::taskInit() {
	start_time = std::chrono::high_resolution_clock::now();

    checkCudaErrors(cudaEventCreate(&start));
    checkCudaErrors(cudaEventCreate(&stop));

    checkCudaErrors(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

	checkCudaErrors(cudaMallocHost((void **)&in_h, num_elements * sizeof(unsigned int)));
	checkCudaErrors(cudaMallocHost((void **)&bins_h, num_bins * sizeof(unsigned int)));
	for (unsigned int i = 0; i < num_elements; i++) {
		in_h[i] = rand() % num_bins;
	}

	checkCudaErrors(cudaMalloc((void**)&in_d, num_elements * sizeof(unsigned int)));
    checkCudaErrors(cudaMalloc((void**)&bins_d, num_bins * sizeof(unsigned int)));
}

std::pair<float, float> Hist::taskCallback() {
	auto task_start = std::chrono::high_resolution_clock::now();
    float taskLaunchTime = std::chrono::duration<float, std::milli>(task_start - start_time).count();

	const unsigned int GRID_SIZE = (int)ceil((float(num_elements)) / BLOCK_SIZE);
	dim3 DimGrid = dim3(GRID_SIZE);
	dim3 DimBlock = dim3(BLOCK_SIZE);

	checkCudaErrors(cudaMemcpyAsync(in_d, in_h, num_elements * sizeof(unsigned int), cudaMemcpyHostToDevice, stream));
	checkCudaErrors(cudaMemsetAsync(bins_d, 0, num_bins * sizeof(unsigned int), stream));

    cudaEventRecord(start, stream);
	histogram_kernel <<<DimGrid, DimBlock, 0, stream>>> (in_d, bins_d, num_elements, num_bins);
    cudaEventRecord(stop, stream);

	cudaEventSynchronize(stop);

	float gpuTime = 0.0f;
    cudaEventElapsedTime(&gpuTime, start, stop);

	checkCudaErrors(cudaMemcpyAsync(bins_h, bins_d, num_bins * sizeof(unsigned int), cudaMemcpyDeviceToHost, stream));

	return std::make_pair(taskLaunchTime, gpuTime);
}

void Hist::taskFinish() {
	checkCudaErrors(cudaFreeHost(in_h));
	checkCudaErrors(cudaFreeHost(bins_h));
	checkCudaErrors(cudaFree(in_d));
	checkCudaErrors(cudaFree(bins_d));
}
