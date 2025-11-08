#ifdef _WIN32
#include <io.h>
#include <windows.h>
#include <process.h>
#define getpid _getpid
#else
#include <unistd.h>
#endif
#include <stdio.h>
#include <assert.h>
#include <fcntl.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <chrono>
#include <random>
#include <vector>

#include "projection.h"
#include <common/include/support.h>
#include <helper_cuda.h>
#include <helper_functions.h>

__global__ void projectPoints(float *d_input, float *d_output, int num_points, float f) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_points) {
        float x = d_input[3 * idx];
        float y = d_input[3 * idx + 1];
        float z = d_input[3 * idx + 2];

		for (int i = 0; i < 1000; i++) {
            x = sinf(x) + cosf(y);
            y = cosf(y) + sinf(x);
            z = tanf(z) + cosf(x);
        }

        // Optionally, you can add more compute-intensive operations here
        // like trigonometric functions to simulate a perspective projection:
        float scale = f / (f + z);
        d_output[2 * idx] = x * scale;
        d_output[2 * idx + 1] = y * scale;
    }
}

// dummy workload to check prime number
bool isPrime(int n) {
    if (n <= 1) return false;
    if (n <= 3) return true;

    if (n % 2 == 0 || n % 3 == 0) return false;

    int i = 5;
    while (i * i <= n) {
        if (n % i == 0 || n % (i + 2) == 0) return false;
        i += 6;
    }
    return true;
}

// Function to compute prime numbers up to a limit
std::vector<int> computePrimes(int limit) {
    std::vector<int> primes;
    for (int i = 2; i <= limit; i++) {
        if (isPrime(i)) {
            primes.push_back(i);
        }
    }
    return primes;
}

Projection::Projection(int num_points_, float focal_length_) {
	num_points = num_points_;
	focal_length = focal_length_;
}

void Projection::taskInit() {
	start_time = std::chrono::high_resolution_clock::now();

	checkCudaErrors(cudaMallocHost((void **)&h_input, sizeof(float) * 3 * num_points));
	checkCudaErrors(cudaMallocHost((void **)&h_output, sizeof(float) * 2 * num_points));

	std::random_device rd;
	std::mt19937 gen(rd());
	std::uniform_real_distribution<> dis(-100.0, 100.0); // Random points in range [-100, 100] for x, y, and z

	for (int i = 0; i < 3 * num_points; i++) {
		h_input[i] = dis(gen);
	}

	checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&d_input), sizeof(float) * 3 * num_points));
	checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&d_output), sizeof(float) * 2 * num_points));

    checkCudaErrors(cudaEventCreate(&start));
    checkCudaErrors(cudaEventCreate(&stop));

	checkCudaErrors(cudaStreamCreate(&stream));
	// checkCudaErrors(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
	printf("taskInit\n");
}

std::pair<float, float> Projection::taskCallback() {
	auto task_start = std::chrono::high_resolution_clock::now();
    float taskLaunchTime = std::chrono::duration<float, std::milli>(task_start - start_time).count();

	std::vector<int> primesBefore = computePrimes(num_points);  // Adjust the limit as needed

	// Compute the centroid of the input points
	float inputCentroidX = 0.0f;
	float inputCentroidY = 0.0f;
	float inputCentroidZ = 0.0f;

	for (int i = 0; i < num_points; i++) {
		inputCentroidX += h_input[3 * i];
		inputCentroidY += h_input[3 * i + 1];
		inputCentroidZ += h_input[3 * i + 2];
	}

	inputCentroidX /= num_points;
	inputCentroidY /= num_points;
	inputCentroidZ /= num_points;

	// *********************************************
	int pid = getpid();
	int threadsPerBlock = 256;
	int blocksPerGrid = (num_points + threadsPerBlock - 1) / threadsPerBlock;

	checkCudaErrors(cudaMemcpyAsync(d_input, h_input, sizeof(float) * 3 * num_points, cudaMemcpyHostToDevice, stream));

	cudaEventRecord(start, stream);
	projectPoints<<<blocksPerGrid, threadsPerBlock, 0, stream>>>(d_input, d_output, num_points, focal_length);
	cudaEventRecord(stop, stream);
	
	cudaEventSynchronize(stop);

    float gpuTime = 0.0f;
    cudaEventElapsedTime(&gpuTime, start, stop);

	checkCudaErrors(cudaMemcpyAsync(h_output, d_output, sizeof(float) * 2 * num_points, cudaMemcpyDeviceToHost, stream));
	// *********************************************

	return std::make_pair(taskLaunchTime, gpuTime);
}

void Projection::taskFinish() {
	cudaFree(d_input);
	cudaFree(d_output);
	cudaFreeHost(h_output);
	cudaFreeHost(h_input);
printf("taskFinish\n");
}

Projection::~Projection() {}