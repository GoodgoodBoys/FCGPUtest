#ifndef __STEREODISPARITY_H__
#define __STEREODISPARITY_H__

#include <cuda.h>
#include <cuda_runtime.h>
#include <base_task.h>
#include <cooperative_groups.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "stereodisparity.h"
#include <common/include/support.h>
#include "helper_cuda.h"
#include <helper_functions.h>

namespace cg = cooperative_groups;

#define blockSize_x 32
#define blockSize_y 8
#define RAD 8
#define STEPS 3

inline int iDivUp(int a, int b) { return (a + b - 1) / b; }

inline void cpu_gold_stereo(unsigned int *img0,
                            unsigned int *img1,
                            unsigned int *odata,
                            int w,
                            int h,
                            int minDisp,
                            int maxDisp)
{
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            unsigned int bestCost = 0xFFFFFFFF;
            unsigned int bestDisparity = 0;

            for (int d = minDisp; d <= maxDisp; d++) {
                unsigned int cost = 0;
                for (int i = -RAD; i <= RAD; i++) {
                    for (int j = -RAD; j <= RAD; j++) {
                        int yy = y + i; if (yy < 0) yy = 0; if (yy >= h) yy = h-1;
                        int xx = x + j; if (xx < 0) xx = 0; if (xx >= w) xx = w-1;
                        int xxd = xx + d; if (xxd < 0) xxd = 0; if (xxd >= w) xxd = w-1;

                        unsigned char *A = (unsigned char*)&img0[yy*w + xx];
                        unsigned char *B = (unsigned char*)&img1[yy*w + xxd];
                        unsigned int absdiff = 0;
                        for (int k = 0; k < 4; k++) absdiff += abs((int)(A[k]-B[k]));
                        cost += absdiff;
                    }
                }
                if (cost < bestCost) { bestCost = cost; bestDisparity = d + 8; }
            }
            odata[y*w + x] = bestDisparity;
        }
    }
}

__device__ unsigned int __usad4(unsigned int A, unsigned int B, unsigned int C = 0)
{
    unsigned int result;
    asm("vabsdiff4.u32.u32.u32.add %0,%1,%2,%3;" : "=r"(result) : "r"(A), "r"(B), "r"(C));
    return result;
}

// CUDA kernel
__global__ void stereoDisparityKernel(unsigned int *g_img0,
                                      unsigned int *g_img1,
                                      unsigned int *g_odata,
                                      int w, int h, int minDisparity, int maxDisparity,
                                      cudaTextureObject_t tex2Dleft,
                                      cudaTextureObject_t tex2Dright)
{
    cg::thread_block cta = cg::this_thread_block();

    int tidx = blockDim.x*blockIdx.x + threadIdx.x;
    int tidy = blockDim.y*blockIdx.y + threadIdx.y;

    const unsigned int sidx = threadIdx.x + RAD;
    const unsigned int sidy = threadIdx.y + RAD;

    __shared__ unsigned int diff[blockSize_y + 2*RAD][blockSize_x + 2*RAD];

    unsigned int imLeftA[STEPS], imLeftB[STEPS];

    for (int i = 0; i < STEPS; i++) {
        int offset = -RAD + i*RAD;
        imLeftA[i] = tex2D<unsigned int>(tex2Dleft, (float)(tidx - RAD), (float)(tidy + offset));
        imLeftB[i] = tex2D<unsigned int>(tex2Dleft, (float)(tidx - RAD + blockSize_x), (float)(tidy + offset));
    }

    unsigned int bestCost = 0xFFFFFFFF;
    unsigned int bestDisparity = 0;

    for (int d = minDisparity; d <= maxDisparity; d++) {
        #pragma unroll
        for (int i = 0; i < STEPS; i++) {
            int offset = -RAD + i*RAD;
            unsigned int imLeft = imLeftA[i];
            unsigned int imRight = tex2D<unsigned int>(tex2Dright, (float)(tidx - RAD + d), (float)(tidy + offset));
            unsigned int cost = __usad4(imLeft, imRight);
            diff[sidy + offset][sidx - RAD] = cost;
        }

        #pragma unroll
        for (int i = 0; i < STEPS; i++) {
            int offset = -RAD + i*RAD;
            if (threadIdx.x < 2*RAD) {
                unsigned int imLeft = imLeftB[i];
                unsigned int imRight = tex2D<unsigned int>(tex2Dright, (float)(tidx - RAD + blockSize_x + d), (float)(tidy + offset));
                unsigned int cost = __usad4(imLeft, imRight);
                diff[sidy + offset][sidx - RAD + blockSize_x] = cost;
            }
        }

        cg::sync(cta);

        #pragma unroll
        for (int j = 0; j < STEPS; j++) {
            int offset = -RAD + j*RAD;
            unsigned int cost = 0;
            #pragma unroll
            for (int i = -RAD; i <= RAD; i++) cost += diff[sidy + offset][sidx + i];
            cg::sync(cta);
            diff[sidy + offset][sidx] = cost;
            cg::sync(cta);
        }

        unsigned int cost = 0;
        #pragma unroll
        for (int i = -RAD; i <= RAD; i++) cost += diff[sidy + i][sidx];

        if (cost < bestCost) { bestCost = cost; bestDisparity = d + 8; }
        cg::sync(cta);
    }

    if (tidy < h && tidx < w) g_odata[tidy*w + tidx] = bestDisparity;
}

Stereodisparity::Stereodisparity(): h_img0(nullptr), h_img1(nullptr), h_odata(nullptr),
    d_img0(nullptr), d_img1(nullptr), d_odata(nullptr),
    w(640), h(480), minDisp(-16), maxDisp(0)
{
    cudaStreamCreate(&stream);
}

Stereodisparity::~Stereodisparity()
{
    taskFinish();
}

void Stereodisparity::taskInit()
{
    start_time = std::chrono::high_resolution_clock::now();

    numData = w*h;
    memSize = sizeof(unsigned int)*numData;

    h_odata = (unsigned int*)malloc(memSize);
    memset(h_odata, 0, memSize);

    checkCudaErrors(cudaMalloc(&d_img0, memSize));
    checkCudaErrors(cudaMalloc(&d_img1, memSize));
    checkCudaErrors(cudaMalloc(&d_odata, memSize));
    checkCudaErrors(cudaMemset(d_img0, 0, memSize));
    checkCudaErrors(cudaMemset(d_img1, 0, memSize));
    checkCudaErrors(cudaMemset(d_odata, 0, memSize));

    // create texture objects
    cudaChannelFormatDesc ca_desc = cudaCreateChannelDesc<unsigned int>();

    cudaResourceDesc texResLeft = {};
    texResLeft.resType = cudaResourceTypePitch2D;
    texResLeft.res.pitch2D.devPtr = d_img0;
    texResLeft.res.pitch2D.desc = ca_desc;
    texResLeft.res.pitch2D.width = w;
    texResLeft.res.pitch2D.height = h;
    texResLeft.res.pitch2D.pitchInBytes = w*sizeof(unsigned int);

    cudaTextureDesc texDescr = {};
    texDescr.normalizedCoords = 0;
    texDescr.filterMode = cudaFilterModePoint;
    texDescr.addressMode[0] = cudaAddressModeClamp;
    texDescr.addressMode[1] = cudaAddressModeClamp;
    texDescr.readMode = cudaReadModeElementType;

    checkCudaErrors(cudaCreateTextureObject(&tex2Dleft, &texResLeft, &texDescr, nullptr));

    cudaResourceDesc texResRight = texResLeft;
    texResRight.res.pitch2D.devPtr = d_img1;
    checkCudaErrors(cudaCreateTextureObject(&tex2Dright, &texResRight, &texDescr, nullptr));

    // printf("[Stereo] taskInit done: w=%u h=%u\n", w, h);
}

std::pair<float, float> Stereodisparity::taskCallback()
{
    cudaEvent_t start, stop;
    checkCudaErrors(cudaEventCreate(&start));
    checkCudaErrors(cudaEventCreate(&stop));

    dim3 threads(blockSize_x, blockSize_y);
    dim3 blocks(iDivUp(w, threads.x), iDivUp(h, threads.y));

    auto task_start = std::chrono::high_resolution_clock::now();
    float taskLaunchTime = std::chrono::duration<float, std::milli>(task_start - start_time).count();

    cudaEventRecord(start, stream);
    stereoDisparityKernel<<<blocks, threads, 0, stream>>>(d_img0, d_img1, d_odata, (int)w, (int)h, minDisp, maxDisp, tex2Dleft, tex2Dright);
    cudaEventRecord(stop, stream);

    cudaEventSynchronize(stop);

    float gpuTime = 0.0f;
    cudaEventElapsedTime(&gpuTime, start, stop);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) fprintf(stderr, "Kernel launch failed: %s\n", cudaGetErrorString(err));

    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) fprintf(stderr, "Stream sync failed: %s\n", cudaGetErrorString(err));

    checkCudaErrors(cudaMemcpyAsync(h_odata, d_odata, memSize, cudaMemcpyDeviceToHost, stream));
    checkCudaErrors(cudaStreamSynchronize(stream));

    return std::make_pair(taskLaunchTime, gpuTime);
}

void Stereodisparity::taskFinish()
{
    if (d_img0) cudaFree(d_img0);
    if (d_img1) cudaFree(d_img1);
    if (d_odata) cudaFree(d_odata);
    if (h_odata) free(h_odata);
    cudaStreamDestroy(stream);
    if (tex2Dleft) cudaDestroyTextureObject(tex2Dleft);
    if (tex2Dright) cudaDestroyTextureObject(tex2Dright);
}

#endif // __STEREODISPARITY_H__
