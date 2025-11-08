#ifndef __SD_H__
#define __SD_H__

#include <cuda_runtime.h>
#include <cuda.h>
#include <base_task.h>

#include <cooperative_groups.h>

class Stereodisparity : public BaseTask {
public:
    Stereodisparity();
    ~Stereodisparity();

    void taskInit();
    std::pair<float, float> taskCallback() override;
    void taskFinish();

    unsigned int* getOutput() { return h_odata; }

    unsigned int w, h;
    int minDisp, maxDisp;
    unsigned int *h_img0, *h_img1;

private:
    cudaStream_t stream;

	std::chrono::time_point<std::chrono::high_resolution_clock> start_time;

    unsigned int *h_odata;
    unsigned int *d_img0, *d_img1, *d_odata;
    size_t memSize;
    size_t numData;

    cudaTextureObject_t tex2Dleft, tex2Dright;
};

#endif // !__SD_H__
