#ifndef __HIST_H__
#define __HIST_H__

#include <cuda.h>
#include <base_task.h>

class Hist : public BaseTask {
public:
	Hist(unsigned int n_elements = 1024, unsigned int n_bins = 256);
	~Hist(){};

	void taskInit();
	std::pair<float, float> taskCallback() override;
	void taskFinish();

private:
	cudaStream_t stream;
	cudaEvent_t start, stop;

	std::chrono::time_point<std::chrono::high_resolution_clock> start_time;
	
	unsigned int* bins_h; // store results
    unsigned int *in_d;
    unsigned int* bins_d;
	unsigned int num_elements, num_bins;
	unsigned int *in_h;
};


#endif // !__HIST_H__