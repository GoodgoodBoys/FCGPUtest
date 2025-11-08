#ifndef __PROJECTION__
#define __PROJECTION__

#include <cuda.h>
#include <base_task.h>

class Projection : public BaseTask {
public:
	Projection(int num_points = 1024, float focal_length = 256);
	~Projection();

	void taskInit();
	std::pair<float, float> taskCallback() override;
	void taskFinish();
private:
	cudaStream_t stream;
	cudaEvent_t start, stop;

	std::chrono::time_point<std::chrono::high_resolution_clock> start_time;

	float *h_input, *h_output;
	float *d_input, *d_output;

	int num_points;
	float focal_length;
};

#endif // !__PROJECTION__