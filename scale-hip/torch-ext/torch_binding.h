#pragma once

#include <torch/torch.h>

// Implemented in scale_hip_hip/scale.hip.
void scale(torch::Tensor &out, torch::Tensor const &input, double factor);
