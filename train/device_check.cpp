// Reports whether libtorch can use the GPU; scripts/setup.sh runs it after
// building. Exit code 0 = GPU usable, 3 = CPU only.
//
//   ./build/polypack_device_check

#include <torch/torch.h>

#include <iostream>

int main() {
  std::cout << "libtorch " << TORCH_VERSION << ", CUDA available: ";
  if (!torch::cuda::is_available()) {
    std::cout << "no (training will run on the CPU)\n";
    return 3;
  }
  std::cout << "yes, " << torch::cuda::device_count() << " device(s)\n";
  const torch::Tensor t = torch::ones({256, 256}, torch::kCUDA);
  const double sum = t.matmul(t).sum().item<double>();
  std::cout << "GPU test (matrix multiply): " << (sum == 256.0 * 256.0 * 256.0 ? "OK" : "WRONG RESULT") << '\n';
  return 0;
}
