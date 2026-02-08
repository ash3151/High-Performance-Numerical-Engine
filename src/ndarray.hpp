#pragma once
#include <vector>
#include <cstddef>
#include <memory>
#include <stdexcept>

class NDArray {
public:
    NDArray(const std::vector<size_t>& shape);

    double* data();
    const double* data() const;

    size_t size() const;
    size_t ndim() const;

    const std::vector<size_t>& shape() const;
    const std::vector<size_t>& strides() const;

    size_t offset(const std::vector<size_t>& indices) const;

    double& at(const std::vector<size_t>& indices);

    double at(const std::vector<size_t>& indices) const;

private:
    std::vector<size_t> shape_;
    std::vector<size_t> strides_;
    size_t size_;
    std::shared_ptr<double[]> data_;
};
