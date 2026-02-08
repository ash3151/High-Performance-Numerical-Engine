#include "ndarray.hpp"

static std::vector<size_t> compute_strides(const std::vector<size_t>& shape) {
    std::vector<size_t> strides(shape.size());
    size_t stride = 1;
    for (int i = shape.size() - 1; i >= 0; --i) {
        strides[i] = stride;
        stride *= shape[i];
    }
    return strides;
}

size_t NDArray::offset(const std::vector<size_t>& idx) const {
    if (idx.size() != shape_.size()) {
        throw std::out_of_range("Invalid number of indices");
    }
    size_t off = 0;
    for (size_t i = 0; i < idx.size(); ++i) {
        if (idx[i] >= shape_[i]) {
            throw std::out_of_range("NDArray index out of bounds");
        }
        off += idx[i] * strides_[i];
    }
    return off;
}


NDArray::NDArray(const std::vector<size_t>& shape)
    : shape_(shape),strides_(compute_strides(shape)), size_(1)
{
    for( auto s: shape_ ) size_ *= s;

    data_ = std::shared_ptr<double[]>(
        new double[size_],
        std::default_delete<double[]>()
    );
}

double* NDArray::data() {
    return data_.get();
}

const double* NDArray::data() const {
    return data_.get();
}

size_t NDArray::size() const {
    return size_;
}

double& NDArray::at(const std::vector<size_t>& idx)
{
    
    return data_[offset(idx)];
}

double NDArray::at(const std::vector<size_t>& idx) const 
{
    return data_[offset(idx)];
}

size_t NDArray::ndim() const {
    return shape_.size();
}

const std::vector<size_t>& NDArray::shape() const {
    return shape_;
}

const std::vector<size_t>& NDArray::strides() const {
    return strides_;
}
