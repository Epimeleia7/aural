#include "aural/common/tensor.hpp"

#include <algorithm>
#include <cstring>
#include <numeric>

namespace aural {

namespace {

std::shared_ptr<void> allocate_float_storage(int64_t count, float fill) {
    require(count >= 0, "negative tensor allocation");
    const size_t bytes = static_cast<size_t>(count) * sizeof(float);
    float* ptr = count == 0 ? nullptr : new float[static_cast<size_t>(count)];
    if (ptr != nullptr) {
        std::fill(ptr, ptr + count, fill);
    }
    (void)bytes;
    return {static_cast<void*>(ptr),
            [](void* p) { delete[] static_cast<float*>(p); }};
}

}  // namespace

Tensor::Tensor(Shape shape, float fill) : shape_(std::move(shape)) {
    numel_ = shape_numel(shape_);
    compute_default_strides();
    owner_ = allocate_float_storage(numel_, fill);
    data_ = static_cast<float*>(owner_.get());
    require(numel_ == 0 || data_ != nullptr, "tensor allocation failed");
}

Tensor::Tensor(Shape shape, const std::vector<float>& values)
    : Tensor(std::move(shape), 0.0f) {
    require(static_cast<int64_t>(values.size()) == numel_,
            "tensor initializer has the wrong number of elements");
    if (numel_ != 0) {
        std::memcpy(data_, values.data(),
                    static_cast<size_t>(numel_) * sizeof(float));
    }
}

Tensor Tensor::from_data(Shape shape, const std::vector<float>& values) {
    require(static_cast<int64_t>(values.size()) == shape_numel(shape),
            "tensor initializer has the wrong number of elements");
    Tensor result(std::move(shape), 0.0f);
    if (result.numel_ != 0) {
        std::memcpy(result.data_, values.data(),
                    static_cast<size_t>(result.numel_) * sizeof(float));
    }
    return result;
}

Tensor Tensor::view(Shape shape, float* data, std::shared_ptr<void> owner) {
    Tensor result;
    result.shape_ = std::move(shape);
    result.numel_ = shape_numel(result.shape_);
    result.compute_default_strides();
    require(result.numel_ == 0 || data != nullptr, "null tensor view");
    result.data_ = data;
    result.owner_ = std::move(owner);
    return result;
}

Tensor Tensor::view(Shape shape, Shape strides, float* data,
                    std::shared_ptr<void> owner) {
    require(shape.size() == strides.size(), "view shape/stride rank mismatch");
    Tensor result;
    result.shape_ = std::move(shape);
    result.strides_ = std::move(strides);
    result.numel_ = shape_numel(result.shape_);
    require(result.numel_ == 0 || data != nullptr, "null tensor view");
    for (int64_t s : result.strides_) {
        require(s >= 0, "negative tensor stride");
    }
    result.data_ = data;
    result.owner_ = std::move(owner);
    return result;
}

void Tensor::compute_default_strides() {
    strides_.assign(shape_.size(), 0);
    int64_t stride = 1;
    for (int64_t i = static_cast<int64_t>(shape_.size()) - 1; i >= 0; --i) {
        strides_[static_cast<size_t>(i)] = stride;
        stride = checked_mul(stride, shape_[static_cast<size_t>(i)]);
    }
}

int64_t Tensor::size(int64_t dim) const {
    if (dim < 0) {
        dim += rank();
    }
    require(dim >= 0 && dim < rank(), "tensor dimension out of range");
    return shape_[static_cast<size_t>(dim)];
}

bool Tensor::is_contiguous() const {
    int64_t expected = 1;
    for (int64_t i = rank() - 1; i >= 0; --i) {
        if (shape_[static_cast<size_t>(i)] == 1) {
            continue;
        }
        if (strides_[static_cast<size_t>(i)] != expected) {
            return false;
        }
        expected = checked_mul(expected, shape_[static_cast<size_t>(i)]);
    }
    return true;
}

Tensor Tensor::contiguous() const {
    if (is_contiguous()) {
        return *this;
    }
    Tensor out(shape_, 0.0f);
    if (numel_ == 0) {
        return out;
    }
    std::vector<int64_t> index(shape_.size(), 0);
    for (int64_t i = 0; i < numel_; ++i) {
        int64_t source = 0;
        for (size_t d = 0; d < shape_.size(); ++d) {
            source += index[d] * strides_[d];
        }
        out.data_[i] = data_[source];
        for (int64_t d = rank() - 1; d >= 0; --d) {
            if (++index[static_cast<size_t>(d)] <
                shape_[static_cast<size_t>(d)]) {
                break;
            }
            index[static_cast<size_t>(d)] = 0;
        }
    }
    return out;
}

Tensor Tensor::reshape(Shape new_shape) const {
    require(shape_numel(new_shape) == numel_, "reshape changes element count");
    if (!is_contiguous()) {
        throw std::runtime_error("reshape requires a contiguous tensor");
    }
    Tensor out = *this;
    out.shape_ = std::move(new_shape);
    out.compute_default_strides();
    return out;
}

Tensor Tensor::clone() const {
    Tensor out(shape_, 0.0f);
    if (numel_ == 0) {
        return out;
    }
    if (is_contiguous()) {
        std::memcpy(out.data_, data_,
                    static_cast<size_t>(numel_) * sizeof(float));
        return out;
    }
    std::vector<int64_t> index(shape_.size(), 0);
    for (int64_t i = 0; i < numel_; ++i) {
        int64_t source = 0;
        for (size_t d = 0; d < shape_.size(); ++d) {
            source += index[d] * strides_[d];
        }
        out.data_[i] = data_[source];
        for (int64_t d = rank() - 1; d >= 0; --d) {
            if (++index[static_cast<size_t>(d)] <
                shape_[static_cast<size_t>(d)]) {
                break;
            }
            index[static_cast<size_t>(d)] = 0;
        }
    }
    return out;
}

void Tensor::fill(float value) {
    require(is_contiguous(), "fill requires a contiguous tensor");
    if (numel_ != 0) {
        std::fill(data_, data_ + numel_, value);
    }
}

float& Tensor::at(std::initializer_list<int64_t> index) {
    return const_cast<float&>(static_cast<const Tensor&>(*this).at(index));
}

const float& Tensor::at(std::initializer_list<int64_t> index) const {
    return at(std::vector<int64_t>(index));
}

float& Tensor::at(const std::vector<int64_t>& index) {
    return const_cast<float&>(static_cast<const Tensor&>(*this).at(index));
}

const float& Tensor::at(const std::vector<int64_t>& index) const {
    require(static_cast<int64_t>(index.size()) == rank(),
            "tensor index rank mismatch");
    int64_t offset = 0;
    for (size_t i = 0; i < index.size(); ++i) {
        require(index[i] >= 0 && index[i] < shape_[i],
                "tensor index out of range");
        offset += index[i] * strides_[i];
    }
    return data_[offset];
}

}  // namespace aural
