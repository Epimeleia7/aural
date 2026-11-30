#pragma once

#include "aural/common/base.hpp"

#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

namespace aural {

// Dense, row-major by default. A Tensor may be a strided view over memory owned
// elsewhere (for example a read-only mmap of the .audw weight file).
class Tensor {
public:
    Tensor() = default;

    explicit Tensor(Shape shape, float fill = 0.0f);
    Tensor(Shape shape, const std::vector<float>& values);

    static Tensor from_data(Shape shape, const std::vector<float>& values);
    static Tensor view(Shape shape, float* data,
                       std::shared_ptr<void> owner = {});
    static Tensor view(Shape shape, Shape strides, float* data,
                       std::shared_ptr<void> owner = {});

    int64_t rank() const { return static_cast<int64_t>(shape_.size()); }
    int64_t size(int64_t dim) const;
    int64_t numel() const { return numel_; }
    const Shape& shape() const { return shape_; }
    const Shape& strides() const { return strides_; }

    float* data() { return data_; }
    const float* data() const { return data_; }
    bool empty() const { return numel_ == 0; }
    bool is_contiguous() const;

    Tensor contiguous() const;
    Tensor reshape(Shape new_shape) const;
    Tensor clone() const;
    void fill(float value);

    float& at(std::initializer_list<int64_t> index);
    const float& at(std::initializer_list<int64_t> index) const;
    float& at(const std::vector<int64_t>& index);
    const float& at(const std::vector<int64_t>& index) const;

private:
    void compute_default_strides();

    Shape shape_;
    Shape strides_;
    int64_t numel_ = 0;
    float* data_ = nullptr;
    std::shared_ptr<void> owner_;
};

}  // namespace aural
