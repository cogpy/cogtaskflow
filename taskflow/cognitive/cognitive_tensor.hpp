#pragma once

#include <vector>
#include <memory>
#include <array>
#include <functional>
#include <algorithm>
#include <type_traits>
#include <unordered_map>
#include <chrono>
#include <thread>
#include <random>
#include "../core/taskflow.hpp"

/**
@file cognitive_tensor.hpp
@brief cognitive tensor data structures for knowledge representation
*/

namespace tf {

// Forward declarations
class CognitiveTensor;
template<typename T> class TypedCognitiveTensor;

/**
@enum CognitiveDataType
@brief Enumeration of cognitive data types supported by tensors
*/
enum class CognitiveDataType {
  FLOAT32,
  FLOAT64, 
  INT32,
  INT64,
  BOOL,
  STRING,
  SYMBOL,
  ATOM_ID
};

/**
@struct CognitiveTensorShape
@brief Represents the multi-dimensional shape of a cognitive tensor
*/
struct CognitiveTensorShape {
  std::vector<size_t> dimensions;
  
  CognitiveTensorShape() = default;
  
  CognitiveTensorShape(std::initializer_list<size_t> dims) : dimensions(dims) {}
  
  template<typename... Args>
  CognitiveTensorShape(Args... args) : dimensions{static_cast<size_t>(args)...} {}
  
  size_t rank() const { return dimensions.size(); }
  
  size_t total_size() const {
    size_t size = 1;
    for(auto dim : dimensions) size *= dim;
    return size;
  }
  
  bool operator==(const CognitiveTensorShape& other) const {
    return dimensions == other.dimensions;
  }
  
  bool operator!=(const CognitiveTensorShape& other) const {
    return !(*this == other);
  }
};

/**
@class CognitiveTensorMetadata
@brief Stores metadata associated with cognitive tensors
*/
class CognitiveTensorMetadata {
public:
  std::string name;
  float attention_value = 0.0f;
  float strength_value = 1.0f; 
  float confidence_value = 1.0f;
  uint64_t creation_time = 0;
  uint64_t last_access_time = 0;
  std::unordered_map<std::string, std::string> tags;
  
  CognitiveTensorMetadata() = default;
  
  CognitiveTensorMetadata(const std::string& n) : name(n) {}
  
  void update_access_time() {
    last_access_time = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::system_clock::now().time_since_epoch()
    ).count();
  }
};

/**
@class CognitiveTensor
@brief Base class for multi-dimensional cognitive data structures
*/
class CognitiveTensor {
public:
  CognitiveTensor(CognitiveDataType type, const CognitiveTensorShape& shape)
    : _data_type(type), _shape(shape), _metadata(std::make_shared<CognitiveTensorMetadata>()) {
    _metadata->creation_time = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::system_clock::now().time_since_epoch()
    ).count();
  }
  
  virtual ~CognitiveTensor() = default;
  
  CognitiveDataType data_type() const { return _data_type; }
  const CognitiveTensorShape& shape() const { return _shape; }
  std::shared_ptr<CognitiveTensorMetadata> metadata() { return _metadata; }
  const std::shared_ptr<CognitiveTensorMetadata> metadata() const { return _metadata; }
  
  virtual void* raw_data() = 0;
  virtual const void* raw_data() const = 0;
  virtual size_t size_in_bytes() const = 0;
  
  virtual std::unique_ptr<CognitiveTensor> clone() const = 0;
  
  // Cognitive operations
  void update_attention(float value) {
    _metadata->attention_value = std::max(0.0f, std::min(1.0f, value));
    _metadata->update_access_time();
  }
  
  float get_attention() const { return _metadata->attention_value; }
  
  void update_strength(float value) {
    _metadata->strength_value = std::max(0.0f, std::min(1.0f, value));
  }
  
  float get_strength() const { return _metadata->strength_value; }
  
  void update_confidence(float value) {
    _metadata->confidence_value = std::max(0.0f, std::min(1.0f, value));
  }
  
  float get_confidence() const { return _metadata->confidence_value; }
  
  // Cognitive importance score combining attention, strength, and confidence
  float cognitive_importance() const {
    return (_metadata->attention_value * 0.4f + 
            _metadata->strength_value * 0.3f + 
            _metadata->confidence_value * 0.3f);
  }
  
protected:
  CognitiveDataType _data_type;
  CognitiveTensorShape _shape;
  std::shared_ptr<CognitiveTensorMetadata> _metadata;
};

/**
@class TypedCognitiveTensor
@brief Typed cognitive tensor implementation
*/
template<typename T>
class TypedCognitiveTensor : public CognitiveTensor {
public:
  TypedCognitiveTensor(const CognitiveTensorShape& shape) 
    : CognitiveTensor(_get_data_type(), shape), _data(shape.total_size()) {}
  
  TypedCognitiveTensor(const CognitiveTensorShape& shape, const T& initial_value)
    : CognitiveTensor(_get_data_type(), shape), _data(shape.total_size(), initial_value) {}
  
  TypedCognitiveTensor(const CognitiveTensorShape& shape, const std::vector<T>& data)
    : CognitiveTensor(_get_data_type(), shape), _data(data) {
    if(_data.size() != shape.total_size()) {
      throw std::invalid_argument("Data size does not match tensor shape");
    }
  }
  
  // Element access
  T& operator[](size_t index) { 
    _metadata->update_access_time();
    return _data[index]; 
  }
  
  const T& operator[](size_t index) const { 
    const_cast<CognitiveTensorMetadata*>(_metadata.get())->update_access_time();
    return _data[index]; 
  }
  
  // Multi-dimensional access
  template<typename... Indices>
  T& at(Indices... indices) {
    return (*this)[_compute_linear_index(indices...)];
  }
  
  template<typename... Indices>
  const T& at(Indices... indices) const {
    return (*this)[_compute_linear_index(indices...)];
  }
  
  // Data access
  std::vector<T>& data() { 
    _metadata->update_access_time();
    return _data; 
  }
  
  const std::vector<T>& data() const { 
    const_cast<CognitiveTensorMetadata*>(_metadata.get())->update_access_time();
    return _data; 
  }
  
  void* raw_data() override { return _data.data(); }
  const void* raw_data() const override { return _data.data(); }
  size_t size_in_bytes() const override { return _data.size() * sizeof(T); }
  
  std::unique_ptr<CognitiveTensor> clone() const override {
    auto cloned = std::make_unique<TypedCognitiveTensor<T>>(_shape, _data);
    *(cloned->_metadata) = *_metadata; // Copy metadata
    return std::move(cloned);
  }
  
  // Cognitive tensor operations using TaskFlow
  template<typename UnaryOp>
  tf::Task apply_parallel(tf::Taskflow& taskflow, UnaryOp op, size_t num_partitions = 0) {
    (void)num_partitions; // Suppress unused parameter warning
    
    return taskflow.emplace([this, op]() {
      // Apply operation to all elements
      for (size_t i = 0; i < _data.size(); ++i) {
        _data[i] = op(_data[i]);
      }
    });
  }
  
  // Element-wise operations
  template<typename BinaryOp>
  tf::Task combine_with(tf::Taskflow& taskflow, const TypedCognitiveTensor<T>& other, 
                       BinaryOp op, size_t num_partitions = 0) {
    if(_shape != other._shape) {
      throw std::invalid_argument("Tensor shapes must match for combination");
    }
    
    (void)num_partitions; // Suppress unused parameter warning
    
    return taskflow.emplace([this, &other, op]() {
      // Combine elements
      for (size_t i = 0; i < _data.size(); ++i) {
        _data[i] = op(_data[i], other._data[i]);
      }
    });
  }
  
  // Reduction operations
  template<typename BinaryOp>
  tf::Task reduce_parallel(tf::Taskflow& taskflow, T& result, T init, BinaryOp op) {
    return taskflow.emplace([this, &result, init, op]() {
      result = init;
      for (const auto& val : _data) {
        result = op(result, val);
      }
    });
  }
  
private:
  std::vector<T> _data;
  
  static CognitiveDataType _get_data_type() {
    if constexpr(std::is_same_v<T, float>) return CognitiveDataType::FLOAT32;
    else if constexpr(std::is_same_v<T, double>) return CognitiveDataType::FLOAT64;
    else if constexpr(std::is_same_v<T, int32_t>) return CognitiveDataType::INT32;
    else if constexpr(std::is_same_v<T, int64_t>) return CognitiveDataType::INT64;
    else if constexpr(std::is_same_v<T, bool>) return CognitiveDataType::BOOL;
    else if constexpr(std::is_same_v<T, std::string>) return CognitiveDataType::STRING;
    else return CognitiveDataType::SYMBOL;
  }
  
  template<typename... Indices>
  size_t _compute_linear_index(Indices... indices) const {
    std::array<size_t, sizeof...(indices)> idx_array = {static_cast<size_t>(indices)...};
    if(idx_array.size() != _shape.rank()) {
      throw std::invalid_argument("Number of indices must match tensor rank");
    }
    
    size_t linear_idx = 0;
    size_t multiplier = 1;
    for(int i = _shape.rank() - 1; i >= 0; --i) {
      if(idx_array[i] >= _shape.dimensions[i]) {
        throw std::out_of_range("Index out of bounds");
      }
      linear_idx += idx_array[i] * multiplier;
      multiplier *= _shape.dimensions[i];
    }
    return linear_idx;
  }
};

// Type aliases for common cognitive tensor types
using FloatCognitiveTensor = TypedCognitiveTensor<float>;
using DoubleCognitiveTensor = TypedCognitiveTensor<double>;
using IntCognitiveTensor = TypedCognitiveTensor<int32_t>;
using LongCognitiveTensor = TypedCognitiveTensor<int64_t>;
using BoolCognitiveTensor = TypedCognitiveTensor<bool>;
using StringCognitiveTensor = TypedCognitiveTensor<std::string>;

} // end of namespace tf