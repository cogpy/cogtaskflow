#pragma once

#include <memory>
#include <queue>
#include <functional>
#include <atomic>
#include <chrono>
#include <future>
#include <thread>
#include <mutex>
#include <algorithm>
#include <cmath>
#include "atom_space.hpp"
#include "../core/executor.hpp"

/**
@file cognitive_executor.hpp
@brief Specialized executor for cognitive workloads
*/

namespace tf {

/**
@enum CognitiveTaskPriority
@brief Priority levels for cognitive tasks
*/
enum class CognitiveTaskPriority {
  CRITICAL = 0,    // Emergency responses, safety-critical operations
  HIGH = 1,        // Attention-focused tasks, immediate reasoning
  NORMAL = 2,      // Regular cognitive processing
  LOW = 3,         // Background learning, maintenance tasks
  BACKGROUND = 4   // Cleanup, memory consolidation
};

/**
@class CognitiveTask
@brief Represents a cognitive processing task with priority and attention values
*/
class CognitiveTask {
public:
  using TaskID = uint64_t;
  
  CognitiveTask(std::function<void()> func, CognitiveTaskPriority priority = CognitiveTaskPriority::NORMAL,
               float attention_requirement = 0.5f, const std::string& name = "")
    : _id(_generate_id()), _func(func), _priority(priority), 
      _attention_requirement(attention_requirement), _name(name) {
    _creation_time = std::chrono::steady_clock::now();
  }
  
  TaskID id() const { return _id; }
  CognitiveTaskPriority priority() const { return _priority; }
  float attention_requirement() const { return _attention_requirement; }
  const std::string& name() const { return _name; }
  
  void execute() const { _func(); }
  
  // Age of task (for scheduling decisions)
  std::chrono::milliseconds age() const {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now() - _creation_time
    );
  }
  
  // Priority score combining priority level, attention requirement, and age
  float priority_score() const {
    float base_score = static_cast<float>(5 - static_cast<int>(_priority));
    float attention_bonus = _attention_requirement * 2.0f;
    float age_penalty = std::min(1.0f, age().count() / 10000.0f); // Age penalty after 10 seconds
    
    return base_score + attention_bonus - age_penalty;
  }
  
private:
  TaskID _id;
  std::function<void()> _func;
  CognitiveTaskPriority _priority;
  float _attention_requirement;
  std::string _name;
  std::chrono::time_point<std::chrono::steady_clock> _creation_time;
  
  static TaskID _generate_id() {
    static std::atomic<TaskID> id_counter{1};
    return id_counter.fetch_add(1);
  }
};

/**
@class AttentionManager
@brief Manages cognitive attention allocation across tasks and atoms
*/
class AttentionManager {
public:
  AttentionManager(float total_attention_capacity = 100.0f) 
    : _total_capacity(total_attention_capacity), _available_attention(total_attention_capacity) {}
  
  // Allocate attention for a task
  bool allocate_attention(float amount) {
    std::lock_guard<std::mutex> lock(_mutex);
    if (_available_attention >= amount) {
      _available_attention -= amount;
      return true;
    }
    return false;
  }
  
  // Release attention when task completes
  void release_attention(float amount) {
    std::lock_guard<std::mutex> lock(_mutex);
    _available_attention = std::min(_total_capacity, _available_attention + amount);
  }
  
  float available_attention() const {
    std::lock_guard<std::mutex> lock(_mutex);
    return _available_attention;
  }
  
  float utilization() const {
    std::lock_guard<std::mutex> lock(_mutex);
    return 1.0f - (_available_attention / _total_capacity);
  }
  
  // Attention decay over time
  void decay_attention(float decay_rate = 0.01f) {
    std::lock_guard<std::mutex> lock(_mutex);
    _available_attention = std::min(_total_capacity, _available_attention + decay_rate);
  }
  
private:
  float _total_capacity;
  float _available_attention;
  mutable std::mutex _mutex;
};

/**
@class CognitiveExecutor
@brief Specialized executor for cognitive task graph computing with attention management
*/
class CognitiveExecutor {
public:
  CognitiveExecutor(size_t num_workers = std::thread::hardware_concurrency(),
                   float attention_capacity = 100.0f)
    : _executor(num_workers), _attention_manager(attention_capacity), _running(false) {
    _atom_space = std::make_shared<AtomSpace>();
  }
  
  ~CognitiveExecutor() {
    stop();
  }
  
  // Start cognitive processing
  void start() {
    _running = true;
    
    // Start attention decay task
    _attention_decay_future = std::async(std::launch::async, [this]() {
      while (_running) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        _attention_manager.decay_attention(0.01f);
      }
    });
    
    // Start cognitive maintenance tasks
    _maintenance_future = std::async(std::launch::async, [this]() {
      while (_running) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        run_maintenance_cycle();
      }
    });
  }
  
  // Stop cognitive processing
  void stop() {
    _running = false;
    if (_attention_decay_future.valid()) {
      _attention_decay_future.wait();
    }
    if (_maintenance_future.valid()) {
      _maintenance_future.wait();
    }
  }
  
  // Access to AtomSpace
  std::shared_ptr<AtomSpace> atom_space() { return _atom_space; }
  
  // Execute a cognitive task with attention management
  std::future<void> run_cognitive_task(const CognitiveTask& task) {
    return _executor.async([this, task]() {
      // Try to allocate attention
      float attention_needed = task.attention_requirement() * 10.0f; // Scale to attention units
      
      if (_attention_manager.allocate_attention(attention_needed)) {
        try {
          task.execute();
        } catch (...) {
          // Ensure attention is released even on exception
          _attention_manager.release_attention(attention_needed);
          throw;
        }
        _attention_manager.release_attention(attention_needed);
      } else {
        // Task deferred due to insufficient attention
        // Could implement a priority queue here
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        // Retry with reduced attention requirement
        if (_attention_manager.allocate_attention(attention_needed * 0.5f)) {
          task.execute();
          _attention_manager.release_attention(attention_needed * 0.5f);
        }
      }
    });
  }
  
  // Execute a TaskFlow with cognitive prioritization
  tf::Future<void> run_cognitive_taskflow(tf::Taskflow& taskflow, 
                                         CognitiveTaskPriority priority = CognitiveTaskPriority::NORMAL) {
    float attention_multiplier = get_attention_multiplier(priority);
    
    // Allocate attention for the entire taskflow
    float base_attention = static_cast<float>(taskflow.num_tasks()) * attention_multiplier;
    
    if (_attention_manager.allocate_attention(base_attention)) {
      auto future = _executor.run(taskflow);
      
      // Release attention when taskflow completes
      std::thread([this, base_attention, future = std::move(future)]() mutable {
        future.wait();
        _attention_manager.release_attention(base_attention);
      }).detach();
      
      return future;
    } else {
      // Return a future that completes immediately with lower priority
      return _executor.run(taskflow);
    }
  }
  
  // Cognitive operations on AtomSpace
  tf::Future<void> update_atom_attention(std::function<float(std::shared_ptr<Atom>)> attention_func) {
    tf::Taskflow taskflow;
    _atom_space->update_attention_parallel(taskflow, attention_func);
    return run_cognitive_taskflow(taskflow, CognitiveTaskPriority::HIGH);
  }
  
  tf::Future<void> spread_attention(float decay_factor = 0.9f) {
    tf::Taskflow taskflow;
    _atom_space->spread_attention_parallel(taskflow, decay_factor);
    return run_cognitive_taskflow(taskflow, CognitiveTaskPriority::NORMAL);
  }
  
  std::future<std::vector<std::shared_ptr<Atom>>> find_patterns(
    std::function<bool(std::shared_ptr<Atom>)> pattern_func) {
    
    return _executor.async([this, pattern_func]() {
      std::vector<std::shared_ptr<Atom>> results;
      tf::Taskflow taskflow;
      _atom_space->find_patterns_parallel(taskflow, pattern_func, results);
      
      tf::Executor temp_executor;
      temp_executor.run(taskflow).wait();
      
      return results;
    });
  }
  
  // Memory management
  tf::Future<void> forget_unimportant_atoms(float importance_threshold = 0.1f) {
    tf::Taskflow taskflow;
    _atom_space->forget_low_importance_atoms(taskflow, importance_threshold);
    return run_cognitive_taskflow(taskflow, CognitiveTaskPriority::BACKGROUND);
  }
  
  // Cognitive tensor operations
  template<typename T>
  tf::Future<void> apply_cognitive_operation(std::shared_ptr<TypedCognitiveTensor<T>> tensor,
                                           std::function<T(T)> operation,
                                           CognitiveTaskPriority priority = CognitiveTaskPriority::NORMAL) {
    tf::Taskflow taskflow;
    tensor->apply_parallel(taskflow, operation);
    return run_cognitive_taskflow(taskflow, priority);
  }
  
  template<typename T>
  std::future<T> reduce_cognitive_tensor(std::shared_ptr<TypedCognitiveTensor<T>> tensor,
                                       T init, std::function<T(T, T)> reduction_op) {
    return _executor.async([tensor, init, reduction_op]() {
      T result;
      tf::Taskflow taskflow;
      tensor->reduce_parallel(taskflow, result, init, reduction_op);
      
      tf::Executor temp_executor;
      temp_executor.run(taskflow).wait();
      
      return result;
    });
  }
  
  // Status and monitoring
  float attention_utilization() const {
    return _attention_manager.utilization();
  }
  
  float available_attention() const {
    return _attention_manager.available_attention();
  }
  
  size_t atom_count() const {
    return _atom_space->size();
  }
  
  // Wait for all tasks to complete
  void wait_for_all() {
    _executor.wait_for_all();
  }
  
private:
  tf::Executor _executor;
  std::shared_ptr<AtomSpace> _atom_space;
  AttentionManager _attention_manager;
  std::atomic<bool> _running;
  std::future<void> _attention_decay_future;
  std::future<void> _maintenance_future;
  
  float get_attention_multiplier(CognitiveTaskPriority priority) {
    switch (priority) {
      case CognitiveTaskPriority::CRITICAL: return 5.0f;
      case CognitiveTaskPriority::HIGH: return 2.0f;
      case CognitiveTaskPriority::NORMAL: return 1.0f;
      case CognitiveTaskPriority::LOW: return 0.5f;
      case CognitiveTaskPriority::BACKGROUND: return 0.1f;
      default: return 1.0f;
    }
  }
  
  void run_maintenance_cycle() {
    // Spread attention between atoms
    spread_attention(0.95f);
    
    // Periodic cleanup of low-importance atoms (every 10 cycles)
    static int cycle_count = 0;
    if (++cycle_count % 10 == 0) {
      forget_unimportant_atoms(0.05f);
    }
    
    // Update atom importance based on recent access patterns
    update_atom_attention([](std::shared_ptr<Atom> atom) {
      auto current_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()
      ).count();
      
      float time_since_access = (current_time - atom->metadata().last_access_time) / 1000.0f;
      float decay_factor = std::exp(-time_since_access / 60.0f); // Decay over 1 minute
      
      return atom->attention() * decay_factor;
    });
  }
};

} // end of namespace tf