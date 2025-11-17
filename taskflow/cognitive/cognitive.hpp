#pragma once

/**
@file cognitive.hpp
@brief Main header for OpenCog cognitive tensor architecture with TaskFlow
*/

#include <random>
#include <iostream>
#include "cognitive_tensor.hpp"
#include "atom_space.hpp" 
#include "cognitive_executor.hpp"

/**
@brief OpenCog Cognitive Tensor Architecture with TaskFlow

This module implements a cognitive computing framework based on OpenCog's design principles,
utilizing TaskFlow's parallel and heterogeneous task graph computing capabilities.

Key Components:
- CognitiveTensor: Multi-dimensional data structures for knowledge representation
- AtomSpace: Knowledge graph using TaskFlow's parallel task execution
- CognitiveExecutor: Specialized executor for cognitive workloads with attention management
- AttentionManager: Cognitive resource allocation and management
- Atom: Basic units of knowledge with truth values and attention values

Features:
- Parallel cognitive processing using TaskFlow task graphs
- Attention-based resource allocation 
- Knowledge representation using cognitive tensors
- Pattern matching and reasoning with parallel execution
- Memory management with importance-based forgetting
- Heterogeneous task distribution for cognitive workloads

Example Usage:

@code{.cpp}
#include <taskflow/cognitive/cognitive.hpp>

int main() {
  // Create cognitive executor
  tf::CognitiveExecutor cognitive_executor(8, 100.0f);
  cognitive_executor.start();
  
  // Create atoms in the atom space
  auto space = cognitive_executor.atom_space();
  auto concept1 = space->add_atom(tf::AtomType::CONCEPT_NODE, "Human");
  auto concept2 = space->add_atom(tf::AtomType::CONCEPT_NODE, "Animal");
  auto inheritance = space->add_link(tf::AtomType::INHERITANCE_LINK, {concept1, concept2});
  
  // Set truth values (strength, confidence)
  inheritance->set_truth_value(0.9f, 0.8f);
  inheritance->set_attention(0.7f);
  
  // Create cognitive tensor for neural representations
  auto tensor = std::make_shared<tf::FloatCognitiveTensor>(
    tf::CognitiveTensorShape{10, 10}, 0.0f);
  
  // Attach tensor to concept
  concept1->set_tensor(tensor);
  
  // Parallel cognitive operations
  auto future1 = cognitive_executor.spread_attention(0.9f);
  auto future2 = cognitive_executor.apply_cognitive_operation(
    tensor, [](float x) { return x + 0.1f; });
  
  // Pattern matching
  auto patterns = cognitive_executor.find_patterns([](auto atom) {
    return atom->type() == tf::AtomType::CONCEPT_NODE && 
           atom->attention() > 0.5f;
  });
  
  future1.wait();
  future2.wait();
  
  auto pattern_results = patterns.get();
  std::cout << "Found " << pattern_results.size() << " high-attention concepts\n";
  
  cognitive_executor.wait_for_all();
  cognitive_executor.stop();
  
  return 0;
}
@endcode
*/

namespace tf {

/**
@namespace tf::cognitive
@brief Namespace for cognitive computing utilities and algorithms
*/
namespace cognitive {

/**
@brief Create a concept node with optional cognitive tensor
*/
inline std::shared_ptr<Atom> create_concept(AtomSpace& space, 
                                           const std::string& name,
                                           std::shared_ptr<CognitiveTensor> tensor = nullptr) {
  return space.add_atom(AtomType::CONCEPT_NODE, tensor, name);
}

/**
@brief Create an inheritance relationship between two atoms
*/
inline std::shared_ptr<Atom> create_inheritance(AtomSpace& space,
                                              std::shared_ptr<Atom> child,
                                              std::shared_ptr<Atom> parent,
                                              float strength = 1.0f,
                                              float confidence = 1.0f) {
  auto link = space.add_link(AtomType::INHERITANCE_LINK, {child, parent});
  link->set_truth_value(strength, confidence);
  return link;
}

/**
@brief Create a similarity relationship between two atoms
*/
inline std::shared_ptr<Atom> create_similarity(AtomSpace& space,
                                             std::shared_ptr<Atom> atom1,
                                             std::shared_ptr<Atom> atom2,
                                             float strength = 1.0f,
                                             float confidence = 1.0f) {
  auto link = space.add_link(AtomType::SIMILARITY_LINK, {atom1, atom2});
  link->set_truth_value(strength, confidence);
  return link;
}

/**
@brief Create an evaluation link (predicate applied to arguments)
*/
inline std::shared_ptr<Atom> create_evaluation(AtomSpace& space,
                                             std::shared_ptr<Atom> predicate,
                                             const std::vector<std::shared_ptr<Atom>>& arguments,
                                             float strength = 1.0f,
                                             float confidence = 1.0f) {
  std::vector<std::shared_ptr<Atom>> all_atoms = {predicate};
  all_atoms.insert(all_atoms.end(), arguments.begin(), arguments.end());
  
  auto link = space.add_link(AtomType::EVALUATION_LINK, all_atoms);
  link->set_truth_value(strength, confidence);
  return link;
}

/**
@brief Utility to create a cognitive tensor with normal distribution initialization
*/
template<typename T>
std::shared_ptr<TypedCognitiveTensor<T>> create_normal_tensor(
  const CognitiveTensorShape& shape, T mean = T{0}, T stddev = T{1}) {
  
  std::vector<T> data(shape.total_size());
  
  // Simple normal distribution approximation using central limit theorem
  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_real_distribution<> dis(-1.0, 1.0);
  
  for (auto& value : data) {
    T sum = T{0};
    for (int i = 0; i < 12; ++i) {
      sum += static_cast<T>(dis(gen));
    }
    value = mean + stddev * sum / T{2}; // Approximate normal distribution
  }
  
  return std::make_shared<TypedCognitiveTensor<T>>(shape, data);
}

/**
@brief Cognitive reasoning task that combines multiple atoms based on logical rules
*/
template<typename LogicOp>
tf::Task create_reasoning_task(tf::Taskflow& taskflow,
                              AtomSpace& space,
                              const std::vector<std::shared_ptr<Atom>>& premises,
                              std::shared_ptr<Atom>& conclusion,
                              LogicOp logic_op) {
  return taskflow.emplace([&space, premises, &conclusion, logic_op]() {
    // Simple reasoning: combine truth values of premises
    float combined_strength = 1.0f;
    float combined_confidence = 1.0f;
    
    for (const auto& premise : premises) {
      combined_strength = logic_op(combined_strength, premise->strength());
      combined_confidence = std::min(combined_confidence, premise->confidence());
    }
    
    if (conclusion) {
      conclusion->set_truth_value(combined_strength, combined_confidence);
      conclusion->set_attention(std::max(0.1f, combined_strength * combined_confidence));
    }
  });
}

/**
@brief Pattern learning task that identifies common structures in the atom space
*/
tf::Task create_pattern_learning_task(tf::Taskflow& taskflow,
                                     AtomSpace& space,
                                     std::vector<std::vector<std::shared_ptr<Atom>>>& discovered_patterns) {
  return taskflow.emplace([&space, &discovered_patterns]() {
    // Simple pattern discovery: find atoms with similar connection patterns
    auto all_atoms = space.get_atoms_by_attention(0.1f, 1.0f);
    discovered_patterns.clear();
    
    std::unordered_map<size_t, std::vector<std::shared_ptr<Atom>>> pattern_groups;
    
    for (auto& atom : all_atoms) {
      // Create a simple pattern signature based on connectivity
      size_t signature = atom->incoming().size() * 1000 + atom->outgoing().size();
      pattern_groups[signature].push_back(atom);
    }
    
    // Keep patterns with multiple instances
    for (auto& [signature, atoms] : pattern_groups) {
      if (atoms.size() >= 2) {
        discovered_patterns.push_back(atoms);
      }
    }
  });
}

} // end of namespace cognitive
} // end of namespace tf