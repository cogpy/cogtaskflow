#pragma once

#include <unordered_map>
#include <unordered_set>
#include <memory>
#include <string>
#include <atomic>
#include <shared_mutex>
#include <queue>
#include <algorithm>
#include <chrono>
#include "cognitive_tensor.hpp"
#include "../core/taskflow.hpp"

/**
@file atom_space.hpp
@brief AtomSpace metagraph implementation using TaskFlow
*/

namespace tf {

// Forward declarations
class Atom;
class AtomSpace;
class CognitiveExecutor;

/**
@enum AtomType
@brief Types of atoms in the cognitive architecture
*/
enum class AtomType {
  CONCEPT_NODE,      // Represents concepts and entities
  PREDICATE_NODE,    // Represents relations and predicates
  LINK_NODE,         // Represents connections between atoms
  EVALUATION_LINK,   // Evaluates predicates on concepts
  INHERITANCE_LINK,  // Represents inheritance relationships
  SIMILARITY_LINK,   // Represents similarity relationships
  IMPLICATION_LINK,  // Represents logical implications
  AND_LINK,          // Logical AND
  OR_LINK,           // Logical OR  
  NOT_LINK,          // Logical NOT
  PROCEDURE_NODE,    // Represents executable procedures
  SCHEMA_NODE,       // Represents behavioral schemas
  CONTEXT_LINK,      // Represents contextual relationships
  TEMPORAL_LINK,     // Represents temporal relationships
  ATTENTION_LINK     // Represents attention relationships
};

/**
@class Atom
@brief Basic unit of knowledge in the cognitive architecture
*/
class Atom {
public:
  using AtomID = uint64_t;
  
  Atom(AtomType type, const std::string& name = "")
    : _id(_generate_id()), _type(type), _name(name), _tensor(nullptr) {
    _metadata.creation_time = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::system_clock::now().time_since_epoch()
    ).count();
  }
  
  Atom(AtomType type, std::shared_ptr<CognitiveTensor> tensor, const std::string& name = "")
    : _id(_generate_id()), _type(type), _name(name), _tensor(tensor) {
    _metadata.creation_time = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::system_clock::now().time_since_epoch()
    ).count();
  }
  
  // Basic properties
  AtomID id() const { return _id; }
  AtomType type() const { return _type; }
  const std::string& name() const { return _name; }
  void set_name(const std::string& name) { _name = name; }
  
  // Cognitive tensor data
  std::shared_ptr<CognitiveTensor> tensor() { return _tensor; }
  const std::shared_ptr<CognitiveTensor> tensor() const { return _tensor; }
  void set_tensor(std::shared_ptr<CognitiveTensor> tensor) { _tensor = tensor; }
  
  // Truth value (OpenCog-style)
  float strength() const { return _metadata.strength_value; }
  float confidence() const { return _metadata.confidence_value; }
  void set_truth_value(float strength, float confidence) {
    _metadata.strength_value = std::max(0.0f, std::min(1.0f, strength));
    _metadata.confidence_value = std::max(0.0f, std::min(1.0f, confidence));
    _metadata.update_access_time();
  }
  
  // Attention value
  float attention() const { return _metadata.attention_value; }
  void set_attention(float attention) {
    _metadata.attention_value = std::max(0.0f, std::min(1.0f, attention));
    _metadata.update_access_time();
  }
  
  // Metadata access
  CognitiveTensorMetadata& metadata() { return _metadata; }
  const CognitiveTensorMetadata& metadata() const { return _metadata; }
  
  // Incoming and outgoing atoms (for links)
  const std::vector<std::shared_ptr<Atom>>& incoming() const { return _incoming; }
  const std::vector<std::shared_ptr<Atom>>& outgoing() const { return _outgoing; }
  
  void add_incoming(std::shared_ptr<Atom> atom) { 
    _incoming.push_back(atom);
    _metadata.update_access_time();
  }
  
  void add_outgoing(std::shared_ptr<Atom> atom) { 
    _outgoing.push_back(atom);
    _metadata.update_access_time();
  }
  
  void remove_incoming(std::shared_ptr<Atom> atom) {
    _incoming.erase(std::remove(_incoming.begin(), _incoming.end(), atom), _incoming.end());
  }
  
  void remove_outgoing(std::shared_ptr<Atom> atom) {
    _outgoing.erase(std::remove(_outgoing.begin(), _outgoing.end(), atom), _outgoing.end());
  }
  
  // Cognitive importance score
  float cognitive_importance() const {
    float base_importance = _metadata.attention_value * 0.5f + 
                           _metadata.strength_value * _metadata.confidence_value * 0.5f;
    
    // Boost importance based on connectivity
    float connectivity_boost = std::min(1.0f, (_incoming.size() + _outgoing.size()) * 0.1f);
    
    return std::min(1.0f, base_importance + connectivity_boost * 0.2f);
  }
  
private:
  AtomID _id;
  AtomType _type;
  std::string _name;
  std::shared_ptr<CognitiveTensor> _tensor;
  CognitiveTensorMetadata _metadata;
  
  std::vector<std::shared_ptr<Atom>> _incoming;  // Atoms that link to this atom
  std::vector<std::shared_ptr<Atom>> _outgoing;  // Atoms this atom links to
  
  static AtomID _generate_id() {
    static std::atomic<AtomID> id_counter{1};
    return id_counter.fetch_add(1);
  }
};

/**
@class AtomSpaceIndex
@brief Indexing system for efficient atom retrieval
*/
class AtomSpaceIndex {
public:
  void add_atom(std::shared_ptr<Atom> atom) {
    std::unique_lock<std::shared_mutex> lock(_mutex);
    
    _by_id[atom->id()] = atom;
    _by_type[atom->type()].insert(atom);
    
    if (!atom->name().empty()) {
      _by_name[atom->name()].insert(atom);
    }
    
    // Index by attention value for efficient attention-based queries
    int attention_bucket = static_cast<int>(atom->attention() * 10);
    _by_attention[attention_bucket].insert(atom);
  }
  
  void remove_atom(std::shared_ptr<Atom> atom) {
    std::unique_lock<std::shared_mutex> lock(_mutex);
    
    _by_id.erase(atom->id());
    _by_type[atom->type()].erase(atom);
    
    if (!atom->name().empty()) {
      _by_name[atom->name()].erase(atom);
    }
    
    // Remove from attention buckets
    for (auto& [bucket, atoms] : _by_attention) {
      atoms.erase(atom);
    }
  }
  
  std::shared_ptr<Atom> get_by_id(Atom::AtomID id) const {
    std::shared_lock<std::shared_mutex> lock(_mutex);
    auto it = _by_id.find(id);
    return (it != _by_id.end()) ? it->second : nullptr;
  }
  
  std::vector<std::shared_ptr<Atom>> get_by_type(AtomType type) const {
    std::shared_lock<std::shared_mutex> lock(_mutex);
    auto it = _by_type.find(type);
    if (it != _by_type.end()) {
      return std::vector<std::shared_ptr<Atom>>(it->second.begin(), it->second.end());
    }
    return {};
  }
  
  std::vector<std::shared_ptr<Atom>> get_by_name(const std::string& name) const {
    std::shared_lock<std::shared_mutex> lock(_mutex);
    auto it = _by_name.find(name);
    if (it != _by_name.end()) {
      return std::vector<std::shared_ptr<Atom>>(it->second.begin(), it->second.end());
    }
    return {};
  }
  
  std::vector<std::shared_ptr<Atom>> get_by_attention_range(float min_attention, float max_attention) const {
    std::shared_lock<std::shared_mutex> lock(_mutex);
    std::vector<std::shared_ptr<Atom>> result;
    
    int min_bucket = static_cast<int>(min_attention * 10);
    int max_bucket = static_cast<int>(max_attention * 10);
    
    for (int bucket = min_bucket; bucket <= max_bucket; ++bucket) {
      auto it = _by_attention.find(bucket);
      if (it != _by_attention.end()) {
        for (const auto& atom : it->second) {
          if (atom->attention() >= min_attention && atom->attention() <= max_attention) {
            result.push_back(atom);
          }
        }
      }
    }
    return result;
  }
  
  size_t size() const {
    std::shared_lock<std::shared_mutex> lock(_mutex);
    return _by_id.size();
  }
  
private:
  mutable std::shared_mutex _mutex;
  std::unordered_map<Atom::AtomID, std::shared_ptr<Atom>> _by_id;
  std::unordered_map<AtomType, std::unordered_set<std::shared_ptr<Atom>>> _by_type;
  std::unordered_map<std::string, std::unordered_set<std::shared_ptr<Atom>>> _by_name;
  std::unordered_map<int, std::unordered_set<std::shared_ptr<Atom>>> _by_attention;
};

/**
@class AtomSpace
@brief Main knowledge graph container using TaskFlow for parallel operations
*/
class AtomSpace {
public:
  AtomSpace() = default;
  
  // Atom management
  std::shared_ptr<Atom> add_atom(AtomType type, const std::string& name = "") {
    auto atom = std::make_shared<Atom>(type, name);
    _index.add_atom(atom);
    return atom;
  }
  
  std::shared_ptr<Atom> add_atom(AtomType type, std::shared_ptr<CognitiveTensor> tensor, 
                                const std::string& name = "") {
    auto atom = std::make_shared<Atom>(type, tensor, name);
    _index.add_atom(atom);
    return atom;
  }
  
  void remove_atom(std::shared_ptr<Atom> atom) {
    if (!atom) return;
    
    // Remove connections
    for (auto& incoming : atom->incoming()) {
      incoming->remove_outgoing(atom);
    }
    
    for (auto& outgoing : atom->outgoing()) {
      outgoing->remove_incoming(atom);
    }
    
    _index.remove_atom(atom);
  }
  
  // Link creation
  std::shared_ptr<Atom> add_link(AtomType link_type, 
                                const std::vector<std::shared_ptr<Atom>>& targets,
                                const std::string& name = "") {
    auto link = add_atom(link_type, name);
    
    for (auto& target : targets) {
      link->add_outgoing(target);
      target->add_incoming(link);
    }
    
    return link;
  }
  
  // Query operations
  std::shared_ptr<Atom> get_atom(Atom::AtomID id) const {
    return _index.get_by_id(id);
  }
  
  std::vector<std::shared_ptr<Atom>> get_atoms_by_type(AtomType type) const {
    return _index.get_by_type(type);
  }
  
  std::vector<std::shared_ptr<Atom>> get_atoms_by_name(const std::string& name) const {
    return _index.get_by_name(name);
  }
  
  std::vector<std::shared_ptr<Atom>> get_atoms_by_attention(float min_attention, float max_attention = 1.0f) const {
    return _index.get_by_attention_range(min_attention, max_attention);
  }
  
  size_t size() const { return _index.size(); }
  
  // Parallel cognitive operations using TaskFlow
  tf::Task update_attention_parallel(tf::Taskflow& taskflow, 
                                    std::function<float(std::shared_ptr<Atom>)> attention_func) {
    return taskflow.emplace([this, attention_func]() {
      auto all_atoms = get_atoms_by_attention(0.0f, 1.0f);
      
      // Update attention values sequentially for now to avoid nested lambda issues
      for (auto& atom : all_atoms) {
        atom->set_attention(attention_func(atom));
      }
    });
  }
  
  tf::Task spread_attention_parallel(tf::Taskflow& taskflow, float decay_factor = 0.9f) {
    return taskflow.emplace([this, decay_factor]() {
      auto high_attention_atoms = get_atoms_by_attention(0.5f, 1.0f);
      
      // Process attention spreading sequentially for now
      for (auto& atom : high_attention_atoms) {
        float current_attention = atom->attention();
        
        // Spread attention to connected atoms
        for (auto& connected : atom->outgoing()) {
          float spread_amount = current_attention * decay_factor * 0.1f;
          float new_attention = std::min(1.0f, connected->attention() + spread_amount);
          connected->set_attention(new_attention);
        }
        
        for (auto& connected : atom->incoming()) {
          float spread_amount = current_attention * decay_factor * 0.1f;
          float new_attention = std::min(1.0f, connected->attention() + spread_amount);
          connected->set_attention(new_attention);
        }
      }
    });
  }
  
  // Pattern matching using TaskFlow
  tf::Task find_patterns_parallel(tf::Taskflow& taskflow,
                                 std::function<bool(std::shared_ptr<Atom>)> pattern_func,
                                 std::vector<std::shared_ptr<Atom>>& results) {
    return taskflow.emplace([this, pattern_func, &results]() {
      auto all_atoms = get_atoms_by_attention(0.0f, 1.0f);
      results.clear();
      
      // Find patterns sequentially for now
      for (const auto& atom : all_atoms) {
        if (pattern_func(atom)) {
          results.push_back(atom);
        }
      }
    });
  }
  
  // Memory management - forgetting low-importance atoms
  tf::Task forget_low_importance_atoms(tf::Taskflow& taskflow, float importance_threshold = 0.1f) {
    return taskflow.emplace([this, importance_threshold]() {
      auto all_atoms = get_atoms_by_attention(0.0f, 1.0f);
      std::vector<std::shared_ptr<Atom>> to_remove;
      
      for (auto& atom : all_atoms) {
        if (atom->cognitive_importance() < importance_threshold) {
          to_remove.push_back(atom);
        }
      }
      
      for (auto& atom : to_remove) {
        remove_atom(atom);
      }
    });
  }
  
private:
  AtomSpaceIndex _index;
};

} // end of namespace tf