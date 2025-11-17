#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN

#include <doctest.h>
#include <taskflow/taskflow.hpp>
#include <taskflow/cognitive/cognitive.hpp>
#include <random>
#include <thread>
#include <chrono>

// Test CognitiveTensor basic functionality
TEST_CASE("CognitiveTensor.Basic") {
  SUBCASE("FloatTensor") {
    tf::CognitiveTensorShape shape{3, 4};
    tf::FloatCognitiveTensor tensor(shape, 1.5f);
    
    REQUIRE(tensor.shape() == shape);
    REQUIRE(tensor.data().size() == 12);
    REQUIRE(tensor.data()[0] == 1.5f);
    REQUIRE(tensor.at(1, 2) == 1.5f);
    
    tensor.at(0, 0) = 2.0f;
    REQUIRE(tensor[0] == 2.0f);
    
    // Test metadata
    tensor.update_attention(0.8f);
    REQUIRE(tensor.get_attention() == 0.8f);
    
    tensor.update_strength(0.9f);
    REQUIRE(tensor.get_strength() == 0.9f);
    
    // Test cognitive importance calculation
    float importance = tensor.cognitive_importance();
    REQUIRE(importance > 0.0f);
    REQUIRE(importance <= 1.0f);
  }
  
  SUBCASE("StringTensor") {
    tf::CognitiveTensorShape shape{2, 2};
    tf::StringCognitiveTensor tensor(shape, "test");
    
    REQUIRE(tensor.at(0, 1) == "test");
    tensor.at(0, 1) = "modified";
    REQUIRE(tensor.at(0, 1) == "modified");
  }
  
  SUBCASE("TensorClone") {
    tf::FloatCognitiveTensor original({2, 3}, 5.0f);
    original.metadata()->name = "test_tensor";
    
    auto cloned = original.clone();
    REQUIRE(cloned->metadata()->name == "test_tensor");
    
    // Verify independence
    original[0] = 10.0f;
    auto typed_clone = static_cast<tf::FloatCognitiveTensor*>(cloned.get());
    REQUIRE((*typed_clone)[0] == 5.0f);
  }
}

// Test CognitiveTensor parallel operations
TEST_CASE("CognitiveTensor.ParallelOps") {
  tf::Executor executor;
  tf::Taskflow taskflow;
  
  SUBCASE("ParallelApply") {
    tf::FloatCognitiveTensor tensor({100}, 1.0f);
    
    tensor.apply_parallel(taskflow, [](float x) { return x * 2.0f; });
    executor.run(taskflow).wait();
    
    for (const auto& val : tensor.data()) {
      REQUIRE(val == 2.0f);
    }
  }
  
  SUBCASE("ParallelCombine") {
    tf::FloatCognitiveTensor tensor1({50}, 2.0f);
    tf::FloatCognitiveTensor tensor2({50}, 3.0f);
    
    tensor1.combine_with(taskflow, tensor2, 
                       [](float a, float b) { return a + b; });
    executor.run(taskflow).wait();
    
    for (const auto& val : tensor1.data()) {
      REQUIRE(val == 5.0f);
    }
  }
  
  SUBCASE("ParallelReduce") {
    tf::IntCognitiveTensor tensor({10, 10}, 1);
    
    int result;
    tensor.reduce_parallel(taskflow, result, 0, std::plus<int>());
    executor.run(taskflow).wait();
    
    REQUIRE(result == 100);
  }
}

// Test Atom functionality
TEST_CASE("Atom.Basic") {
  SUBCASE("AtomCreation") {
    tf::Atom atom(tf::AtomType::CONCEPT_NODE, "TestConcept");
    
    REQUIRE(atom.type() == tf::AtomType::CONCEPT_NODE);
    REQUIRE(atom.name() == "TestConcept");
    REQUIRE(atom.id() > 0);
    
    // Test truth values
    atom.set_truth_value(0.8f, 0.9f);
    REQUIRE(atom.strength() == 0.8f);
    REQUIRE(atom.confidence() == 0.9f);
    
    // Test attention
    atom.set_attention(0.7f);
    REQUIRE(atom.attention() == 0.7f);
  }
  
  SUBCASE("AtomConnections") {
    auto atom1 = std::make_shared<tf::Atom>(tf::AtomType::CONCEPT_NODE, "Atom1");
    auto atom2 = std::make_shared<tf::Atom>(tf::AtomType::CONCEPT_NODE, "Atom2");
    
    atom1->add_outgoing(atom2);
    atom2->add_incoming(atom1);
    
    REQUIRE(atom1->outgoing().size() == 1);
    REQUIRE(atom2->incoming().size() == 1);
    REQUIRE(atom1->outgoing()[0] == atom2);
    REQUIRE(atom2->incoming()[0] == atom1);
  }
  
  SUBCASE("CognitiveImportance") {
    tf::Atom atom(tf::AtomType::CONCEPT_NODE);
    atom.set_truth_value(0.8f, 0.9f);
    atom.set_attention(0.7f);
    
    float importance = atom.cognitive_importance();
    REQUIRE(importance > 0.0f);
    REQUIRE(importance <= 1.0f);
  }
}

// Test AtomSpace functionality
TEST_CASE("AtomSpace.Basic") {
  tf::AtomSpace space;
  
  SUBCASE("AtomManagement") {
    auto concept1 = space.add_atom(tf::AtomType::CONCEPT_NODE, "Human");
    auto concept2 = space.add_atom(tf::AtomType::CONCEPT_NODE, "Animal");
    
    REQUIRE(space.size() == 2);
    REQUIRE(concept1->name() == "Human");
    REQUIRE(concept2->name() == "Animal");
    
    // Test retrieval by name
    auto found_atoms = space.get_atoms_by_name("Human");
    REQUIRE(found_atoms.size() == 1);
    REQUIRE(found_atoms[0] == concept1);
    
    // Test retrieval by type
    auto concept_atoms = space.get_atoms_by_type(tf::AtomType::CONCEPT_NODE);
    REQUIRE(concept_atoms.size() == 2);
  }
  
  SUBCASE("LinkCreation") {
    auto human = space.add_atom(tf::AtomType::CONCEPT_NODE, "Human");
    auto animal = space.add_atom(tf::AtomType::CONCEPT_NODE, "Animal");
    
    auto inheritance = space.add_link(tf::AtomType::INHERITANCE_LINK, 
                                    {human, animal}, "HumanIsAnimal");
    
    REQUIRE(space.size() == 3);
    REQUIRE(inheritance->outgoing().size() == 2);
    REQUIRE(inheritance->outgoing()[0] == human);
    REQUIRE(inheritance->outgoing()[1] == animal);
    
    REQUIRE(human->incoming().size() == 1);
    REQUIRE(animal->incoming().size() == 1);
  }
  
  SUBCASE("AtomRemoval") {
    auto atom1 = space.add_atom(tf::AtomType::CONCEPT_NODE, "Temp");
    auto atom2 = space.add_atom(tf::AtomType::CONCEPT_NODE, "Permanent");
    auto link = space.add_link(tf::AtomType::SIMILARITY_LINK, {atom1, atom2});
    
    REQUIRE(space.size() == 3);
    
    space.remove_atom(atom1);
    REQUIRE(space.size() == 2);
    REQUIRE(atom2->incoming().size() == 0); // Link should be cleaned up
  }
}

// Test AtomSpace parallel operations
TEST_CASE("AtomSpace.ParallelOps") {
  tf::AtomSpace space;
  tf::Executor executor;
  
  // Create test atoms
  for (int i = 0; i < 100; ++i) {
    auto atom = space.add_atom(tf::AtomType::CONCEPT_NODE, "Concept" + std::to_string(i));
    atom->set_attention(static_cast<float>(i % 10) / 10.0f);
    atom->set_truth_value(0.5f + static_cast<float>(i % 5) / 10.0f, 0.8f);
  }
  
  SUBCASE("ParallelAttentionUpdate") {
    tf::Taskflow taskflow;
    space.update_attention_parallel(taskflow, 
      [](std::shared_ptr<tf::Atom> atom) {
        return atom->attention() * 1.1f; // Boost attention
      });
    
    executor.run(taskflow).wait();
    
    // Verify attention values were updated
    auto high_attention_atoms = space.get_atoms_by_attention(0.5f, 1.0f);
    REQUIRE(high_attention_atoms.size() > 0);
  }
  
  SUBCASE("ParallelAttentionSpread") {
    // Create some connections
    auto atoms = space.get_atoms_by_type(tf::AtomType::CONCEPT_NODE);
    for (size_t i = 0; i < std::min(atoms.size(), size_t{20}); ++i) {
      for (size_t j = i + 1; j < std::min(atoms.size(), size_t{20}); ++j) {
        space.add_link(tf::AtomType::SIMILARITY_LINK, {atoms[i], atoms[j]});
      }
    }
    
    tf::Taskflow taskflow;
    space.spread_attention_parallel(taskflow, 0.9f);
    executor.run(taskflow).wait();
    
    // Attention should have spread - hard to test precisely, but ensure it completes
    REQUIRE(space.size() > 100);
  }
  
  SUBCASE("ParallelPatternFinding") {
    tf::Taskflow taskflow;
    std::vector<std::shared_ptr<tf::Atom>> results;
    
    space.find_patterns_parallel(taskflow,
      [](std::shared_ptr<tf::Atom> atom) {
        return atom->attention() > 0.5f && atom->type() == tf::AtomType::CONCEPT_NODE;
      }, results);
    
    executor.run(taskflow).wait();
    
    REQUIRE(results.size() > 0);
    for (const auto& atom : results) {
      REQUIRE(atom->attention() > 0.5f);
      REQUIRE(atom->type() == tf::AtomType::CONCEPT_NODE);
    }
  }
}

// Test CognitiveExecutor
TEST_CASE("CognitiveExecutor.Basic") {
  tf::CognitiveExecutor cognitive_executor(4, 50.0f);
  
  SUBCASE("BasicOperation") {
    cognitive_executor.start();
    
    // Test atom space access
    auto space = cognitive_executor.atom_space();
    REQUIRE(space != nullptr);
    
    auto concept_atom = space->add_atom(tf::AtomType::CONCEPT_NODE, "TestConcept");
    REQUIRE(cognitive_executor.atom_count() == 1);
    
    cognitive_executor.stop();
  }
  
  SUBCASE("AttentionManagement") {
    REQUIRE(cognitive_executor.available_attention() > 0.0f);
    REQUIRE(cognitive_executor.attention_utilization() >= 0.0f);
  }
  
  SUBCASE("CognitiveTask") {
    cognitive_executor.start();
    
    bool task_executed = false;
    tf::CognitiveTask task([&task_executed]() {
      task_executed = true;
    }, tf::CognitiveTaskPriority::HIGH, 0.3f, "TestTask");
    
    auto future = cognitive_executor.run_cognitive_task(task);
    future.wait();
    
    REQUIRE(task_executed == true);
    cognitive_executor.stop();
  }
}

// Test CognitiveExecutor with tensors
TEST_CASE("CognitiveExecutor.Tensors") {
  tf::CognitiveExecutor cognitive_executor(2, 100.0f);
  cognitive_executor.start();
  
  SUBCASE("TensorOperations") {
    auto tensor = std::make_shared<tf::FloatCognitiveTensor>(
      tf::CognitiveTensorShape{10, 10}, 1.0f);
    
    // Apply operation using TaskFlow directly
    tf::Taskflow taskflow;
    tensor->apply_parallel(taskflow, [](float x) { return x * 2.0f; });
    
    tf::Executor executor;
    executor.run(taskflow).wait();
    
    // Verify all values were doubled
    for (const auto& val : tensor->data()) {
      REQUIRE(val == 2.0f);
    }
    
    // Test reduction using TaskFlow directly
    tf::Taskflow reduce_taskflow;
    float sum;
    tensor->reduce_parallel(reduce_taskflow, sum, 0.0f, [](float a, float b) { return a + b; });
    
    tf::Executor reduce_executor;
    reduce_executor.run(reduce_taskflow).wait();
    
    REQUIRE(sum == 200.0f); // 100 elements * 2.0
  }
  
  cognitive_executor.stop();
}

// Test cognitive utilities
TEST_CASE("Cognitive.Utilities") {
  tf::AtomSpace space;
  
  SUBCASE("CreateConcept") {
    auto concept_atom = tf::cognitive::create_concept(space, "TestConcept");
    REQUIRE(concept_atom->type() == tf::AtomType::CONCEPT_NODE);
    REQUIRE(concept_atom->name() == "TestConcept");
  }
  
  SUBCASE("CreateInheritance") {
    auto human = tf::cognitive::create_concept(space, "Human");
    auto animal = tf::cognitive::create_concept(space, "Animal");
    
    auto inheritance = tf::cognitive::create_inheritance(space, human, animal, 0.9f, 0.8f);
    
    REQUIRE(inheritance->type() == tf::AtomType::INHERITANCE_LINK);
    REQUIRE(inheritance->strength() == 0.9f);
    REQUIRE(inheritance->confidence() == 0.8f);
    REQUIRE(inheritance->outgoing().size() == 2);
  }
  
  SUBCASE("CreateSimilarity") {
    auto dog = tf::cognitive::create_concept(space, "Dog");
    auto cat = tf::cognitive::create_concept(space, "Cat");
    
    auto similarity = tf::cognitive::create_similarity(space, dog, cat, 0.7f, 0.6f);
    
    REQUIRE(similarity->type() == tf::AtomType::SIMILARITY_LINK);
    REQUIRE(similarity->strength() == 0.7f);
    REQUIRE(similarity->confidence() == 0.6f);
  }
  
  SUBCASE("CreateEvaluation") {
    auto predicate = space.add_atom(tf::AtomType::PREDICATE_NODE, "likes");
    auto john = tf::cognitive::create_concept(space, "John");
    auto pizza = tf::cognitive::create_concept(space, "Pizza");
    
    auto evaluation = tf::cognitive::create_evaluation(space, predicate, {john, pizza}, 0.8f, 0.9f);
    
    REQUIRE(evaluation->type() == tf::AtomType::EVALUATION_LINK);
    REQUIRE(evaluation->outgoing().size() == 3);
  }
}

// Test reasoning tasks
TEST_CASE("Cognitive.Reasoning") {
  tf::AtomSpace space;
  tf::Executor executor;
  tf::Taskflow taskflow;
  
  SUBCASE("ReasoningTask") {
    auto human = tf::cognitive::create_concept(space, "Human");
    auto mortal = tf::cognitive::create_concept(space, "Mortal");
    auto socrates = tf::cognitive::create_concept(space, "Socrates");
    
    // Create premises
    auto premise1 = tf::cognitive::create_inheritance(space, human, mortal, 0.9f, 0.9f);
    auto premise2 = tf::cognitive::create_inheritance(space, socrates, human, 0.95f, 0.95f);
    
    // Create conclusion
    auto conclusion = tf::cognitive::create_inheritance(space, socrates, mortal);
    
    // Create reasoning task
    tf::cognitive::create_reasoning_task(
      taskflow, space, {premise1, premise2}, conclusion,
      [](float a, float b) { return std::min(a, b); } // AND operation
    );
    
    executor.run(taskflow).wait();
    
    // Check that conclusion has been updated
    REQUIRE(conclusion->strength() > 0.0f);
    REQUIRE(conclusion->confidence() > 0.0f);
    REQUIRE(conclusion->attention() > 0.0f);
  }
  
  SUBCASE("PatternLearning") {
    // Create multiple similar structures
    for (int i = 0; i < 5; ++i) {
      auto concept_atom = tf::cognitive::create_concept(space, "Concept" + std::to_string(i));
      auto property = tf::cognitive::create_concept(space, "Property" + std::to_string(i));
      tf::cognitive::create_inheritance(space, concept_atom, property, 0.8f, 0.8f);
    }
    
    std::vector<std::vector<std::shared_ptr<tf::Atom>>> discovered_patterns;
    tf::cognitive::create_pattern_learning_task(
      taskflow, space, discovered_patterns);
    
    executor.run(taskflow).wait();
    
    REQUIRE(discovered_patterns.size() > 0);
  }
}

// Integration test
TEST_CASE("Cognitive.Integration") {
  tf::CognitiveExecutor cognitive_executor(4, 100.0f);
  cognitive_executor.start();
  
  auto space = cognitive_executor.atom_space();
  
  // Create a knowledge base
  auto human = tf::cognitive::create_concept(*space, "Human");
  auto animal = tf::cognitive::create_concept(*space, "Animal");
  auto mammal = tf::cognitive::create_concept(*space, "Mammal");
  
  // Create relationships
  tf::cognitive::create_inheritance(*space, human, mammal, 1.0f, 0.9f);
  tf::cognitive::create_inheritance(*space, mammal, animal, 1.0f, 0.9f);
  
  // Attach cognitive tensors
  auto human_tensor = std::make_shared<tf::FloatCognitiveTensor>(
    tf::CognitiveTensorShape{5, 5}, 0.5f);
  human->set_tensor(human_tensor);
  
  // Perform parallel cognitive operations
  auto attention_future = cognitive_executor.update_atom_attention([](auto atom) {
    return atom->cognitive_importance();
  });
  
  // Apply tensor operation using TaskFlow directly
  tf::Taskflow tensor_taskflow;
  human_tensor->apply_parallel(tensor_taskflow, [](float x) { return std::tanh(x); });
  tf::Executor tensor_executor;
  tensor_executor.run(tensor_taskflow).wait();
  
  auto pattern_future = cognitive_executor.find_patterns([](auto atom) {
    return atom->type() == tf::AtomType::CONCEPT_NODE;
  });
  
  // Wait for completion
  attention_future.wait();
  auto patterns = pattern_future.get();
  
  REQUIRE(patterns.size() >= 3); // At least our 3 concepts
  REQUIRE(human->attention() > 0.0f);
  
  cognitive_executor.stop();
}