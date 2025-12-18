---
stepsCompleted: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
inputDocuments: []
documentCounts:
  briefs: 0
  research: 0
  brainstorming: 0
  projectDocs: 0
workflowType: "prd"
lastStep: 11
project_name: "e-commerce"
user_name: "Root"
date: "2025-12-10T19:26:57Z"
---

# Product Requirements Document - e-commerce

**Author:** Root
**Date:** 2025-12-10T19:26:57Z

## Executive Summary

This platform addresses a problem with scripts: our application will be able to identify all the places and characters described on the script. it needs to output a full description of them. the analysis would be output under assets/scripts/output/{script_name} and needs to create 3 diferent files {script_name}\_places.json and {script_name}\_characters.json and {script_name}\_summary.json. the places and characters information should be described below.

## Project Classification

**Technical Type:** agent/workflow
**Domain:** General (Script analysis)
**Complexity:** Medium
**Project Context:** Greenfield - new project

## App Specific Requirements

### Project-Type Overview

This is a agent/workflow application designed to run in CLI. analyst requiring read and process scripts in pdf format under assets/scripts folder, it shoud extract information from the given pdf (places and characters). for each character include the next information: name, personality, sentiments, phisical description, looking(clothes, accesories), and a personal opicnion of this character, and any other use full metadata. for the places includes the following information: name, hour, int/ext, characters involved there, plot of the scenes description on that place, and any other usefull metadata

### Technical Architecture Considerations

**Application Architecture:**

- **agent/workflow:** The platform will use a agent/workflow to provide a smooth, dynamic CLI user experience
- **State Management:** The entire application must use StateGraph(State) throughout. All data processing should work with Python data structures stored in the state. JSON conversion should ONLY happen at the final step in the write functions (write_places_file, write_characters_file, write_summary_file), which read from the state and generate JSON files
- **State Accumulation:** The workflow uses state accumulation to avoid duplicates and build data incrementally. Each extraction function reads existing data from state, merges with new data, and updates the state with accumulated results
- **Subgraphs:** The workflow uses subgraphs for modularity:
  - `create_places_subgraph()`: Handles places extraction as a separate subgraph
  - `create_characters_subgraph()`: Handles characters extraction as a separate subgraph
  - Subgraphs are integrated into the main workflow as nodes
- **Structured Output:** Uses Pydantic models with `llm.with_structured_output()` to eliminate manual parsing:
  - `Place`, `PlaceMetadata`, `PlacesList`: Models for places extraction
  - `Character`, `CharacterMetadata`, `CharactersList`: Models for characters extraction
  - `SummaryData`: Model for summary generation
  - No manual parsing (ast.literal_eval) required - LLM returns structured data directly
- **Read mode:** agent/workflow should use embedings to provide agent/workflow context
- **tool updates** cli should provide information about which tool/node is executed
- **vector store** use InMemoryVectorStore
- **summary** the final summary output json file should contain
  {
  "summary":
  "sentiment"
  "personality"
  "coreIdeas": []
  "opinion"
  }
  use the {script_name}\_places.json and {script_name}\_characters.json to generate this
- **llm model** qwen3:8b
- **embeddings** qwen3-embedding:8b

**Framework Selection:**

- Modern langgraph framework

## Implementation Details

### Data Extraction Strategy

1. **Structured Output with Pydantic:**

   - All LLM interactions use `with_structured_output()` to get validated data structures
   - Eliminates parsing errors and ensures data consistency
   - Models enforce required fields and data types

2. **State-Based Data Accumulation:**

   - Each extraction function reads existing data from state before processing
   - New data is merged with existing data, avoiding duplicates
   - State is updated incrementally throughout the workflow

3. **Subgraph Architecture:**

   - Places and characters extraction are implemented as separate subgraphs
   - Subgraphs can be reused, tested independently, and provide better error isolation
   - Main workflow orchestrates subgraphs as nodes

4. **Context Enhancement:**
   - Characters extraction uses places data from state to identify character names
   - Vectorstore provides relevant context for each extraction step
   - Existing data informs prompts to avoid duplicates and improve accuracy
