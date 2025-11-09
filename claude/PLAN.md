# PubMed Clinical Trial Classifier - Implementation Plan

**Project:** AI-Scientist PubMed Analysis
**Date:** 2025-11-09
**Branch:** claude/pubmed-clinical-trial-classifier-011CUxXT1jnGFfqqz9HnL7CL

---

## Table of Contents
1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Structured Output Approach](#structured-output-approach)
4. [Component Breakdown](#component-breakdown)
5. [Implementation Roadmap](#implementation-roadmap)
6. [Dependencies](#dependencies)
7. [File Structure](#file-structure)

---

## Overview

Build a Python-based system to classify PubMed articles as clinical trials and extract structured data using local Ollama models. The system must handle small open-source models that struggle with strict JSON formatting.

**Key Requirements:**
- Parse PubMed CSV data (abstract column)
- Classify each article as clinical trial or not
- Extract additional structured data fields
- Use local Ollama models (non-Anthropic)
- Handle poor JSON output from smaller models
- Extensible for future data extraction needs

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Main Orchestrator                         │
│              (classify_clinical_trials.py)                   │
└─────────────────────────────────────────────────────────────┘
                            │
        ┌───────────────────┼───────────────────┐
        │                   │                   │
        ▼                   ▼                   ▼
┌──────────────┐   ┌──────────────┐   ┌──────────────┐
│ CSV Handler  │   │Ollama Client │   │JSON Validator│
│              │   │              │   │              │
│- Read CSV    │   │- Connect to  │   │- Constrained │
│- Batch proc  │   │  Ollama      │   │  generation  │
│- Save results│   │- Send prompts│   │- Validation  │
│              │   │- Get response│   │- Retry logic │
└──────────────┘   └──────────────┘   └──────────────┘
        │                   │                   │
        └───────────────────┼───────────────────┘
                            │
                            ▼
                ┌─────────────────────┐
                │   Prompt Template   │
                │   (YAML/JSON)       │
                └─────────────────────┘
```

---

## Structured Output Approach

### Challenge
Small open-source models (e.g., Llama 3, Mistral, Gemma) struggle with strict JSON formatting, often producing:
- Invalid JSON syntax
- Missing quotes or brackets
- Extra text before/after JSON
- Inconsistent field names

### Recommended Solutions

#### **Option A: Outlines Library (RECOMMENDED)**

**Approach:** Constrained/Guided Generation
- Forces model to generate ONLY valid JSON
- Uses grammar-based constraints during decoding
- Works with Ollama API
- Guarantees valid output structure

**Advantages:**
- 100% valid JSON output
- No post-processing needed
- Works with any model
- Catches errors during generation

**Implementation:**
```python
from outlines import models, generate

# Define schema
schema = {
    "type": "object",
    "properties": {
        "is_clinical_trial": {"type": "boolean"},
        "confidence": {"type": "number"},
        "trial_phase": {"type": "string"}
    }
}

# Generate with constraints
model = models.ollama("llama3")
generator = generate.json(model, schema)
result = generator(prompt)  # Always valid JSON
```

**Dependencies:**
```bash
pip install outlines
```

---

#### **Option B: Post-Processing + Validation (FALLBACK)**

**Approach:** Fuzzy parsing with retry logic
- Extract JSON using multiple strategies
- Validate with Pydantic
- Retry with clarifying prompts if failed
- Repair malformed JSON

**Advantages:**
- Simpler setup
- More flexible
- Works with streaming responses
- Good fallback option

**Implementation:**
```python
from json_repair import repair_json
from pydantic import BaseModel
import re

def extract_json(text):
    # Strategy 1: Find JSON block
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except:
            # Strategy 2: Repair JSON
            return repair_json(match.group())
    # Strategy 3: Retry with simpler prompt
    return retry_with_simpler_prompt()
```

**Dependencies:**
```bash
pip install json-repair jsonschema pydantic
```

---

### **Recommendation**
Start with **Option A (Outlines)** for maximum reliability. Keep Option B as fallback for edge cases.

---

## Component Breakdown

### 1. Prompt Design (`prompts/clinical_trial_classifier.yaml`)

**Purpose:** Define clear, structured prompts for classification and extraction

**Structure:**
```yaml
system_prompt: |
  You are a medical research expert specializing in clinical trial identification.
  Analyze PubMed abstracts and extract structured information.

task_description: |
  Determine if the abstract describes a clinical trial and extract key details.

output_schema:
  is_clinical_trial: boolean
  confidence: float (0.0-1.0)
  trial_phase: string (Phase I/II/III/IV or null)
  study_type: string (RCT, observational, case-control, etc.)
  intervention_type: string (drug, device, behavioral, etc.)
  primary_outcome: string
  sample_size: integer or null

few_shot_examples:
  - abstract: "A randomized, double-blind, placebo-controlled trial..."
    output:
      is_clinical_trial: true
      confidence: 0.95
      trial_phase: "Phase III"

instructions: |
  1. Read the abstract carefully
  2. Identify clinical trial markers (randomization, control groups, interventions)
  3. Extract all available fields
  4. Respond ONLY with valid JSON
  5. Use null for missing information
```

**Extensibility:**
- Easy to add new extraction fields
- Version control for prompt iterations
- A/B testing different prompts

---

### 2. CSV Parser (`src/csv_handler.py`)

**Purpose:** Handle PubMed CSV reading, writing, and batch processing

**Key Features:**
```python
class PubMedCSVHandler:
    def __init__(self, csv_path):
        # Auto-detect abstract column name
        # Support common variants: Abstract, abstract, AB, abstractText

    def load_data(self, batch_size=100):
        # Yield batches for memory efficiency
        # Track progress

    def detect_abstract_column(self):
        # Find column containing abstracts
        # Handle missing/malformed data

    def save_results(self, output_path, results):
        # Merge original data with classifications
        # Add new columns for extracted fields
        # Incremental saves (resume capability)

    def validate_csv(self):
        # Check file exists
        # Verify required columns
        # Report statistics
```

**Error Handling:**
- Missing abstract column
- Empty abstracts
- Encoding issues
- Large file support (chunking)

---

### 3. Ollama Interface (`src/ollama_client.py`)

**Purpose:** Manage communication with local Ollama models

**Key Features:**
```python
class OllamaClient:
    def __init__(self, model_name="llama3", base_url="http://localhost:11434"):
        # Connection management
        # Model validation

    def generate(self, prompt, schema=None):
        # Send prompt to Ollama
        # Apply JSON schema constraints if using Outlines
        # Stream or batch responses

    def check_connection(self):
        # Verify Ollama is running
        # List available models

    def format_prompt(self, template, abstract):
        # Combine template with abstract
        # Apply proper formatting for model

    async def generate_async(self, prompts):
        # Parallel processing for batches
        # Rate limiting
```

**Configuration:**
```yaml
ollama:
  model: "llama3"
  base_url: "http://localhost:11434"
  temperature: 0.1  # Low for consistency
  max_tokens: 500
  timeout: 30
```

---

### 4. Structured JSON Validator (`src/json_validator.py`)

**Purpose:** Ensure reliable JSON extraction from small model outputs

**Architecture:**
```python
class StructuredOutputValidator:
    def __init__(self, schema, use_outlines=True):
        self.schema = schema
        self.pydantic_model = self._create_pydantic_model(schema)

    def validate_and_parse(self, response_text):
        """
        Multi-strategy parsing:
        1. Direct JSON parse (if model outputs clean JSON)
        2. Regex extraction + parse
        3. JSON repair
        4. Fallback to field extraction
        """

    def _strategy_1_direct(self, text):
        # Try direct json.loads()

    def _strategy_2_regex(self, text):
        # Extract JSON block with regex

    def _strategy_3_repair(self, text):
        # Use json-repair library

    def _strategy_4_field_extraction(self, text):
        # Extract fields individually with regex
        # Build JSON manually

    def validate_with_pydantic(self, data):
        # Ensure all required fields present
        # Type checking
        # Value constraints
```

**With Outlines Integration:**
```python
from outlines import models, generate

class OutlinesValidator:
    def __init__(self, model_name, schema):
        self.model = models.ollama(model_name)
        self.generator = generate.json(self.model, schema)

    def generate_structured(self, prompt):
        # Always returns valid JSON matching schema
        return self.generator(prompt)
```

**Retry Logic:**
```python
def parse_with_retry(self, response, max_retries=3):
    for attempt in range(max_retries):
        try:
            return self.validate_and_parse(response)
        except ValidationError as e:
            # Log error
            # Try next strategy
            if attempt == max_retries - 1:
                return self._create_error_response(e)
```

---

### 5. Data Models (`src/models.py`)

**Purpose:** Define Pydantic models for type safety and validation

```python
from pydantic import BaseModel, Field, validator
from typing import Optional

class ClinicalTrialClassification(BaseModel):
    """Output schema for clinical trial classification"""

    # Core classification
    is_clinical_trial: bool = Field(
        description="Whether the article describes a clinical trial"
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Confidence score (0.0-1.0)"
    )

    # Trial details
    trial_phase: Optional[str] = Field(
        None,
        description="Trial phase: Phase I, II, III, IV, or null"
    )
    study_type: Optional[str] = Field(
        None,
        description="Study type: RCT, observational, case-control, etc."
    )
    intervention_type: Optional[str] = Field(
        None,
        description="Type of intervention: drug, device, behavioral, etc."
    )

    # Study characteristics
    sample_size: Optional[int] = Field(
        None, ge=0,
        description="Number of participants"
    )
    primary_outcome: Optional[str] = Field(
        None,
        description="Primary outcome measure"
    )

    # Metadata
    extraction_method: str = Field(
        default="llm",
        description="How data was extracted"
    )
    model_used: Optional[str] = None

    @validator('trial_phase')
    def validate_phase(cls, v):
        if v is None:
            return v
        valid_phases = ["Phase I", "Phase II", "Phase III", "Phase IV",
                       "Phase I/II", "Phase II/III"]
        if v not in valid_phases:
            return None
        return v

class ProcessingResult(BaseModel):
    """Result of processing a single abstract"""

    pubmed_id: Optional[str] = None
    abstract: str
    classification: Optional[ClinicalTrialClassification] = None
    error: Optional[str] = None
    processing_time: float
    timestamp: str
```

---

### 6. Main Orchestrator (`classify_clinical_trials.py`)

**Purpose:** Coordinate all components and run the pipeline

```python
#!/usr/bin/env python3
"""
PubMed Clinical Trial Classifier

Classifies PubMed abstracts as clinical trials and extracts structured data
using local Ollama models with robust JSON parsing.
"""

import argparse
from pathlib import Path
from src.csv_handler import PubMedCSVHandler
from src.ollama_client import OllamaClient
from src.json_validator import StructuredOutputValidator
from src.models import ClinicalTrialClassification
import yaml
from tqdm import tqdm
import logging

def main():
    # Parse arguments
    parser = argparse.ArgumentParser(description="Classify clinical trials")
    parser.add_argument("--input", required=True, help="Input CSV file")
    parser.add_argument("--output", required=True, help="Output CSV file")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--model", default="llama3")
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Initialize components
    csv_handler = PubMedCSVHandler(args.input)
    ollama_client = OllamaClient(model_name=args.model)
    validator = StructuredOutputValidator(
        schema=ClinicalTrialClassification.schema(),
        use_outlines=config.get('use_outlines', True)
    )

    # Load prompt template
    prompt_template = load_prompt_template(config['prompt_file'])

    # Process abstracts
    results = []
    for batch in tqdm(csv_handler.load_batches(args.batch_size)):
        for row in batch:
            abstract = row[csv_handler.abstract_column]

            # Generate classification
            prompt = format_prompt(prompt_template, abstract)
            response = ollama_client.generate(prompt)

            # Parse and validate
            classification = validator.validate_and_parse(response)

            # Store result
            result = create_result(row, classification)
            results.append(result)

        # Save incrementally
        csv_handler.save_results(args.output, results)

    print(f"Processing complete. Results saved to {args.output}")

if __name__ == "__main__":
    main()
```

---

## Implementation Roadmap

### Phase 1: Setup & Infrastructure
**Goal:** Establish project structure and dependencies

1. Create directory structure
2. Set up virtual environment
3. Install dependencies
4. Create configuration files
5. Set up logging

**Deliverables:**
- [ ] Project structure created
- [ ] `requirements.txt` with all dependencies
- [ ] `config.yaml` template
- [ ] Basic logging setup

---

### Phase 2: Core Components
**Goal:** Build fundamental building blocks

1. Define Pydantic models (`models.py`)
2. Implement JSON validator with Outlines (`json_validator.py`)
3. Build Ollama client wrapper (`ollama_client.py`)
4. Create CSV handler (`csv_handler.py`)

**Deliverables:**
- [ ] Pydantic models defined
- [ ] JSON validator with multiple strategies
- [ ] Ollama client with error handling
- [ ] CSV handler with auto-detection

---

### Phase 3: Prompt Engineering
**Goal:** Design effective prompts for classification

1. Create initial prompt template
2. Test with sample abstracts
3. Iterate on prompt design
4. Add few-shot examples
5. Validate output quality

**Deliverables:**
- [ ] Prompt template file
- [ ] Few-shot examples
- [ ] Prompt versioning system

---

### Phase 4: Integration
**Goal:** Connect all components

1. Build main orchestrator script
2. Implement batch processing
3. Add progress tracking
4. Implement resume capability
5. Error handling and logging

**Deliverables:**
- [ ] Working end-to-end pipeline
- [ ] Batch processing
- [ ] Progress saving/resuming
- [ ] Comprehensive error handling

---

### Phase 5: Testing & Validation
**Goal:** Ensure reliability and accuracy

1. Test with sample data
2. Validate JSON parsing with various models
3. Benchmark processing speed
4. Test error recovery
5. Validate classification accuracy

**Deliverables:**
- [ ] Test suite
- [ ] Sample data results
- [ ] Performance benchmarks
- [ ] Accuracy metrics

---

### Phase 6: Enhancement & Documentation
**Goal:** Polish and document

1. Add configuration options
2. Create usage documentation
3. Add example notebooks
4. Performance optimization
5. Add monitoring/metrics

**Deliverables:**
- [ ] User documentation
- [ ] Example usage
- [ ] README with setup instructions
- [ ] Performance optimizations

---

## Dependencies

### Core Dependencies
```txt
# Data handling
pandas>=2.0.0
numpy>=1.24.0

# Validation
pydantic>=2.0.0
jsonschema>=4.17.0

# Ollama interaction
ollama>=0.1.0
requests>=2.31.0

# Structured output (Option A - Recommended)
outlines>=0.0.20

# JSON repair (Option B - Fallback)
json-repair>=0.7.0

# Configuration
pyyaml>=6.0
python-dotenv>=1.0.0

# Progress tracking
tqdm>=4.65.0
rich>=13.0.0

# Logging
loguru>=0.7.0

# Testing
pytest>=7.4.0
pytest-asyncio>=0.21.0
```

### Installation
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Verify Ollama is running
curl http://localhost:11434/api/tags
```

---

## File Structure

```
pubmed_clinical_trial_classifier/
│
├── classify_clinical_trials.py      # Main entry point
├── config.yaml                       # Configuration
├── requirements.txt                  # Python dependencies
├── README.md                         # Documentation
│
├── prompts/
│   ├── clinical_trial_classifier.yaml    # Main prompt template
│   └── versions/                         # Prompt version history
│       ├── v1_basic.yaml
│       └── v2_enhanced.yaml
│
├── src/
│   ├── __init__.py
│   ├── csv_handler.py               # CSV operations
│   ├── ollama_client.py             # Ollama interface
│   ├── json_validator.py            # Structured output handler
│   ├── models.py                    # Pydantic models
│   └── utils.py                     # Utility functions
│
├── tests/
│   ├── __init__.py
│   ├── test_csv_handler.py
│   ├── test_ollama_client.py
│   ├── test_json_validator.py
│   └── sample_data/
│       └── sample_abstracts.csv
│
├── output/
│   ├── results/                     # Classification results
│   ├── logs/                        # Log files
│   └── checkpoints/                 # Resume points
│
├── notebooks/
│   ├── 01_explore_data.ipynb        # Data exploration
│   ├── 02_test_prompts.ipynb        # Prompt testing
│   └── 03_analyze_results.ipynb     # Results analysis
│
└── docs/
    ├── setup.md                     # Setup instructions
    ├── usage.md                     # Usage guide
    └── troubleshooting.md           # Common issues
```

---

## Configuration Example

**config.yaml**
```yaml
# Ollama settings
ollama:
  model: "llama3"
  base_url: "http://localhost:11434"
  temperature: 0.1
  max_tokens: 500
  timeout: 30

# Processing settings
processing:
  batch_size: 10
  max_retries: 3
  save_frequency: 100  # Save every N records
  use_outlines: true   # Use constrained generation

# Paths
paths:
  prompt_template: "prompts/clinical_trial_classifier.yaml"
  output_dir: "output/results"
  log_dir: "output/logs"
  checkpoint_dir: "output/checkpoints"

# CSV settings
csv:
  abstract_column_names:  # Try these column names in order
    - "Abstract"
    - "abstract"
    - "AB"
    - "abstractText"
    - "ArticleAbstract"

# Logging
logging:
  level: "INFO"
  format: "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
  save_to_file: true

# Output schema (fields to extract)
schema:
  required_fields:
    - is_clinical_trial
    - confidence
  optional_fields:
    - trial_phase
    - study_type
    - intervention_type
    - sample_size
    - primary_outcome
```

---

## Next Steps

### Immediate Actions
1. **Verify environment:**
   - Check if `data/pubmed_data_2000.csv` exists
   - Confirm Ollama is installed and running
   - Verify which model is available

2. **Choose structured output approach:**
   - Test Outlines library with your Ollama setup
   - Fallback to post-processing if needed

3. **Define extraction schema:**
   - Finalize list of fields to extract
   - Prioritize fields by importance

4. **Start implementation:**
   - Begin with core components (Phase 2)
   - Test with sample data
   - Iterate on prompt design

### Questions to Resolve
1. What Ollama model are you using? (llama3, mistral, gemma, etc.)
2. What additional fields do you want to extract beyond clinical trial classification?
3. Do you have the CSV file ready, or should we create sample data for testing?
4. What is your priority: speed vs. accuracy?

---

## Resources

### Structured Output Libraries
- **Outlines:** https://github.com/outlines-dev/outlines
- **Guidance:** https://github.com/guidance-ai/guidance
- **JSONFormer:** https://github.com/1rgs/jsonformer
- **LangChain Output Parsers:** https://python.langchain.com/docs/modules/model_io/output_parsers/

### Ollama Documentation
- **Python Client:** https://github.com/ollama/ollama-python
- **API Reference:** https://github.com/ollama/ollama/blob/main/docs/api.md
- **Model Library:** https://ollama.ai/library

### Additional Tools
- **Pydantic:** https://docs.pydantic.dev/
- **json-repair:** https://github.com/mangiucugna/json_repair

---

## Conclusion

This plan provides a comprehensive, modular approach to building a robust clinical trial classifier that works with small open-source models. The key innovation is using constrained generation (Outlines) to guarantee valid JSON output, eliminating the main weakness of smaller models.

The system is designed to be:
- ✅ **Extensible:** Easy to add new extraction fields
- ✅ **Reliable:** Multiple fallback strategies for JSON parsing
- ✅ **Efficient:** Batch processing with progress tracking
- ✅ **Maintainable:** Modular components, clear separation of concerns
- ✅ **Testable:** Comprehensive error handling and logging

Ready to proceed with implementation once you confirm the approach and answer the outstanding questions.
