# AI Engineer Essentials Bootcamp MiniProject

## Overview
This project demonstrates the implementation of a modular AI-powered system utilizing multiple Large Language Model (LLM) providers, including OpenAI, Google GenAI, and Groq. The codebase is designed to handle structured data extraction, consistency testing, and intelligent task routing within an automated pipeline.

## Project Structure
The repository follows a modular architecture to separate concerns between interactive execution, reusable logic, and data management:

- **`notebooks/`**: Main execution environment containing step-by-step implementations for Parts 0 through 5.
- **`utils/`**: Core Python modules for LLM client management, configuration loading, and token tracking.
- **`config/`**: Centralized settings stored in YAML format for model parameters and system behavior.
- **`data/`**: Source input files, including news feeds and synthesized financial data.
- **`output/`**: Destination for all generated artifacts such as CSV logs and Excel reports.

## Assignment Parts
1. **Part 0: Verification**: Connectivity and environment sanity checks for all LLM providers.
2. **Part 1: Contract Analysis**: Use of few-shot prompting to extract metadata (District, Effective Date, Termination Notice) from legal documents.
3. **Part 2: Stability Experiment**: Testing model output consistency over temperature difference as iterations and logging results to `stability_experiment_results.csv`.
4. **Part 3: Logical Communication**: Implementation of a dynamic router (`router.py`) to direct traffic between Logic and Communication models.
5. **Part 4: The Budget Keeper**: Synthesis of financial data and generation of a formatted `flood_report.xlsx`.
6. **Part 5: News Feed Extraction**: Classification of raw messages and structured export to `classified_messages.xlsx`.

## Installation & Setup

### Prerequisites
- **Python 3.11+**
- **uv**: This project utilizes `uv` for lightning-fast dependency management.

### Environment Variables
To run this project, create a `.env` file in the root directory. You can use `.env.example` as a template:

## How to Run

1. Activate the virtual environment:
   - Linux/macOS: `source .venv/bin/activate`
   - Windows: `.venv\Scripts\activate`

2. Launch Jupyter or use the VS Code Jupyter extension.

3. Execute the notebooks in the `notebooks/` directory sequentially from **Part 0** to **Part 5**.

## Key Technical Implementation

- **Routing Logic**: Implemented in `utils/router.py`, dynamically selects appropriate model type based on task intent.

- **Client Abstraction**: `utils/llm_client.py` provides unified interface for multiple LLM providers, keeping code provider-agnostic.

- **Data Reporting**: Uses pandas to generate formatted Excel reports from LLM-extracted data.
