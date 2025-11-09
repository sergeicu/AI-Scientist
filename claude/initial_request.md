# Initial User Request

**Date:** 2025-11-09

## Task Description

I need you to look at data/pubmed_data_2000.csv - i need to parse the abstract column (or similar name) and then for each article quantify whether it is a clinical trial or not. Build a python script that would do that. Imagine that i have a local model running via ollama (that i can query) about each abstract. Build a prompt file that my python script would use to run each abstract text through. We will work on the prompt together with you - aside from classifying articles into clinical trial or not we will be extracting a whole host of other data.

In addition to this note that i will not be using anthropic or other model in my ollama - so i will struggle with strict json parsing - smaller open source models aren't so good at it - therefore i need to install other tools that will help me do that - for this i did some initial research here:

- https://towardsdatascience.com/using-googles-langextract-and-gemma-for-structured-data-extraction/
- https://www.linkedin.com/pulse/structured-output-small-language-models-sergei-savvov-kldvf/

Evaluate both approaches and we will try one of these.

Please make a plan for all the components separately:
- Prompt design
- CSV parsing file
- Structured JSON verifier (using tool above)
- Ollama instantiator
