# Assignment 3B: Implementing a transformer in PyTorch

Self-attention implemented in PyTorch and built up into a transformer, used for
sentiment classification on IMDb and for autoregressive text generation.

## Contents

| File | Description |
|---|---|
| `assignment_3.ipynb` | The code for all questions, with outputs |
| `plots/` | The figures used in the report |

## Overview

- **Part 1 (question 1):** padding batches of IMDb reviews and converting them to tensors.
- **Part 2 (questions 2 and 3):** baseline model (embedding, global pooling, linear layer)
  with three different global pools.
- **Part 3 (questions 4 to 9):** simple and full self-attention, position embeddings, and a
  transformer block, compared on IMDb, IMDb-synth and XOR.
- **Part 4 (questions 10 to 14):** an autoregressive transformer: batching, training,
  loss estimation and sampling.

## Running the code

Install `wget` (`pip install wget`) and add the course's dataset script
(https://gist.github.com/pbloem/1e7750850d3e1095e3ccfb3e98e3db77) next to the notebook.
Then run the notebook cells from top to bottom. The datasets are downloaded on the first
run and are not included in this repository.
