AI Attribution Policy

## Disclosure
I used AI tools (specifically ChatGPT) to guide me for the development of this project. The AI was used for code generation, debugging support, and documentation formatting.

## Prompt Links
The full log of prompts used for code generation and debugging of assignment 2 is given below:

## assignment 2
https://chatgpt.com/share/6968f170-b544-800e-a2fc-7ffe98b1b3f6

## Verification Methods
I ensured the reliability of the AI-generated code through the following independent checks:
1.  **Code Review**: I manually inspected the `src/model.py` file to confirm that the Cholesky decomposition logic was correctly implemented to enforce physical constraints (Hermitian and PSD properties).
2.  **Performance Testing**: I ran the `evaluate.py` script on a separate test set of 1,000 samples. The resulting Mean Fidelity of 0.9708 confirmed that the model generalizes well beyond the training data.
3.  **Data Consistency**: I added assertions in the data generation loop to verify that every synthetic quantum state produced by the Ginibre ensemble had a trace of 1.0 and non-negative eigenvalues.