# Coding standards

Proposed team baseline, to be adopted at kickoff. Keep the project simple and modular; use Python 3.11 for shared development, Python 3.10+ as the declared compatibility range.

## Naming and style
- Files, functions and variables: snake_case; classes: PascalCase; module constants: UPPER_CASE.
- Use English identifiers and short English docstrings for public interfaces; team discussions may be Arabic.
- Use type hints for public functions and shared contracts. NumPy array comments/docstrings specify shape, dtype, range, coordinate space and ownership.
- Use four spaces, UTF-8, LF, Ruff formatting, explicit imports; no wildcard imports or mutable global state.
- One responsibility per function/module. Prefer meaningful names over abbreviations, except documented CV names (H_f2g, fps, roi).
- Parameters such as confidence, kernel size, scale and timing intervals belong in shared configuration rather than unexplained constants. Record tuned values with experiment evidence.

## Dependency boundaries
- video, grid, recognition, search, tracking and ar contain independent algorithms. They may import approved shared contracts/configuration, not the GUI, CLI or controller.
- pipeline orchestrates the units; CLI owns argument parsing and display lifecycle. No circular imports or hidden cross-module mutation.
- Recognition never reads the word list to overwrite raw letters. Search consumes readings, not camera state. Rendering consumes geometry/results and does not rerun detection or recognition.
- No machine learning, OCR engines or ready-made grid solvers. No additional runtime packages without team agreement.

## Errors and performance
Use logging for diagnosis, meaningful exceptions for invalid configuration, and explicit invalid/None results for expected CV failures. Never use broad silent except blocks. Release camera and windows on exit. Avoid copying full frames unnecessarily; document when a function mutates inputs. Use deterministic seeds for synthetic tests. Benchmark before optimizing. Do not log every frame at INFO by default; record metrics separately.

## Review checklist
Run Ruff and tests, explain design choices, preserve public contracts and reference data, handle edge cases, and attach real evidence. See definition_of_done.md.
