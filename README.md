# Task: Update All Project README Files

You are working on the Arabic Intent AI project.

Your task is to review and update ALL existing README.md files so they accurately document the latest implementation and project structure.

## 1. Inspect Before Editing

- Inspect the complete project structure.
- Find every existing README.md file in the root, backend, frontend, and other relevant directories.
- Read the actual source code, configuration files, dependencies, API routes, model artifacts, and frontend implementation.
- Use the latest available implementation as the source of truth.
- Do not assume features exist just because they were planned.

## 2. Root README.md.

Create a professional project overview containing:

- Project title and description.
- Main objectives and supported functionality.
- System architecture.
- Technologies and frameworks.
- Project directory structure.
- Model artifacts and their roles.
- Installation and setup instructions.
- Environment configuration.
- How to run the backend and frontend.
- API overview.
- Available prediction methods.
- Example usage and sample prediction response.
- Current implementation status and known limitations.

## 3. Backend README.md

Document the actual backend implementation:

- Python version and dependencies.
- Virtual environment setup.
- Environment variables.
- Local model loading and initialization.
- Model artifact filenames and configuration.
- Prediction endpoints and request/response schemas.
- Validation and error handling.
- Database and prediction history.
- API documentation URL.
- Running the backend.
- Running tests.

Document the local model accurately:
- `intent_model.pt`
- `intent_classifier.py`
- `nlp_utils.py`
- `intent_mapping_provisional.json`
- `few_shot_examples_v3.json`

Inspect the actual implementation to confirm which files are required at runtime.

Important: `intent_model.pt` is a Scikit-learn/Joblib artifact, not a PyTorch neural-network checkpoint. Do not describe it as a PyTorch model.

## 4. Frontend README.md

Document:

- Framework and dependencies.
- Installation instructions.
- Environment variables and API base URL.
- Development and production commands.
- Arabic RTL and English LTR support, if confirmed in the code.
- Language switching and theme functionality, if implemented.
- Prediction interface and supported methods.
- Result display: predicted intent, confidence, top predictions, explanation, and retrieved examples.
- Backend integration.
- Error and loading states.

## 5. Important Technical Accuracy

The current local prediction integration uses a traditional Scikit-learn classifier with 14 intent categories.

Do NOT describe this classifier as Qwen, an LLM, or a Transformer.

If the project also contains Zero-shot or Few-shot LLM functionality, document it separately only after verifying the actual implementation and configuration.

Use the exact Arabic and English intent labels from the actual mapping used by the running backend. Do not substitute an older or provisional mapping without verifying it.

## 6. Verification

- Verify every command against the actual package/configuration files.
- Verify endpoint paths against the actual FastAPI routes.
- Verify filenames and directory paths.
- Do not invent screenshots, URLs, test results, performance metrics, or completed features.
- Distinguish implemented, tested, and planned features.

The latest available execution evidence indicates:
- Backend tests: 53 passed.
- Local model loading and a sample prediction succeeded.
- Frontend typecheck and production build succeeded.
- Backend started successfully on port 8000.
- Full browser-based end-to-end verification must only be marked complete if you actually verify it.

## 7. Documentation Quality

- Write professional, clear English.
- Use Markdown headings, tables, code blocks, and useful links.
- Add a clear Quick Start section.
- Keep the documentation consistent across all README files.
- Avoid unnecessary repetition.
- Do not include private paths from the developer's machine.
- Do not expose secrets, API keys, tokens, or personal information.

## 8. Restrictions

- Documentation changes only.
- Do not modify Python, TypeScript, JavaScript, configuration, model, or dataset files.
- Do not retrain or replace the model.
- Do not rename or delete any files.
- Preserve useful existing documentation and update outdated sections instead of blindly replacing everything.

At the end, provide a report listing:
1. Every README file updated.
2. Main changes made in each file.
3. Any missing information that prevented accurate documentation.
4. Any inconsistencies discovered between the README files and the actual implementation.

Do not claim the task is complete until all relevant README files have been reviewed and updated.
