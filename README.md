# AI Study Assistant

A beginner-friendly but portfolio-ready Streamlit project that helps students study from uploaded notes and documents. The app now supports two study modes:

- `Local Mode`
- `AI-Powered Mode`

Local Mode always works as the fallback, while AI-Powered Mode can optionally use an API key for stronger output quality.

## Project Purpose

This project is designed to show how to build a realistic educational AI-style application without jumping straight into a full RAG stack on day one. It focuses on:

- clean document ingestion for `.txt` and `.pdf`
- safer local processing for long documents
- structured study outputs
- dual-mode architecture with local fallback and optional AI enhancement
- modular Python code that can grow into embeddings and retrieval later

## Current Features

- Upload `.txt` and `.pdf` study materials
- Clean and normalize extracted text
- Split long text into logical chunks
- Trim very large documents to keep the app responsive on a normal laptop
- Generate a structured study summary
- Generate short-answer quiz questions
- Generate multiple-choice quiz questions
- Generate revision flashcards
- Answer questions using only the uploaded document content
- Switch between Local Mode and AI-Powered Mode

## Study Modes

### Local Mode

Local Mode is the default and fully working fallback. It:

- cleans and chunks the document locally
- extracts local concepts and study facts
- generates summary, quiz questions, flashcards, and grounded answers without external APIs

### AI-Powered Mode

AI-Powered Mode is optional. It:

- reuses the same cleaned local preprocessing pipeline
- sends grounded prompts to an AI model for stronger summary, quiz, flashcard, and Q&A outputs
- keeps the same app interface and falls back to Local Mode when it is not configured

### Fallback Behavior

If AI-Powered Mode is selected but an API key is missing or the AI engine cannot be initialized, the app:

- shows a clear message in the UI
- automatically switches back to Local Mode
- keeps the app usable instead of failing

## Project Structure

```text
AI-Study-Assistant/
|-- app.py
|-- README.md
|-- requirements.txt
|-- uploads/
`-- src/
    |-- ai_engine.py
    |-- document_loader.py
    |-- flashcards.py
    |-- qa_helper.py
    |-- quiz_generator.py
    |-- summarizer.py
    |-- study_engine.py
    `-- utils.py
```

## Current Workflow

1. Upload a `.txt` or `.pdf` file in the Streamlit interface
2. Save the file locally in the `uploads/` folder
3. Extract and clean the document text
4. Trim overly long documents so the app stays responsive
5. Split the processed text into logical chunks
6. Build a shared analysis through the study-engine architecture
7. Use either Local Mode or AI-Powered Mode to generate summary, quiz questions, flashcards, and grounded answers

## How the Main Modules Work

- `document_loader.py`
  Loads files, extracts raw text, cleans it, trims large documents, and builds logical chunks.

- `study_engine.py`
  Defines the engine abstraction, the local study engine, and the mode-selection / fallback logic.

- `ai_engine.py`
  Defines the optional AI-backed engine that uses the same preprocessing pipeline but upgrades generation quality when an API key is available.

- `summarizer.py`
  Delegates summary generation to the active study engine.

- `quiz_generator.py`
  Delegates quiz generation to the active study engine.

- `flashcards.py`
  Delegates flashcard generation to the active study engine.

- `qa_helper.py`
  Delegates grounded Q&A to the active study engine.

- `utils.py`
  Contains stronger text-cleaning, chunking, and formatting helpers used by the engines.

## Installation

Open a terminal in the project folder:

```powershell
cd "C:\Users\sefu\Documents\New project 3\AI-Study-Assistant"
```

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate the virtual environment:

```powershell
.venv\Scripts\activate
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

## Optional AI Configuration

You can use the app in two ways:

1. `Local Mode`
   - No API key is needed

2. `AI-Powered Mode`
   - Paste an API key into the sidebar when the app is running
   - Or set an environment variable before starting the app:

```powershell
$env:OPENAI_API_KEY="your_api_key_here"
```

Optional model override:

```powershell
$env:OPENAI_MODEL="gpt-4.1-mini"
```

## Run the App

Start Streamlit:

```powershell
streamlit run app.py
```

Then open the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

Inside the app:

1. Choose `Local Mode` or `AI-Powered Mode` in the sidebar
2. If you choose AI-Powered Mode, provide an API key in the sidebar or through `OPENAI_API_KEY`
3. Upload a `.txt` or `.pdf` file
4. Review the generated study outputs

## How to Test Both Modes

### Test Local Mode

1. Start the app without setting an API key
2. Keep `Local Mode` selected
3. Upload a short `.txt` note file
4. Confirm summary, quiz, flashcards, and Q&A all work normally

### Test AI Fallback

1. Select `AI-Powered Mode`
2. Do not provide an API key
3. Confirm the app clearly says it is falling back to Local Mode
4. Confirm the app still works

### Test AI-Powered Mode

1. Set `OPENAI_API_KEY` or paste a key into the sidebar
2. Select `AI-Powered Mode`
3. Upload a study document
4. Confirm the app says AI-Powered Mode is active
5. Compare the summary, quiz, flashcards, and Q&A with Local Mode

## Current Limitations

- Local Mode still uses heuristic text processing, not a real language model
- PDF quality depends on whether the PDF contains selectable text
- The local engine is cleaner and more structured than before, but it still cannot truly paraphrase like an LLM
- AI-Powered Mode quality depends on model behavior, prompt quality, and API availability
- Q&A is grounded to the notes, but the local fallback is still a lightweight retrieval approach
- Very large files are intentionally trimmed for performance and simplicity

## Future Plan: Embeddings, Retrieval, and RAG

The current code is intentionally structured so a stronger retrieval system can be added later.

Planned next steps:

1. Add richer prompt templates and stronger output validation for AI mode
2. Replace basic local matching with embeddings
3. Store chunk embeddings for semantic retrieval
4. Retrieve the most relevant chunks for each question
5. Add a true RAG pipeline with retrieved evidence passed into AI prompts
6. Keep both local fallback and AI-enhanced modes in the same modular architecture

## Portfolio Angle

This project is a stronger portfolio piece now because it demonstrates:

- Streamlit app development
- modular Python project structure
- practical document processing
- local retrieval-style reasoning
- clean engine abstraction for multiple generation backends
- graceful fallback behavior in a real application
- a realistic path from local heuristics to AI-assisted and RAG-based architecture
