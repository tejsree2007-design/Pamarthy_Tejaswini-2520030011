# Week-13 GenAI Lab: Embeddings and Information Retrieval

## Aim
To implement and compare TF-IDF, BM25, and Sentence-Transformers for information retrieval on course-material queries and evaluate their search effectiveness.

## What this project does
1. Loads a small sample course-material collection from `data/course_materials.json`.
2. Runs the same six queries through TF-IDF, BM25, and Sentence-Transformers.
3. Ranks the documents for each query.
4. Evaluates the rankings using Precision@3, Recall@3, and Mean Reciprocal Rank (MRR).
5. Saves detailed rankings and metric summaries as CSV files in `outputs/`.

## Requirements
- Python 3.10 or newer (Python 3.14 may work depending on compatible PyTorch wheels available for your computer).
- Internet access for the first installation and first model download.
- No paid API key is required.

## Setup in PyCharm on Windows

1. Extract the ZIP file.
2. In PyCharm, choose **Open** and select the extracted `Week-13` folder.
3. Open **Terminal** at the bottom of PyCharm.
4. Create a virtual environment (if PyCharm has not already created one):

   ```powershell
   py -m venv .venv
   ```

5. Activate it:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation, run this once in that terminal:

   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
   ```

   Then activate again.

6. Install libraries:

   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

7. Open `main.py` and click the green Run button, or run:

   ```powershell
   python main.py
   ```

## First run note
Sentence-Transformers downloads the pretrained `all-MiniLM-L6-v2` model the first time it runs. This can take a while. Keep the internet connection active until the download finishes. The model is then cached locally for later runs.

## Project files
- `main.py` - complete experiment source code.
- `requirements.txt` - Python dependencies.
- `data/course_materials.json` - sample course notes and queries with expected relevant document IDs.
- `outputs/` - generated CSV results (created/updated after a successful run).
- `LAB_DOCUMENTATION.md` - notebook-ready aim, procedure, screenshots, and result guidance.

## Using your own course material
The included JSON file is a sample dataset so the experiment runs immediately. You can later replace or extend its `documents` and `queries` entries with your own course notes. Keep each document's `id`, `title`, and `content`, and each query's `id`, `query`, and `relevant_doc_ids`.

## Metrics
- Precision@3: fraction of the top three retrieved documents that are relevant.
- Recall@3: fraction of all labelled relevant documents found in the top three.
- MRR: reciprocal rank of the first relevant result, averaged over queries.

The relevance labels in the sample dataset are manually provided for this teaching experiment. Results depend on the dataset, labels, model, and software versions. Do not assume one method must always win.
