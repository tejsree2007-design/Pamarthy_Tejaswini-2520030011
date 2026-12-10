import time
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM


# ------------------------------------------------
# 1. Create FastAPI application
# ------------------------------------------------

app = FastAPI(
    title="Exp 10 - Three Transformer Families - DSA Tutor"
)

BASE_DIR = Path(__file__).resolve().parent
HTML_FILE = BASE_DIR / "static" / "index.html"


# ------------------------------------------------
# 2. Load all three models once
# ------------------------------------------------

print("Loading models ...")

bert = pipeline(
    "fill-mask",
    model="bert-base-uncased"
)

gpt2 = pipeline(
    "text-generation",
    model="distilgpt2"
)

flan_tok = AutoTokenizer.from_pretrained(
    "google/flan-t5-small"
)

flan_model = AutoModelForSeq2SeqLM.from_pretrained(
    "google/flan-t5-small"
)

print("Models ready.")


# ------------------------------------------------
# 3. Golden Question Set
# ------------------------------------------------

GOLDEN = [
    {
        "question": "Which data structure uses LIFO order?",
        "expected": "stack",
        "cloze": "The data structure that uses LIFO order is a [MASK].",
        "stem": "The data structure that uses LIFO order is a"
    },
    {
        "question": "Which data structure uses FIFO order?",
        "expected": "queue",
        "cloze": "The data structure that uses FIFO order is a [MASK].",
        "stem": "The data structure that uses FIFO order is a"
    },
    {
        "question": "Which search halves a sorted array at every step?",
        "expected": "binary",
        "cloze": "The search that halves a sorted array at every step is [MASK] search.",
        "stem": "The search that halves a sorted array at every step is called"
    },
    {
        "question": "Which graph traversal uses a queue?",
        "expected": "breadth",
        "cloze": "The graph traversal that uses a queue is [MASK]-first search.",
        "stem": "The graph traversal that uses a queue is called"
    },
    {
        "question": "A function that calls itself is called what?",
        "expected": "recursive",
        "cloze": "A function that calls itself is called a [MASK] function.",
        "stem": "A function that calls itself is called a"
    }
]


# ------------------------------------------------
# 4. Measure execution time
# ------------------------------------------------

def timed(fn, *args):
    start_time = time.time()

    output = fn(*args)

    elapsed_time = round(
        (time.time() - start_time) * 1000
    )

    return output, elapsed_time


# ------------------------------------------------
# 5. BERT prediction
# ------------------------------------------------

def run_bert(cloze):
    output = bert(cloze, top_k=3)

    return [
        {
            "token": item["token_str"].strip(),
            "p": round(item["score"], 3)
        }
        for item in output
    ]


# ------------------------------------------------
# 6. DistilGPT-2 text generation
# ------------------------------------------------

def run_gpt2(stem, max_new_tokens=25):

    output = gpt2(
        stem,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=gpt2.tokenizer.eos_token_id
    )[0]["generated_text"]

    return output[len(stem):].strip()


# ------------------------------------------------
# 7. Flan-T5 text generation
# ------------------------------------------------

def run_flan(prompt, max_new_tokens=40):

    inputs = flan_tok(
        prompt,
        return_tensors="pt"
    )

    output = flan_model.generate(
        **inputs,
        max_new_tokens=max_new_tokens
    )

    return flan_tok.decode(
        output[0],
        skip_special_tokens=True
    )


# ------------------------------------------------
# 8. Input validation
# ------------------------------------------------

class CompareIn(BaseModel):

    bert_text: str

    text: str

    context: Optional[str] = None


# ------------------------------------------------
# 9. Home webpage
# ------------------------------------------------

@app.get("/")
def home():

    return FileResponse(str(HTML_FILE))


# ------------------------------------------------
# 10. Compare all three models
# ------------------------------------------------

@app.post("/compare")
def compare(body: CompareIn):

    context = (body.context or "").strip()

    text = body.text.strip()

    bert_input = f"{context} {body.bert_text}".strip()

    if text.endswith("?"):

        gpt2_input = (
            f"{context} Question: {text}\nAnswer:"
        ).strip()

        flan_input = (
            f"Context: {context}\nQuestion: {text}"
            if context else text
        )

    else:

        gpt2_input = f"{context} {text}".strip()

        flan_input = (
            f"Context: {context}\n{text}"
            if context else text
        )

    # Store all model inputs
    result = {
        "inputs": {
            "bert": bert_input,
            "gpt2": gpt2_input,
            "flan": flan_input
        }
    }

    # BERT prediction
    if "[MASK]" in bert_input:

        bert_output, bert_time = timed(
            run_bert,
            bert_input
        )

    else:

        bert_output = [
            {
                "token": "Add [MASK] to the BERT sentence",
                "p": 0
            }
        ]

        bert_time = 0

    result["bert"] = bert_output
    result["bert_ms"] = bert_time

    # DistilGPT-2 prediction
    gpt2_output, gpt2_time = timed(
        run_gpt2,
        gpt2_input
    )

    result["gpt2"] = gpt2_output
    result["gpt2_ms"] = gpt2_time

    # Flan-T5 prediction
    flan_output, flan_time = timed(
        run_flan,
        flan_input
    )

    result["flan"] = flan_output
    result["flan_ms"] = flan_time

    # IMPORTANT: Return the complete JSON result
    return result


# ------------------------------------------------
# 11. Golden Question Evaluation
# ------------------------------------------------

@app.get("/golden")
def golden():

    rows = []

    score = {
        "bert": 0,
        "gpt2": 0,
        "flan": 0
    }

    for question in GOLDEN:

        # BERT
        bert_answer = run_bert(
            question["cloze"]
        )[0]["token"]

        # DistilGPT-2
        gpt2_answer = run_gpt2(
            question["stem"],
            12
        )

        gpt2_first = (
            gpt2_answer.split()[0].strip(".,")
            if gpt2_answer else ""
        )

        # Flan-T5
        flan_answer = run_flan(
            f"Answer the question in one word: {question['question']}",
            10
        ).split()

        flan_first = (
            flan_answer[0].strip(".,")
            if flan_answer else ""
        )

        expected = question["expected"]

        # Check answers
        hits = {
            "bert": bert_answer.lower().startswith(expected),
            "gpt2": gpt2_first.lower().startswith(expected),
            "flan": flan_first.lower().startswith(expected)
        }

        # Update scores
        for model_name in score:

            if hits[model_name]:
                score[model_name] += 1

        # Store results
        rows.append({
            "question": question["question"],
            "expected": expected,
            "bert": bert_answer,
            "gpt2": gpt2_first,
            "flan": flan_first,
            "hits": hits
        })

    # Return Golden Evaluation results
    return {
        "rows": rows,
        "score": score,
        "total": len(GOLDEN)
    }


# ------------------------------------------------
# 12. Run FastAPI server
# ------------------------------------------------

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )
