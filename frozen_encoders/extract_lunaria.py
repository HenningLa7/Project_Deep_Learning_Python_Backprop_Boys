"""Lunaria features: one upload per sentence, four kinds of answer features.

Step 1 of a frozen-encoder run with Lunaria (step 2 is probe.py, unchanged).

Lunaria (Magnolia Psychometrics, pilot version v0) is the successor of SurveyBot3000. It runs only on Magnolia's
server (hosted API). Its /embeddings route returns, per text, the vectors behind its predictions:
    vector      11,625 numbers; the predicted correlation of two items is the dot product of their vectors
    construct   2,560 numbers; the dot product of two construct vectors is the items' "construct alignment"
    named       1,556 numbers, the model's named features (GET /lunaria/v0/features describes them)
(/embeddings is marked experimental by Magnolia and needs a key with the scope "vectors".)

What this script does:
- Each answer to q3-q6 is split into sentences, as in extract_sentence_encoder.py (_sent version). Lunaria refuses
  texts over 500 characters (max_chars), so a longer "sentence" (Whisper sometimes writes a long stretch of speech
  as one) is cut into pieces of whole words; the pieces then count as sentences.
- Every distinct sentence is sent once to /embeddings. The 240 reference items (IPIP-HEXACO, Ashton, Lee &
  Goldberg, 2007, public domain, hexaco_ipip_items.csv, in the first person) are sent once too.
- From the vectors, per sentence, then averaged over the sentences of each answer (every sentence counts the same):
    lunaria_items      240: predicted correlation with each reference item (dot product of the item vectors)
    lunaria_facets     24: predicted correlation with each facet's sum score (reverse-keyed items flipped),
                       computed from the item correlations (formula in facet_scores)
    lunaria_construct  2,560: the construct vector
    lunaria_named      1,556: the named-feature vector
  The 11,625-number item vector itself is not saved: per answer it would be too large for probe.py's ridge.
  Saved as data/embeddings/lunaria_<kind>.npz (git-ignored, never commit them) with the keys "id" and
  "q3" ... "q6" as in the other files, plus "features" (column names), "model" and "revision". Magnolia asks to
  report the model and revision with the results.

API calls are limited (lunaria_setup.CALL_QUOTA), so the script is careful with them:
- one call per batch of at most max_new_items sentences (48: the most new texts the server encodes per call);
  the whole data set takes about 450 calls, --check about 11, --dry-run 1;
- if the server refuses a batch because it lowered max_new_items, the script reads the new limit once and makes
  the following batches smaller, instead of letting the client re-send each batch in pieces;
- every server answer is saved at once in data/lunaria_cache/ (git-ignored), so nothing is ever requested twice:
  a stopped run (daily limit, network, call budget) continues where it left off when started again;
- each run stops before it would make more than --max-calls calls, and adds its calls to the call log
  (python frozen_encoders/lunaria_setup.py explains it).

What is sent to the server: the sentence texts only (each distinct one once, without participant ids, scores or
anything else), plus the 240 reference items. The server caches the items it has encoded (Magnolia's docs: "items
the server has encoded before are cached"). Whether transcript text may be sent at all is a question of the AVI6
user agreement: see the Data protection section in CLAUDE.md.

Run by a team member, after storing the API key once (python frozen_encoders/lunaria_setup.py --set-key):
    python frozen_encoders/extract_lunaria.py --dry-run   # 1 call, sends no text: counts sentences and calls
    python frozen_encoders/extract_lunaria.py --check     # 8 participants (about 11 calls); no feature files
    python frozen_encoders/extract_lunaria.py             # all participants (about 450 calls), saves the files
Then:
    python frozen_encoders/probe.py lunaria_facets   (and lunaria_items, lunaria_construct, lunaria_named)
"""
import argparse
import base64
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm  # progress bar over the API calls

from lunaria_setup import CALL_QUOTA, CallBudgetExceeded, calls_logged, log_calls, make_client
from magnolia_api import NEW_ITEMS, APIError


# =====================================================================================================
# Settings
# =====================================================================================================
REPO_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = REPO_DIR / "data" / "AVI_Personality_transcripts.csv"
EMBEDDINGS_DIR = REPO_DIR / "data" / "embeddings"     # inside data/, so git ignores it
CACHE_DIR = REPO_DIR / "data" / "lunaria_cache"        # server answers per sentence; inside data/, git-ignored
REFERENCE_FILE = Path(__file__).resolve().parent / "hexaco_ipip_items.csv"

QUESTIONS = ["q3", "q4", "q5", "q6"]
CHECK_PARTICIPANTS = 8           # --check: only this many participants
SENTENCE_END = r"(?<=[.!?])\s+"  # a sentence ends with . ! or ? followed by a space (as in extract_sentence_encoder.py)
VECTOR_KINDS = ["vector", "construct", "named"]   # what /embeddings returns per text
SAVED_KINDS = ["construct", "named"]               # the vectors saved as features (see the docstring)
DEFAULT_MAX_CALLS = 600          # per run: the full run needs about 450


# =====================================================================================================
# Text preparation
# =====================================================================================================
def tidy(texts):
    """Replace runs of spaces and line breaks with one space. Punctuation stays (as in extract_sentence_encoder.py)."""
    return texts.str.replace(r"\s+", " ", regex=True).str.strip()


def split_sentences(text):
    """Split an answer into sentences. An answer without . ! or ? stays one piece."""
    pieces = re.split(SENTENCE_END, text)
    return [piece for piece in pieces if piece.strip() != ""]


def cut_long_sentence(sentence, max_chars):
    """Cut a sentence longer than max_chars into pieces of whole words, each at most max_chars - 1 characters.

    One character less than the limit, because the server adds a final "." to a text that does not end in . ? or !
    """
    limit = max_chars - 1
    if len(sentence) <= limit:
        return [sentence]
    pieces = []
    current = ""
    for word in sentence.split(" "):
        candidate = word if current == "" else current + " " + word
        if len(candidate) <= limit:
            current = candidate
        else:
            if current != "":
                pieces.append(current)
            current = word[:limit]  # a single word longer than the limit (not in our data) is cut
    if current != "":
        pieces.append(current)
    return pieces


def load_answers(check, max_chars):
    """Participant ids and, per question, the list of sentence pieces of every answer."""
    data = pd.read_csv(DATA_FILE, encoding="utf-8-sig")
    if check:
        data = data.head(CHECK_PARTICIPANTS)

    # Stop with a clear message if an answer is missing (it would silently become the text "nan").
    text_columns = [f"{question}_text" for question in QUESTIONS]
    n_missing = int(data[text_columns].isna().sum().sum())
    if n_missing > 0:
        raise ValueError(f"{n_missing} answers are missing in {DATA_FILE.name}")

    sentences_per_question = {}
    n_cut = 0
    for question in QUESTIONS:
        answers = tidy(data[f"{question}_text"]).to_list()
        pieces_per_answer = []
        for answer in answers:
            pieces = []
            for sentence in split_sentences(answer):
                sentence_pieces = cut_long_sentence(sentence, max_chars)
                n_cut += len(sentence_pieces) > 1
                pieces.extend(sentence_pieces)
            pieces_per_answer.append(pieces)
        sentences_per_question[question] = pieces_per_answer
    ids = data["id"].to_numpy(dtype=str)  # plain text, so the .npz files can be read without pickle
    return ids, sentences_per_question, n_cut


def load_references():
    """The 240 reference items with an id per item, e.g. "H:Sinc_01"."""
    references = pd.read_csv(REFERENCE_FILE)
    number_in_facet = references.groupby("facet_code").cumcount() + 1
    references["ref_id"] = references["facet_code"] + "_" + number_in_facet.map("{:02d}".format)
    return references


# =====================================================================================================
# Local cache of the server's answers (in data/, git-ignored)
# =====================================================================================================
def cache_folder(revision, references):
    """One cache folder per model revision and set of reference items, so old answers are never mixed in."""
    fingerprint = hashlib.sha256("\n".join(references["item"]).encode("utf-8")).hexdigest()[:8]
    return CACHE_DIR / f"{revision}_{fingerprint}"


def cached_texts(folder):
    """The texts already in the cache (reads only the texts, not the numbers)."""
    texts = set()
    for file in sorted(folder.glob("sentences_*.npz")):
        with np.load(file) as saved:
            texts.update(str(text) for text in saved["texts"])
    return texts


def read_cache(folder):
    """All cached sentences: {text: {"items": 240 numbers, "construct": ..., "named": ...}}."""
    cached = {}
    for file in sorted(folder.glob("sentences_*.npz")):
        # Read each array of the file once. (saved[kind] reads the array from disk anew every time it is used,
        # so using it inside the loop below would keep one full copy per sentence in memory: many GB.)
        with np.load(file) as saved:
            texts = saved["texts"]
            arrays = {kind: saved[kind] for kind in ["items"] + SAVED_KINDS}
        for row, text in enumerate(texts):
            cached[str(text)] = {kind: arrays[kind][row] for kind in arrays}
    return cached


def save_npz_safely(file, **arrays):
    """np.savez, but written under a temporary name first and renamed only when complete. A run stopped while
    writing (Ctrl+C) then leaves no half-written file that would make the next run crash."""
    temporary = file.with_name(file.name + ".partial")
    with open(temporary, "wb") as handle:
        np.savez(handle, **arrays)
    temporary.replace(file)


def save_to_cache(folder, texts, arrays):
    """Save one call's answer as its own file right away, so nothing is lost if the run stops later."""
    number = len(list(folder.glob("sentences_*.npz"))) + 1
    save_npz_safely(folder / f"sentences_{number:05d}.npz", texts=np.array(texts, dtype=str), **arrays)


# =====================================================================================================
# Talking to the server
# =====================================================================================================
def decode(text):
    """A base64 vector from /embeddings -> NumPy array of float32 (Magnolia's docs give this recipe)."""
    return np.frombuffer(base64.b64decode(text), dtype="<f4")


def fetch_vectors(client, texts, revision):
    """One call to /embeddings: the vectors of these texts, one row per text, in the order sent."""
    body = {"items": texts, "include": VECTOR_KINDS, "encoding": "base64"}
    # client._send makes exactly one call (plus waits the server asks for). client.post would, after a refusal
    # for too many new items, re-send the batch in pieces by itself: several calls per batch. We handle that
    # case ourselves in fetch_all, at the cost of one extra call.
    response = client._send("POST", "/embeddings", body)
    if revision is not None and str(response.get("revision")) != str(revision):
        raise SystemExit(f"The server now runs revision {response.get('revision')}, not {revision}. "
                         f"Run the script again: it starts a new cache for the new revision.")
    if len(response["items"]) != len(texts):
        raise SystemExit(f"Sent {len(texts)} texts, got {len(response['items'])} back: stopping.")
    return {kind: np.array([decode(item[kind]) for item in response["items"]]) for kind in VECTOR_KINDS}


def new_item_cap(client):
    """The current max_new_items of the model (the server may lower it while it is busy). Costs one call."""
    return client.get("/model")["limits"][NEW_ITEMS]


def read_reference_parts(folder):
    """Reference item vectors cached so far, one file per call: {item text: 11,625 numbers}."""
    vectors = {}
    for file in sorted(folder.glob("reference_part_*.npz")):
        with np.load(file) as saved:
            texts, rows = saved["texts"], saved["vector"]
        for text, row in zip(texts, rows):
            vectors[str(text)] = row
    return vectors


def reference_vectors(client, references, folder, revision, per_call):
    """The 240 reference items' item vectors (5 calls, once). Each call's answer is cached at once, so a run
    that stops during this step does not lose the calls already answered."""
    file = folder / "reference_vectors.npy"   # all 240, in the order of the reference file
    if file.exists():
        return np.load(file)
    cached = read_reference_parts(folder)
    missing = [text for text in references["item"] if text not in cached]
    starts = range(0, len(missing), per_call)
    # The bar moves only when a call is answered: encoding new texts takes the server a while per call.
    for start in tqdm(starts, desc="Reference items", unit="call"):
        batch = missing[start:start + per_call]
        vectors = fetch_vectors(client, batch, revision)["vector"]
        number = len(list(folder.glob("reference_part_*.npz"))) + 1
        save_npz_safely(folder / f"reference_part_{number:02d}.npz", texts=np.array(batch, dtype=str), vector=vectors)
        cached.update(zip(batch, vectors))
    matrix = np.array([cached[text] for text in references["item"]])
    temporary = file.with_name(file.name + ".partial")   # same idea as save_npz_safely
    with open(temporary, "wb") as handle:
        np.save(handle, matrix)
    temporary.replace(file)
    return matrix


def fetch_all(client, sentences, reference_matrix, folder, revision, per_call):
    """Send the sentences that are not cached yet, per_call at a time, and cache each answer at once."""
    progress = tqdm(total=len(sentences), desc="Lunaria", unit="sentence")
    position = 0
    while position < len(sentences):
        batch = sentences[position:position + per_call]
        try:
            vectors = fetch_vectors(client, batch, revision)
        except APIError as error:
            if NEW_ITEMS not in str(error.detail):
                raise
            # The server lowered its limit: read the new one (1 call) and continue with smaller batches.
            per_call = max(1, min(per_call - 1, new_item_cap(client)))
            tqdm.write(f"The server now takes at most {per_call} new texts per call; continuing with that.")
            continue
        # Predicted correlation with each reference item = dot product of the two item vectors (Magnolia's docs).
        arrays = {"items": (vectors["vector"] @ reference_matrix.T).astype("float32")}
        for kind in SAVED_KINDS:
            arrays[kind] = vectors[kind].astype("float32")
        save_to_cache(folder, batch, arrays)
        position += len(batch)
        progress.update(len(batch))
    progress.close()


# =====================================================================================================
# From sentence numbers to answer features
# =====================================================================================================
def facet_scores(item_rows, reference_matrix, references):
    """Correlation of each sentence with each facet's sum score.

    For a sentence s and a facet with items j (keyed k_j = +1 or -1):
        r(s, facet) = sum_j k_j * r(s, j) / sqrt( sum_j sum_l k_j * k_l * r(j, l) )
    In words: how the sentence relates to the facet's items (reverse-keyed ones flipped), divided by the spread of
    the facet's sum score, which is larger the more its items agree with each other.
    """
    item_by_item = reference_matrix @ reference_matrix.T   # predicted correlations among the reference items
    np.fill_diagonal(item_by_item, 1.0)                    # an item correlates 1 with itself
    facet_codes = list(dict.fromkeys(references["facet_code"]))
    keys = references["keyed"].to_numpy(dtype="float64")
    scores = np.zeros((item_rows.shape[0], len(facet_codes)))
    for column, facet in enumerate(facet_codes):
        in_facet = (references["facet_code"] == facet).to_numpy()
        k = keys[in_facet]
        covariance = item_rows[:, in_facet] @ k
        variance_of_sum = k @ item_by_item[np.ix_(in_facet, in_facet)] @ k
        scores[:, column] = covariance / np.sqrt(variance_of_sum)
    return scores, facet_codes


def answer_features(sentences_per_answer, row_of_sentence):
    """One row per answer: the average of its sentences' rows (every sentence counts the same)."""
    n_features = len(next(iter(row_of_sentence.values())))
    features = np.zeros((len(sentences_per_answer), n_features), dtype="float32")
    for answer_index, sentences in enumerate(sentences_per_answer):
        rows = np.array([row_of_sentence[sentence] for sentence in sentences])
        features[answer_index] = rows.mean(axis=0)
    return features


# =====================================================================================================
# Main
# =====================================================================================================
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true",
                        help="1 call, sends no text: count sentences and the calls a run would need")
    parser.add_argument("--check", action="store_true",
                        help=f"only {CHECK_PARTICIPANTS} participants; their sentences are sent and cached, "
                             f"no feature files are saved")
    parser.add_argument("--max-calls", type=int, default=DEFAULT_MAX_CALLS,
                        help=f"stop before this run makes more API calls (default {DEFAULT_MAX_CALLS})")
    args = parser.parse_args()
    mode = "dry run" if args.dry_run else ("check" if args.check else "full run")

    client = make_client(budget=args.max_calls)
    try:
        run(client, args)
    except (APIError, CallBudgetExceeded, requests.RequestException) as error:
        raise SystemExit(f"Stopped: {error}\nEverything the server answered so far is cached in data/lunaria_cache/. "
                         f"Run the same command again to continue (after a daily limit: once it has reset).")
    except KeyboardInterrupt:
        raise SystemExit("\nStopped with Ctrl+C. Everything the server answered so far is cached in "
                         "data/lunaria_cache/ (only the call that was still waiting is lost). "
                         "Run the same command again to continue.")
    finally:
        log_calls(client, f"extract_lunaria {mode}")


def run(client, args):
    # Which model, revision and limits the server has now (1 call, sends no data).
    model_info = client.get("/model")
    model = str(model_info.get("model", "lunaria"))
    revision = str(model_info.get("revision", "unknown"))
    limits = model_info.get("limits") or {}
    max_chars = limits.get("max_chars") or 500
    per_call = min(limits.get(NEW_ITEMS) or 48, limits.get("embeddings_max_items") or 100)
    print(f"Model: {model}, revision: {revision}")
    print(f"Limits used here: {max_chars} characters per text, {per_call} new texts per call")

    ids, sentences_per_question, n_cut = load_answers(args.check, max_chars)
    references = load_references()
    all_sentences = [sentence for question in QUESTIONS
                     for answer in sentences_per_question[question] for sentence in answer]
    unique_sentences = list(dict.fromkeys(all_sentences))
    print(f"Participants: {len(ids)}, answers: {len(ids) * len(QUESTIONS)}, sentences: {len(all_sentences)} "
          f"({len(unique_sentences)} different; {n_cut} sentences over {max_chars - 1} characters were cut "
          f"into pieces)")

    folder = cache_folder(revision, references)
    already_cached = cached_texts(folder) if folder.exists() else set()
    to_send = [sentence for sentence in unique_sentences if sentence not in already_cached]
    calls_needed = -(-len(to_send) // per_call)          # rounded up
    if not (folder / "reference_vectors.npy").exists():
        cached_references = read_reference_parts(folder) if folder.exists() else {}
        n_missing = sum(text not in cached_references for text in references["item"])
        calls_needed += -(-n_missing // per_call)  # the 240 reference items, once
    left = CALL_QUOTA - calls_logged() - client.session.calls
    print(f"Already cached: {len(unique_sentences) - len(to_send)} sentences; to send: {len(to_send)}")
    print(f"This run needs about {calls_needed} calls; about {left} of {CALL_QUOTA} are left.")

    if args.dry_run:
        print("Dry run: no text sent, nothing saved.")
        return
    if calls_needed > args.max_calls - client.session.calls:
        raise SystemExit(f"This run would need about {calls_needed} calls, more than --max-calls allows "
                         f"({args.max_calls}). Raise --max-calls if that is intended.")

    folder.mkdir(parents=True, exist_ok=True)
    print("Waiting for the server: the progress bars move each time a call is answered.")
    reference_matrix = reference_vectors(client, references, folder, revision, per_call).astype("float64")
    fetch_all(client, to_send, reference_matrix, folder, revision, per_call)

    # Everything is cached now: per sentence, then per answer.
    cached = read_cache(folder)
    item_rows = np.array([cached[sentence]["items"] for sentence in unique_sentences], dtype="float64")
    facet_rows, facet_codes = facet_scores(item_rows, reference_matrix, references)
    rows_per_kind = {
        "items": dict(zip(unique_sentences, item_rows)),
        "facets": dict(zip(unique_sentences, facet_rows)),
    }
    for kind in SAVED_KINDS:
        rows_per_kind[kind] = {sentence: cached[sentence][kind] for sentence in unique_sentences}
    feature_names = {
        "items": references["ref_id"].to_list(),
        "facets": facet_codes,
    }
    for kind in SAVED_KINDS:
        n_numbers = len(next(iter(rows_per_kind[kind].values())))
        feature_names[kind] = [f"{kind}_{index:04d}" for index in range(n_numbers)]

    files = {}
    for kind, row_of_sentence in rows_per_kind.items():
        files[kind] = {"id": ids, "features": np.array(feature_names[kind], dtype=str)}
        for question in QUESTIONS:
            files[kind][question] = answer_features(sentences_per_question[question], row_of_sentence)
            values = files[kind][question]
            print(f"{kind} {question}: {values.shape}, all values finite: {np.isfinite(values).all()}, "
                  f"range {values.min():.2f} to {values.max():.2f}")

    if args.check:
        print("Check finished: sentences cached (the full run will not send them again), no feature files saved.")
        return

    EMBEDDINGS_DIR.mkdir(exist_ok=True)
    for kind, arrays in files.items():
        out_file = EMBEDDINGS_DIR / f"lunaria_{kind}.npz"
        save_npz_safely(out_file, model=np.array(model), revision=np.array(revision), **arrays)
        print(f"Saved {out_file.relative_to(REPO_DIR)}")
    print(f"Report with the results: Lunaria {model}, revision {revision}")
    print("Next: python frozen_encoders/probe.py lunaria_facets   "
          "(and lunaria_items, lunaria_construct, lunaria_named)")


if __name__ == "__main__":
    main()
