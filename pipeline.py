#!/usr/bin/env python3
"""Offline study assistant: passage -> summary + 3 grounded quiz questions.

Runs the ExecuTorch llama_main binary locally on the Raspberry Pi. No network needed.

Usage (on the Pi, inside ~/executorch-deployment):
    source setup_env.sh
    python3 pipeline.py --passage passage.txt

Guardrails:
  * passage-only prompts, low temperature
  * summary: every number and name must appear in the passage, else retry,
    else fall back to an extractive summary (the passage's own sentences)
  * quiz: every question must carry an evidence sentence that really exists in
    the passage and an answer supported by it; failures are retried then dropped
"""
import argparse
import concurrent.futures as cf
import difflib
import os
import re
import resource
import socket
import subprocess
import textwrap
import sys
import time

SYSTEM = (
    "You are a patient tutor for Grade 8 students in rural schools. "
    "Use simple words and short sentences. Use ONLY facts stated in the passage. "
    "Never add outside facts."
)
STOP = set(
    "the a an and or of to in on for with is are was were be been it its this that these those as at by from "
    "which who whom has have had not but they their them can will".split()
)
LOG = []  # (label, seconds)


# ---------------------------------------------------------------- helpers
def norm(t):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", t.lower())).strip()


def sentences(t):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s.strip()]


def syllables(w):
    w = w.lower()
    n = len(re.findall(r"[aeiouy]+", w))
    if w.endswith("e") and not w.endswith(("le", "ee")) and n > 1:
        n -= 1
    return max(n, 1)


def fk_grade(t):
    words = re.findall(r"[A-Za-z']+", t)
    sents = max(len(sentences(t)), 1)
    if not words:
        return 0.0
    syl = sum(syllables(w) for w in words)
    return 0.39 * len(words) / sents + 11.8 * syl / len(words) - 15.59


def online():
    try:
        socket.create_connection(("1.1.1.1", 53), timeout=2).close()
        return True
    except OSError:
        return False


# ---------------------------------------------------------------- LLM call
def chat(system, user, use_template=True):
    if not use_template:
        return f"{system}\n\n{user}\n"
    return (
        "<|start_header_id|>system<|end_header_id|>\n\n" + system + "<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n" + user + "<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def clean(out):
    out = "\n".join(l for l in out.splitlines() if not l.startswith("PyTorchObserver"))
    out = re.sub(r"<\|[^|>]*\|>", "", out)
    return out.strip()


def run_llm(args, prompt, temperature, label, seq_len=None):
    cmd = [
        args.bin, "--model_path", args.model, "--tokenizer_path", args.tokenizer,
        "--seq_len", str(seq_len or args.seq_len), "--num_bos", "1", "--temperature", str(temperature),
        "--prompt", prompt,
    ]
    if args.threads:
        cmd += ["--cpu_threads", str(args.threads)]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    LOG.append((label, time.time() - t0))
    out = p.stdout
    if prompt in out:  # runner echoes the prompt; keep only the generation
        out = out.split(prompt, 1)[1]
    out = clean(out)
    if p.returncode != 0 and not out:
        sys.exit("llama_main failed:\n" + p.stderr[-800:])
    if args.debug:
        print(f"--- raw [{label}] ---\n{out}\n--- end ---", file=sys.stderr)
    return out


# ---------------------------------------------------------------- summary
def summary_ok(summary, passage, ratio=0.7):
    # no upper word cap on the summary; it only has to be real text and clearly shorter than the passage
    if len(summary) < 20 or len(summary.split()) >= ratio * len(passage.split()):
        return False, "bad length"
    pn = norm(passage)
    for n in re.findall(r"\d[\d,.]*", summary):
        if norm(n) not in pn:
            return False, f"number '{n}' not in passage"
    for s in sentences(summary):
        for w in re.findall(r"[A-Za-z][A-Za-z'-]*", s)[1:]:
            if w[0].isupper() and norm(w) not in pn:
                return False, f"name '{w}' not in passage"
    return True, ""


def extractive_summary(passage, k=None):
    sents = sentences(passage)
    k = k or max(3, round(len(sents) * 0.35))
    freq = {}
    for w in norm(passage).split():
        if w not in STOP:
            freq[w] = freq.get(w, 0) + 1
    scored = sorted(
        range(len(sents)),
        key=lambda i: -sum(freq.get(w, 0) for w in norm(sents[i]).split()) / (len(sents[i].split()) + 5),
    )[:k]
    return " ".join(sents[i] for i in sorted(scored))


def ranked_sentences(passage):
    """Passage sentences, most informative first (same word-frequency score as the extractive summary)."""
    sents = sentences(passage)
    freq = {}
    for w in norm(passage).split():
        if w not in STOP:
            freq[w] = freq.get(w, 0) + 1
    order = sorted(
        range(len(sents)),
        key=lambda i: -sum(freq.get(w, 0) for w in norm(sents[i]).split()) / (len(sents[i].split()) + 5),
    )
    return [sents[i] for i in order]


def clean_summary(s):
    """Drop the model's intro line ("Here is a summary...:") and join lines."""
    lines = [l.strip() for l in s.splitlines() if l.strip()]
    if lines and re.match(r"(?i)^(here|sure|okay|certainly)\b.*:$", lines[0]):
        lines = lines[1:]
    return " ".join(lines)


def chunk_passage(passage, max_words=130):
    """Split into paragraph groups of about max_words, in order, so every part gets summarised."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", passage) if p.strip()]
    if len(paras) < 2:  # no blank lines: fall back to sentence groups
        paras = sentences(passage)
    chunks, cur = [], []
    for p in paras:
        if cur and sum(len(x.split()) for x in cur) + len(p.split()) > max_words:
            chunks.append(" ".join(cur))
            cur = []
        cur.append(p)
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def summarize_chunk(args, chunk, idx, total):
    if len(chunk.split()) < 30:  # already short enough, keep as is
        return chunk, 0
    user = (
        f"Passage:\n{chunk}\n\nSummarize this passage in 1 to 3 simple sentences. "
        "Keep every key fact. Output only the summary, with no introduction."
    )
    for i in range(args.tries):
        temp = 0.2 if i == 0 else 0.4
        s = clean_summary(run_llm(args, chat(SYSTEM, user, not args.no_template), temp, f"summary part {idx}/{total} try {i + 1}"))
        ok, why = summary_ok(s, chunk, ratio=0.9)
        if ok:
            return s, i
        print(f"  [guardrail] summary part {idx} rejected: {why}", file=sys.stderr)
    # extractive fallback for this part only: its single most informative sentence
    return extractive_summary(chunk, k=1), args.tries


def make_summary(args, passage):
    """Summarise chunk by chunk (small models otherwise cover only the start), then join in order."""
    chunks = chunk_passage(passage)
    workers = max(1, min(args.parallel, len(chunks)))
    if workers > 1 and not args.threads:
        args.threads = max(1, (os.cpu_count() or 4) // workers)  # share the cores between runs
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:  # map keeps the chunks in order
        results = list(ex.map(lambda t: summarize_chunk(args, t[1], t[0], len(chunks)), enumerate(chunks, 1)))
    parts = [r[0] for r in results]
    retries = sum(r[1] for r in results)
    fallbacks = sum(r[1] >= args.tries for r in results)
    how = f"model summary, {len(chunks)} parts covering the whole passage (validated)"
    if fallbacks:
        how += f"; {fallbacks} part(s) used the extractive fallback"
    return " ".join(parts), how, retries


# ---------------------------------------------------------------- quiz
QUIZ_RE = re.compile(
    r"Q\d*[:.)]\s*(.+?)\s*\n\s*A\d*[:.)]\s*(.+?)\s*\n\s*E\d*[:.)]\s*(.+?)(?=\n\s*Q\d*[:.)]|\Z)", re.S
)


def check_item(a, e, psents):
    best = max(psents, key=lambda s: difflib.SequenceMatcher(None, norm(e), norm(s)).ratio())
    if difflib.SequenceMatcher(None, norm(e), norm(best)).ratio() < 0.85:
        return None  # evidence sentence is not really in the passage
    at, et = set(norm(a).split()), set(norm(best).split())
    if not at or len(at & et) / len(at) < 0.8:
        return None  # answer not supported by that sentence
    return best


def question_ok(q, a=""):
    """A usable quiz question: complete (ends with '?', at least 6 words) and does not contain its own answer."""
    if not q.endswith("?") or len(q.split()) < 6:
        return False
    qt, at = set(norm(q).split()), norm(a).split()
    if at and sum(w in qt for w in at) / len(at) >= 0.5:
        return False
    return True


FILL_EXAMPLE = (
    "Example:\nSentence: Plants take in carbon dioxide through small openings called stomata.\n"
    "Q: Through which small openings do plants take in carbon dioxide?\nA: Stomata"
)


def fill_questions(args, passage, good, seen, want, max_attempts):
    """Sentence-anchored fill. One passage sentence in, one question + short answer out.
    The evidence IS that sentence, so it cannot be misquoted; the answer must still come from it.
    Appends to `good` until it holds `want` items. Returns (generated, filled)."""
    used = {norm(ev) for _, _, ev in good}
    attempts = generated = filled = 0
    for sent in ranked_sentences(passage):
        if len(good) >= want or attempts >= max_attempts:
            break
        if norm(sent) in used or len(sent.split()) < 8:
            continue
        attempts += 1
        ask = (
            f"Sentence: {sent}\n\nWrite one complete quiz question that can be answered using ONLY this sentence. "
            "The question must be a full sentence ending with a question mark and must make sense on its own. "
            "Give a short answer (1 to 8 words) copied from the sentence.\n"
            f"Format:\nQ: <question>\nA: <answer>\n\n{FILL_EXAMPLE}"
        )
        raw = run_llm(args, chat(SYSTEM, ask, not args.no_template), 0.3, "quiz fill", seq_len=args.fill_seq_len)
        m = re.search(r"Q\d*[:.)]\s*(.+?)\s*\n\s*A\d*[:.)]\s*(.+)", raw, re.S)
        if not m:
            continue
        q, a = (re.sub(r"\s+", " ", g).strip().split("\n")[0] for g in m.groups())
        generated += 1
        at, st = set(norm(a).split()), set(norm(sent).split())
        ok = (
            question_ok(q, a)                       # complete question, does not give the answer away
            and norm(q) not in seen
            and at
            and len(at & st) / len(at) >= 0.8       # answer is supported by the sentence
            and len(a.split()) <= 10
        )
        if ok:
            seen.add(norm(q))
            used.add(norm(sent))
            good.append((q, a, sent))
            filled += 1
        else:
            print(f"  [guardrail] dropped anchored question: {q}", file=sys.stderr)
    return generated, filled


def make_quiz(args, passage):
    psents = sentences(passage)
    user = (
        f"Passage:\n{passage}\n\nWrite exactly 3 quiz questions that test understanding of the passage. "
        "Use exactly this format for each:\nQ1: <question>\nA1: <short answer using words from the passage>\n"
        "E1: <the exact sentence from the passage that proves the answer>\n"
    )
    good, seen, generated, filled = [], set(), 0, 0
    # Pass 1: free-form (3 questions, each with an evidence sentence the model must quote)
    for i in range(args.quiz_tries):
        temp = 0.2 if i == 0 else 0.5
        raw = run_llm(args, chat(SYSTEM, user, not args.no_template), temp, f"quiz try {i + 1}")
        for m in QUIZ_RE.finditer(raw):
            q, a, e = (re.sub(r"\s+", " ", g).strip() for g in m.groups())
            generated += 1
            if not question_ok(q, a) or norm(q) in seen:
                print(f"  [guardrail] dropped weak or incomplete question: {q}", file=sys.stderr)
                continue
            ev = check_item(a, e, psents)
            if ev:
                seen.add(norm(q))
                good.append((q, a, ev))
            else:
                print(f"  [guardrail] dropped ungrounded question: {q}", file=sys.stderr)
        if len(good) >= 3:
            break

    # Pass 2: sentence-anchored fill (see fill_questions)
    if len(good) < 3:
        g, f = fill_questions(args, passage, good, seen, 3, args.max_fill)
        generated += g
        filled += f
    return good[:3], generated, filled


# ---------------------------------------------------------------- interactive mode (only with --interactive)
def content_words(t):
    return [w for w in norm(t).split() if w not in STOP]


QSTOP = set(
    "what who why how when where which does do did tell about me explain please passage text say says said "
    "mean means give one some any there here also very can could would should ok okay yes no hi hello hey thanks thank hmm".split()
)


def stem(w):
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)]
            break
    if w.endswith("e") and len(w) > 3:  # cause/causes -> caus, reduce/reduced -> reduc
        w = w[:-1]
    return w


SYNONYMS = [
    "effect impact consequence result outcome harm harmful affect damage",
    "cause reason source origin due behind",
    "reduce prevent stop solution fix control tackle way avoid lower minimize combat remedy",
    "farm agriculture crop farmer food harvest",
    "disease illness sick sickness health",
    "problem issue challenge threat danger risk trouble",
    "animal wildlife species",
    "ice glacier",
    "fuel coal petrol diesel",
    "tree forest deforestation",
]
SYN_GROUPS = [{stem(w) for w in g.split()} for g in SYNONYMS]


def qwords(t):
    return [stem(w) for w in content_words(t) if w not in QSTOP]


def concepts(question, psents):
    """Question words as concepts (a word plus its synonyms). Words the passage never uses are dropped."""
    stems = [{stem(w) for w in norm(x).split()} for x in psents]
    seen_all = set().union(*stems) if stems else set()
    out = []
    for w in qwords(question):
        c = {w}
        for g in SYN_GROUPS:
            if w in g:
                c |= g
        if c & seen_all and c not in out:
            out.append(c)
    return out, stems


def retrieve(question, psents, k=3):
    """Passage sentences that match the question, best first. Rare concepts count more than common ones
    (so 'global warming', which is in almost every sentence, does not swamp the real keywords).
    The sentence right after the best match is added too. Returns [(score, sentence)]."""
    import math
    cons, stems = concepts(question, psents)
    if not cons:
        return []
    n = len(psents)
    idf = [math.log(1 + n / (1 + sum(bool(c & st) for st in stems))) for c in cons]
    total = sum(idf)
    scored = [(sum(w for c, w in zip(cons, idf) if c & st) / total, i) for i, st in enumerate(stems)]
    scored = sorted([x for x in scored if x[0] > 0], key=lambda x: -x[0])[:k]
    if not scored:
        return []
    picked = {i for _, i in scored}
    nxt = scored[0][1] + 1
    if nxt < n and nxt not in picked:
        picked.add(nxt)
    best = dict((i, sc) for sc, i in scored)
    return [(best.get(i, 0.0), psents[i]) for i in sorted(picked, key=lambda i: (-best.get(i, 0.0), i))]


DOUBT_SYSTEM = (
    "You are a friendly, patient tutor for Grade 8 students in rural schools. "
    "Explain clearly in simple words and short sentences."
)


def clean_answer(raw):
    t = re.sub(r"(?im)^\s*(a|answer)\s*[:.)]\s*", "", raw.strip())
    t = " ".join(t.split())
    words = t.split()
    if len(words) > 90:  # keep it short; cut at the last full sentence
        t = " ".join(words[:90])
        t = t[: t.rfind(".") + 1] or t
    return t


def answer_doubt(args, passage, psents, question):
    """Free answer to the student's question, with the best-matching passage sentences as background notes."""
    first = (norm(question).split() or [""])[0]
    hits = retrieve(question, psents)
    if not hits and re.match(r"^(h+i+|h+e+l+o+|hey+|namaste|vanakkam)$", first):
        return "Hello! Ask me anything about this topic."
    if not qwords(question):
        return "Please ask a full question."
    notes = "\n".join(x for x in psents if x in {h[1] for h in hits[:3]})
    ask = (
        (f"Background notes:\n{notes}\n\n" if notes else "")
        + f"Student question: {question}\n\n"
        "Answer the question clearly in 2 to 4 simple sentences. "
        + ("" if hits else "If the question is not related to global warming, climate or the environment, reply exactly: OFF TOPIC\n")
        + "Output only the answer."
    )
    for i in range(2):
        raw = run_llm(args, chat(DOUBT_SYSTEM, ask, not args.no_template), 0.3 if i == 0 else 0.5, "doubt", seq_len=args.fill_seq_len + 256)
        if "OFF TOPIC" in raw.upper():
            return "I can only help with questions about this topic."
        ans = clean_answer(raw)
        if len(ans.split()) >= 4:
            return ans
    return "Sorry, I couldn't form a good answer. Please try asking in a different way."


def grade_answer(args, question, correct, evidence, student):
    """Returns (is_correct, how). Word overlap first (instant); the model only judges borderline answers."""
    st, ct = norm(student), norm(correct)
    if not st:
        return False, "no answer given"
    if len(st.split()) > 3 * len(ct.split()) + 6:
        return False, "answer too long, give a short answer"
    cw = content_words(correct) or ct.split()
    sw = set(st.split())
    overlap = sum(w in sw for w in cw) / len(cw)
    if overlap >= 0.6:
        return True, "matches the correct answer"
    if overlap < 0.25:
        return False, "does not match"
    ask = (
        f"Question: {question}\nCorrect answer: {correct}\nEvidence: {evidence}\nStudent answer: {student}\n\n"
        "Does the student answer mean the same as the correct answer? Reply with exactly YES or NO."
    )
    raw = run_llm(args, chat(SYSTEM, ask, not args.no_template), 0.0, "grade", seq_len=args.fill_seq_len)
    return raw.strip().upper().startswith("YES"), "judged by the model"


def take_quiz(args, passage, quiz):
    while True:
        raw = input("How many questions do you want? (1-10, Enter for 3): ").strip()
        if not raw:
            n = 3
            break
        if raw.isdigit() and 1 <= int(raw) <= 10:
            n = int(raw)
            break
        print("Please type a number from 1 to 10.")
    if len(quiz) < n:
        print(f"Preparing {n - len(quiz)} more question(s) from the passage, please wait...")
        fill_questions(args, passage, quiz, {norm(q) for q, _, _ in quiz}, n, max_attempts=(n - len(quiz)) * 3)
        if len(quiz) < n:
            print(f"Only {len(quiz)} good question(s) could be made from this passage.")
    items = quiz[:n]
    if not items:
        print("No quiz questions are available for this passage.")
        return
    score = 0
    for i, (q, a, ev) in enumerate(items, 1):
        print(f"\nQ{i}. {q}")
        student = input("Your answer: ").strip()
        ok, how = grade_answer(args, q, a, ev, student)
        score += ok
        print(("  Correct!" if ok else "  Not quite.") + f" ({how})")
        if not ok:
            print(f"  Right answer: {a}\n  Why (from the passage): \"{ev}\"")
    pct = round(100 * score / len(items))
    print(f"\nScore: {score}/{len(items)} ({pct}%)")
    print("Great work!" if pct == 100 else "Good effort. Read the passage again and try once more." if pct >= 50 else "Keep going. Read the summary again, then retry the quiz.")


def ask_doubts(args, passage):
    psents = sentences(passage)
    print('Ask anything about this topic. Type "back" (or just press Enter) to return to the menu.')
    while True:
        q = input('\nYour question (or "back"): ').strip()
        if not q or q.lower() in ("back", "b", "menu", "m", "exit", "quit", "q", "0", "4"):
            return
        print("\n" + textwrap.fill(answer_doubt(args, passage, psents, q), 76))


def interactive(args, passage, summary, quiz):
    try:
        import readline  # noqa: F401  (arrow keys and line editing in input())
    except ImportError:
        pass
    if not args.text and (not args.passage or args.passage == "-"):
        # the passage was read from stdin (already at its end), so read the keyboard directly
        try:
            sys.stdin = open("/dev/tty")
        except OSError:
            sys.exit("Interactive mode needs a keyboard (terminal).")
    while True:
        print("\n" + "=" * 64 + "\nINTERACTIVE TUTOR (offline)\n" + "=" * 64)
        print("1) Take the quiz and get graded\n2) Ask a question about the passage\n3) Show the summary again\n4) Exit")
        try:
            c = input("Choose 1-4: ").strip()
        except (EOFError, KeyboardInterrupt):  # Ctrl+C / Ctrl+D at the menu itself exits
            print()
            return
        if c == "4":
            return
        try:  # Ctrl+C inside quiz or doubts goes back to this menu instead of killing the program
            if c == "1":
                take_quiz(args, passage, quiz)
            elif c == "2":
                ask_doubts(args, passage)
            elif c == "3":
                print("\n" + textwrap.fill(summary, 76))
        except (EOFError, KeyboardInterrupt):
            print("\n(back to the menu)")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passage", help="path to a text file with the passage ('-' reads from stdin)")
    ap.add_argument("--text", help="the passage itself, as text in quotes")
    ap.add_argument("--bin", default="./llama_main")
    ap.add_argument("--model", default="./llama3_2.pte")
    ap.add_argument("--tokenizer", default="./tokenizer.model")
    ap.add_argument("--model-name", default="Llama 3.2 1B Instruct (SpinQuant INT4, ExecuTorch XNNPACK)")
    ap.add_argument("--seq-len", type=int, default=2048, help="total tokens (prompt + answer); the runner caps it at the model's limit")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--parallel", type=int, default=1, help="summary chunks to run at the same time (benchmark on the Pi; 1 = one after another)")
    ap.add_argument("--tries", type=int, default=3, help="summary attempts before the extractive fallback")
    ap.add_argument("--quiz-tries", type=int, default=1, help="free-form quiz attempts before sentence-anchored fill")
    ap.add_argument("--fill-seq-len", type=int, default=384, help="token cap for each sentence-anchored call")
    ap.add_argument("--max-fill", type=int, default=6, help="max sentence-anchored attempts")
    ap.add_argument("--no-template", action="store_true", help="skip the Llama 3 chat template")
    ap.add_argument("--interactive", action="store_true", help="after the report, open a menu: take the quiz and get graded, or ask your own questions")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    if args.text:
        raw = args.text
    elif args.passage and args.passage != "-":
        with open(args.passage, encoding="utf-8") as f:
            raw = f.read()
    else:
        if sys.stdin.isatty():
            print("Paste the passage, then press Enter and Ctrl+D:")
        raw = sys.stdin.read()
    passage = re.sub(r"\s+", " ", raw).strip()
    if not passage:
        sys.exit("No passage given. Use --passage FILE, --text \"...\", or paste it when prompted.")
    n_words = len(passage.split())
    print(f"Passage: {n_words} words")
    print("Network:", "ON (inference is still fully local)" if online() else "OFFLINE, no cloud calls possible")

    t0 = time.time()
    summary, how, s_retries = make_summary(args, passage)
    quiz, generated, filled = make_quiz(args, passage)
    total = time.time() - t0

    print("\n" + "=" * 64 + "\nSUMMARY\n" + "=" * 64)
    print(textwrap.fill(summary, 76))
    print(f"({how})")
    print("\n" + "=" * 64 + "\nQUIZ\n" + "=" * 64)
    for i, (q, a, ev) in enumerate(quiz, 1):
        print(f"Q{i}. {q}\n    Answer: {a}\n    Evidence from passage: \"{ev}\"\n")
    if len(quiz) < 3:
        print(f"Only {len(quiz)} question(s) passed validation. Unsupported questions were dropped, not shown.")

    size_mb = os.path.getsize(args.model) / 1e6
    peak_mb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024  # KB -> MB on Linux
    print("=" * 64 + "\nMETRICS\n" + "=" * 64)
    print(f"Model:            {args.model_name}")
    print(f"Model file size:  {size_mb:,.0f} MB")
    print(f"Peak RAM (llama): {peak_mb:,.0f} MB")
    print(f"Total time:       {total:.1f} s")
    for label, sec in LOG:
        print(f"  {label:<16}{sec:6.1f} s")
    print(f"Quiz validation:  {len(quiz)} kept of {generated} generated ({filled} from sentence-anchored fill)")
    print(f"Summary retries:  {s_retries}")
    print(f"Readability (Flesch-Kincaid grade): passage {fk_grade(passage):.1f} -> summary {fk_grade(summary):.1f}")
    if args.interactive:
        interactive(args, passage, summary, quiz)


if __name__ == "__main__":
    main()
