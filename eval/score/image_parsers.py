"""Answer parsers of the image benchmarks: CountBenchQA, AI2D, ChartQA, OCRBench, RealWorldQA and
TextVQA.

The VQA answer normaliser (``EvalAIAnswerProcessor``, from Facebook MMF through lmms-eval), the
OCRBench and RealWorldQA matching come from https://github.com/EvolvingLMMs-Lab/lmms-eval (v0.7.1,
``lmms_eval/tasks/*/utils.py``) under its MIT licence:

    Copyright (c) 2024 LMMs-Lab

        Permission is hereby granted, free of charge, to any person obtaining a copy of this software
        and associated documentation files (the "Software"), to deal in the Software without
        restriction, including without limitation the rights to use, copy, modify, merge, publish,
        distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
        Software is furnished to do so, subject to the following conditions:

        The above copyright notice and this permission notice shall be included in all copies or
        substantial portions of the Software.

        THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
        BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
        NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
        DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
        OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

The rest (counting, option letters, relaxed correctness) are the parsers of the authors' scoring
code, which the paper's scores were computed with.
"""

import re
import statistics
import string
import unicodedata

# fmt: off

class EvalAIAnswerProcessor:
    """
    Processes an answer similar to Eval AI
        copied from
        https://github.com/facebookresearch/mmf/blob/c46b3b3391275b4181567db80943473a89ab98ab/pythia/tasks/processors.py#L897
    """

    CONTRACTIONS = {
        "aint": "ain't",
        "arent": "aren't",
        "cant": "can't",
        "couldve": "could've",
        "couldnt": "couldn't",
        "couldn'tve": "couldn't've",
        "couldnt've": "couldn't've",
        "didnt": "didn't",
        "doesnt": "doesn't",
        "dont": "don't",
        "hadnt": "hadn't",
        "hadnt've": "hadn't've",
        "hadn'tve": "hadn't've",
        "hasnt": "hasn't",
        "havent": "haven't",
        "hed": "he'd",
        "hed've": "he'd've",
        "he'dve": "he'd've",
        "hes": "he's",
        "howd": "how'd",
        "howll": "how'll",
        "hows": "how's",
        "Id've": "I'd've",
        "I'dve": "I'd've",
        "Im": "I'm",
        "Ive": "I've",
        "isnt": "isn't",
        "itd": "it'd",
        "itd've": "it'd've",
        "it'dve": "it'd've",
        "itll": "it'll",
        "let's": "let's",
        "maam": "ma'am",
        "mightnt": "mightn't",
        "mightnt've": "mightn't've",
        "mightn'tve": "mightn't've",
        "mightve": "might've",
        "mustnt": "mustn't",
        "mustve": "must've",
        "neednt": "needn't",
        "notve": "not've",
        "oclock": "o'clock",
        "oughtnt": "oughtn't",
        "ow's'at": "'ow's'at",
        "'ows'at": "'ow's'at",
        "'ow'sat": "'ow's'at",
        "shant": "shan't",
        "shed've": "she'd've",
        "she'dve": "she'd've",
        "she's": "she's",
        "shouldve": "should've",
        "shouldnt": "shouldn't",
        "shouldnt've": "shouldn't've",
        "shouldn'tve": "shouldn't've",
        "somebody'd": "somebodyd",
        "somebodyd've": "somebody'd've",
        "somebody'dve": "somebody'd've",
        "somebodyll": "somebody'll",
        "somebodys": "somebody's",
        "someoned": "someone'd",
        "someoned've": "someone'd've",
        "someone'dve": "someone'd've",
        "someonell": "someone'll",
        "someones": "someone's",
        "somethingd": "something'd",
        "somethingd've": "something'd've",
        "something'dve": "something'd've",
        "somethingll": "something'll",
        "thats": "that's",
        "thered": "there'd",
        "thered've": "there'd've",
        "there'dve": "there'd've",
        "therere": "there're",
        "theres": "there's",
        "theyd": "they'd",
        "theyd've": "they'd've",
        "they'dve": "they'd've",
        "theyll": "they'll",
        "theyre": "they're",
        "theyve": "they've",
        "twas": "'twas",
        "wasnt": "wasn't",
        "wed've": "we'd've",
        "we'dve": "we'd've",
        "weve": "we've",
        "werent": "weren't",
        "whatll": "what'll",
        "whatre": "what're",
        "whats": "what's",
        "whatve": "what've",
        "whens": "when's",
        "whered": "where'd",
        "wheres": "where's",
        "whereve": "where've",
        "whod": "who'd",
        "whod've": "who'd've",
        "who'dve": "who'd've",
        "wholl": "who'll",
        "whos": "who's",
        "whove": "who've",
        "whyll": "why'll",
        "whyre": "why're",
        "whys": "why's",
        "wont": "won't",
        "wouldve": "would've",
        "wouldnt": "wouldn't",
        "wouldnt've": "wouldn't've",
        "wouldn'tve": "wouldn't've",
        "yall": "y'all",
        "yall'll": "y'all'll",
        "y'allll": "y'all'll",
        "yall'd've": "y'all'd've",
        "y'alld've": "y'all'd've",
        "y'all'dve": "y'all'd've",
        "youd": "you'd",
        "youd've": "you'd've",
        "you'dve": "you'd've",
        "youll": "you'll",
        "youre": "you're",
        "youve": "you've",
    }

    NUMBER_MAP = {
        "none": "0",
        "zero": "0",
        "one": "1",
        "two": "2",
        "three": "3",
        "four": "4",
        "five": "5",
        "six": "6",
        "seven": "7",
        "eight": "8",
        "nine": "9",
        "ten": "10",
    }
    ARTICLES = ["a", "an", "the"]
    PERIOD_STRIP = re.compile(r"(?!<=\d)(\.)(?!\d)")
    COMMA_STRIP = re.compile(r"(?<=\d)(\,)+(?=\d)")
    PUNCTUATIONS = [
        ";",
        r"/",
        "[",
        "]",
        '"',
        "{",
        "}",
        "(",
        ")",
        "=",
        "+",
        "\\",
        "_",
        "-",
        ">",
        "<",
        "@",
        "`",
        ",",
        "?",
        "!",
    ]

    def __init__(self, *args, **kwargs):
        pass

    def word_tokenize(self, word):
        word = word.lower()
        word = word.replace(",", "").replace("?", "").replace("'s", " 's")
        return word.strip()

    def process_punctuation(self, in_text):
        out_text = in_text
        for p in self.PUNCTUATIONS:
            if (p + " " in in_text or " " + p in in_text) or (re.search(self.COMMA_STRIP, in_text) is not None):
                out_text = out_text.replace(p, "")
            else:
                out_text = out_text.replace(p, " ")
        out_text = self.PERIOD_STRIP.sub("", out_text, re.UNICODE)
        return out_text

    def process_digit_article(self, in_text):
        out_text = []
        temp_text = in_text.lower().split()
        for word in temp_text:
            word = self.NUMBER_MAP.setdefault(word, word)
            if word not in self.ARTICLES:
                out_text.append(word)
            else:
                pass
        for word_id, word in enumerate(out_text):
            if word in self.CONTRACTIONS:
                out_text[word_id] = self.CONTRACTIONS[word]
        out_text = " ".join(out_text)
        return out_text

    def __call__(self, item):
        item = self.word_tokenize(item)
        item = item.replace("\n", " ").replace("\t", " ").strip()
        item = self.process_punctuation(item)
        item = self.process_digit_article(item)
        return item




#: Spelled-out number words → digit strings.
_NUMBER_MAP = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
    "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18",
    "nineteen": "19", "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50",
    "sixty": "60", "seventy": "70", "eighty": "80", "ninety": "90", "hundred": "100",
}  # fmt: skip

#: Matched case-insensitively: the prompt asks for "a single number", and a model
#: answering in words puts it at the start of a sentence ("Three."), which a
#: case-sensitive match scored wrong despite the answer being correct.
_NUMBER_PATTERN = re.compile(
    r"\b" + r"\b|\b".join(_NUMBER_MAP) + r"|\b[0-9]+" + r"\b", re.IGNORECASE
)


#: CJK numeral digits, including the traditional `兩` and the Kangxi radicals NFKC folds away.
_CJK_DIGITS = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "兩": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}  # fmt: skip

#: 0-99 written in CJK numerals, and nothing else. Structure is validated here rather than in code
#: so a malformed form like `十十` or `零十` is REFUSED instead of reaching a lookup that raises.
_UNIT = "[零〇一二两兩三四五六七八九]"
_NONZERO = "[一二两兩三四五六七八九]"
_CJK_NUMBER = re.compile(rf"^(?:{_UNIT}|十|十{_NONZERO}|{_NONZERO}十|{_NONZERO}十{_NONZERO})$")

#: At most ONE closing punctuation mark and at most ONE classifier. `rstrip` took an arbitrary
#: sequence, which turned `一个个！` -- "one by one", not a count -- into `一`, the answer "1".
_TRAILER = re.compile(r"[个只]?[。.!！]?$")


# As in the authors' scoring code, which scored the paper: every model is scored the same way.
def _cjk_number(text: str) -> str | None:
    """Return the count this answer names, when the WHOLE answer is a number.

    Whole-answer only, and that restriction is the substance rather than caution. A model asked a
    question it cannot yet answer replies `收到，我会留意，等有答案时第一时间告诉你。` -- "understood,
    I'll tell you as soon as I have an answer" -- which contains `第一时间`, and `一` is one. On AI2D
    one model emits 1295 such acknowledgements. Reading a numeral out of a sentence would score
    every one of them as the answer "1". A refusal is the designed outcome; a number taken from
    prose is a defect.

    NFKC first, so a Kangxi radical (`⼋`, U+2F0B, which AURA emits for eight) and a full-width
    digit read the same as the ordinary character. CJK numerals cover 0-99, the range a counting
    question asks; a whole answer that is plain digits after normalisation is returned as-is, which
    is what the ASCII path would have done had the digits not been full-width.
    """
    body = _TRAILER.sub("", unicodedata.normalize("NFKC", text).strip()).strip()
    if not body:
        return None
    # `isdigit()` is true for forms `int()` will not read -- `፩` (Ethiopic one), `⓵`, `❶` -- and
    # `int()` additionally refuses any string over 4300 digits. Both raised rather than returning
    # no answer, on nothing more exotic than model output. Ask `int()` and take its refusal as the
    # answer: that keeps the numerals it DOES read, such as Arabic-Indic `١٢` and Devanagari `१२`,
    # which a length or ASCII guard would have thrown away with the rest.
    if body.isdigit():
        try:
            return str(int(body))
        except ValueError:
            return None
    if not _CJK_NUMBER.match(body):
        return None
    if "十" not in body:
        return str(_CJK_DIGITS[body])
    tens, _, units = body.partition("十")
    return str(10 * (_CJK_DIGITS[tens] if tens else 1) + (_CJK_DIGITS[units] if units else 0))


def _extract_number(text: str) -> str:
    """Return the first number in ``text`` as a digit string, or ``"-1"``."""
    match = re.search(_NUMBER_PATTERN, text)
    if match is None:
        # The ASCII path searches anywhere in the answer, which is long-standing behaviour for
        # English. The CJK path deliberately does not -- see `_cjk_number`.
        return _cjk_number(text) or "-1"
    found = match.group()
    return found if found.isdigit() else _NUMBER_MAP.get(found.lower(), "-1")


# fmt: on

_ANSWER_LETTER = re.compile(
    r"^\s*(?:(?:answer\s*:|(?:the answer is|answer is)\s*:?)[ \t]*)?"
    r"[([]?([a-z])[)\]]?[.!?,;:'\"]*\s*$",
    re.IGNORECASE,
)
_LEADING_LETTER = re.compile(r"^\s*\(?([A-D])\b")
_PUNCTUATION = str.maketrans("", "", string.punctuation)
_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)


def _soft_accuracy(reply: str, answers: list[str]) -> float:
    """The VQA accuracy: mean over the annotators left out of min(1, matches of the others / 3)."""
    if not answers:
        return 0.0
    scores = []
    for i in range(len(answers)):
        matches = [a for j, a in enumerate(answers) if i != j and a == reply]
        scores.append(min(1, len(matches) / 3))
    return statistics.mean(scores)


def count_hit(text: str, number: str) -> float:
    """CountBenchQA: the first number of the reply (digits or words) is the gold count."""
    return float(_extract_number(text) == number)


def option_letter_hit(text: str, letter: str) -> float:
    """AI2D: the reply is the gold letter alone (``A``, ``(A)``, ``Answer: A``), or opens with it.

    The second reading is the lenient one the paper's scores used: with the strict one alone,
    MOSS-VL, which answers ``A. text``, would score 11.0 instead of 65.8 (and the Qwen2.5-VL
    models 63.8 and 73.9 instead of 72.5 and 75.5).
    """
    match = _ANSWER_LETTER.fullmatch(text)
    if match:
        return float(match.group(1).upper() == letter)
    lead = _LEADING_LETTER.match(text)
    return float(lead is not None and lead.group(1) == letter)


def _normalise(text: str) -> str:
    text = text.lower().translate(_PUNCTUATION)
    return re.sub(r"\s+", " ", _ARTICLES.sub(" ", text)).strip()


def _number(text: str) -> float | None:
    try:
        return float(text.strip().rstrip("%").replace(",", ""))
    except ValueError:
        return None


def relaxed_hit(text: str, references: list[str]) -> float:
    """ChartQA relaxed correctness: numbers within 5%, other answers equal once normalised."""
    prediction = text.rstrip(".")

    def score(reference: str) -> float:
        pred, ref = _number(prediction), _number(reference)
        if pred is not None and ref is not None:
            if ref == 0.0:
                return float(pred == 0.0)
            return float(abs(pred - ref) / abs(ref) <= 0.05)
        return float(_normalise(prediction) == _normalise(reference))

    return max((score(str(reference)) for reference in references), default=0.0)


def ocrbench_hit(text: str, answers: list[str], dataset: str) -> float:
    """OCRBench: an accepted answer appears in the reply (spaces ignored for HME100k)."""
    text = text.strip()
    hit = 0.0
    for answer in answers:
        if dataset == "HME100k":
            answer = answer.strip().replace("\n", " ").replace(" ", "")
            reply = text.replace("\n", " ").replace(" ", "")
        else:
            answer = answer.lower().strip().replace("\n", " ")
            reply = text.lower().replace("\n", " ")
        hit = max(hit, float(answer in reply))
    return hit


_NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}  # fmt: skip


def realworldqa_hit(text: str, answer: str, question: str) -> float:
    """RealWorldQA: lmms-eval's matching, where an option named in the reply counts as its letter
    and a reply in parentheses, ``(B)``, or after ``Answer:`` counts as the letter."""
    stripped = re.sub(
        r"^(?:(?:the answer is|answer is)(?=\s|:|$):?\s*|answer:\s*)", "", text, flags=re.IGNORECASE
    )
    text = stripped if stripped.strip() else text
    parenthesised = re.fullmatch(r"\s*\(([A-Z])\)\s*\.?\s*", text)
    text = parenthesised.group(1) if parenthesised else text
    text = _NUMBER_WORDS.get(text.lower(), text)
    options = re.compile(r"\b([A-Z])\.\s+([^\n]*)").findall(question)
    letters = {option: chr(ord("A") + i) for i, (_, option) in enumerate(options)}
    cleaned = re.sub(r"[^\w\s]", "", text).strip()
    if letters:
        match = re.search("|".join(re.escape(option) for option in letters), cleaned)
        if match and match.group(0) in letters:
            cleaned = letters[match.group(0)]
    return float(cleaned.lower().strip().rstrip(".") == answer.lower().strip())


def textvqa_hit(text: str, answers: list[str]) -> float:
    """TextVQA: the soft accuracy of the 10 annotators (leave one out, 3 matches is 1)."""
    processor = EvalAIAnswerProcessor()
    reply = processor(text)
    normalised = [processor(answer) for answer in answers]
    return _soft_accuracy(reply, normalised)
