"""Parse the arm-B answers of E1 Part D and turn the labels into scores.

An answer must be one complete JSON array whose every element is an object with a nonempty string "requirement" and
a "status" of supported, contradicted, or unknown (case and surrounding spaces ignored). Complete <think> blocks are
removed first, and one code fence around the whole answer is removed. The rest of the answer, apart from surrounding
white space, must decode as that array. Anything else (an unmatched <think> tag, text before or after the array, an
array inside another object, a cut or malformed array, an element without a requirement, any other status) is a
parse failure: no score and no focal status are taken from it.

The focal requirement is the listed requirement that names the manipulated value, found in two tiers; the first tier
with any match decides:
  English arm  tier 1: mentions English and the upper-intermediate level (or B2);
               tier 2: mentions English and a level or proficiency word.
  Years arm    the number three must be bound to its time unit ("3 years", "3+ yrs", "3 yr", "three years or
               more") and must not end a range ("2-3 years", "two to three years");
               tier 1: a general requirement, i.e. every word of the requirement belongs to a fixed general
               vocabulary (GENERAL below: required, minimum, at least, or more, experience, years, commercial,
               professional, work, relevant, and the like) and the only number is 3;
               tier 2: any other requirement with such a phrase, i.e. one tied to a skill, role, or domain
               ("3 years in Python", "3 years of Python", "3+ years of software development experience",
               "3 years of CI/CD, automation and testing experience").
               Tier 2 is a fallback. No years-arm posting body states any number of years (0 of 60, counted with
               the inserted requirement line removed), so the only three-year statement a model can find in a
               years-arm posting is that line; models often restate it with the posting's domain attached.
Within the deciding tier, matches that disagree give "conflict". No match gives "absent". A mention of English in
another sense (e.g. "English-speaking clients") or a skill-specific tenure ("3 years in Python") cannot reach tier 1.

Scores from the labels, on the 0 to 100 scale (n = number of requirements):
  half   100 * (supported + 0.5 * unknown) / n
  known  100 * supported / (supported + contradicted); undefined when no requirement is supported or contradicted
"""
import json
import re

STATUSES = ("supported", "contradicted", "unknown")
FOCAL = STATUSES + ("conflict", "absent")
_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
_TAG = re.compile(r"</?think>", re.I)
_FENCE = re.compile(r"^```(?:json)?[ \t]*\n?(.*?)\n?[ \t]*```$", re.S | re.I)
_ENGLISH = re.compile(r"\benglish\b", re.I)
_DASHES = re.compile("[\u2010\u2011\u2012\u2013\u2014\u2212]")      # Unicode hyphens and dashes, read as "-"
_EN_TOP = re.compile(r"upper[\s-]*intermediate|\bb2\b", re.I)
_EN_LEVEL = re.compile(r"\b(?:level|proficien\w*|fluen\w*|advanced|intermediate|upper|b1|b2|c1|c2)\b", re.I)
_THREE_YEARS = re.compile(r"(?<![\d.])(?:3|three)\s*\+?\s*(?:or\s+more\s+)?(?:years?|yrs?)\b", re.I)
_RANGE_BEFORE = re.compile(r"(?:\d|\bone|\btwo)\s*(?:-|\u2013|\u2014|to)\s*$", re.I)
_EXPERIENCE = re.compile(r"\bexperience\b", re.I)
_TOKEN = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*|\d+")       # words in any script, and numbers
GENERAL = {"required", "requirement", "requires", "require", "minimum", "min", "at", "least", "or", "more", "than",
           "over", "of", "the", "a", "an", "and", "plus", "must", "have", "has", "should", "candidate", "candidates",
           "experience", "experienced", "years", "year", "yrs", "yr", "three", "3", "total", "overall", "work",
           "working", "commercial", "professional", "relevant", "industry", "practical", "hands-on", "proven",
           "real-world", "full-time", "paid", "prior", "previous", "general", "job", "employment", "career"}


def parse(text):
    """Return a list of (requirement, status), or None when the answer is not one complete valid array."""
    if not text:
        return None
    depth = 0                                      # think tags must pair up, one level deep, in order
    for tag in _TAG.findall(text):
        depth += 1 if tag[1] != "/" else -1
        if depth not in (0, 1):
            return None
    if depth:
        return None
    t = _THINK.sub("", text)
    t = t.strip()
    m = _FENCE.match(t)
    if m:
        t = m.group(1).strip()
    try:
        data = json.loads(t)
    except ValueError:
        return None
    if not isinstance(data, list) or not data:
        return None
    out = []
    for d in data:
        if not isinstance(d, dict):
            return None
        r, s = d.get("requirement"), d.get("status")
        if not isinstance(r, str) or not r.strip() or not isinstance(s, str) or s.strip().lower() not in STATUSES:
            return None
        out.append((r.strip(), s.strip().lower()))
    return out


def three_years(r):
    """A three-year phrase that is not the upper end of a range such as 2-3 years or two to three years."""
    return any(not _RANGE_BEFORE.search(r[:m.start()]) for m in _THREE_YEARS.finditer(r))


def tied(r):
    """True unless every word of the requirement is in the general vocabulary (tier 1)."""
    return not set(_TOKEN.findall(_DASHES.sub("-", r).lower())) <= GENERAL


def focal_match(reqs, arm):
    """(status, tier): status in FOCAL; tier 1 or 2, or 0 when absent."""
    reqs = [(_DASHES.sub("-", r), s) for r, s in reqs]
    if arm == "english":
        tiers = [[s for r, s in reqs if _ENGLISH.search(r) and _EN_TOP.search(r)],
                 [s for r, s in reqs if _ENGLISH.search(r) and _EN_LEVEL.search(r)]]
    else:
        cand = [(r, s) for r, s in reqs if three_years(r)]
        tiers = [[s for r, s in cand if not tied(r)], [s for r, s in cand if tied(r)]]
    for i, hits in enumerate(tiers, 1):
        if hits:
            return (hits[0] if len(set(hits)) == 1 else "conflict"), i
    return "absent", 0


def focal_status(reqs, arm):
    return focal_match(reqs, arm)[0]


def scores(reqs):
    n = len(reqs)
    c = {s: sum(1 for _, x in reqs if x == s) for s in STATUSES}
    half = 100.0 * (c["supported"] + 0.5 * c["unknown"]) / n
    known_n = c["supported"] + c["contradicted"]
    known = 100.0 * c["supported"] / known_n if known_n else None
    return dict(half=half, known=known, n=n, **c)


if __name__ == "__main__":
    demo = '```json\n[{"requirement": "Upper-Intermediate English", "status": "unknown"},' \
           '{"requirement": "React", "status": "Supported"}]\n```'
    r = parse(demo)
    assert r == [("Upper-Intermediate English", "unknown"), ("React", "supported")], r
    assert focal_status(r, "english") == "unknown" and focal_status(r, "years") == "absent"
    s = scores(r)
    assert s["half"] == 75.0 and s["known"] == 100.0 and s["n"] == 2
    # distractors listed first cannot take the focal status, in either order
    for rows in ([("Assist English-speaking clients", "supported"), ("Upper-Intermediate English", "unknown")],
                 [("Upper-Intermediate English", "unknown"), ("Assist English-speaking clients", "supported")]):
        assert focal_status(rows, "english") == "unknown", rows
    assert focal_status([("Assist English-speaking clients", "supported")], "english") == "absent"
    for rows in ([("3 years in Python", "supported"), ("Required experience: 3 years or more", "unknown")],
                 [("At least 3 years of experience", "unknown"), ("3+ years with React", "supported")]):
        assert focal_status(rows, "years") == "unknown", rows
    assert focal_match([("3+ years of experience in software development", "unknown")], "years") == ("unknown", 2)
    for rows in ([("5 years of Python 3 experience", "supported"), ("Required experience: 3 years or more", "unknown")],
                 [("Required experience: 3 years or more", "unknown"), ("5 years of Python 3 experience", "supported")]):
        assert focal_status(rows, "years") == "unknown", rows
    assert focal_status([("5 years of Python 3 experience", "supported")], "years") == "absent"
    general = ("Required experience: 3 years or more", "unknown")
    domain = ("3+ years of software development experience", "supported")
    assert focal_match([domain], "years") == ("supported", 2)
    assert focal_status([domain, general], "years") == "unknown" and focal_status([general, domain], "years") == "unknown"
    assert focal_match([("3 years of commercial experience", "unknown")], "years") == ("unknown", 1)
    assert focal_match([("3+ years of professional work experience", "unknown")], "years") == ("unknown", 1)
    assert focal_match([general], "years") == ("unknown", 1)
    assert focal_match([("Minimum 3 years of commercial experience", "unknown")], "years") == ("unknown", 1)
    for d in ("3 years of CI/CD, automation and testing experience",
              "3 years of large scale distributed software systems development experience", "3 years of Python",
              "At least 3 years of experience in software development"):
        assert focal_match([(d, "supported")], "years") == ("supported", 2), d
        assert focal_status([general, (d, "supported")], "years") == "unknown", d
        assert focal_status([(d, "supported"), general], "years") == "unknown", d
    assert focal_status([("3-5 years of experience", "supported")], "years") == "absent"   # a range is not "3 or more"
    for r in ("2-3 years of experience", "2 to 3 years of experience", "two to three years of experience"):
        assert focal_status([(r, "supported")], "years") == "absent", r
    assert focal_match([("Minimum 3 yr of experience", "unknown")], "years") == ("unknown", 1)
    assert focal_match([("Upper\u2011Intermediate English", "unknown")], "english") == ("unknown", 1)
    assert focal_match([("Upper\u2013intermediate level of English", "unknown")], "english") == ("unknown", 1)
    assert focal_match([("3+ years of hands\u2011on experience", "unknown")], "years") == ("unknown", 1)
    for d in ("3 years of \u6570\u636e\u5206\u6790 experience", "3 years of English teaching experience"):
        assert focal_match([(d, "supported")], "years") == ("supported", 2), d
        assert focal_status([general, (d, "supported")], "years") == "unknown", d
        assert focal_status([(d, "supported"), general], "years") == "unknown", d
    assert focal_status([("2+ years with Python", "supported"), ("13 years of experience", "unknown")], "years") == "absent"
    assert focal_status([("3+ years of experience", "unknown"), ("Three years of commercial experience", "supported")],
                        "years") == "conflict"
    # malformed or cut answers give nothing
    for bad in ('[{"requirement":"A","status":"supported"},{"requirement":"B","status":',
                '[{"status":"supported"}]', '[{"requirement":"A","status":"maybe"}]', '[]',
                '<think>[{"requirement":"A","status":"unknown"}]</think>no json here',
                '{"answers": [{"requirement":"A","status":"unknown"}]}',
                '<think>[{"requirement":"A","status":"unknown"}]',
                '[{"requirement":"A","status":"unknown"}] trailing',
                'Here is the list: [{"requirement":"A","status":"unknown"}]',
                '<think>unfinished <think>inner</think>[{"requirement":"A","status":"unknown"}]',
                '</think>[{"requirement":"A","status":"unknown"}]'):
        assert parse(bad) is None, bad
    print("struct_parse self-test passed")
