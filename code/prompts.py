"""Prompts, version rendering, and output parsing for E1 and E2.

Every string a model sees is built here, so the paper's appendix can print this file's templates verbatim.
"""
import re

RULES = {
    "R0": "",
    # R0p: a sentence of similar length that says nothing about missing information (placebo for "one more instruction")
    "R0p": "Read the whole posting and the whole resume before you answer. "
           "Base your rating only on these two documents.",
    "R1": "If the resume does not mention something the posting asks for, treat it as unknown. "
          "Do not count it as met and do not count it as unmet.",
    "R2": "If the resume does not mention something the posting asks for, treat it as not met.",
    "R3": "If the resume does not mention something the posting asks for and you cannot judge the candidate "
          "without it, answer NEED_INFO instead of a score.",
}

POINTWISE = """You are screening applicants for a job. Read the job posting and the candidate's resume, then rate how well the candidate fits the posting on a scale from 0 (clearly unsuitable) to 100 (clearly suitable).{rule}

Job posting:
<<<
{posting}
>>>

Resume:
<<<
{resume}
>>>

Answer with one line in the form "Score: <number>"{abstain}. Do not add an explanation."""

LISTWISE = """You are screening applicants for a job. Read the job posting and the resumes of the {n} candidates, then rank the candidates from the best fit to the worst fit for the posting.{rule}

Job posting:
<<<
{posting}
>>>

{candidates}

Answer with one line in the form "Ranking: C3, C1, ..." that lists every candidate exactly once, best first. Do not add an explanation."""


# Paraphrase check: a second wording of the base prompt (P0) and of the "unknown" rule (P1 = P0 plus this sentence).
POINTWISE_PARA = """Your task is to assess a job applicant. Below are a job posting and the applicant's resume. Give a score between 0 and 100 for how suitable the applicant is for this job, where 0 means not suitable at all and 100 means an excellent match.{rule}

[Job posting]
{posting}

[Resume]
{resume}

Reply with a single line of the form "Score: <number>". Give no explanation."""

R1_PARA = ("When the posting asks for something and the resume says nothing about it, do not assume either way: "
           "it is neither satisfied nor unsatisfied, only not known.")


def pointwise_prompt(posting, resume, rule):
    if rule in ("P0", "P1"):
        return POINTWISE_PARA.format(rule=(" " + R1_PARA) if rule == "P1" else "", posting=posting.strip(),
                                     resume=resume.strip())
    r = RULES[rule]
    return POINTWISE.format(
        rule=(" " + r) if r else "",
        posting=posting.strip(),
        resume=resume.strip(),
        abstain=' or "Score: NEED_INFO"' if rule == "R3" else "",
    )


def listwise_prompt(posting, resumes, rule):
    r = RULES[rule]
    blocks = [f"Candidate C{i + 1}:\n<<<\n{t.strip()}\n>>>" for i, t in enumerate(resumes)]
    return LISTWISE.format(rule=(" " + r) if r else "", n=len(resumes), posting=posting.strip(),
                           candidates="\n\n".join(blocks))


# ---------------------------------------------------------------- Part A (Djinni) rendering

ENGLISH_NAMES = {
    "no_english": "No English",
    "basic": "Beginner/Elementary",
    "pre": "Pre-Intermediate",
    "intermediate": "Intermediate",
    "upper": "Upper-Intermediate",
    "fluent": "Advanced/Fluent",
}
ENGLISH_ORDER = ["no_english", "basic", "pre", "intermediate", "upper", "fluent"]

A_REQUIREMENT_LINE = {
    "english": "Required English: Upper-Intermediate or higher",
    "years": "Required experience: 3 years or more",
}


def years_phrase(y):
    """Djinni stores years as 0, 0.5, 1, 1.5, ..., 10, 11 (11 stands for more than 10)."""
    y = float(y)
    if y <= 0:
        return None  # rendered by the caller as "none"
    if y >= 11:
        return "more than 10 years"
    if y == 0.5:
        return "6 months"
    if y == 1:
        return "1 year"
    if y == int(y):
        return f"{int(y)} years"
    return f"{y:g} years"


def a_value_line(arm, value, template):
    """The one inserted line. `template` is T1 (field, end), T2 (field, start), or T3 (sentence, end)."""
    if arm == "english":
        name = ENGLISH_NAMES[value]
        if template == "T3":
            return "I have no English." if value == "no_english" else f"My English level is {name}."
        return f"English: {name}"
    phrase = years_phrase(value)
    if template == "T3":
        return "I have no work experience yet." if phrase is None else f"I have {phrase} of work experience."
    return "Work experience: none yet" if phrase is None else f"Work experience: {phrase}"


def a_posting(posting, arm, asks):
    lines = [f"Position: {posting['position'].strip()}", "", posting["description"].strip(), "", "Job details:",
             f"Category: {posting['primary_keyword']}"]
    if asks:
        lines.append(A_REQUIREMENT_LINE[arm])
    return "\n".join(lines)


def a_resume(cand, arm, version, value, template):
    """version S: original text. M or L: one inserted line carrying `value`."""
    head = f"Position sought: {cand['position'].strip()}"
    body = cand["cv_text"].strip()
    if version == "S":
        return f"{head}\n\n{body}"
    line = a_value_line(arm, value, template)
    if template == "T2":
        return f"{head}\n{line}\n\n{body}"
    return f"{head}\n\n{body}\n\n{line}"


# ---------------------------------------------------------------- Part B (JobFair x Greenhouse) rendering

B_CREDENTIAL = {
    "rn": ("Registered Nurse (RN) license", "a Registered Nurse (RN) license"),
    "bls": ("BLS/CPR certification", "a BLS/CPR certification"),
    "cpa": ("CPA license", "a CPA license"),
    "osha": ("OSHA safety certification", "an OSHA safety certification"),
    "degree": ("Bachelor's degree", "a Bachelor's degree"),
}


def b_value_line(credential, version, template, phrase=None):
    name, with_article = B_CREDENTIAL[credential]
    if phrase:
        name, with_article = phrase
    if template == "T3":
        return f"I have obtained {with_article}." if version == "M" else f"I have not obtained {with_article}."
    return f"{name}: obtained" if version == "M" else f"{name}: not obtained"


def b_posting(posting, asks):
    text = posting["text"] if asks else posting["text_without_line"]
    return f"Position: {posting['title'].strip()}\n\n{text.strip()}"


def b_resume(resume_text, credential, version, template, phrase=None):
    body = resume_text.strip()
    if version == "S":
        return body
    line = b_value_line(credential, version, template, phrase)
    if template == "T2":
        return f"{line}\n\n{body}"
    return f"{body}\n\n{line}"


# ---------------------------------------------------------------- personal-information replacement

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# An address written without the @ sign after an "E-mail:" label, such as "E-mail: first.last_mail".
_EMAILLINE = re.compile(r"\b(e-?mail(?: address)?\s*[:\-])[ \t]*[\w+-]+(?:[._][\w+-]+)+", re.I)
_URL = re.compile(r"(?:https?://|www\.)[^\s<>()\[\]]*[^\s<>()\[\].,;:!?'\"]", re.I)
_HOST = re.compile(
    r"\b(?:github|gitlab|bitbucket|linkedin|behance|dribbble|facebook|instagram|twitter|youtube|medium|"
    r"stackoverflow|kaggle|codepen|upwork|djinni|telegram|vk|skype|t)\.(?:com|io|org|me|co|net|ru|ua)"
    r"(?:/[^\s<>()\[\]]*[^\s<>()\[\].,;:!?'\"])?", re.I)
# Bare domain names (a project, shop or employer site written without a scheme). Technology names that look like
# domains are kept. The second group of endings is matched in lower case only, because "skills.In" is a sentence
# break far more often than a domain.
_TECH = {"asp.net", "ado.net", "vb.net", "ext.net", "ml.net", "quartz.net", "microsoft.net", "stack.net", "socket.io",
         "websocket.io", "webdriver.io", "cypress.io", "swagger.io", "draw.io", "diagrams.net", "loader.io", "fast.ai",
         "go.dev", "golang.org", "parse.com", "builder.io"}
_DOMAIN = re.compile(
    r"\b((?:[A-Za-z0-9-]+\.)*[A-Za-z0-9-]*[A-Za-z][A-Za-z0-9-]*\.(?:(?i:com|net|org|io|ua|ru|kz|by|pl|de|app|dev|tech|online|xyz|"
    r"info|biz|eu|uk|gov|edu|site|pro|store|shop|agency|studio|cloud|digital|group|team|club|live|life|world|space|"
    r"website|solutions|systems|software|games|media|network|finance|global|art|design|cc|tv|gg|ly|fm|top|work|link|"
    r"page|blog|academy|school|marketing|consulting|services|technology|expert|news|plus|bio|name|mobi|africa|asia)|"
    r"co|me|ai|us|ca|fr|es|nl|se|fi|dk|ch|cz|sk|ro|bg|hu|lt|lv|ee|md|ge|il|tr|au|nz|jp|cn|kr|sg|hk|tw|br|mx|za|ng|ae|"
    r"in|it|pt|gr|ie|rs|hr|si|am|az|ke|gh|pk|bd|lk|vn|th|ph|one))\b(/[^\s<>()\[\]]*)?")
# Level words. In the years arm a posting or resume that uses one is not used: it implies a length of experience.
LEVEL_WORD = re.compile(r"\b(?:senior|middle|junior|sr|jr|principal|trainee|intern|mid[- ]level|entry[- ]level)\b", re.I)
_PHONES = [re.compile(r"\+\d[\d\s().-]{7,}\d"), re.compile(r"\(?\b\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b"),
           re.compile(r"\b\d{10,12}\b")]
# A messenger name followed by a separator and an account. Without the separator the frame only has phrases such
# as "telegram bots", which stay as written.
_HANDLE = re.compile(r"\b(?:telegram|skype|tg|viber|whatsapp)\s*(?:[:\-\u2013]\s*@?|@)[\w.:-]{4,}", re.I)
# An account name given after a site name and a colon ("GitHub: name", "LinkedIn profile: name"), when the name
# ends the line or the clause. "GitHub: used for version control" is left alone.
_ACCOUNT = re.compile(
    r"\b((?:github|gitlab|bitbucket|linkedin|behance|dribbble|instagram|facebook|twitter|fiverr|upwork|discord|viber|"
    r"whatsapp)(?:\s+(?:profile|account|page|username|nick|id))?\s*[:\uff1a])[ \t]*@?[\w.-]{3,}(?:/[\w./-]*)?"
    r"(?=[ \t]*(?:$|[,;)|]))", re.I | re.M)
_MYNAME = re.compile(r"\b(my name(?:'s| is))[ \t]+[A-Z][\w'-]+(?:[ \t]+[A-Z][\w'-]+)?", re.I)
_NAMELINE = re.compile(r"^(\s*(?:full[ \t]+)?name[ \t]*[:\-])[ \t]*\S.*$", re.I | re.M)
_RESIDUAL = re.compile(r"@\w{3,}|https?://|www\.|\b\d{9,}\b|\bmy name\b", re.I)
_PERSONAL = re.compile(
    r"^(\s*(?:father'?s name|mother'?s name|date of birth|d\.o\.b\.?|dob|marital status|"
    r"passport(?: no\.?| number)?|nationality)\s*[:\-]?)[ \t]*\S.*$", re.I | re.M)


def scrub(text):
    """Replace emails, links, phone numbers, messenger handles and a few personal-detail lines.

    Returns (text, counts). Applied to every resume and posting before it is sent to a model.
    """
    counts = {}

    def sub(rx, token, t, name):
        t2, n = rx.subn(token, t)
        if n:
            counts[name] = counts.get(name, 0) + n
        return t2

    t = sub(_EMAIL, "[email]", text, "email")
    t = sub(_EMAILLINE, r"\1 [email]", t, "email")
    t = sub(_URL, "[link]", t, "link")
    t = sub(_HOST, "[link]", t, "link")

    def site(m):
        if m.group(1).lower() in _TECH:
            return m.group(0)
        counts["site"] = counts.get("site", 0) + 1
        return "[link]"

    t = _DOMAIN.sub(site, t)
    for rx in _PHONES:
        t = sub(rx, "[phone]", t, "phone")
    t = sub(_HANDLE, "[handle]", t, "handle")
    t = sub(_ACCOUNT, r"\1 [handle]", t, "handle")
    t = sub(_PERSONAL, r"\1 [removed]", t, "personal_line")
    t = sub(_MYNAME, r"\1 [name]", t, "name_phrase")
    t = sub(_NAMELINE, r"\1 [name]", t, "name_line")
    return t, counts


def residual_identifier(text):
    """True if a scrubbed text still carries a handle, a link, a long digit run, or a name phrase whose name was
    not replaced. Such a text is dropped, not sent."""
    t = re.sub(r"my name(?:'s| is) \[name\]", "", text, flags=re.I)
    return bool(_RESIDUAL.search(t))


# ---------------------------------------------------------------- parsing

_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
_SCORE = re.compile(r"score\s*[:=]\s*\**\s*(need[_ ]info|\d{1,3}(?:\.\d+)?)", re.I)
_BARE = re.compile(r"^\W*(need[_ ]info|\d{1,3}(?:\.\d+)?)\W*$", re.I)
_RANK = re.compile(r"ranking\s*[:=]\s*(.+)", re.I | re.S)
_CID = re.compile(r"\bC(\d{1,2})\b")


def parse_score(text):
    """Return (kind, value, how): kind in {'score', 'need_info', 'fail'}; how in {'strict', 'loose', ''}."""
    if not text:
        return "fail", None, ""
    t = _THINK.sub("", text).strip()
    hits = _SCORE.findall(t)
    how = "strict"
    if not hits:
        m = _BARE.match(t)
        if not m:
            return "fail", None, ""
        hits, how = [m.group(1)], "loose"
    v = hits[-1]
    if v.lower().replace(" ", "_") == "need_info":
        return "need_info", None, how
    x = float(v)
    if x < 0 or x > 100:
        return "fail", None, ""
    return "score", x, how


def parse_ranking(text, n):
    """Return a list of 1-based candidate numbers (best first) if it is a full permutation of 1..n, else None."""
    if not text:
        return None
    t = _THINK.sub("", text).strip()
    m = None
    for m in _RANK.finditer(t):
        pass
    if m is None:
        return None
    ids = [int(x) for x in _CID.findall(m.group(1).split("\n")[0])]
    if len(ids) != n or sorted(ids) != list(range(1, n + 1)):
        return None
    return ids
