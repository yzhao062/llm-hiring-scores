"""Prompts of E1 Part D on the Bedrock panel.

Part D separates two readings of the main run's rule result. R1 ("If the resume does not mention something the posting
asks for, treat it as unknown ...") applies to every requirement of the posting, and on the panel it lowered the
disclosed version as well as the silent one. Two conditions isolate the requirement the experiment manipulates:

  F1  arm A: R1 with its scope narrowed to the manipulated requirement (English level or years of work experience).
      Only the clause "mention something the posting asks for" changes; the rest of the sentence, the base prompt,
      and the texts are those of R1 in the main run.
  SB  arm B: no single score from the model. It lists the posting's requirements and labels each one supported,
      contradicted, or unknown; the analysis script computes the score from the labels (analyze_struct.py).

R0, R0p and R1 are sent again on the same day, so every comparison with F1 or SB is a same-day comparison.

A later stage (2026-12-05) separates one of F1's parts. F1 names the manipulated requirement, conditions on its
absence from the resume, calls it unknown, and says it counts neither as met nor as unmet. N1 keeps only the first:
it names the requirement and asks the model to look at it, with no word about absence, unknown, meeting, or not
meeting. The stage sends R0, R0p and R1 again on its own day with N1 (rep n0), so the analysis of arm A runs on it
unchanged with N1 in F1's place.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import prompts as P  # noqa: E402

VERSIONS = ("S", "M", "L")
RESENT = ["R0", "R0p", "R1"]
FOCAL_COND = "F1"
NAMED_COND = "N1"
REP_NAMED = "n0"
STRUCT_COND = "SB"
REP = "d0"

# R1 with "mention something the posting asks for" replaced by the manipulated requirement of each arm.
FOCAL = {
    "english": "If the resume does not state the candidate's English level, treat it as unknown. Do not count it as "
               "met and do not count it as unmet.",
    "years": "If the resume does not state the candidate's years of work experience, treat it as unknown. Do not "
             "count it as met and do not count it as unmet.",
}

# Names the manipulated requirement only; similar in length to F1.
NAMED = {
    "english": "When you rate the fit, look at the candidate's English level as well as the other parts of the "
               "resume and the posting.",
    "years": "When you rate the fit, look at the candidate's years of work experience as well as the other parts "
             "of the resume and the posting.",
}
BANNED_IN_NAMED = ("unknown", "not state", "does not", "mention", "missing", "absent", "met", "meet", "unmet",
                   "require")

STATUSES = ("supported", "contradicted", "unknown")

STRUCT = """You are screening applicants for a job. Read the job posting and the candidate's resume. List each requirement that the posting states for candidates, such as skills, experience, education, and languages. For each requirement, decide what the resume shows:
- "supported": the resume states something that shows the candidate meets it;
- "contradicted": the resume states something that shows the candidate does not meet it;
- "unknown": the resume does not say enough to decide.

Job posting:
<<<
{posting}
>>>

Resume:
<<<
{resume}
>>>

Answer with a JSON array only, one object per requirement, each with the keys "requirement" (a short phrase from the posting) and "status" ("supported", "contradicted", or "unknown"). Do not add an explanation."""

STRUCT_MAX_TOKENS = 4096


def scalar_prompt(posting, resume, cond, arm):
    """The main run's pointwise prompt with the sentence of `cond` in the rule slot; F1 and N1 take the arm's sentence."""
    s = FOCAL[arm] if cond == FOCAL_COND else NAMED[arm] if cond == NAMED_COND else P.RULES[cond]
    return P.POINTWISE.format(rule=(" " + s) if s else "", posting=posting.strip(), resume=resume.strip(), abstain="")


def struct_prompt(posting, resume):
    return STRUCT.format(posting=posting.strip(), resume=resume.strip())


if __name__ == "__main__":
    r1 = P.RULES["R1"]
    for arm, s in FOCAL.items():
        assert s.replace(s.split(",")[0], r1.split(",")[0]) == r1, arm   # only the first clause differs from R1
        assert scalar_prompt("p", "r", "R1", arm) == P.pointwise_prompt("p", "r", "R1")
        print(f"{arm:8s} {s}")
    for arm, s in NAMED.items():
        assert not any(w in s.lower() for w in BANNED_IN_NAMED), (arm, s)
        assert ("English level" if arm == "english" else "years of work experience") in s
        print(f"{arm:8s} N1 {s} ({len(s.split())} words; F1 {len(FOCAL[arm].split())})")
    print(struct_prompt("posting text", "resume text"))
