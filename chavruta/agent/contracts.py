"""Typed stage outputs (port of galt-agent-pi src/contracts.ts, re-cut for the Talmud).

Each model stage must return one of these through a `submit_analysis` tool call; a result
that fails validation gets one corrective retry, then fails visibly.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

MoveKind = Literal[
    "mishnah",      # the Mishnah being discussed
    "baraita",      # a tannaitic source quoted in the Gemara ("tanya", "tanu rabbanan")
    "verse",        # a verse quoted as a source
    "statement",    # a teaching (memra) stated by a sage
    "question",     # an inquiry that seeks information
    "challenge",    # kushya: an objection from a source or logic
    "answer",       # teirutz: a reply to a question or challenge
    "support",      # raya / tanya nami: a source brought in support
    "refutation",   # teyuvta / a challenge that is not answered, or a rejection of a proof
    "resolution",   # the sugya's conclusion of a thread
    "teiku",        # left unresolved
    "story",        # narrative (aggadah, ma'aseh)
    "other",
]
Era = Literal["tanna", "amora", "stam", "unknown"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Move(Strict):
    id: str = Field(pattern=r"^M[1-9][0-9]*$")
    segment_ref: str = Field(description="Ref of the segment this move is in, exactly as given in the input")
    kind: MoveKind
    speaker: str = Field(description='Sage in English transliteration as en_literal names him (e.g. "Rabbi Eliezer", '
                                     '"the Rabbis", "Rabban Gamliel", "Rava"), or "stam" for an anonymous voice')
    speaker_era: Era
    in_the_name_of: list[str] = Field(default_factory=list, description="Sages the speaker transmits from "
                                      "('Rabbi Zerika said that Rabbi Ami said …': speaker Rabbi Zerika, in_the_name_of ['Rabbi Ami', …])")
    quote_aramaic: str = Field(description="Exact contiguous substring of that segment's `aramaic`, 2-25 words")
    quote_en: str = Field(default="", description="Exact contiguous substring of that segment's `en_literal`, or empty")
    summary: str = Field(description="One sentence in your own words: what this move does")
    responds_to: list[str] = Field(default_factory=list, description="Ids of earlier moves this move answers, challenges, supports or resolves")
    cites: list[str] = Field(default_factory=list, description="Sources the move quotes, as named in the text (e.g. 'Deuteronomy 6:7', 'the Mishnah')")


class Thread(Strict):
    id: str = Field(pattern=r"^T[1-9][0-9]*$")
    question: str = Field(description="The question this thread of the sugya is about")
    move_ids: list[str]


class SugyaMap(Strict):
    topic: str = Field(description="What the passage is about, one line")
    moves: list[Move]
    threads: list[Thread]


class Position(Strict):
    holder: str = Field(description='Sage holding the view, in English transliteration as for Move.speaker, or "stam"')
    holder_era: Era
    view: str
    move_ids: list[str]


class Dispute(Strict):
    id: str = Field(pattern=r"^D[1-9][0-9]*$")
    question: str
    positions: list[Position] = Field(min_length=2)
    status: Literal["resolved", "stands", "teiku", "reconciled_by_distinction", "unclear"]
    resolution: str = Field(description="How the sugya itself concludes, in its own terms. Not a ruling.")
    resolution_move_ids: list[str] = Field(default_factory=list)
    distinction: str = Field(default="", description="When the conflict is only apparent: the distinction in case, scope or time the Gemara uses (ukimta)")


class Term(Strict):
    term: str = Field(description="Transliterated term, e.g. 'tzeit hakokhavim', 'harchakah min ha-aveirah', 'teyuvta'")
    kind: Literal["concept", "formula"] = Field(
        description="concept: halakhic or conceptual vocabulary the sugya turns on (teruma, tzeit hakokhavim, "
                    "ashmura); formula: the Talmud's argument formulas (ka mashma lan, i ba'it eima, teyuvta)")
    aramaic: str = Field(description="The term exactly as it appears in the Aramaic")
    meaning_here: str
    defined_by: str | None = Field(default=None, description="Sage or commentator whose specific definition of this term is given here, in English transliteration, or null if shared/unattributed")
    move_ids: list[str]


class DisputeMap(Strict):
    disputes: list[Dispute]
    terms: list[Term]


# moves that derive a point; questions, stories, verses and Mishnah citations are inputs, not inferences
INFERENCE_MOVE_KINDS = {"statement", "baraita", "challenge", "answer", "support", "refutation", "resolution"}

InferenceKind = Literal[
    "kal_vachomer", "gezeirah_shavah", "binyan_av", "hekesh", "semukhim", "derasha_other",
    "sevara", "from_authoritative_source", "contradiction_between_sources", "ukimta", "other",
]


class KalVachomerForm(Strict):
    minor_case: str = Field(description="The lenient / minor case (kal) from which the inference argues")
    major_case: str = Field(description="The stringent / major case (chomer) to which the inference extends")
    minor_ruling: str = Field(description="The rule known to hold in the minor case")
    derived_ruling: str = Field(description="The rule inferred for the major case")
    exceeds_source: bool = Field(description="True if derived_ruling is stricter than minor_ruling (triggers the dayo limit)")
    dayo_objection_raised: bool = Field(default=False, description="True if a move in the passage explicitly invokes dayo against this inference")


class Inference(Strict):
    move_id: str
    kind: InferenceKind
    premise_move_ids: list[str] = Field(default_factory=list)
    explanation: str
    valid_by_its_own_rules: Literal["yes", "no", "contested", "unclear"]
    dayo_applies: bool | None = Field(default=None, description="For kal_vachomer only: does the dayo limit constrain the conclusion; null for all other kinds")
    kal_vachomer: KalVachomerForm | None = Field(default=None, description="Required when kind is kal_vachomer; null otherwise")
    shared_word: str | None = Field(default=None, description="For gezeirah_shavah: exact shared Hebrew/Aramaic word linking the two verses, copied from the passage; null otherwise")
    common_feature: str | None = Field(default=None, description="For binyan_av: the shared characteristic (tzad hashaveh) generalizing from the source case; null otherwise")
    distinction: str | None = Field(default=None, description="For ukimta: the case, scope or time restriction resolving the conflict; null otherwise")


class InferenceAudit(Strict):
    inferences: list[Inference]


class Synthesis(Strict):
    summary: str = Field(description="3-6 sentences: the question, the positions, how the passage resolves. No halakhic ruling.")
    open_questions: list[str] = Field(default_factory=list)
    reading_notes: list[str] = Field(default_factory=list, description="Where this analysis is interpretive, uncertain or depends on the translation")


class SugyaStart(Strict):
    start_ref: str = Field(description="Ref of the first segment of this sugya, exactly as given")
    title: str = Field(description="The question or topic the sugya pursues, one line")


class SugyaSplit(Strict):
    sugyot: list[SugyaStart] = Field(min_length=1)
