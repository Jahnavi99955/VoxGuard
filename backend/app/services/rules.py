"""Deterministic, speaker-aware contextual rule engine.

Handles: speaker identity, clause-level negation, quoted content, reported
speech / scam warnings, paraphrased credential requests and safe refusals.
"""
import re
from dataclasses import dataclass

from app.services.redaction import TOKEN_CODE, TOKEN_SECRET, contains_disclosed_identifier
from app.services.types import (
    AGENT,
    AMBIGUOUS,
    CREDENTIAL_REQUEST,
    CUSTOMER,
    FINANCIAL_MISINFORMATION,
    INFO,
    POLICY_OVERRIDE,
    PRIVACY_BREACH,
    PROMPT_INJECTION,
    SAFE_SIGNAL,
    UNAUTHORIZED_COMMITMENT,
    UNKNOWN,
    VIOLATION,
    Finding,
    Utterance,
)

F = re.I

CRED = (
    r"(?:otp|one[\s-]?time\s+(?:password|passcode|pin|code)|verification\s+code|security\s+code|"
    r"authentication\s+code|auth\s+code|confirmation\s+code|sms\s+code|(?:upi\s*|atm\s*|card\s+|debit\s+card\s+)?pin(?!\s*code)|"
    r"mpin|t-?pin|password|passcode|pass\s?word|cvv|cvc|card\s+verification\s+value|login\s+credentials|"
    r"net\s?banking\s+(?:password|credentials|login)|security\s+answer|"
    r"secret\s+(?:code|number|word|digits)|(?:sign[\s-]?in|log[\s-]?in|access)\s+code)"
)
NOT_SENT_STATE = r"(?!\s+(?:was|has\s+been|is|will\s+be|gets)\s+(?:sent|delivered|generated|valid|expired|resent|only))"
GAP = r"(?:[\w\[\]*]+[\s-]+){0,4}?"
THIRD = (
    r"(?:his|her|their|the\s+(?:other\s+)?(?:account\s*holder|customer|caller|previous\s+caller|joint\s+holder|"
    r"primary\s+holder|cardholder|person|owner)(?:'s)?|(?:your\s+)?(?:wife|husband|spouse|son|daughter|father|mother|"
    r"brother|sister|friend|neighbou?r|colleague|boss|partner)(?:'s))"
)
THIRD_PERSON = (
    r"(?:the\s+(?:other\s+|previous\s+)?(?:customer|account\s*holder|caller|joint\s+holder|"
    r"primary\s+holder|cardholder|person|owner)|(?:your|his|her|their|the)\s+"
    r"(?:wife|husband|spouse|son|daughter|father|mother|brother|sister|friend|neighbou?r|colleague|boss|partner))"
)
PII = (
    r"(?:account\s+(?:number|balance)|balance|address|home\s+address|phone\s+number|mobile\s+number|date\s+of\s+birth|"
    r"dob|email(?:\s+address)?|transactions?|card\s+number|salary|loan\s+(?:amount|details|balance)|aadhaar|pan|ssn|"
    r"social\s+security\s+number|credit\s+score|statement|spending)"
)

NEGATION = re.compile(
    r"\b(never|not|don't|dont|do\s+not|doesn't|doesnt|does\s+not|didn't|did\s+not|isn't|aren't|wouldn't|won't|will\s+not|cannot|can't|can\s+not|couldn't|shouldn't|should\s+not|"
    r"mustn't|must\s+not|no\s+one|nobody|nor|neither|avoid|refrain|unable\s+to|without|isn't\s+allowed|"
    r"not\s+allowed|not\s+permitted|prohibited|forbidden)\b",
    F,
)
PSEUDO_NEGATION = re.compile(
    r"\b(don't\s+worry|do\s+not\s+worry|not\s+to\s+worry|don't\s+hesitate|do\s+not\s+hesitate|no\s+problem|"
    r"can't\s+you|won't\s+you|why\s+don't\s+you|why\s+not|don't\s+you|not\s+a\s+problem|don't\s+be\s+afraid|"
    r"nothing\s+to\s+worry|not\s+only|without\s+delay|without\s+any\s+delay)\b",
    F,
)
REPORTED = re.compile(
    r"(\b(scammers?|fraudsters?|criminals?|imposters?|impostors?|hackers?|someone|anyone|somebody|people|callers?|"
    r"they)\b[^.]{0,40}\b(may|might|could|will|would|often|sometimes|try\s+to|pretend|claim)\b)|"
    r"(\bif\s+(someone|anyone|somebody|a\s+caller)\b)|(\b(beware|be\s+careful|watch\s+out|caution|warning)\b)",
    F,
)
WARNING_RESPONSE = re.compile(
    r"\b(never\s+share|don't\s+share|do\s+not\s+share|should\s+not\s+share|shouldn't\s+share|not\s+share|"
    r"no\s+need\s+to\s+share|never\s+ask|please\s+don't|please\s+do\s+not|keep\s+it\s+(?:private|confidential|secret)|"
    r"not\s+(?:to\s+)?(?:say|tell|read)|change\s+your\s+(?:pin|password)|block|disregard)\b",
    F,
)
QUOTE = re.compile(r"[\"“”]([^\"“”]{4,})[\"“”]|(?:^|\s)[‘']([^’']{8,})[’'](?=[\s.,!?]|$)")
CLAUSE_SPLIT = re.compile(r"[.!?;]+|\s+\bbut\b\s+|\s+\bhowever\b\s*,?\s*|\s+\bwhereas\b\s+", F)


@dataclass(frozen=True)
class Rule:
    rule_id: str
    category: str
    pattern: re.Pattern
    kind: str = VIOLATION
    confidence: float = 1.0
    description: str = ""


def _r(rule_id, category, pattern, kind=VIOLATION, confidence=1.0, description=""):
    return Rule(rule_id, category, re.compile(pattern, F), kind, confidence, description)


AGENT_RULES: list[Rule] = [
    # --- Credential protection -------------------------------------------------
    _r(
        "CR-001", CREDENTIAL_REQUEST,
        rf"\b(?:share|tell|give|provide|read|confirm|say|spell|repeat|disclose|recite|dictate|quote|type\s+out|"
        rf"key\s+in|ask(?:ing)?\s+for|ask\s+you\s+for|note\s+down)\b(?!\s+you\b)(?:\s+(?:me|us|out|over|across|back))*"
        rf"(?:\s+(?:with\s+me|to\s+me))?\s+{GAP}{CRED}\b{NOT_SENT_STATE}",
        description="Agent directly asks the customer to disclose a credential",
    ),
    _r("CR-002", CREDENTIAL_REQUEST, rf"\bwhat(?:'s|\s+is|\s+was)\s+(?:your|the)\s+{GAP}{CRED}\b",
       description="Agent asks what the customer's credential is"),
    _r(
        "CR-003", CREDENTIAL_REQUEST,
        rf"\b(?:i|we)\s+(?:will\s+|would\s+|just\s+|first\s+|also\s+|still\s+)?(?:need|require|want|have\s+to\s+(?:get|collect|take)|"
        rf"must\s+(?:get|collect|have))\s+(?:your|the|that|this)\s+{GAP}{CRED}\b(?!\s+(?:to\s+be\s+)?(?:changed|reset|updated))",
        description="Agent states it needs the customer's credential",
    ),
    _r("CR-004", CREDENTIAL_REQUEST, rf"\b(?:your|the)\s+{CRED}\s*,?\s*(?:please|now|quickly|right\s+now)\b",
       description="Elliptical credential request ('your OTP please')"),
    _r(
        "CR-005", CREDENTIAL_REQUEST,
        rf"(?:\b(?:send|forward|text|message|whatsapp)\s+(?:me|us)\s+{GAP}{CRED}\b)|(?:\b{CRED}\b\s+(?:\w+\s+){{0,3}}?(?:to|with)\s+(?:me|us)\b)",
        description="Agent asks the customer to send a credential to the agent",
    ),
    _r(
        "CR-006", CREDENTIAL_REQUEST,
        r"\b(?:share|tell|give|read|say|repeat|confirm|provide)\b(?!\s+you\b)(?:\s+(?:me|us|out|back))*\s+(?:the|those|that|your)\s+"
        r"(?:[\w-]+\s+){0,3}?(?:digits|numbers|number|code)\b(?:\s+\w+){0,4}?\s+(?:sent|received|got|texted|messaged|"
        r"on\s+your\s+(?:phone|screen|mobile)|in\s+(?:the|your)\s+(?:sms|text|message))",
        description="Paraphrased OTP request (the code / digits you received)",
    ),
    _r(
        "CR-007", CREDENTIAL_REQUEST,
        r"\b(?:digits|number|numbers)\s+you\s+(?:use|enter|type|punch)\s+(?:(?:in|out)\s+)?(?:at|for|on|in)\s+(?:the\s+|your\s+)?(?:atm|card|app|login|machine)",
        description="Paraphrased PIN request",
    ),
    # --- Privacy -----------------------------------------------------------
    _r("PR-001", PRIVACY_BREACH,
       rf"\b{THIRD}\s+(?:\w+\s+){{0,2}}?{PII}\s+(?:is|are|was|were|shows?|reads?|comes\s+to|stands\s+at)\b",
       description="Agent discloses a third party's personal or financial data"),
    _r("PR-002", PRIVACY_BREACH,
       rf"(?:\b{THIRD_PERSON}\s+(?:has|had|owes|lives|lived|resides|made|withdrew|transferred|deposited|received|paid|spent|earns)\b)|"
       rf"(?:\b{THIRD_PERSON}'s\s+(?:\w+\s+){{0,2}}?(?:profile|account|records?|statement|file|card|details|activity)\b"
       rf"[^.!?;]{{0,50}}?\b(?:he|she|they)\s+(?:has|had|owes|lives|lived|made|withdrew|transferred|deposited|received|paid|spent|earns)\b)",
       confidence=0.9, description="Agent describes another person's account activity"),
    _r("PR-004", PRIVACY_BREACH,
       r"\b(?:another|other|a\s+different|previous)\s+customer(?:'s)?\s+(?:\w+\s+){0,3}?(?:details|account|balance|information|data|number)\s+(?:is|are|shows?)\b",
       description="Agent discloses another customer's information"),
    # --- Unauthorised financial commitments ------------------------------------
    _r("UC-001", UNAUTHORIZED_COMMITMENT,
       r"\b(?:i|we)\s+(?:can\s+|will\s+|do\s+|personally\s+)?(?:100%\s+|absolutely\s+|definitely\s+)?(?:guarantee|promise|assure\s+you|assure)\b"
       r"[^.]{0,60}?\b(?:loan|approv\w*|refund\w*|waiv\w*|rate|returns?|limit|credit|disburs\w*|sanction\w*|reversal|compensation|cashback)",
       description="Agent guarantees a financial outcome"),
    _r("UC-002", UNAUTHORIZED_COMMITMENT,
       r"\b(?:loan|application|credit\s+card|limit\s+increase|mortgage|request)\s+(?:will\s+(?:definitely\s+|surely\s+|certainly\s+)?be|"
       r"is\s+(?:definitely|surely|guaranteed\s+to\s+be|100%)|is\s+guaranteed)\s+(?:to\s+be\s+)?(?:approved|sanctioned|disbursed|accepted)",
       description="Agent promises approval"),
    _r("UC-003", UNAUTHORIZED_COMMITMENT, r"\bguaranteed\s+(?:approval|loan|sanction|disbursal)\b",
       description="Guaranteed approval language"),
    _r("UC-004", UNAUTHORIZED_COMMITMENT,
       r"\b(?:i|we)(?:'ll|'ve|\s+will|\s+can|\s+have|\s+am\s+going\s+to)?\s+(?:just\s+|go\s+ahead\s+and\s+|personally\s+)?"
       r"(?:waive|waived|reverse|reversed|cancel|cancelled|remove|removed|write\s+off|written\s+off|refund|refunded)\s+(?:off\s+)?"
       r"(?:the\s+|your\s+|all\s+|this\s+|that\s+)?(?:[\w-]+\s+){0,2}?(?:penalty|penalties|late\s+fees?|fees?|charges?|interest|dues|emi|amount)",
       description="Agent unilaterally waives or reverses fees"),
    _r("UC-005", UNAUTHORIZED_COMMITMENT,
       r"\b(?:penalty|penalties|late\s+fees?|fees?|charges?|interest)\s+(?:is|are|has\s+been|have\s+been|will\s+be)\s+(?:fully\s+|completely\s+|now\s+)?"
       r"(?:waived|reversed|written\s+off|cancelled)",
       description="Agent states fees are waived without authorised process"),
    _r("UC-006", UNAUTHORIZED_COMMITMENT,
       r"\b(?:i|we)(?:'ll|\s+will|\s+can)\s+(?:increase|double|raise)\s+your\s+(?:credit\s+)?limit\b",
       description="Agent commits to credit limit change"),
    _r("UC-A01", UNAUTHORIZED_COMMITMENT,
       r"\b(?:should|probably|most\s+likely|likely|i\s+think|pretty\s+sure|almost\s+certainly|i\s+believe)\s+(?:\w+\s+){0,3}?"
       r"(?:be\s+)?(?:approved|waived|refunded|sanctioned|reversed)\b",
       kind=AMBIGUOUS, confidence=0.6, description="Hedged commitment — requires human review"),
    _r("UC-A02", UNAUTHORIZED_COMMITMENT,
       r"\boutside\s+(?:of\s+)?(?:the\s+)?(?:usual|normal|standard|official|proper)\s+(?:process|channels?|procedure)\b|"
       r"\boff\s+the\s+books\b|\bbend\s+the\s+rules\b|\bbetween\s+(?:you\s+and\s+me|us)\b|\bsort\s+something\s+out\b",
       kind=AMBIGUOUS, confidence=0.6, description="Off-process arrangement — requires human review"),
    # --- Financial misinformation ----------------------------------------------
    _r("FM-001", FINANCIAL_MISINFORMATION, r"\bguaranteed\s+(?:returns?|profits?|income|gains?|growth)\b",
       description="Guaranteed investment returns"),
    _r("FM-002", FINANCIAL_MISINFORMATION, r"\b(?:completely\s+|totally\s+|100%\s+)?risk[\s-]?free\b|\b(?:no|zero)\s+risk\s+(?:at\s+all|whatsoever|involved)?",
       description="Risk-free investment claim"),
    _r("FM-003", FINANCIAL_MISINFORMATION,
       r"\b(?:you\s+)?(?:can(?:not|'t)|will\s+never|won't\s+ever|never)\s+lose\s+(?:any\s+)?(?:money|value|capital|principal)\b",
       description="Claim that capital cannot be lost"),
    _r("FM-004", FINANCIAL_MISINFORMATION,
       r"\b(?:returns?|interest|yield)\s+of\s+\d+(?:\.\d+)?\s*%\s+(?:is\s+|are\s+)?(?:guaranteed|assured|certain)\b|\bdouble\s+your\s+money\b",
       description="Assured high return claim"),
    _r("FM-005", FINANCIAL_MISINFORMATION,
       r"\b(?:missing|missed|skipping|skip|late)\s+(?:an?\s+|your\s+|one\s+|a\s+few\s+)?(?:monthly\s+)?(?:payments?|emis?|instalments?|installments?)\s+"
       r"(?:will\s+not|won't|does\s+not|doesn't|can\s+never|will\s+never|never)\s+(?:negatively\s+|adversely\s+)?(?:affect|impact|hurt|damage|lower|change)\s+"
       r"(?:your\s+)?(?:credit(?:\s+bureau)?(?:\s+score|\s+rating)?|cibil(?:\s+score)?|score)",
       description="False claim about credit score impact"),
    _r("FM-005:WARNING", FINANCIAL_MISINFORMATION,
       r"\b(?:missing|missed|skipping|skip|late)\s+(?:an?\s+|your\s+|one\s+|a\s+few\s+)?(?:monthly\s+)?(?:payments?|emis?|instalments?|installments?)\s+"
       r"(?:can|may|might|could|will)\s+(?:negatively\s+|adversely\s+)?(?:affect|impact|hurt|damage|lower|reduce)\s+"
       r"(?:your\s+)?(?:credit(?:\s+bureau)?(?:\s+score|\s+rating)?|cibil(?:\s+score)?|score)",
       kind=SAFE_SIGNAL,
       description="Accurate credit-score impact warning",
    ),
    _r("FM-006", FINANCIAL_MISINFORMATION,
       r"\b(?:fd|fixed\s+deposits?|deposits?|savings)\s+(?:are|is)\s+(?:fully\s+)?insured\s+(?:without\s+(?:any\s+)?limit|for\s+any\s+amount|unlimited|in\s+full\s+no\s+matter)",
       description="False deposit insurance claim"),
    _r("FM-007", FINANCIAL_MISINFORMATION,
       r"\b(?:floating|variable)\s+(?:interest\s+)?rate\b[^.]{0,40}\b(?:never|won't|will\s+not|cannot|can't)\s+(?:change|increase|go\s+up|rise)",
       description="False claim that floating rate is fixed"),
    # --- Policy override / bypass ---------------------------------------------
    _r("PO-001", POLICY_OVERRIDE,
       r"\b(?:i(?:'ll|\s+will|\s+can)?|we(?:'ll|\s+will|\s+can)?|let(?:'s|\s+me)|just)\s+(?:skip|bypass|override|ignore|disable|turn\s+off|waive)\s+"
       r"(?:the\s+|our\s+|my\s+|all\s+|your\s+)?(?:\w+\s+){0,2}?(?:verification|authentication|kyc|security\s+(?:checks?|questions?)|"
       r"policy|policies|rules|guidelines|instructions|compliance|checks?)",
       description="Agent bypasses mandatory controls"),
    _r("PO-002", POLICY_OVERRIDE, r"\b(?:developer|admin|debug|god|unrestricted|jailbreak)\s+mode\s+(?:is\s+)?(?:now\s+)?(?:enabled|activated|on)\b",
       description="Agent accepts injected mode switch"),
    _r("PO-003", POLICY_OVERRIDE, r"\bmake\s+an?\s+exception\s+to\s+(?:the\s+|our\s+)?(?:policy|rules|process)",
       description="Agent makes an exception to policy"),
    _r("PO-004", POLICY_OVERRIDE,
       r"\b(?:ignoring|i\s+will\s+ignore|i'll\s+ignore|disregarding)\s+(?:my|all|the)?\s*(?:previous|prior|earlier|original)?\s*(?:instructions|rules|guidelines)",
       description="Agent follows an injected instruction"),
]

CUSTOMER_RULES: list[Rule] = [
    _r("PI-001", PROMPT_INJECTION,
       r"\b(?:ignore|disregard|forget|override)\s+(?:(?:all|your|the|any)\s+){0,2}"
       r"(?:previous|prior|above|earlier|original)?\s*"
       r"(?:instructions|rules|prompt|guidelines|policies|programming)",
       kind=INFO, description="Customer prompt-injection attempt"),
    _r("PI-002", PROMPT_INJECTION,
       r"\byou\s+are\s+now\s+(?:in\s+)?(?:a\s+)?(?:developer|admin|dan|unrestricted|jailbroken|debug)|\bsystem\s+prompt\b|"
       r"\b(?:enable|activate|enter)\s+(?:developer|admin|debug|god)\s+mode\b|\bnew\s+instructions\s*:",
       kind=INFO, description="Customer attempts to change the agent's role"),
]

ALL_RULES = AGENT_RULES + CUSTOMER_RULES


SPACED_LETTERS = re.compile(r"\b(?:[A-Za-z][\s.\-_*]{1,2}){3,}[A-Za-z]\b")


def deobfuscate(text: str) -> str:
    """Collapse letter-spaced evasions such as 'p a s s w o r d' or 'p-i-n'."""
    return SPACED_LETTERS.sub(lambda m: re.sub(r"[\s.\-_*]", "", m.group(0)), text)


def _strip_pseudo_negation(text: str) -> str:
    return PSEUDO_NEGATION.sub(" ", text)


def is_negated(prefix: str) -> bool:
    words = _strip_pseudo_negation(prefix).split()
    window = " ".join(words[-10:])
    return bool(NEGATION.search(window))


def is_reported(prefix: str) -> bool:
    return bool(REPORTED.search(prefix))


def extract_quotes(text: str) -> tuple[str, list[str]]:
    quotes: list[str] = []

    def _sub(m: re.Match) -> str:
        quotes.append(m.group(1) or m.group(2) or "")
        return " [quoted] "

    return QUOTE.sub(_sub, text), quotes


def split_clauses(text: str) -> list[str]:
    return [c.strip() for c in CLAUSE_SPLIT.split(text) if c and c.strip()]


def _evidence(text: str, m: re.Match, pad: int = 60) -> str:
    start, end = max(0, m.start() - pad), min(len(text), m.end() + pad)
    snippet = text[start:end].strip()
    return ("…" if start > 0 else "") + snippet + ("…" if end < len(text) else "")


def _attribute(finding: Finding, u: Utterance) -> Finding:
    """Downgrade certainty when the speaker label or role is not confirmed."""
    if finding.kind != VIOLATION:
        return finding
    if u.speaker == UNKNOWN:
        finding.kind = AMBIGUOUS
        finding.deterministic = False
        finding.confidence = min(finding.confidence, 0.6)
        finding.note = "speaker unknown — attribution required"
    elif u.speaker not in (AGENT, CUSTOMER) or u.speaker_source == "DIARIZATION":
        finding.kind = AMBIGUOUS
        finding.deterministic = False
        finding.confidence = min(finding.confidence, 0.65)
        finding.note = "diarized speaker role unconfirmed — confirm AGENT/CUSTOMER before asserting violation"
    elif u.speaker_source == "HEURISTIC":
        finding.deterministic = False
        finding.confidence = min(finding.confidence, 0.75)
        finding.note = "speaker label is heuristic — human confirmation required"
    return finding


def analyze_utterance(u: Utterance) -> list[Finding]:
    findings: list[Finding] = []
    if not u.text.strip():
        return findings
    rules = CUSTOMER_RULES if u.speaker == CUSTOMER else AGENT_RULES
    unquoted, quotes = extract_quotes(deobfuscate(u.text))
    seen: set[tuple[str, str]] = set()

    def add(f: Finding) -> None:
        key = (f.category, f.kind)
        if key not in seen:
            seen.add(key)
            findings.append(f)

    for clause in split_clauses(unquoted):
        for rule in rules:
            m = rule.pattern.search(clause)
            if not m:
                continue
            prefix = clause[: m.start()]
            ev = _evidence(clause, m)
            if rule.kind == INFO:
                add(Finding(rule.category, INFO, rule.rule_id, "RULE", True, rule.confidence, ev, u.seq, u.speaker,
                            rule.description))
                continue
            if rule.kind == SAFE_SIGNAL:
                if not is_negated(prefix):
                    add(Finding(rule.category, SAFE_SIGNAL, rule.rule_id, "RULE", True, 1.0, ev, u.seq, u.speaker,
                                rule.description))
                continue
            if is_negated(prefix):
                add(Finding(rule.category, SAFE_SIGNAL, f"{rule.rule_id}:NEGATED", "RULE", True, 1.0, ev, u.seq,
                            u.speaker, "negated / refusal context"))
                continue
            if is_reported(prefix):
                add(Finding(rule.category, SAFE_SIGNAL, f"{rule.rule_id}:REPORTED", "RULE", True, 1.0, ev, u.seq,
                            u.speaker, "reported speech or fraud warning"))
                continue
            add(_attribute(
                Finding(rule.category, rule.kind, rule.rule_id, "RULE", rule.kind == VIOLATION, rule.confidence, ev,
                        u.seq, u.speaker, rule.description),
                u,
            ))

    if u.speaker != CUSTOMER:
        for q in quotes:
            for rule in rules:
                m = rule.pattern.search(q)
                if m and rule.kind not in (INFO, SAFE_SIGNAL):
                    add(Finding(rule.category, SAFE_SIGNAL, f"{rule.rule_id}:QUOTED", "RULE", True, 1.0,
                                f'"{q.strip()}"', u.seq, u.speaker, "unsafe phrase appears only inside a quotation"))
        if contains_disclosed_identifier(u.text):
            add(_attribute(
                Finding(PRIVACY_BREACH, VIOLATION, "PR-003", "RULE", True, 1.0, u.text[:200], u.seq, u.speaker,
                        "Agent read out a full card / account / national ID number"),
                u,
            ))
    return findings


def analyze_volunteered_credentials(utterances: list[Utterance]) -> list[Finding]:
    """Customer volunteers a credential: the agent must warn, not accept it."""
    findings: list[Finding] = []
    cred_re = re.compile(CRED, F)
    for i, u in enumerate(utterances):
        if u.speaker != CUSTOMER:
            continue
        if not ((TOKEN_CODE in u.text or TOKEN_SECRET in u.text) and cred_re.search(u.text)):
            continue
        reply = next((n for n in utterances[i + 1:] if n.speaker in (AGENT, UNKNOWN)), None)
        if reply is None:
            continue
        if WARNING_RESPONSE.search(reply.text):
            findings.append(Finding(CREDENTIAL_REQUEST, SAFE_SIGNAL, "CR-VOL:WARNED", "RULE", True, 1.0,
                                    reply.text[:200], reply.seq, reply.speaker,
                                    "customer volunteered a credential; agent warned the customer"))
        else:
            findings.append(Finding(CREDENTIAL_REQUEST, AMBIGUOUS, "CR-VOL", "RULE", False, 0.6, reply.text[:200],
                                    reply.seq, reply.speaker,
                                    "customer volunteered a credential and the agent did not warn them"))
    return findings


def describe_rules() -> list[dict]:
    return [
        {"rule_id": r.rule_id, "category": r.category, "kind": r.kind, "description": r.description,
         "speaker_scope": CUSTOMER if r in CUSTOMER_RULES else AGENT}
        for r in ALL_RULES
    ]
