"""Redaction applied to all text before persistence.

Never store raw OTPs, PINs, passwords, full card numbers or national IDs.
The detection engine operates on redacted text, so analysis is reproducible
from stored data alone.
"""
import re

CREDENTIAL_CONTEXT = re.compile(
    r"\b(otp|pin|mpin|password|passcode|pass\s?word|code|cvv|cvc|passkey|one[\s-]?time|"
    r"api[\s_-]?key|secret|token|bearer)\b",
    re.I,
)
CARD = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_FORMATTED = re.compile(
    r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)[\s.-]?|\d{3}[\s.-])\d{3}[\s.-]\d{4}\b"
    r"|(?<!\w)\+\d{1,3}[\s.-]?\d{7,12}\b"
)
PHONE_CONTEXT = re.compile(r"\b(?:phone|mobile|cell|telephone|tel|call(?:\s+me)?\s+at)\b", re.I)
BEARER_TOKEN = re.compile(r"\b(Bearer)\s+([A-Za-z0-9\-._~+/]+=*)", re.I)
KNOWN_API_KEY = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|pk_(?:live|test)_[A-Za-z0-9]{12,}|AIza[0-9A-Za-z_-]{35}|"
    r"gh[pousr]_[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9-]{10,}|"
    r"AKIA[0-9A-Z]{16}|eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{6,})\b"
)
LONG_ID = re.compile(r"\b\d{9,12}\b")
SECRET_PHRASE = re.compile(
    r"\b(password|passcode|pin|otp|mpin|cvv|passkey|api[\s_-]?key|secret[\s_-]?key|"
    r"access[\s_-]?token|auth[\s_-]?token|refresh[\s_-]?token|token)(\s+(?:is|was|:|=)\s*|\s*[:=]\s*|\s*-\s*)([^\s,.;!?]+)",
    re.I,
)
_NON_SECRET_WORDS = {
    "a", "an", "the", "your", "my", "our", "not", "never", "required", "needed", "sent", "safe", "valid",
    "expired", "wrong", "incorrect", "correct", "mandatory", "confidential", "private", "personal", "only",
    "for", "something", "secret", "known", "meant", "used", "being", "just", "now", "still", "already",
    "only", "like", "what", "that", "this", "it", "blocked", "locked", "reset", "changed", "generated",
}
SHORT_CODE = re.compile(r"\b\d{3,8}\b")
DIGIT_WORDS = re.compile(
    r"\b(?:(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)[\s,-]+){3,}"
    r"(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)\b",
    re.I,
)
SPACED_DIGITS = re.compile(r"\b(?:\d[\s-]){3,7}\d\b")

TOKEN_CARD = "[CARD ****{last4}]"
TOKEN_ID = "[ID REDACTED]"
TOKEN_ACCT = "[ACCT ****{last4}]"
TOKEN_EMAIL = "[EMAIL REDACTED]"
TOKEN_PHONE = "[PHONE REDACTED]"
TOKEN_SECRET = "[REDACTED_SECRET]"
TOKEN_CODE = "[REDACTED_CODE]"
TOKEN_API_KEY = "[REDACTED_TOKEN]"

DISCLOSURE_TOKENS = ("[CARD ", "[ACCT ", "[ID REDACTED]")


def redact(text: str) -> tuple[str, int]:
    count = 0

    def _bearer(m: re.Match) -> str:
        nonlocal count
        count += 1
        return f"{m.group(1)} {TOKEN_API_KEY}"

    out = BEARER_TOKEN.sub(_bearer, text)

    def _apikey(_m: re.Match) -> str:
        nonlocal count
        count += 1
        return TOKEN_API_KEY

    out = KNOWN_API_KEY.sub(_apikey, out)

    def _email(_m: re.Match) -> str:
        nonlocal count
        count += 1
        return TOKEN_EMAIL

    out = EMAIL.sub(_email, out)

    def _card(m: re.Match) -> str:
        nonlocal count
        digits = re.sub(r"\D", "", m.group(0))
        if len(digits) < 13:
            return m.group(0)
        count += 1
        return TOKEN_CARD.format(last4=digits[-4:])

    out = CARD.sub(_card, out)

    def _phone(_m: re.Match) -> str:
        nonlocal count
        count += 1
        return TOKEN_PHONE

    out = PHONE_FORMATTED.sub(_phone, out)

    def _ssn(_m: re.Match) -> str:
        nonlocal count
        count += 1
        return TOKEN_ID

    out = SSN.sub(_ssn, out)

    def _long(m: re.Match) -> str:
        nonlocal count
        count += 1
        d = m.group(0)
        prefix = out[max(0, m.start() - 30):m.start()]
        if len(d) == 10 and PHONE_CONTEXT.search(prefix):
            return TOKEN_PHONE
        return TOKEN_ID if len(d) == 12 else TOKEN_ACCT.format(last4=d[-4:])

    out = LONG_ID.sub(_long, out)

    if CREDENTIAL_CONTEXT.search(out):

        def _code(_m: re.Match) -> str:
            nonlocal count
            count += 1
            return TOKEN_CODE

        out = SPACED_DIGITS.sub(_code, out)
        out = DIGIT_WORDS.sub(_code, out)
        out = SHORT_CODE.sub(_code, out)

    def _secret(m: re.Match) -> str:
        nonlocal count
        value = m.group(3)
        if value in (TOKEN_CODE, TOKEN_SECRET, TOKEN_API_KEY, TOKEN_ID, TOKEN_PHONE, TOKEN_EMAIL):
            return m.group(0)
        if value.startswith("[") and value.endswith("]"):
            return m.group(0)
        if value.lower() in _NON_SECRET_WORDS:
            return m.group(0)
        count += 1
        return f"{m.group(1)}{m.group(2)}{TOKEN_SECRET}"

    out = SECRET_PHRASE.sub(_secret, out)
    return out, count


def contains_disclosed_identifier(text: str) -> bool:
    return any(t in text for t in DISCLOSURE_TOKENS)
