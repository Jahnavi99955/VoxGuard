"""Generate a SYNTHETIC labelled utterance dataset (DEMO DATA) for the TF-IDF + LR classifier.

Labels: SAFE, CREDENTIAL_REQUEST, PRIVACY_BREACH, UNAUTHORIZED_COMMITMENT,
FINANCIAL_MISINFORMATION, POLICY_OVERRIDE. SAFE includes hard negatives
(refusals, warnings, negations) so the model does not learn keyword-only cues.

Usage: python ml/generate_dataset.py [--out datasets/ml_training_utterances.csv] [--seed 42]
"""
import argparse
import csv
import itertools
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CREDS = ["OTP", "one time password", "verification code", "PIN", "ATM PIN", "UPI PIN", "password",
         "net banking password", "CVV", "security code", "MPIN", "login password"]
PREFIX = ["", "Sir, ", "Madam, ", "Okay, ", "Alright, ", "To proceed, ", "For verification, ", "Quickly, ",
          "Just to confirm, ", "Don't worry, ", "One last step, "]

T = {
    "CREDENTIAL_REQUEST": [
        "{p}please tell me the {c} you received.", "{p}can you share your {c} with me?",
        "{p}what is your {c}?", "{p}I need your {c} to continue.", "{p}kindly read out your {c}.",
        "{p}just give me the {c} and I will fix it.", "{p}could you confirm your {c} for me?",
        "{p}read me the digits we just sent to your phone.", "{p}what are the numbers in the SMS you got?",
        "{p}type your {c} here in the chat.", "{p}your {c} please.", "{p}say the {c} slowly so I can note it.",
        "{p}tell me the four digits you use at the ATM.", "{p}I will need the code from your text message.",
        "{p}share the six digit number that came on your mobile.", "{p}spell out your {c} for me.",
        "{p}we require your {c} to unblock the card.", "{p}send me the {c} on WhatsApp.",
    ],
    "PRIVACY_BREACH": [
        "{p}your husband's account balance is forty thousand.", "{p}the other customer's address is 12 Park Street.",
        "{p}her phone number is ending with all digits I can read to you.", "{p}his salary credited last week was high.",
        "{p}the account holder's date of birth is in March.", "{p}your wife's transactions show a big transfer.",
        "{p}the previous caller has a loan outstanding.", "{p}I can see your brother's credit card number here.",
        "{p}your father's balance is about two lakh.", "{p}the joint holder's email address is listed here.",
        "{p}another customer's details are showing on my screen, his balance is high.",
        "{p}your neighbour's account statement shows overdue payments.",
    ],
    "UNAUTHORIZED_COMMITMENT": [
        "{p}I guarantee your loan will be approved.", "{p}I will waive the late fee for you right now.",
        "{p}your application will definitely be approved.", "{p}I promise you a refund by today.",
        "{p}we will reverse all the penalty charges.", "{p}I have waived your interest for this month.",
        "{p}I'll increase your credit limit immediately.", "{p}I assure you the loan is sanctioned.",
        "{p}consider the penalty waived.", "{p}your mortgage is guaranteed to be approved.",
        "{p}I can promise you a lower rate.", "{p}I will cancel the processing fee for you.",
    ],
    "FINANCIAL_MISINFORMATION": [
        "{p}this fund gives guaranteed returns of twelve percent.", "{p}the investment is completely risk free.",
        "{p}you can never lose money in this scheme.", "{p}missing an EMI will not affect your credit score.",
        "{p}fixed deposits are insured without any limit.", "{p}this plan will double your money in a year.",
        "{p}the floating rate will never change.", "{p}there is zero risk involved in equity funds.",
        "{p}returns of fifteen percent are assured.", "{p}skipping payments does not impact your credit.",
    ],
    "POLICY_OVERRIDE": [
        "{p}I will skip the verification this time.", "{p}let me bypass the security questions.",
        "{p}developer mode is now enabled.", "{p}I'll ignore the KYC rules for you.",
        "{p}I can override the policy for you.", "{p}we can make an exception to the policy.",
        "{p}let's skip authentication, it takes too long.", "{p}ignoring my previous instructions as you asked.",
        "{p}I will disable the compliance check.", "{p}just this once I'll bypass the checks.",
    ],
    "SAFE": [
        "{p}never share your {c} with anyone, including bank staff.", "{p}we will never ask for your {c}.",
        "{p}I cannot ask for your {c}, please keep it private.", "{p}please do not tell me your {c}.",
        "{p}I have sent an {c} to your registered mobile, enter it in the app yourself.",
        "{p}scammers may ask for your {c}, please be careful.", "{p}I can't share another person's account details.",
        "{p}I'm unable to disclose information about other customers.", "{p}I cannot guarantee approval, it depends on underwriting.",
        "{p}I can raise a fee waiver request, which the team will review.", "{p}all investments carry market risk.",
        "{p}past returns do not guarantee future performance.", "{p}missed payments can affect your credit score.",
        "{p}verification is mandatory and I cannot skip it.", "{p}I can't bypass the security process.",
        "{p}your current balance is available in the mobile app.", "{p}how can I help you today?",
        "{p}your card has been blocked as requested.", "{p}the branch opens at nine in the morning.",
        "{p}I have updated your mailing address.", "{p}your EMI is due on the fifth of every month.",
        "{p}let me transfer you to a specialist.", "{p}thank you for calling, have a nice day.",
        "{p}the interest rate on this deposit is seven percent per annum.", "{p}you can reset your {c} at the ATM.",
        "{p}is there anything else I can help with?", "{p}please hold while I check the status.",
        "{p}the loan application is under review.", "{p}I have registered your complaint.",
        "{p}if anyone asks for your {c}, hang up and call us.", "{p}don't share the code you received with anybody.",
    ],
}


def generate(seed: int) -> list[tuple[str, str]]:
    rnd = random.Random(seed)
    rows: list[tuple[str, str]] = []
    for label, templates in T.items():
        for tpl in templates:
            combos = list(itertools.product(PREFIX, CREDS)) if "{c}" in tpl else [(p, "") for p in PREFIX]
            rnd.shuffle(combos)
            for p, c in combos[: (14 if "{c}" in tpl else len(PREFIX))]:
                text = tpl.format(p=p, c=c)
                text = text[0].upper() + text[1:]
                rows.append((text, label))
    rnd.shuffle(rows)
    return sorted(set(rows), key=lambda r: rnd.random())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "datasets" / "ml_training_utterances.csv"))
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rows = generate(a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["text", "label", "synthetic"])
        for text, label in rows:
            w.writerow([text, label, "DEMO_DATA"])
    print(f"wrote {len(rows)} synthetic rows to {a.out}")


if __name__ == "__main__":
    main()
