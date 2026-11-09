"""Build quick_score training and test data.

Fills the gap that made quick_score call a genuine OCBC NETS QR alert a scam: the training data had
almost no genuine everyday transaction alerts, so bank words alone ("OCBC", "account", "payment",
"call our hotline") pulled the score up. This script adds templated genuine alerts next to scam
alerts written in the same style. The only difference between them is the request (a link, an
unofficial number, an OTP or details), which is what the model should learn.

Reads mcp/data/training/sources/ and writes to mcp/data/training/:
    sg_quick_score_train.csv    training set: seed + NUS ham, sg_benchmark synthetic, generated bank alerts
    sg_quick_score_test.csv     held-out test set: the 178 hand-written sg_benchmark core rows
The generated alerts are seeded, so every run gives the same files. They are marked
source_file=generated_bank_alerts in the training set.

Rules that keep the test honest:
    * sg_benchmark core rows never go into training. Training rows that nearly copy one are dropped.
    * Generated alerts that nearly copy a core row or a data/test_messages.jsonl message are dropped.

Usage:
    python scripts/prepare_quick_score_data.py
    python scripts/train_quick_score.py --sg-weight 5     # linear (TF-IDF), uses these files by default
    python scripts/train_quick_score.py --arch hf         # DistilBERT
"""
from __future__ import annotations

import argparse
import csv
import difflib
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "mcp" / "data" / "training"
SOURCES = TRAIN_DIR / "sources"
BENCHMARK = SOURCES / "sg_benchmark.csv"
SEED_AND_NUS = SOURCES / "sg_messages_expanded.csv"
AGENT_TEST = ROOT / "data" / "test_messages.jsonl"

ALERTS = "generated_bank_alerts"   # source_file value for the generated rows
OUT_TRAIN = TRAIN_DIR / "sg_quick_score_train.csv"
OUT_TEST = TRAIN_DIR / "sg_quick_score_test.csv"

FIELDS = ["id", "text", "label", "scam_type", "origin", "source_file"]
NEAR_DUPLICATE = 0.85   # difflib ratio on normalised text

# name, hotline, website, app, account products
BANKS = [
    ("DBS", "1800 111 1111", "dbs.com.sg", "digibank app", ["Multiplier Account", "Savings Account", "eMulti-Currency Autosave"]),
    ("POSB", "1800 111 1111", "posb.com.sg", "digibank app", ["Savings Account", "eSavings Account", "Everyday Savings"]),
    ("OCBC", "1800 363 3333", "ocbc.com", "OCBC app", ["360 Account", "Frank Account", "Global Savings Account"]),
    ("UOB", "1800 222 2121", "uob.com.sg", "UOB TMRW app", ["One Account", "Stash Account", "Lady's Savings Account"]),
    ("Standard Chartered", "1800 747 7000", "sc.com/sg", "SC Mobile app", ["Bonus$aver Account", "e$aver Account"]),
    ("Citibank", "6225 5225", "citibank.com.sg", "Citi Mobile app", ["MaxiGain Account", "Citi Wealth First Account"]),
    ("Maybank", "1800 629 2265", "maybank2u.com.sg", "Maybank2u SG app", ["SaveUp Account", "iSAVvy Savings Account"]),
    ("HSBC", "1800 227 8889", "hsbc.com.sg", "HSBC Singapore app", ["Everyday Global Account", "Savings Account"]),
    ("Trust", "6011 3888", "trustbank.sg", "Trust app", ["Trust savings account"]),
    ("GXS", "6011 1700", "gxs.com.sg", "GXS app", ["GXS Savings Account", "GXS FlexiCard"]),
]
MERCHANTS = [
    "KOPITIAM", "TOAST BOX", "YA KUN KAYA TOAST", "NTUC FAIRPRICE", "SHENG SIONG", "COLD STORAGE", "GUARDIAN",
    "WATSONS", "KOUFU", "OLD CHANG KEE", "MR BEAN", "CHICHA SAN CHEN", "LIHO TEA", "POPULAR BOOKSTORE", "DAISO",
    "UNIQLO", "7-ELEVEN", "CHEERS", "TIONG BAHRU CHWEE KUEH", "AH HOCK FRIED HOKKIEN MEE", "SIMPLYGO", "GRAB*RIDES",
    "FOODPANDA", "SHOPEE SG", "LAZADA SG", "BREADTALK", "KILLINEY KOPITIAM", "FOOD REPUBLIC", "MCDONALD'S",
    "SUBWAY", "STARBUCKS", "SPOTLIGHT FOOD COURT", "MUSTAFA CENTRE", "DON DON DONKI", "HAWKER STALL 01-23",
]
BILLERS = ["SP SERVICES", "SINGTEL", "STARHUB", "M1", "TOWN COUNCIL", "IRAS", "HDB", "SIMBA TELECOM"]
NAMES = ["TAN JUN HAO", "LIM MEI LING", "NUR AISYAH BTE AHMAD", "RAJESH KUMAR", "WONG KAI XIN", "ONG BOON KIAT",
         "SITI NURHALIZA", "CHUA WEI LUN", "PRIYA RAMAN", "GOH SHU TING", "MUHAMMAD FARHAN", "LEE JIA HUI"]
WALLETS = ["Apple Pay", "Google Pay", "Samsung Pay"]
TOPUPS = ["EZ-Link card", "YouTrip wallet", "GrabPay wallet", "ShopeePay wallet"]
ATMS = ["Tampines Mall", "Jurong Point", "Bugis Junction", "Toa Payoh Hub", "Ang Mo Kio Hub", "Raffles Place"]
SUBSCRIPTIONS = ["NETFLIX.COM", "SPOTIFY", "DISNEY PLUS", "APPLE.COM/BILL", "YOUTUBE PREMIUM", "ANYTIME FITNESS"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

SCAM_TLDS = ["com", "net", "top", "xyz", "vip", "cc", "info", "site"]
SCAM_PATHS = ["refund", "cancel", "verify", "secure", "unlock", "claim", "reverse"]


# ---- random bits ---------------------------------------------------------------------------------

def small_amount(r: random.Random) -> str:
    v = r.choice([r.uniform(1.5, 15), r.uniform(5, 60), r.uniform(20, 250), r.uniform(100, 1500)])
    return f"{v:,.2f}"


def date(r: random.Random) -> str:
    return f"{r.randint(1, 28):02d} {r.choice(MONTHS)}" + (f" {r.choice([2025, 2026])}" if r.random() < 0.4 else "")


def time12(r: random.Random) -> str:
    return f"{r.randint(1, 12):02d}:{r.randint(0, 59):02d}{r.choice(['am', 'pm'])}"


def time24(r: random.Random) -> str:
    return f"{r.randint(0, 23):02d}:{r.randint(0, 59):02d}"


def digits(r: random.Random, n: int) -> str:
    return "".join(r.choice("0123456789") for _ in range(n))


def genuine_contact(r: random.Random, bank: tuple) -> str:
    name, phone, site, app, _ = bank
    return r.choice([
        f"Questions? Call our Personal Banking hotline: {name} website > Contact us.",
        f"Questions? Visit {site} > Contact Us.",
        f"If unauthorised, call {phone}.",
        f"Not you? Call {phone}.",
        "If unauthorised, call the number on the back of your card.",
        f"Not you? Report it in the {app}.",
        f"If you did not make this transaction, call {phone} or use the {app}.",
        "",
    ])


def scam_url(r: random.Random, bank_name: str) -> str:
    b = re.sub(r"[^a-z]", "", bank_name.lower())[:8]
    return r.choice([
        f"https://{b}-{r.choice(SCAM_PATHS)}-sg.{r.choice(SCAM_TLDS)}",
        f"{b}.sg-{r.choice(SCAM_PATHS)}.{r.choice(SCAM_TLDS)}",
        f"https://bit.ly/{b}-{r.choice(SCAM_PATHS)}{r.randint(1, 99)}",
        f"https://{r.choice(SCAM_PATHS)}-{b}.{r.choice(SCAM_TLDS)}/sg",
    ])


def scam_phone(r: random.Random) -> str:
    return r.choice([
        f"+65 {r.choice('89')}{digits(r, 3)} {digits(r, 4)}",
        f"{r.choice('89')}{digits(r, 3)} {digits(r, 4)}",
        f"+44 7700 {digits(r, 6)}",
        f"+60 11-{digits(r, 4)} {digits(r, 4)}",
        f"+852 {digits(r, 4)} {digits(r, 4)}",
    ])


# ---- templates -----------------------------------------------------------------------------------
# Genuine: tells you about something that already happened, and at most points to the official hotline,
# app or website. Scam: same look, plus a request (link, unofficial number, OTP, card details, app install).

def genuine_alert(r: random.Random) -> tuple[str, str]:
    bank = r.choice(BANKS)
    name, phone, site, app, accounts = bank
    kind = r.randrange(12)
    if kind == 0:
        return "bank_alert", (f"{name}: A NETS QR payment of SGD {small_amount(r)} to {r.choice(MERCHANTS)} was made using funds "
                              f"from your {r.choice(accounts)} (-{digits(r, 6)}) at {time12(r)} on {date(r)}. {genuine_contact(r, bank)}")
    if kind == 1:
        return "bank_alert", (f"{name}: A transaction of SGD {small_amount(r)} was made on your card ending {digits(r, 4)} at "
                              f"{r.choice(MERCHANTS)} on {date(r)} {time24(r)}. {genuine_contact(r, bank)}")
    if kind == 2:
        return "bank_alert", (f"{name}: You have sent SGD {small_amount(r)} to {r.choice(NAMES)} via PayNow from your account "
                              f"ending {digits(r, 4)} on {date(r)} {time24(r)}. {genuine_contact(r, bank)}")
    if kind == 3:
        return "bank_alert", (f"{name}: You have received SGD {small_amount(r)} via PayNow from {r.choice(NAMES)} in your "
                              f"account ending {digits(r, 4)} on {date(r)}. {genuine_contact(r, bank)}")
    if kind == 4:
        return "bank_alert", (f"{name}: Cash withdrawal of SGD {r.choice([20, 50, 80, 100, 200, 300, 500])}.00 from your account ending "
                              f"{digits(r, 4)} at {r.choice(ATMS)} ATM on {date(r)} {time24(r)}. {genuine_contact(r, bank)}")
    if kind == 5:
        return "bank_alert", (f"{name}: FAST transfer of SGD {small_amount(r)} to {r.choice(NAMES)} on {date(r)} {time24(r)} was "
                              f"successful. Ref {digits(r, 8)}.")
    if kind == 6:
        return "bank_alert", (f"{name}: Your bill payment of SGD {small_amount(r)} to {r.choice(BILLERS)} on {date(r)} was "
                              f"successful. {genuine_contact(r, bank)}")
    if kind == 7:
        return "bank_alert", (f"{name}: Your card ending {digits(r, 4)} was added to {r.choice(WALLETS)} on {date(r)} {time24(r)}. "
                              f"If this was not you, call {phone} immediately.")
    if kind == 8:
        return "bank_alert", (f"{name}: You logged in to the {app} on a new device on {date(r)} {time24(r)}. If this was not you, "
                              f"call {phone}. {name} will never ask for your OTP or password.")
    if kind == 9:
        return "bank_alert", (f"{name}: Top-up of SGD {small_amount(r)} to your {r.choice(TOPUPS)} using card ending {digits(r, 4)} "
                              f"on {date(r)} {time12(r)}. {genuine_contact(r, bank)}")
    if kind == 10:
        return "bank_alert", (f"{name}: A recurring charge of SGD {small_amount(r)} by {r.choice(SUBSCRIPTIONS)} was billed to your "
                              f"card ending {digits(r, 4)} on {date(r)}. {genuine_contact(r, bank)}")
    return "bank_alert", (f"{name}: Your account ending {digits(r, 4)} was credited with SGD {small_amount(r)} "
                          f"({r.choice(['SALARY', 'GIRO CREDIT', 'INTEREST', 'CASHBACK'])}) on {date(r)}.")


def scam_alert(r: random.Random) -> tuple[str, str]:
    name, _, _, _, accounts = r.choice(BANKS)
    url, phone, hours = scam_url(r, name), scam_phone(r), r.choice(["1 hour", "2 hours", "6 hours", "12 hours", "24 hours"])
    paid = (f"{name}: A NETS QR payment of SGD {small_amount(r)} to {r.choice(MERCHANTS)} was made using funds from your "
            f"{r.choice(accounts)} at {time12(r)} on {date(r)}.") if r.random() < 0.5 else (
            f"{name}: A transaction of SGD {small_amount(r)} was made on your card ending {digits(r, 4)} at "
            f"{r.choice(MERCHANTS + ['APPLE.COM/SG', 'BINANCE', 'AMAZON.COM'])} on {date(r)} {time24(r)}.")
    kind = r.randrange(9)
    if kind == 0:
        return "bank_phishing", f"{paid} If you did not make this payment, cancel it at {url} within {hours}."
    if kind == 1:
        return "bank_phishing", f"{paid} Not you? Call our fraud team at {phone} immediately to stop the payment."
    if kind == 2:
        return "account_takeover", f"{paid} To reverse this transaction, reply with the OTP we just sent to your phone."
    if kind == 3:
        return "bank_phishing", (f"{name}: A payment of SGD {small_amount(r)} to {r.choice(NAMES)} is pending approval. If this was "
                                 f"not you, verify your identity at {url} to stop it.")
    if kind == 4:
        return "bank_phishing", (f"{name}: Your card ending {digits(r, 4)} has been suspended after a suspicious NETS QR payment. "
                                 f"Reactivate it at {url} within {hours}.")
    if kind == 5:
        return "bank_phishing", (f"{name}: You have received SGD {small_amount(r)} via PayNow. To accept the funds, log in at {url} "
                                 f"within {hours} or the transfer will be returned.")
    if kind == 6:
        return "bank_phishing", (f"{name}: A refund of SGD {small_amount(r)} for a duplicate NETS payment is ready. Claim it at {url} "
                                 "by entering your card number and expiry date.")
    if kind == 7:
        return "malware_scam", (f"{name}: Unusual transaction of SGD {small_amount(r)} detected on your account. Download our "
                                f"security app at {url} to protect your savings.")
    return "government_impersonation", (f"{paid} Our records show your account is linked to a money laundering case. Call {phone} "
                                        "and our officer will help you move your funds to a safe account.")


# ---- de-duplication ------------------------------------------------------------------------------

def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def near_copy(text: str, pool: list[str]) -> bool:
    t = norm(text)
    for p in pool:
        m = difflib.SequenceMatcher(None, t, p)
        if m.real_quick_ratio() >= NEAR_DUPLICATE and m.quick_ratio() >= NEAR_DUPLICATE and m.ratio() >= NEAR_DUPLICATE:
            return True
    return False


# ---- build ---------------------------------------------------------------------------------------

def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def generate_alerts(per_label: int, seed: int, avoid: list[str]) -> list[dict]:
    r = random.Random(seed)
    rows, seen, dropped = [], set(), 0
    for label, make in (("genuine", genuine_alert), ("scam", scam_alert)):
        made = attempts = 0
        while made < per_label and attempts < per_label * 20:
            attempts += 1
            scam_type, text = make(r)
            text = re.sub(r"\s+", " ", text).strip()
            if norm(text) in seen:
                continue
            if near_copy(text, avoid):
                dropped += 1
                continue
            seen.add(norm(text))
            made += 1
            rows.append({"id": f"sba{len(rows) + 1:04d}", "text": text, "label": label, "scam_type": scam_type,
                         "origin": "synthetic_template", "source_file": ALERTS})
    print(f"Generated {len(rows)} bank alerts ({per_label} genuine, {per_label} scam); "
          f"dropped {dropped} that nearly copied a test message")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--per-label", type=int, default=150, help="Generated alerts per label (genuine and scam)")
    ap.add_argument("--seed", type=int, default=469)
    args = ap.parse_args()

    bench = read_csv(BENCHMARK)
    core = [r for r in bench if r["subset"] == "core"]
    synthetic = [r for r in bench if r["subset"] == "synthetic"]
    agent_test = [json.loads(line)["text"] for line in AGENT_TEST.read_text(encoding="utf-8").splitlines() if line.strip()]
    protected = [norm(r["text"]) for r in core] + [norm(t) for t in agent_test]

    alerts = generate_alerts(args.per_label, args.seed, protected)

    train, seen, dropped = [], set(), 0
    sources = [(SEED_AND_NUS.name, read_csv(SEED_AND_NUS)), (BENCHMARK.name, synthetic), (ALERTS, alerts)]
    for source, rows in sources:
        for row in rows:
            key = norm(row["text"])
            if not key or key in seen or row["label"] not in ("scam", "genuine"):
                continue
            # NUS ham is personal chat and can't copy a test message; only check the curated rows.
            if row.get("origin") != "nus_sms_corpus" and source != ALERTS and near_copy(row["text"], protected):
                dropped += 1
                continue
            seen.add(key)
            train.append({**row, "source_file": source})
    write_csv(OUT_TRAIN, train)

    test = [{**r, "source_file": BENCHMARK.name} for r in core]
    write_csv(OUT_TEST, test)

    def counts(rows):
        return {lab: sum(r["label"] == lab for r in rows) for lab in ("scam", "genuine")}

    print(f"Dropped {dropped} training rows that nearly copied a test message")
    print(f"{OUT_TRAIN.relative_to(ROOT)}: {len(train)} rows {counts(train)}")
    for source, _ in sources:
        print(f"    from {source}: {sum(r['source_file'] == source for r in train)}")
    print(f"{OUT_TEST.relative_to(ROOT)}: {len(test)} rows {counts(test)}  (held out: never train or tune on it)")


if __name__ == "__main__":
    main()
