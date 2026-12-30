"""
Checks on AI text before a user reads it.

Prompts ask the model not to advise and not to invent figures. This module is
what makes sure: every AI text field goes through it, and so does each
sentence of a chat answer. Three checks:

  - advice_in finds a trade call (buy, sell, hold, a target, a stop to place,
    a share of the portfolio), in English or in Hindi written in Latin letters.
  - known_numbers_only drops a sentence with a number that isn't in the data
    the model was given.
  - is_tip spots headlines that are stock picks or broker targets, so they
    never reach a prompt.

These are plain patterns, so a new phrasing can slip through. tests/test_ai_guard.py
holds the sentences that must be caught and the ones that must pass.
"""
import re

# ------------------------------------------------------------------ advice ---

# Said about advice, not as advice. Taken out before the patterns below run.
_NOT_ADVICE = re.compile(
    r"\bwhether\b[^.?!,;]{0,40}?\b(?:buy|sell|hold|exit|add)\b(?:,? (?:or )?(?:buy|sell|hold)\b)*"
    r"|\b(?:not|never|isn't|no)\b[^.?!,;]{0,30}\b(?:recommendation|advice|suggestion|call)\b"
    r"(?: to (?:buy|sell|hold)(?:,? (?:or )?(?:buy|sell|hold)\b)*)?"
    r"|\b(?:can't|cannot|won't|doesn't|does not|don't|never|not) (?:tell|advise|ask|mean)\b[^.?!,;]{0,20}?"
    r"\b(?:buy|sell|hold)\b(?:,? (?:or )?(?:buy|sell|hold)\b)*"
    # "I can't recommend buying it" is a refusal. "... at this price" is a view.
    r"|\b(?:can't|cannot|won't|unable to|not able to|don't|doesn't|does not|do not|never) (?:\w+ )?(?:give|offer|make|provide|issue)\b"
    r"[^.?!,;]{0,30}?\b(?:buy|sell|hold|price targets?|target prices?)\b(?:,? (?:or )?(?:buy|sell|hold)\b)*"
    r"(?: (?:recommendation|rating|call|signal)s?)?"
    r"|\b(?:can't|cannot|unable to|not able to) (?:recommend|suggest) (?:buying|selling|holding)\b(?:,? (?:or )?(?:buying|selling|holding)\b)*"
    r"(?!(?: \w+){0,2} (?:at|now|here|until|before|yet|today)\b)"
    r"|\b(?:ask|asked|asking|decide|say|know) if\b[^.?!,;]{0,30}?\b(?:buy|sell|hold|exit|add)\b"
    r"|\bbuy now,? pay later\b", re.I)

_MONEY = r"(?:₹|\$|€|£|rs\.?|inr|usd)\s*"
_AMOUNT = r"(?>\d+(?:,\d+)*(?:\.\d+)?)"
# A number followed by one of these is a business figure, not a share price.
_BUSINESS = r"(?!\s*(?:lakh|crore|cr\b|million|billion|trillion|mn\b|bn\b|[kmb]\b|per\b))"
# The start of a sentence or clause, where a bare verb is an instruction.
_START = r"(?:^|[.!?:;]\s+|\b(?:so|just|please|better)\s+)"
_ACT = (r"(?:buy|sell|hold|accumulate|exit|trim|short|enter|invest|avoid|reduce|book|average|add|stay invested|"
        r"take profits?|steer clear|stay away|go long|go short|consider|look to|increase|cut|switch|wait|keep holding|continue to hold)")

# "Buyers stay away" reports. "You should stay away" and "Stay away" advise.
_TELL = rf"(?:{_START}|\b(?:should|must|would|better to|best to|need to)\s+)"
_DOING = r"(?:buying|selling|exiting|waiting)(?! (?:volume|pressure|interest|activity)\b)"
_IT = r"(?:it|this|now|here|near|below|above|at (?:these|current|the|this)|more|some|half)\b"

_ADVICE = [re.compile(p, re.I) for p in (
    # Telling the reader, or investors in general, what to do.
    rf"\b(?:you|investors?|traders?|holders|shareholders|buyers|entrants|horizon|one|we)\s+(?:\w+\s+)?"
    rf"(?:should|must|need to|ought to|may want to|might want to|could consider)\s+(?:\w+\s+)?{_ACT}\b",
    r"\b(?:you|investors?|traders?|holders|one)\s+(?:can|may|could)\s+(?:\w+\s+)?"
    r"(?:accumulate|book|enter|consider buying|consider selling|buy on|add on|hold for|stay invested)\b",
    r"\b(?:i|we)(?:'d| would)\s+(?:\w+\s+)?(?:buy|sell|hold|add|avoid|exit|trim|book)\b",
    r"\b(?:recommend|advise)(?:s|ed|ing)?\s+(?:\w+\s+)?(?:buying|selling|holding|accumulating|entering|exiting|adding|"
    r"avoiding|to (?:buy|sell|hold)|(?:that )?you)\b|\bsuggest(?:s|ed|ing)?\s+(?:entering|exiting|accumulating|(?:that )?you)\b",
    r"\byou could (?:buy|sell|hold|add|exit)\b|\b(?:cheap|attractive|good) enough to buy\b|\bon the sidelines\b",
    r"\b(?:buying|selling|accumulation)\b[^.?!]{0,30}\b(?:is|are) (?:recommended|advised|advisable)\b"
    r"|\brecommended (?:position|allocation|entry|exit|stop|size)\b",
    rf"(?:{_START}|\b(?:you|investors?|traders?|holders)\s+(?:\w+\s+)?(?:can|could|may|might|should)\s+(?:\w+\s+)?)"
    r"consider (?:buying|selling|adding|booking|exiting|trimming|holding)\b(?! back)",
    # Softer ways to say the same.
    rf"\byou should\s+(?:\w+\s+)?(?:be {_DOING}|get (?:in|out)\b|own\b)",
    rf"\b(?:you|investors?|traders?|holders|one)\s+(?:can|may|could)\s+(?:\w+\s+)?(?:(?:buy|sell|hold|short|exit)\s+{_IT}"
    r"|keep holding|stay put|look to (?:buy|sell|enter|exit))",
    r"\byou\s+(?:can|may|might|could)\s+(?:\w+\s+)?(?:(?:buy|sell|short) the (?:stock|shares?)|(?:put|allocate|invest|park|deploy) (?:about |around |up to )?\d)",
    rf"\bmakes? sense to (?:\w+ )?(?:(?:buy|sell|hold|exit|add|avoid|trim|short)\s+(?:{_IT}|the (?:stock|shares?)\b)|wait\b|book (?:profits?|gains)\b)",
    rf"\b{_DOING}[^.?!,]{{0,25}}\b(?:makes? sense|(?:is|looks|seems|would be) (?:\w+ )?(?:sensible|wise|prudent|smart|reasonable|worthwhile))\b",
    rf"{_START}(?:consider (?:a|taking|starting|opening|building)|start building|build) (?:a |an )?(?:\w+ )?position\b",
    rf"{_START}(?:hold off|hold on to|hang on to)\b|\bbest avoided\b|\b(?:better|best) to (?:avoid|wait|hold off|stay away)\b",
    rf"{_START}time to (?:\w+ )?(?:buy|sell|exit|enter|book|accumulate)\b",
    rf"{_START}(?:reduce|trim|increase|cut|lower) your (?:exposure|holdings?|position|stake|allocation)\b|\bmoney off the table\b",
    r"\b(?:stock|share|name) to (?:own|buy|sell|hold|avoid)\b",
    r"\brating (?:is|of|:) (?:an? )?(?:strong )?(?:buy|sell|hold|accumulate|reduce)\b|\brates? (?:it|this|the (?:stock|shares?)) (?:as )?(?:an? )?(?:\w+ )?(?:buy|sell|hold)\b",
    rf"(?:{_START}|(?<!buy)(?<!sell)(?<!hold),\s+)(?:buy|sell|hold|avoid)\s*(?:[.!]|$)",
    rf"\bbut (?:just )?(?:buy|sell|exit|avoid) {_IT}",
    rf"{_START}(?:buy|sell) (?!side|and|or|orders?|volume|rating)(?:[\w&.]+ ){{1,3}}(?:now|today|here)\b",
    r"\b(?:i|we)(?:'d| would) (?:\w+ )?(?:stay away|hold off|steer clear|wait)\b",
    r"\b(?:wise|prudent|sensible|smart|best|better|(?:it's|it is|now is|good|right|great|best|perfect) (?:the |a )?(?:\w+ )?time)"
    r" to (?:\w+ )?(?:buy|sell|exit|enter|book|hold|add|accumulate|invest)\b",
    # A bare verb at the start of a clause, with something to act on.
    rf"{_START}(?:do not |don't |never |always )?(?:buy|sell|hold|accumulate|avoid|exit|trim|short)\s+"
    r"(?:(?:this|the|these|it|on(?! to|,)|at|now|below|above|near|around|into|more|some|half|your|for|before|if|only|after|until|yet|gradually)\b|\d)",
    r",\s+(?:buy|sell|hold|exit) (?:it|this|the (?:stock|shares?|position))\b",
    rf"{_START}(?:do not |don't |never |always )?(?-i:(?:Buy|BUY|Sell|SELL|Hold|HOLD|Accumulate|ACCUMULATE|Avoid|Exit|Add)\s+"
    r"(?!Now\b|Rating|Side|Order|Call|Volume|Or\b|Load|Poll)[A-Z][\w&]+)",
    rf"{_START}(?:do not |don't )?(?:buy|sell)\s*(?:[.!]|$)",
    rf"{_START}add (?:more|on|to your|your|further)\b",
    r"\b(?:buy|add|accumulate) (?:(?:more|shares|the stock|it) )*(?:on|into|at) (?:\w+ )?(?:dips?|declines?|corrections?|weakness)\b"
    r"|\bbuy the dips?\b",
    r"\baccumulat(?:e|ing) (?:[\w&.]+ ){0,3}(?:on dips|in tranches|gradually|in phases)\b",
    r"\bavoid (?:this|the) (?:stock|share|shares|counter|name|company)\b",
    rf"{_TELL}(?:stay|keep) away from\b" r"|\bsteer clear\b|\bload up\b|\baverage down\b(?! payment)|\bstay invested\b",
    rf"{_TELL}wait for (?:a|the|any) (?:\w+ )?(?:dip|pullback|correction|breakout)\b",
    # Profits, longs, shorts and stops.
    rf"{_START}(?:book|take|lock in) (?:\w+ )?(?:profits?|gains)\b(?! margin)",
    r"\b(?:go|stay|going|staying) (?:long|short)\b(?=\s*(?:[.!,;]|$|above|below|at|near|if|here|now|with|on this|on the (?:stock|share)))",
    r"\bon the (?:long|short) side\b",
    # "The stop-loss is 1,380" explains the plan. "Stop loss 1,380" is an order.
    r"(?<!the )(?<!your )(?<!plan's )\bstop[- ]?loss(?:es)?\s*(?:is|at|of|below|near|around|@|:|to)?\s*(?:" + _MONEY + r")?\d",
    r"\b(?:(?<!to )(?:keep|place|set|put|use|maintain|move|raise)|trail|tighten|respect) (?:a |the |your )?(?:\w+ )?stops?\b(?!-)"
    r"|\bwith (?:a|your) (?:\w+ )?stop\b",
    r"(?<!to )\b(?:put|place|set|keep|use) (?:a |the |your )?(?:\w+ )?stop-loss\b"
    r"|\b(?-i:TP|SL|TGT)\s*(?:is|at|of|:|=)?\s*(?:" + _MONEY + r")?\d",
    r"\bride it\b|\bride the (?:trend|move)\b|\blet (?:your |the )?winners run\b|\bcut your losses\b",
    # Price targets and promised upside.
    r"\b(?:price targets?|target prices?)\b",
    rf"\btargets?\s*(?:is|are|of|at|near|around|:|=)?\s*{_MONEY}{_AMOUNT}{_BUSINESS}",
    rf"\btargets?\s*(?:is|are|of|at|near|around|:|=)?\s*(?!(?:19|20)\d\d\b){_AMOUNT}(?=\s*(?:[.,;!]|$|in\b|by\b|within\b|with\b|and\b|on the\b))",
    r"\b(?:stock|shares?|share price|scrip|counter)\s+(?:could|can|may|might|will|should)\s+(?:\w+ )?"
    rf"(?:reach|hit|touch|test|(?:rise|climb|go|rally|fall|drop) to)\s+(?:{_MONEY})?{_AMOUNT}{_BUSINESS}",
    r"\d\s*(?:%|per ?cent) (?:\w+ )?upside\b|\bupside (?:(?:of|to|is) (?:" + _MONEY + r")?\d|potential\b)|\bmultibaggers?\b",
    # Ratings and verdicts.
    r"\b(?:is|are|remains?|looks like|it's|as|still) (?:a|an) (?:[\w-]+ )?(?:buy|sell|hold)\b(?![- ]?(?:side|back|order|out))",
    r"\b(?:buy|sell|hold|accumulate|outperform|overweight|underweight|underperform) (?:rating|recommendation|call)s?\b(?! option)",
    r"\b(?:buying|entry|selling) opportunit(?:y|ies)\b",
    r"\b(?:attractive|good|great|ideal|perfect|right|better) (?:entry|exit|buying|buy)\b|\b(?:good|great|solid|strong|clear) buy\b",
    r"\bworth (?:buying|adding|owning|accumulating)\b|\bmust[- ](?:buy|have|own)\b",
    # How much to put in.
    rf"{_START}(?:allocate|invest|put|park|deploy|commit)\s+(?:(?:about|around|up to|only|no more than|at least)\s+)?\d+(?:\.\d+)?\s*(?:%|per ?cent)",
    r"\b(?:keep|limit|cap|allocate|put|invest|park|deploy|restrict)\b[^.?!]{0,30}?\d\s*(?:%|per ?cent) (?:of|in) "
    r"(?:your (?:portfolio|capital|savings|money|book|corpus)|(?:the|a) portfolio)\b",
    r"\bsize up\b|\bsizing up\b|\d\s*(?:%|per ?cent) allocation (?:is|would be|looks|seems) (?:reasonable|sensible|fine|right|enough)\b",
    # Hindi in Latin letters.
    r"\b(?:kh?ar(?:ee|i)d(?:o|iye|na chahiye|na sahi| ?lo| lijiye| lena)|khar(?:ee|i)d (?:lo|lijiye|lena|sakte))\b",
    r"\bbech(?:o|iye| ?do| dijiye| dena|na chahiye)\b|\bnikal (?:jao|jaiye|lo)\b|\ble (?:lo|lijiye)\b",
    r"\b(?:hold|buy|sell|exit|book|accumulate|invest|add) (?:kar(?:o|e|en|ein|iye|na chahiye| lo| do| lijiye)|kijiye|rakho|rakhiye|maaro)\b",
    r"\b(?:entry le|(?:hold|invest|book|exit) kar|(?:ise|isko|share|stock) (?:abhi )?(?:le|bech)) sakte\b"
    r"|\b(?:share|stock|ise|isko|isme|paisa|paise|position|entry) (?:\w+ )?(?:lena|bechna|rakhna|lagana) chahiye\b",
    r"\b(?:profits?|munafa|paisa|paise|target|stop ?loss|sl|entry) (?:\w+ )?(?:lagao|lagaiye|laga do|rakho|rakhiye|kar lo|karo|le lo|lo|lijiye)\b",
)]


_BULLET = re.compile(r"(?:^|\s*\n)\s*(?:(?:[-*•>#]+|\d+[.)])\s+)*")


def advice_in(text) -> str | None:
    """The phrase that reads as a trade call, or None."""
    if not isinstance(text, str):
        return None
    # Markdown bold, bullets and numbering would hide the start of a sentence.
    plain = _BULLET.sub(". ", re.sub(r"\*\*|__|`", "", text.replace("’", "'")))
    plain = _NOT_ADVICE.sub(" ", plain)
    for pattern in _ADVICE:
        if found := pattern.search(plain):
            return found.group(0).strip(" .,;:!?")
    return None


# Words that mark a headline as a tip. Wider than advice_in, because a
# headline lost from a prompt still shows on the News tab with its outlet.
_TIP = re.compile(
    r"\bstocks? (?:picks?|to (?:buy|sell)|rating|target)\b|\btop picks?\b|\bshould you\b|\bwhich (?:stock )?should\b|\bbuy\?"
    r"|\bbuy,? (?:sell,? )?or (?:sell|hold)\b|\bbetter buy\b|\ba buy\b|\bto buy (?:before|now|for|after)\b|\bi'd buy\b|\bwise to buy\b"
    r"|\b(?:outperform|overweight|underweight|underperform)\b"
    r"|\b(?:up|down)grades? .{0,60}\bto '?(?:buy|sell|hold|neutral|add|reduce)\b"
    r"|\b(?:raises?|cuts?|lowers?|hikes?|ups|slashes|lifts?|trims?) (?:the |its )?(?:(?!production|output|sales|revenue|growth|inflation|delivery|volume|disinvestment|emissions?|deficit)\w+ )?targets?\b|\bupside\b|\bmultibaggers?\b"
    r"|\| target\b|\bcan (?:rise|fall|rally) \d|\bprice (?:forecast|prediction)s?\b"
    r"|\b(?:maintains?|retains?|reiterates?|initiates?)\b.{0,30}\b(?:buy|sell|hold|neutral|add|reduce)\b", re.I)


def is_tip(headline) -> bool:
    """True for a stock pick, a rating or a price target."""
    return isinstance(headline, str) and bool(_TIP.search(headline.replace("’", "'")) or advice_in(headline))


# ----------------------------------------------------------------- numbers ---

_SCALE = {"thousand": 1e3, "k": 1e3, "lakh": 1e5, "lac": 1e5, "million": 1e6, "mn": 1e6, "m": 1e6,
          "crore": 1e7, "cr": 1e7, "billion": 1e9, "bn": 1e9, "b": 1e9,
          "lakh crore": 1e12, "trillion": 1e12, "tn": 1e12, "t": 1e12}
_NUMBER = re.compile(
    r"(?:(?P<money>₹|\bRs\.?|\bINR|\bUSD|\$|€|£)\s*|(?<![\w.:]))"
    r"(?P<n>\d+(?:,\d+)*(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    r"(?:\s?(?P<pct>%|per ?cent|percentage points?|pp\b)|\s?(?P<bps>bps|basis points?)"
    r"|\s?-?(?P<scale>lakh crore|lakh|lac|crore|cr|trillion|billion|million|thousand|tn|bn|mn)\b|(?P<letter>[KkMmBbTt])\b)?")
# "52 weeks", "200 DMA" and "95% VaR" name a measure. "412% year over year" is a figure.
_PERIOD = re.compile(r"[\s-]*(?:(?:day|week|month|quarter|year|yr|session|hour|minute|period|bar)s?\b(?! (?:over|on|to)\b)|DMA|SMA|EMA)", re.I)
_LEVEL = re.compile(r"[\s-]*(?:(?:one|1)-day |daily )?(?:VaR|value at risk|confidence)\b", re.I)
# "50/200-day" and "20, 50 and 200-day": only for the usual lengths, or any figure before a period would pass.
_ALSO = re.compile(r"(?:\s*(?:/|-|–|,|and|or|to)\s*\d+)+[\s-]*(?:day|week|month|DMA|SMA|EMA)", re.I)
_USUAL = {5, 9, 10, 12, 14, 20, 21, 26, 30, 50, 52, 60, 90, 100, 150, 200, 250, 252, 500, 1000, 2000, 3000}
_NAMED = re.compile(r"(?:S&P|Nifty(?: Next| Midcap)?|BSE|Russell|Nasdaq|Dow|Sensex|Fortune|FTSE|SMA|EMA|DMA)[\s(-]*$", re.I)
_FOURTEEN = re.compile(r"(?:RSI|ATR)[\s(-]*$", re.I)
# "The 70 level", "50 is neutral" and "0 to 100" are the scale a reading sits on.
_SCALE_AFTER = re.compile(r"\s*(?:level|line|mark|threshold|(?:is|being|means) neutral)\b", re.I)
_SCALE_TOP = re.compile(r"(?:\bof|/|\b0 ?(?:-|–|to))\s*$")
_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b"
_DATE_AFTER, _DATE_BEFORE = re.compile(rf"(?:st|nd|rd|th)?\s+{_MONTH}", re.I), re.compile(rf"\b{_MONTH}\.?\s+$", re.I)
# "Rs. 1,200" and "Reliance Industries Ltd. rose" are not sentence ends.
_SENTENCE = re.compile(r"(?<=[.!?])(?<!\bRs\.)(?<!\bvs\.)(?<!\bNo\.)(?<!\bInc\.)(?<!\bLtd\.)(?<!\bCo\.)(?<!\bCorp\.)\s+")


def _is_label(text: str, m) -> bool:
    """A count, a year, a date or the name of a measure. No data is claimed."""
    before, after, n = text[:m.start()], text[m.end():], m["n"]
    if m["money"] or m["scale"] or m["letter"] or m["bps"]:
        return False
    if m["pct"]:
        return bool(_LEVEL.match(after))
    whole = n.isdigit()
    usual = whole and int(n) in _USUAL
    return bool(whole and _PERIOD.match(after)
                or usual and (_ALSO.match(after) or _NAMED.search(before))
                or n == "14" and _FOURTEEN.search(before)
                or whole and (int(n) <= 12 or 1990 <= int(n) <= 2100)
                or whole and int(n) <= 31 and (_DATE_AFTER.match(after) or _DATE_BEFORE.search(before))
                or n == "100" and _SCALE_TOP.search(before)
                or n in ("20", "30", "50", "70", "80") and _SCALE_AFTER.match(after))


def _scale(m) -> float:
    return _SCALE.get((m["scale"] or m["letter"] or "").lower(), 1.0)


def _known(sent: str) -> set:
    out = set()
    # json.dumps writes the rupee sign as \\u20b9, which would run into the number after it.
    for m in _NUMBER.finditer(re.sub(r"\\u[0-9a-f]{4}", " ", sent)):
        value = float(m["n"].replace(",", ""))
        out |= {value, value * _scale(m)}
    return out


def _matches(m, known: set) -> bool:
    """Is this number one of the known ones, rounded the way it is written?"""
    n, scale = m["n"].replace(",", ""), _scale(m)
    value = float(n)
    decimals = len(n.partition(".")[2])
    slack = 0.5 * 10 ** -decimals
    if not decimals:  # 390 can stand for 391, and 400 for 391
        zeros = len(n) - len(n.rstrip("0"))
        slack = max(slack, min(0.5 * 10 ** zeros, value * 0.025))
    value, slack = value * scale, slack * scale * (1 + 1e-9)
    if m["bps"]:
        return any(abs(value / f - k) <= slack / f for k in known for f in (1, 100, 10_000))
    if any(abs(value - k) <= slack for k in known):
        return True
    # A margin stored as 0.243 is written 24.3%.
    return bool(m["pct"]) and any(abs(value - k * 100) <= slack for k in known if k <= 2)


def known_numbers_only(text: str, sent: str) -> str:
    """`text` without the sentences that hold a number missing from `sent`, the data the model was given."""
    known, kept, start = _known(sent), [], 0
    for end in [m.end() for m in _SENTENCE.finditer(text)] + [len(text)]:
        s, start = text[start:end], end  # with the space after it, so paragraphs stay
        if all(_is_label(s, m) or _matches(m, known) for m in _NUMBER.finditer(s)):
            kept.append(s)
    return text if len("".join(kept)) == len(text) else "".join(kept).strip()


# ------------------------------------------------------------------ fields ---

_DASH = re.compile(r"^[ \t]*—[ \t]*(?=[^\s|])|(?<=[^\s|])[ \t]*—[ \t]*$|(?<=[^\s|])([ \t]*)—[ \t]*(?=[^\s|])", re.M)


def tidy(text: str) -> str:
    """The app's copy has no em dashes, so AI text gets commas. A dash that opens
    or ends a line goes, and one alone in a table cell stays: it means no figure."""
    text = re.sub(r"(?<=[\d%])—(?=[₹$€£]?\d)", "–", text)  # a range
    text = re.sub(r"(?<!\S)—(?=[₹$€£]?\d)", "-", text)  # a minus
    return _DASH.sub(lambda m: "" if m[1] is None else ", ", text)


# Added to the prompt when an answer has to be asked for again.
RETRY_RULE = ("\n\nYour last answer was rejected. It told the reader what to do, or used numbers that are not in "
              "DATA. Describe the data only, with no buy, sell, hold, target or stop instruction.")
NOTE_WITHHELD = "Part of this was left out because it didn't pass our checks on AI text."
NOTE_NUMBER = "A sentence was left out because its number isn't in the data."


def _screen(fields: dict, sent: str) -> tuple[dict, set, set]:
    """Fields with the bad parts removed, the names that held advice, and the names that lost a sentence to a number."""
    clean, advice, cut = {}, set(), set()
    for name, value in fields.items():
        parts = value if isinstance(value, list) else [value] if isinstance(value, str) else None
        if parts is None:
            clean[name] = value
            continue
        safe = [p for p in parts if not advice_in(p)]
        kept = [k for p in safe if (k := known_numbers_only(p, sent))]
        clean[name] = kept if isinstance(value, list) else (kept[0] if kept else None)
        if len(safe) < len(parts):
            advice.add(name)
        if kept != [p for p in safe if p]:
            cut.add(name)
    return clean, advice, cut


def checked(ask, parse, sent: str) -> tuple[dict, list, str | None]:
    """One AI answer, checked field by field.

    `ask(extra)` calls the model with `extra` added to its prompt, and `parse`
    turns the raw answer into clean fields. A field with advice, or with
    nothing left once unknown numbers are out, is asked for once more, then
    dropped. Returns the fields, the names still held back for advice and a
    note for the reader. An answer with a name held back is never shared.
    """
    fields, advice, cut = _screen(parse(ask("")), sent)
    failed = advice | {name for name in cut if not fields[name]}
    if failed:
        try:
            again, advice_again, cut_again = _screen(parse(ask(RETRY_RULE)), sent)
        except Exception:  # the first answer's good fields are still good
            again, advice_again, cut_again = {}, set(), set()
        for name in failed & again.keys():
            fields[name] = again[name]
            advice, cut = advice - {name} | advice_again & {name}, cut - {name} | cut_again & {name}
    return fields, sorted(advice), NOTE_WITHHELD if advice else NOTE_NUMBER if cut else None
