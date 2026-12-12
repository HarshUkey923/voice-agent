"""Checks for the answers collected on the call. Each check returns (ok, value_or_problem)."""
import re
import unicodedata

import phonenumbers
from email_validator import EmailNotValidError, validate_email

# ---- settings you can change -----------------------------------------
DEFAULT_REGION = "IN"        # numbers without a country code are read as Indian
CHECK_EMAIL_DOMAIN = False   # True also looks up the email's domain in DNS (slower, can reject valid emails)
ADDRESS_NEEDS_PIN = True     # require a 6-digit PIN code in addresses
# -----------------------------------------------------------------------


def check_name(value):
    words = [w for w in re.split(r"\s+", value.strip()) if w]
    if len(words) < 2:
        return False, "Only one name was given. Ask for the full name, including the last name."
    # letters (any script) and combining marks are fine; digits and symbols are not
    allowed = lambda ch: unicodedata.category(ch)[0] in ("L", "M") or ch in "'.-"
    if not all(allowed(ch) for w in words for ch in w):
        return False, "The name contains unusual characters. Ask the user to spell it out."
    return True, " ".join(words)


def check_email(value):
    cleaned = value.strip().replace(" ", "").lower()
    try:
        result = validate_email(cleaned, check_deliverability=CHECK_EMAIL_DOMAIN)
        return True, result.normalized
    except EmailNotValidError as e:
        return False, (
            f"That email address isn't valid ({e}). "
            "Ask the user to spell it out slowly, letter by letter, including the part after the @."
        )


def check_phone(value):
    try:
        number = phonenumbers.parse(value.strip(), DEFAULT_REGION)
    except phonenumbers.NumberParseException:
        return False, "That doesn't look like a phone number. Ask for it again, digit by digit."
    if not phonenumbers.is_valid_number(number):
        return False, (
            "That phone number isn't valid (wrong length or prefix). "
            "Ask the user to repeat it digit by digit, including the country code if it isn't Indian."
        )
    return True, phonenumbers.format_number(number, phonenumbers.PhoneNumberFormat.E164)


def check_address(value):
    text = " ".join(value.split())
    problems = []
    if len(text) < 15:
        problems.append("it is too short")
    if not re.search(r"\d", text):
        problems.append("there is no house, flat or building number")
    if ADDRESS_NEEDS_PIN and not re.search(r"(?<!\d)\d{6}(?!\d)", text):
        problems.append("there is no 6-digit PIN code")
    if problems:
        return False, "The address is incomplete: " + ", ".join(problems) + ". Ask only for the missing parts."
    return True, text


def check_text(value):
    text = " ".join(value.split())
    if not text:
        return False, "The answer was empty. Ask again."
    return True, text


VALIDATORS = {
    "name": check_name,
    "email": check_email,
    "phone": check_phone,
    "address": check_address,
    "text": check_text,
}


def validate(kind, value):
    return VALIDATORS.get(kind, check_text)(value)


def speakable(kind, value):
    """A version of a stored value that is easy to read out loud."""
    if kind == "phone":
        try:
            number = phonenumbers.parse(value, DEFAULT_REGION)
            return phonenumbers.format_number(number, phonenumbers.PhoneNumberFormat.INTERNATIONAL)
        except phonenumbers.NumberParseException:
            pass
    return value