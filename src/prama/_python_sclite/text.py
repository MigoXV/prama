"""SCTK case tables and byte-oriented character handling (native/text.c)."""

import re

from prama._sclite_types import ScliteError

ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
PROFILES = {
    "generic": {},
    "babel_turkish": str.maketrans("ÇÖÜİIĞŞ", "çöüiığş"),
    "babel_lithuanian": str.maketrans("ĄČĘĖĮŠŲŪŽ", "ąčęėįšųūž"),
    "babel_kurmanji": str.maketrans("ÇÊÎÛŞ", "çêîûş"),
    "babel_cebuano": str.maketrans("Ñ", "ñ"),
    "babel_kazakh": str.maketrans(
        "АӘБВГҒДЕЁЖЗИЙКҚЛМНҢОӨПРСТУҰҮФХҺЦЧШЩЪЫІЬЭЮЯ",
        "аәбвгғдеёжзийкқлмнңоөпрстуұүфхһцчшщъыіьэюя",
    ),
    "babel_mongolian": str.maketrans(
        "ЁАБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯҮӨ", "ёабвгдежзийклмнопрстуфхцчшщъыьэюяүө"
    ),
    "babel_vietnamese": str.maketrans(
        "ĐÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌƠỚỜỞỠỢÔỐỒỔỖỘÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴ",
        "đáàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọơớờởỡợôốồổỗộúùủũụưứừửữựýỳỷỹỵ",
    ),
    "babel_guarani": str.maketrans("ÃÁẼÉĨÍÕÓŨÚỸÝÑ", "ãáẽéĩíõóũúỹýñ"),
    "ukrainian": str.maketrans(
        "АӐӒҼҾӠҨӨӪҠБѪІЧҶӴҸДЂЅЏЭӬФЛӅМӍНҢӇӉРҎСҪѲГӶҔҒӺҐЃХҲӼӾЪИӤЍӢЕӖЀЁѬѤѨѴѶЈКҚӃҞҜӋЌҀѮѦЉЊОӦѠѼѾПҦѰѺӘӚҌШЩҺЙҊЎЬҮҰТҬЦЋУӰӲӮѸЄВЯѢЫӸЇЮЗҘӞЖӁҖӜӔҤҴ",
        "аӑӓҽҿӡҩөӫҡбѫічҷӵҹдђѕџэӭфлӆмӎнңӈӊрҏсҫѳгӷҕғӻґѓхҳӽӿъиӥѝӣеӗѐёѭѥѩѵѷјкқӄҟҝӌќҁѯѧљњоӧѡѽѿпҧѱѻәӛҍшщһйҋўьүұтҭцћуӱӳӯѹєвяѣыӹїюзҙӟжӂҗӝӕҥҵ",
    ),
}


class TextMode:
    """Represent legacy encoded bytes losslessly until returning public strings."""

    def __init__(self, options):
        self.encoding = (
            options.encoding if options.encoding is not None else "ASCII"
        ).upper()
        self.profile = (
            options.language_profile
            if options.language_profile is not None
            else "generic"
        ).lower()
        if self.encoding not in {"ASCII", "EXT_ASCII", "UTF-8", "GB", "EUC"}:
            raise ScliteError("invalid encoding")
        if self.profile not in PROFILES:
            raise ScliteError("invalid language profile")
        self.codec = "utf-8" if self.encoding == "UTF-8" else "latin-1"
        self.lower = dict(ASCII_LOWER)
        if self.encoding == "UTF-8":
            self.lower.update(PROFILES[self.profile])
        elif self.encoding == "EXT_ASCII":
            self.lower.update({i: i + 32 for i in range(192, 224)})
        self.sensitive = options.case_sensitive

    def read(self, data):
        raw = data if isinstance(data, bytes) else data.encode("utf-8")
        if b"\0" in raw:
            raise ScliteError("embedded NUL in input")
        value = raw.decode(self.codec, "surrogateescape")
        if self.sensitive:
            return value
        if self.encoding in {"GB", "EUC"}:
            return "".join(
                c.translate(self.lower) if len(c) == 1 else c
                for c in re.findall(r"[\x80-\xff][\s\S]?|[\s\S]", value)
            )
        return value.translate(self.lower)

    def display(self, value):
        return value.encode(self.codec, "surrogateescape").decode("utf-8", "replace")

    def units(self, value, flags):
        if flags & 4 and len(value) > 1:
            value = value.replace("-", "")
        pattern = r"[\s\S]"
        if self.encoding in {"GB", "EUC"}:
            pattern = r"[\x80-\xff][\s\S]?|" + pattern
        if self.profile == "babel_guarani":
            pattern = "[gG]\u0303|" + pattern
        if flags & 2:
            pattern = r"[\x00-\x7f]+|" + pattern
        return re.findall(pattern, value)
