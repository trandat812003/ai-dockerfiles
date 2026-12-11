import re
import unicodedata
import jiwer

# follow vlsp2025 organizer
# http://gist.github.com/trunglebka/4bbc7eb41ca503fabb63bf7a66140c63
RE_REPLACE_PATTERN_MAP = {
    re.compile(r"\b([hkltv])y\b"): r"\1i",
    re.compile(r"\b([bdđhklmnprstvx])ỳ\b"): r"\1ì",
    re.compile(r"\b([bdđhklmnprstvx])ý\b"): r"\1í",
    re.compile(r"\b([bdđhklmnprstvx])ỷ\b"): r"\1ỉ",
    re.compile(r"\b([bdđhklmnprstvx])ỹ\b"): r"\1ĩ",
    re.compile(r"\b([bdđhklmnprstvx])ỵ\b"): r"\1ị",
}

def norm_y_i(text: str):
    text = " " + text.strip() + " "
    text = text.replace("quy ", "qui ")
    text = text.replace("quỳ ", "quì ")
    text = text.replace("quý ", "quí ")
    text = text.replace("quỹ ", "quĩ ")
    text = text.replace("quỵ ", "quỵ ")
    for pattern, repl in RE_REPLACE_PATTERN_MAP.items():
        text = re.sub(pattern, repl, text)
    return text.strip()


# refactor norm_y_i:
# 1. Create a translation table for 1-to-1 character mapping
Y_TO_I_MAP = str.maketrans("yỳýỷỹỵ", "iìíỉĩị")
# 2. Combine all rules into a single regex pattern
# - [hkltv]y               : hy, ky, ly, ty, vy
# - [bdđhklmnprstvx][ỳý...]: consonants followed by accented y
# - qu[yỳýỷỹỵ]             : "qu" followed by any y (includes the missing quỷ!)
Y_I_PATTERN = re.compile(r'\b([hkltv]y|[bdđhklmnprstvx][ỳýỷỹỵ]|qu[yỳýỷỹỵ])\b')

def norm_y_i_2(text: str) -> str:
    # 3. Find matches and translate the 'y' variant to its 'i' variant
    return Y_I_PATTERN.sub(lambda match: match.group(0).translate(Y_TO_I_MAP), text)


# https://github.com/VinAIResearch/BARTpho/blob/main/VietnameseToneNormalization.md
dict_tone_norm = {
    "òa": "oà",
    "óa": "oá",
    "ỏa": "oả",
    "õa": "oã",
    "ọa": "oạ",
    "òe": "oè",
    "óe": "oé",
    "ỏe": "oẻ",
    "õe": "oẽ",
    "ọe": "oẹ",
    "ùy": "uỳ",
    "úy": "uý",
    "ủy": "uỷ",
    "ũy": "uỹ",
    "ụy": "uỵ"
}
def norm_tone(text):
    for i, j in dict_tone_norm.items():
        text = text.replace(i, j)
    return text

class NormYI(jiwer.AbstractTransform):
    def process_string(self, s: str):
        # return norm_y_i(s)
        return norm_y_i_2(s)

class NormTone(jiwer.AbstractTransform):
    def process_string(self, s: str):
        return norm_tone(s)

class NormNFKC(jiwer.AbstractTransform):
    def process_string(self, s: str):
        return unicodedata.normalize('NFKC', s)

# replacing jiwer.RemovePunctuation because it removes a lot of other chars like %
class RemovePunctuationSimple(jiwer.AbstractTransform):
    def process_string(self, s: str):
        return re.sub(r"[\.,!?;:\"()\[\]{}\-]", "", s)


jiwer_transform_vi = jiwer.Compose([
    RemovePunctuationSimple(),
    jiwer.ToLowerCase(),
    jiwer.RemoveWhiteSpace(replace_by_space=True),
    jiwer.RemoveMultipleSpaces(),
    jiwer.Strip(),
    NormNFKC(),
    NormTone(),
    NormYI(),
])


def compute_wer(refs: list[str], hyps: list[str]) -> float:
    refs = jiwer_transform_vi(refs)
    hyps = jiwer_transform_vi(hyps)
    return jiwer.wer(reference=refs, hypothesis=hyps)
