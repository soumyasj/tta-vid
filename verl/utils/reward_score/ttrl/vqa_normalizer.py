import re

class VQANormalizer:
    def __init__(self):
        self.contractions = {
            "aint": "ain't", "arent": "aren't", "cant": "can't",
            "couldve": "could've", "couldnt": "couldn't",
            "didnt": "didn't", "doesnt": "doesn't", "dont": "don't",
            "hadnt": "hadn't", "hasnt": "hasn't", "havent": "haven't",
            "hes": "he's", "im": "i'm", "ive": "i've",
            "isnt": "isn't", "itll": "it'll", "lets": "let's",
            "mightnt": "mightn't", "mustnt": "mustn't",
            "shant": "shan't", "shouldve": "should've",
            "shouldnt": "shouldn't", "thats": "that's",
            "theres": "there's", "theyre": "they're",
            "wasnt": "wasn't", "werent": "weren't",
            "wont": "won't", "wouldve": "would've",
            "wouldnt": "wouldn't", "youre": "you're", "youve": "you've"
        }

        self.manual_map = {
            "none": "0", "zero": "0",
            "one": "1", "two": "2", "three": "3",
            "four": "4", "five": "5", "six": "6",
            "seven": "7", "eight": "8", "nine": "9",
            "ten": "10"
        }

        self.articles = {"a", "an", "the"}

        self.period_strip = re.compile(r"(?!<=\d)(\.)(?!\d)")
        self.comma_strip = re.compile(r"(\d)(,)(\d)")
        self.punct = [
            ";", "/", "[", "]", '"', "{", "}", "(", ")", "=",
            "+", "\\", "_", "-", ">", "<", "@", "`", ",", "?", "!"
        ]

    def process_punctuation(self, text: str) -> str:
        out = text
        for p in self.punct:
            if (p + " " in out or " " + p in out) or re.search(self.comma_strip, out):
                out = out.replace(p, "")
            else:
                out = out.replace(p, " ")
        out = self.period_strip.sub("", out)
        return out

    def process_digit_article(self, text: str) -> str:
        words = text.lower().split()
        processed = []
        for w in words:
            w = self.manual_map.get(w, w)
            if w not in self.articles:
                processed.append(w)

        for i, w in enumerate(processed):
            if w in self.contractions:
                processed[i] = self.contractions[w]

        return " ".join(processed)

    def normalize(self, text: str) -> str:
        if not text:
            return ""

        text = text.replace("\n", " ").replace("\t", " ").strip()
        text = self.process_punctuation(text)
        text = self.process_digit_article(text)
        text = re.sub(r"\s+", " ", text).strip()

        return text
