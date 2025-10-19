# Constants and mappings

TIME_WORDS = {
    "yesterday": "YESTERDAY",
    "today": "TODAY",
    "tomorrow": "TOMORROW",
    "last week": "LAST-WEEK",
    "next week": "NEXT-WEEK",
    "last month": "LAST-MONTH",
    "next month": "NEXT-MONTH",
    "last year": "LAST-YEAR",
    "next year": "NEXT-YEAR",
    "now": "NOW"
}

LOC_PREPS = {"to", "at", "in", "on", "into", "onto", "inside", "outside", 
             "near", "around", "behind", "between", "from", "by", "with", "via"}

PSYCH_OR_OBJECT_TOPICALIZE = {"like", "love", "hate", "want", "need", "buy", 
                              "eat", "see", "have", "get", "build", "find", 
                              "watch", "look", "hear", "listen", "feel"}

PRON_MAP = {
    "i": "IX-me", "me": "IX-me",
    "you": "IX-you",
    "we": "IX-we", "us": "IX-we",
    "he": "IX-₃", "him": "IX-₃",
    "she": "IX-₃", "her": "IX-₃",
    "they": "IX-₃", "them": "IX-₃",
    "it": "IX-₃"
}

POSS_MAP = {"my": "MY", "your": "YOUR", "his": "HIS", "her": "HER", 
            "their": "THEIR", "our": "OUR", "its": "ITS"}

ARTICLES = {"a", "an", "the"}
BE_FORMS = {"am", "is", "are", "was", "were", "be", "been", "being"}
NEG_WORDS = {"not", "don't", "doesn't", "didn't", "no", "never"}

# Common dative verbs that always take indirect objects
COMMON_DATIVE_VERBS = {
    "give", "tell", "show", "send", "lend", "offer", "pass",
    "hand", "bring", "write", "read", "teach", "promise"
}

# Special mapping for dative verb suffixes (use original pronouns)
DATIVE_SUFFIX_MAP = {
    "i": "ME", "me": "ME",
    "you": "YOU",
    "we": "US", "us": "US",
    "he": "HIM", "him": "HIM",
    "she": "HER", "her": "HER",
    "they": "THEM", "them": "THEM",
    "it": "IT"
}

# Perception verbs that topicalize objects
PERCEPTION_VERBS = {
    "watch", "see", "look", "hear", "listen", "feel"
}