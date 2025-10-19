from typing import List
import spacy
from typing import Optional

from constants import PRON_MAP, POSS_MAP, BE_FORMS, NEG_WORDS, LOC_PREPS
from constants import COMMON_DATIVE_VERBS, DATIVE_SUFFIX_MAP, PERCEPTION_VERBS
from nlp_utils import nsubj_token, main_verb, dobj_token, contains_wh, is_question


def np_gloss(head) -> str:
    """Return a gloss for a noun phrase anchored at 'head': N + ADJ (post-nominal) + possessives kept."""
    poss = []
    adjs = []
    compounds = []
    quantifiers = []  # for quantifiers like "all", "many", "some", etc.
    
    for c in head.lefts:
        if c.dep_ == "poss" and c.lower_ in POSS_MAP:
            poss.append(POSS_MAP[c.lower_])
        elif c.dep_ in {"compound"}:
            compounds.append(c.text.upper())
        elif c.pos_ == "ADJ":
            adjs.append(c.text.upper())
        elif c.dep_ == "det" and c.lower_ in POSS_MAP:
            poss.append(POSS_MAP[c.lower_])
        elif c.dep_ == "det" and c.lower_ in {"all", "many", "some", "few", "several", "most"}:
            quantifiers.append(c.text.upper())

    # adjectives to the right
    for c in head.rights:
        if c.pos_ == "ADJ":
            adjs.append(c.text.upper())

    core = " ".join([*compounds, head.text.upper()])
    tail = " ".join(adjs)
    core_with_adjs = (core if not tail else f"{core} {tail}").strip()
    
    # Add quantifiers AFTER the noun phrase
    if quantifiers:
        core_with_adjs = f"{core_with_adjs} {' '.join(quantifiers)}"
    
    if poss:
        return f"{' '.join(poss)} {core_with_adjs}".strip()
    return core_with_adjs

def pp_loc_topic(doc) -> Optional[str]:
    """Find a locative prepositional phrase and return its object NP gloss as topic."""
    
    # Look for the pattern: [verb] to [noun]
    for i, token in enumerate(doc):
        if token.lower_ == "to" and i + 1 < len(doc):
            next_token = doc[i + 1]
            if next_token.pos_ in {"NOUN", "PROPN"}:
                return np_gloss(next_token)
    
    return None

def pron_gloss(token_text: str) -> str:
    return PRON_MAP.get(token_text.lower(), token_text.upper())

def smart_verb_handler(mv, doc):
    """
    Smart verb handler that combines multiple approaches:
    1. First try dependency patterns
    2. Fall back to common verb list for known patterns
    3. Default to simple lemma
    """
    
    # For dative verbs, look for ANY object pronoun (dobj or iobj)
    if mv.lemma_.lower() in COMMON_DATIVE_VERBS:
        # Look for any object pronoun (direct or indirect)
        for token in doc:
            if token.dep_ in {"dobj", "obj", "dative", "iobj"} and token.pos_ == "PRON":
                suffix = DATIVE_SUFFIX_MAP.get(token.text.lower(), token.text.upper())
                return f"{mv.lemma_.upper()}-{suffix}"
    
    # For perception verbs, just return the verb (object will be topicalized)
    if mv.lemma_.lower() in PERCEPTION_VERBS:
        return mv.lemma_.upper()
    
    return mv.lemma_.upper()


def build_comment(doc, topic_heads,wh_flag,q_flag,wh_word):
    root = doc[:].root
    # Handle fragments/subordinate clauses
    text = doc.text.lower().strip()
    if text.startswith(('because', 'although', 'since', 'when', 'if', 'after', 'before')):
        subj = nsubj_token(doc)
        if subj and subj not in topic_heads:
            subj_gloss = PRON_MAP.get(subj.lower_, subj.text.upper())

            # Find the adjective (e.g., "tired")
            adj_comp = next((t for t in doc if t.dep_ in {"acomp", "attr"} and t.pos_ == "ADJ"), None)
            if adj_comp:
                return f"{subj_gloss} {adj_comp.text.upper()}"

            # Find main verb if no adjective
            mv = main_verb(doc)
            if mv:
                return f"{subj_gloss} {mv.lemma_.upper()}"

        return doc.text.upper()

    # Check for WH-questions first
    if wh_flag and q_flag:

        # Since wh_phrase is a list, we need to handle it properly
        wh_words_text = " ".join(wh_word).upper() if wh_word else ""

        # Handle different types of WH-questions
        # 1. Copular questions (How are you? What is that?) - OMIT BE verbs
        be_verb = next((t for t in doc if t.lemma_.lower() in BE_FORMS), None)
        if be_verb:
            subj = nsubj_token(doc)
            if subj and subj not in topic_heads:
                subj_gloss = PRON_MAP.get(subj.lower_, subj.text.upper())
                return f"{subj_gloss} {wh_words_text}" if wh_word else subj_gloss

        # 2. Verbal questions (Where did you go? What do you want?)
        mv = main_verb(doc)
        if mv:
            subj = nsubj_token(doc)
            subj_gloss = PRON_MAP.get(subj.lower_, subj.text.upper()) if subj and subj not in topic_heads else ""

            # Handle DO-support in questions - OMIT the auxiliary "do"
            aux_verb = next((t for t in doc if t.lower_ in {"do", "does", "did"}), None)
            if aux_verb:
                # Skip the auxiliary, just use main verb
                verb_gloss = mv.lemma_.upper()
                return f"{subj_gloss} {verb_gloss} {wh_words_text}" if wh_word else f"{subj_gloss} {verb_gloss}"
            else:
                verb_gloss = mv.lemma_.upper()
                return f"{subj_gloss} {verb_gloss} {wh_words_text}" if wh_word else f"{subj_gloss} {verb_gloss}"

        return wh_words_text if wh_word else "WH"

    # Handle copular sentences with a locative prepositional phrase (for non-questions)
    be_verb = next((t for t in doc if t.lemma_.lower() in BE_FORMS), None)
    if be_verb:
        # Check if this is progressive tense (BE + ING) - if so, skip early return
        mv = main_verb(doc)
        is_progressive = mv and mv.tag_ == "VBG" and any(t.head == mv for t in doc if t.lemma_.lower() in BE_FORMS)
        
        if not is_progressive:  
            loc_prep_phrase_token = next((t for t in doc if t.dep_ == "prep" and t.lower_ in LOC_PREPS), None)
            if loc_prep_phrase_token:
                pobj = next((c for c in loc_prep_phrase_token.children if c.dep_ == "pobj"), None)
                if pobj:
                    prep_gloss = loc_prep_phrase_token.text.upper()
                    loc_gloss = np_gloss(pobj)
                    return f"{prep_gloss} {loc_gloss}".strip()

            location_adv = next((t for t in doc if t.dep_ in {"advmod", "prt"} and t.lower_ in {"here", "there", "away","home"}), None)
            if location_adv:
                return location_adv.text.upper()

    # Handle nominal complements in copular sentences (e.g., "my house" in "This is my house")
    if be_verb:
        attr = next((t for t in doc if t.dep_ in {"attr", "acomp"} and t.pos_ in {"NOUN", "PROPN"}), None)
        if attr and attr not in topic_heads:
            return np_gloss(attr)

    # Handle adjective comments (e.g., "fast")
    adj_comp = next((t for t in doc if t.dep_ in {"acomp", "attr"} and t.pos_ == "ADJ"), None)
    location_adv = next((t for t in doc if t.dep_ in {"advmod", "prt"} and t.lower_ in {"here", "there", "away"} and t.pos_ == "ADV"), None)

    if adj_comp:
        # Include subject if there's no topic
        if not topic_heads:
            subj = nsubj_token(doc)
            if subj:
                subj_gloss = PRON_MAP.get(subj.lower_, subj.text.upper())
                return f"{subj_gloss} {adj_comp.text.upper()}"
        return adj_comp.text.upper()

    # Handle proper noun comments (e.g., "John")
    name_attr = next((t for t in doc if t.dep_ == "attr" and t.pos_ == "PROPN"), None)
    if name_attr:
        return np_gloss(name_attr)

    # Check for continuative aspect
    has_still = any(token.lower_ in {"still", "continue", "continuing"} for token in doc)
    if has_still:
        subj = nsubj_token(doc)
        subj_gloss = PRON_MAP.get(subj.lower_, subj.text.upper()) if subj and subj not in topic_heads else ""
        return f"{subj_gloss} CONTINUE".strip()

    # Otherwise, proceed with verb handling
    mv = main_verb(doc)
    if not mv and root.pos_ == "VERB":
        mv = root
    
    # NOUN PHRASE HANDLING HERE 
    if not mv:    
        # Just return prepositional phrases that aren't topicalized
        for token in doc:
            if token.dep_ == "prep" and token.lower_ in LOC_PREPS:
                pobj = next((c for c in token.children if c.dep_ == "pobj"), None)
                if pobj and pobj not in topic_heads:
                    return f"IN {np_gloss(pobj)}"
        
        return ""  # Return empty if nothing left to say

    # Subject pronoun - DON'T include if it's already topicalized
    subj = nsubj_token(doc)
    subj_gloss = ""
    if subj and subj not in topic_heads:
        subj_gloss = PRON_MAP.get(subj.lower_, subj.text.upper())

    # Use smart verb handler instead of simple lemma
    verb_gloss = smart_verb_handler(mv, doc)

    # Check if the verb already incorporates an object (contains hyphen)
    verb_includes_object = "-" in verb_gloss

    # Motion/directional tweaks
    if mv.lemma_.lower() == "go":
        has_to = any(t.dep_ == "prep" and t.lower_ == "to" for t in mv.children) or any(t.lower_ == "to" for t in doc)
        verb_gloss = "GO-TO" if has_to else "GO"
    elif mv.lemma_.lower() in {"walk", "run", "drive", "move"}:
        has_to = any(t.dep_ == "prep" and t.lower_ == "to" for t in mv.children) or any(t.lower_ == "to" for t in doc)
        if has_to:
            verb_gloss = f"{mv.lemma_.upper()}-TO"

    # Negation
    neg_present = any(t.lower_ in NEG_WORDS or t.dep_ == "neg" for t in doc)
    neg_suffix = " _neg" if neg_present else ""

    # Object (direct object) - but skip if it's already topicalized OR if verb already includes it
    obj_piece = ""
    if not verb_includes_object:
        dobj = next((t for t in doc if t.dep_ in {"dobj","obj"}), None)
        if dobj and dobj not in topic_heads:
            obj_piece = np_gloss(dobj)

    # Prepositional objects (like "on the table")
    prep_pieces = []
    for token in doc:
        if token.dep_ == "prep" and token.lower_ in LOC_PREPS:
            pobj = next((c for c in token.children if c.dep_ == "pobj"), None)
            if pobj and pobj not in topic_heads:
                prep_pieces.append(np_gloss(pobj))

    location_adverbs = []
    for token in doc:
        if token.dep_ in {"advmod", "prt"} and token.lower_ in {"here", "there", "away", "back", "home"}:
            if token not in topic_heads:
                location_adverbs.append(token.text.upper())

    # Handle "why" comments from the original sentence
    if "why" in doc.text.lower():
        reason_text = doc.text.split("?")[1].strip()
        if reason_text:
            reason_doc = nlp(reason_text)
            subj = nsubj_token(reason_doc)
            subj_gloss = PRON_MAP.get(subj.lower_, subj.text.upper()) if subj else ""
            comment_parts = [subj_gloss]

            mv = main_verb(reason_doc)
            if mv:
                comment_parts.append(mv.lemma_.upper())

            adj_comp = next((t for t in reason_doc if t.dep_ in {"acomp", "attr"} and t.pos_ == "ADJ"), None)
            if adj_comp:
                comment_parts.append(adj_comp.text.upper())

            return " ".join(comment_parts).strip()

    parts = [p for p in [subj_gloss, verb_gloss, obj_piece] + prep_pieces + location_adverbs if p]

    return (" ".join(parts) + neg_suffix).strip()