from typing import List, Tuple, Optional
import spacy

from constants import LOC_PREPS, PSYCH_OR_OBJECT_TOPICALIZE, BE_FORMS, PRON_MAP
from nlp_utils import extract_time, nsubj_token, main_verb, dobj_token, is_question, contains_wh
from gloss_utils import pp_loc_topic, np_gloss, pron_gloss

def choose_topics(doc, wh_flag: bool,q_flag: bool) -> Tuple[List[str], List[spacy.tokens.Token], str]:    
    # Check if this is a fragment/subordinate clause first
    text = doc.text.lower().strip()
    if text.startswith(('because', 'although', 'since', 'when', 'if', 'after', 'before')):
        return [], [], "fragment-no-topic"

    # Get main verb once at the beginning
    mv = main_verb(doc)

    # Handle imperative sentences 
    root = doc[:].root
    if root.pos_ == "VERB" and nsubj_token(doc) is None:
        
        # 1. Look for location adverbs
        location_adv = next((t for t in doc if t.dep_ in {"advmod", "prt"} and t.lower_ in {"here", "there", "away","home"}), None)
        if location_adv:
            return [location_adv.text.upper()], [location_adv], "imperative-loc"
        
        # 2. Look for prepositional objects
        for token in doc:
            if token.dep_ == "prep" and token.lower_ in {"to", "at", "in", "on"}:
                pobj = next((c for c in token.children if c.dep_ == "pobj"), None)
                if pobj:
                    return [np_gloss(pobj)], [pobj], "imperative-prep-obj"
        
        # 3. Look for direct objects
        dobj = dobj_token(doc)
        if dobj:
            return [np_gloss(dobj)], [dobj], "imperative-dobj"
        
        return [], [], "imperative-no-topic"

    # Time + Location topicalization 
    time_phrase = extract_time(doc)
    if time_phrase and any(t.lower_ in LOC_PREPS for t in doc):
        loc = pp_loc_topic(doc)
        if loc:
            head = next((t for t in doc if t.text.upper() in loc.split()), None)
            return [loc], [head] if head else [], "time-loc"

    # Motion with destination ("go to", "come to") 
    if mv and mv.lemma_.lower() in {"go", "come", "move", "travel", "walk", "run", "drive"}:
        # Look for "to" preposition
        for token in doc:
            if token.dep_ in {"prep", "agent"} and token.lower_ == "to":
                # Look for the object of "to"
                pobj = next((c for c in token.children if c.dep_ in {"pobj", "dobj"}), None)
                if pobj and pobj.pos_ in {"NOUN", "PROPN", "PRON"}:
                    return [np_gloss(pobj)], [pobj], "destination"
        
        # Check for direct objects that might be destinations
        dobj = dobj_token(doc)
        if dobj and dobj.pos_ in {"NOUN", "PROPN"}:
            return [np_gloss(dobj)], [dobj], "destination-direct"

    # Verbs with "to" preposition
    if mv and mv.lemma_.lower() in {"listen", "talk", "speak", "refer", "respond"}:
        to_token = next((t for t in doc if t.dep_ == "prep" and t.lower_ == "to"), None)
        if to_token:
            pobj = next((c for c in to_token.children if c.dep_ == "pobj"), None)
            if pobj:
                return [np_gloss(pobj)], [pobj], "verb-to-obj"


    # Instrumental/Method topicalization (e.g., "I go by bus")
    mv = main_verb(doc)
    if mv and mv.lemma_.lower() in {"go", "come", "travel", "move"}:
        for token in doc:
            if token.dep_ == "prep" and token.lower_ in {"by", "with", "via"}:
                pobj = next((c for c in token.children if c.dep_ == "pobj"), None)
                if pobj:
                    return [np_gloss(pobj)], [pobj], "instrumental"

    # Copular sentences handling
    be_verbs = [t for t in doc if t.lemma_.lower() in BE_FORMS]
    if be_verbs:
        # Copular sentences with location phrases
        loc_prep_phrase_token = next((t for t in doc if t.dep_ == "prep" and t.lower_ in LOC_PREPS), None)
        if loc_prep_phrase_token:
            subj = nsubj_token(doc)
            if subj:
                subj_gloss = PRON_MAP.get(subj.lower_, subj.text.upper()) if subj.pos_ == "PRON" else np_gloss(subj)
                return [subj_gloss], [subj], "cop-loc-subj"

        # Simple copular sentences without location
        subj = nsubj_token(doc)
        if subj:
            attr = next((t for t in doc if t.dep_ in {"attr", "acomp"}), None)
            if attr:
                subj_gloss = PRON_MAP.get(subj.lower_, subj.text.upper()) if subj.pos_ == "PRON" else np_gloss(subj)
                return [subj_gloss], [subj], "copular"

    # ADJ as root topicalization
    root = doc[:].root
    if root.pos_ == "ADJ":
        subj = nsubj_token(doc)
        if subj:
            subj_gloss = PRON_MAP.get(subj.lower_, subj.text.upper()) if subj.pos_ == "PRON" else np_gloss(subj)
            return [subj_gloss], [subj], "subj-adj"

    # Ditransitive verbs
    mv = main_verb(doc)
    if mv and mv.lemma_.lower() in {"give", "lend"}:
        obj = dobj_token(doc)
        if obj:
            return [np_gloss(obj)], [obj], "give-lend-obj"

    # Psych/transfer verbs
    if mv and mv.lemma_.lower() in PSYCH_OR_OBJECT_TOPICALIZE:
        obj = dobj_token(doc)
        if obj:
            return [np_gloss(obj)], [obj], "obj"

    # Perception verbs
    if mv and mv.lemma_.lower() in {"watch", "see", "look", "hear", "listen", "feel"}:
        obj = dobj_token(doc)
        if obj:
            return [np_gloss(obj)], [obj], "perception-obj"

    # Gerunds/verb objects - MODIFIED
    if mv and mv.pos_ == "VERB":
        for token in doc:
            if token.dep_ in {"xcomp", "ccomp", "dobj"} and token.pos_ in {"VERB", "NOUN"}:
                if token.pos_ == "VERB":
                    # Don't topicalize verbs
                    return [], [], "no-topic-verb-gerund"
                else:  # It's a NOUN
                    return [np_gloss(token)], [token], "gerund-noun"

    # Continuative aspect 
    if any(token.lower_ in {"still", "continue", "continuing"} for token in doc):
      mv = main_verb(doc)
      if mv and mv.pos_ == "VERB":
          # TOPICALIZE the verb for continuative aspect
          return [mv.lemma_.upper()], [mv], "continuative-verb"
    # Don't topicalize first-person pronouns
    subj = nsubj_token(doc)
    if subj and subj.lower_ in {"i", "me"} and not q_flag:
        return [], [], "no-topic-first-person"

    # WH-questions: don't topicalize pronouns
    if wh_flag and q_flag:
        subj = nsubj_token(doc)
        if subj and subj.pos_ == "PRON":
            return [], [], "wh-no-topic"

    # Fallback: subject as topic
    if subj and not (q_flag and subj.pos_ == "PRON"):
        subj_gloss = PRON_MAP.get(subj.lower_, subj.text.upper()) if subj.pos_ == "PRON" else np_gloss(subj)
        return [subj_gloss], [subj], "subj"

    # Last resort 
    content = next((t for t in doc if t.pos_ in {"NOUN","PROPN","PRON"}), doc[0])
    
    # Don't topicalize verbs in last resort
    if content.pos_ == "VERB":
        return [], [], "no-topic-verb-last-resort"
    
    if content.pos_ == "PRON":
        content_gloss = PRON_MAP.get(content.lower_, content.text.upper())
        return [content_gloss], [content], "fallback"
    else:
        return [np_gloss(content)], [content], "fallback"