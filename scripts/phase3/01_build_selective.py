"""Morphological ambiguity detection and selective diacritization.

Requires CAMeL morphology DB and original Undiac/Full datasets. Writes only to
work/. The frozen selective CSV remains authoritative for exact replay.
"""
import argparse
from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache
import unicodedata
import regex
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from datasets import load_dataset
from camel_tools.morphology.database import MorphologyDB
from camel_tools.morphology.analyzer import Analyzer
from camel_tools.utils.dediac import dediac_ar
from common import ROOT, DATA, WORK, FIELDS, CONFIG, read_csv, save_csv

WORD_RE = regex.compile(r'\p{L}[\p{L}\p{M}]*')
ARABIC_LETTERS_RE = regex.compile(r'[\u0621-\u063A\u0641-\u064A]+')
ORTH_MAP = str.maketrans({'أ':'ا','إ':'ا','آ':'ا','ٱ':'ا','ؤ':'و','ئ':'ي','ى':'ي','ی':'ي','ک':'ك','ة':'ه'})
CONTENT_PREFIXES = ('noun','verb','adj')
FINAL_MARKS = 'ًٌٍَُِْ'


def make_detector():
    analyzer = Analyzer(MorphologyDB.builtin_db('calima-msa-r13'), backoff='NONE')

    @lru_cache(maxsize=100000)
    def morphological_ambiguity(word):
        groups = {}
        for analysis in analyzer.analyze(word):
            lex, pos, form = (analysis.get(k) for k in ('lex','pos','diac'))
            if not (lex and pos and form):
                continue
            if not isinstance(pos, str) or not pos.startswith(CONTENT_PREFIXES):
                continue
            if dediac_ar(form) != word:
                continue
            groups.setdefault((lex, pos), set()).add(form.rstrip(FINAL_MARKS))
        keys = list(groups)
        return any(a != b for i, k in enumerate(keys) for l in keys[i+1:]
                   for a in groups[k] for b in groups[l])

    assert all(morphological_ambiguity(w) for w in ['علم','ملك','شعر','كتب'])
    assert not morphological_ambiguity('مشروع')
    return morphological_ambiguity


def canonical_word(word):
    return dediac_ar(unicodedata.normalize('NFC', word)).translate(ORTH_MAP)


def build_field(text, full, qid, field, detector):
    if not isinstance(text, str):
        return text, []
    um = list(WORD_RE.finditer(text))
    candidates = [(i,m) for i,m in enumerate(um)
                  if ARABIC_LETTERS_RE.fullmatch(m.group()) and detector(m.group())]
    if not candidates:
        return text, []
    fm = list(WORD_RE.finditer(full)) if isinstance(full,str) else []
    if not isinstance(full,str):
        matched = {}
    elif len(um) == len(fm):
        # Exact original position-wise policy when token counts match.
        matched = dict(enumerate(range(len(um))))
    else:
        # Sequence alignment for fields with unequal token counts.
        matcher = SequenceMatcher(None, [canonical_word(m.group()) for m in um],
                                  [canonical_word(m.group()) for m in fm], autojunk=False)
        matched = {b.a+k:b.b+k for b in matcher.get_matching_blocks() for k in range(b.size)}
    logs, replacements = [], []
    for i,m in candidates:
        word = m.group()
        fword = fm[matched[i]].group() if i in matched else ''
        if not isinstance(full,str): status = 'missing_full'
        elif i not in matched: status = 'unaligned_candidate'
        elif canonical_word(word) != canonical_word(fword): status = 'base_mismatch'
        elif dediac_ar(fword) == fword: status = 'no_diacritics'
        else:
            # Whole-token copy is deliberate: normalized matches can retain orthographic changes.
            status = 'copied_exact' if dediac_ar(fword) == word else 'copied_orthographic'
            replacements.append((m.start(),m.end(),fword))
        logs.append(dict(ID=qid,Field=field,Token_Index=i,Word=word,Full_Word=fword,Status=status))
    for start,end,word in reversed(replacements):
        text = text[:start] + word + text[end:]
    return text, logs


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=str,default=str(WORK/'preprocessing'))
    ap.add_argument('--undiac-revision',default=None,help='Optional dataset revision; original revision not supplied')
    ap.add_argument('--full-revision',default=None)
    args=ap.parse_args()
    from pathlib import Path
    out=Path(args.output)
    undiac=load_dataset('go-inoue/ArabicMMLU_undiac','All',split='test',revision=args.undiac_revision)
    full=load_dataset('go-inoue/ArabicMMLU_full','All',split='test',revision=args.full_revision)
    ids=[str(r['ID']) for r in undiac]
    full_by_id={str(r['ID']):r for r in full}
    assert len(ids)==len(set(ids))==len(full)==len(full_by_id)==14455
    assert set(ids)==set(full_by_id)
    frozen=read_csv(ROOT/'metadata/ArabicMMLU_frozen_eval_split.csv').set_index('ID').Evaluation_Split
    assert set(ids)==set(frozen.index)
    rng=np.random.default_rng(CONFIG['seed'])
    shuffled=rng.permutation(np.asarray(ids,dtype=str))
    cal=set(shuffled[:round(len(ids)*CONFIG['calibration_ratio'])])
    assert cal==set(frozen[frozen.eq('calibration')].index), 'Dataset order/split differs from archived run'
    detector=make_detector(); rows=[]; audit=[]
    for u in tqdm(undiac,desc='Build selective input'):
        qid=str(u['ID']); f=full_by_id[qid]; row=dict(u); logs=[]
        assert u['Answer Key']==f['Answer Key']
        for field in FIELDS:
            row[field], decisions=build_field(u.get(field),f.get(field),qid,field,detector)
            logs.extend(decisions)
        copied=sum(l['Status'] in ('copied_exact','copied_orthographic') for l in logs)
        row.update(candidate_count=len(logs),copied_words=copied,eligible=int(copied>0),Evaluation_Split=frozen[qid])
        rows.append(row);audit.extend(logs)
    rebuilt=pd.DataFrame(rows); log=pd.DataFrame(audit)
    assert len(rebuilt)==14455 and rebuilt.ID.is_unique
    assert tuple(rebuilt[c].sum() for c in ['candidate_count','copied_words','eligible'])==(103851,102792,13950)
    save_csv(rebuilt,out/'selective_rebuilt.csv');save_csv(log,out/'alignment_audit.csv')
    # Semantic CSV equality (missing text serialized as empty), not file-byte equality.
    expected=read_csv(DATA/'ArabicMMLU_selective_test.csv',keep_default_na=False).set_index('ID')
    actual=read_csv(out/'selective_rebuilt.csv',keep_default_na=False).set_index('ID')
    for column in expected.columns:
        pd.testing.assert_series_equal(actual.loc[expected.index,column].astype(str),expected[column].astype(str),check_names=False)
    print('Selective data matches frozen input; alignment:',Counter(log.Status))

if __name__=='__main__': main()
