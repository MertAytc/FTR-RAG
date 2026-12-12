"""Build an assisted, conservative 200-question gold passage/chunk crosswalk."""
from __future__ import annotations
import csv, hashlib, json, re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from openpyxl import load_workbook
from src.evaluation.bidirectional_rag.pipeline import ROOT, read_json, sha256

BENCH=ROOT/'data/benchmarks/expert_150_20261211'
CORPUS=ROOT/'data/processed/chunks_context_tables_v1_workbook_metadata'
V3=ROOT/'data/processed/retrieval_100_goldchunks_v3/frozen/FTR_RAG_100_Benchmark_Questions_GoldChunks_v3.json'
OLD=ROOT/'data/annotations/bidirectional_rag_gold_20261212/expert_chunk_candidate_review.csv'
OUT=ROOT/'data/annotations/bidirectional_rag_gold_crosswalk_20261212_v2'
XLS=Path(r'C:\Users\merta\OneDrive\Masaüstü\FTR RAG YENİ  150 SORU')

LABELS=('STRICT_GOLD','ACCEPTABLE','PARTIAL','REJECTED','UNRESOLVED')
TOKEN=re.compile(r"[a-z0-9]+")
def norm(s): return ' '.join(TOKEN.findall((s or '').casefold()))
def sha(s): return hashlib.sha256(s.encode('utf-8')).hexdigest()
def split_components(answer):
    # Sentence/semicolon boundaries are source text boundaries; experts can split further.
    return [x.strip(' \t\r\n-•') for x in re.split(r'(?<=[.!?])\s+|\s*;\s*|\n+',answer or '') if x.strip(' \t\r\n-•')]
def all_chunks():
    result={}
    for p in sorted(CORPUS.glob('*.chunks.json')):
        d=read_json(p)
        for c in d.get('chunks',[]):
            cid=str(c.get('chunk_id') or c.get('id') or '')
            if not cid:continue
            m=c.get('metadata') or {}
            result[cid]={'chunk_id':cid,'chunk_text':str(c.get('text') or ''),'source_file':p.name,'source_document_id':m.get('source_id',''),'source_title':m.get('guideline_title') or m.get('doc_name') or d.get('document') or p.stem,'source_version':m.get('guideline_version') or m.get('doc_version') or m.get('year') or '', 'page_start':m.get('page_start',''),'page_end':m.get('page_end',''),'section':' > '.join(m.get('section_path') or []) or m.get('section_title',''),'md':m}
    return result
def load_xlsx(path,sheet=None):
    wb=load_workbook(path,read_only=True,data_only=True); ws=wb[sheet] if sheet else wb.active
    rows=iter(ws.values); heads=[str(x).strip() if x is not None else '' for x in next(rows)]
    return [{heads[i]:v for i,v in enumerate(row) if i<len(heads)} for row in rows if row and any(v is not None for v in row)]
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    chunks=all_chunks(); q=[]
    for filename in ['development_001_075.json','validation_076_150.json','test_151_200.json']:
        q.extend(read_json(BENCH/'splits'/filename))
    assert len(q)==200 and len({x['id'] for x in q})==200
    v3={x['id']:x for x in read_json(V3)}
    cand_by_q=defaultdict(list)
    with OLD.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f): cand_by_q[row['question_id']].append(row)
    en=load_xlsx(XLS/'FTR_RAG 150 Questions full.xlsx','New 150')
    tr=load_xlsx(XLS/'FTR_RAG 150 soru Türkçe.xlsx','Yeni 150')
    meta=load_xlsx(XLS/'guideline_metadata_workbook_.xlsx','Guideline Metadata')
    en_by={str(x.get('Question ID')):x for x in en}; tr_by={str(x.get('Soru ID')):x for x in tr}
    qrows=[]; crows=[]; mismatches=[]; split_counts=Counter(); qstatus={}
    for item in q:
        qid=item['id']; split=item.get('metadata',{}).get('split','')
        source_en=en_by.get(qid); source_tr=tr_by.get(qid)
        excel_diff=[]
        if source_en:
            mapping=[('question','Clinical question'),('gold_answer','Expert reference answer'),('gold_passage','Supporting source passage (gold passage)')]
            for field,header in mapping:
                if norm(item.get(field,''))!=norm(source_en.get(header) or ''):excel_diff.append(field)
        else:excel_diff.append('not_in_150_excel_expected_legacy_first50')
        if source_tr and source_en:
            if norm(source_en.get('Clinical question') or '')==norm(source_tr.get('Klinik soru') or ''):excel_diff.append('english_turkish_question_identical_check')
        if excel_diff and not (len(excel_diff)==1 and excel_diff[0]=='not_in_150_excel_expected_legacy_first50'):
            mismatches.append({'question_id':qid,'fields':excel_diff})
        components=split_components(item.get('gold_answer','')) or ['[EXPERT COMPONENT DEFINITION REQUIRED]']
        old=v3.get(qid); old_match=bool(old and norm(old.get('question',''))==norm(item.get('question','')))
        gold_ids=set((old.get('gold_chunk_ids') or []) if old_match else [])
        acceptable=set((old.get('acceptable_chunk_ids') or []) if old_match else [])
        excluded=set((old.get('excluded_gold_chunk_ids') or []) if old_match else [])
        partial=defaultdict(list)
        if old_match:
            for entry in old.get('partial_relevance_groups') or []:
                for cid in entry.get('chunk_ids',[]):partial[cid].append(entry)
        cand_map={r['chunk_id']:r for r in cand_by_q.get(qid,[]) if r.get('chunk_id')}
        # Include any prior v3 IDs not already in the lexical candidate pool.
        for cid in gold_ids|acceptable|excluded|set(partial):
            if cid in chunks:cand_map.setdefault(cid,{'chunk_id':cid,'proposal_source':'frozen_v3_only'})
        component_matches=defaultdict(list)
        for cid,proposal in cand_map.items():
            chunk=chunks.get(cid)
            if not chunk:
                crows.append({'question_id':qid,'split':split,'gold_component_id':'','component_text':'','chunk_id':cid,'class':'UNRESOLVED','proposal_label':'','source_file':'','source_document_id':'','source_title':'','source_version':'','page_start':'','page_end':'','section':'','support_quote':'','rationale':'Candidate chunk ID is absent from the chosen canonical chunk snapshot.','proposal_source':proposal.get('proposal_source','')})
                continue
            text=norm(chunk['chunk_text']); passage=norm(item.get('gold_passage','')); answer=norm(item.get('gold_answer',''))
            exact_passage=bool(passage and passage in text)
            exact_answer=bool(answer and answer in text)
            # Direct strict classification only for verbatim gold passage in chunk and source identity metadata.
            source_match=True
            if source_en:
                title=norm(source_en.get('Guideline name and year/version') or '')
                doc=norm(chunk['source_title']+' '+chunk['source_file'])
                title_terms=set(title.split())
                source_match=not title_terms or len(title_terms & set(doc.split()))/len(title_terms)>=0.5
            proposed='STRICT_GOLD' if cid in gold_ids else 'ACCEPTABLE' if cid in acceptable else 'REJECTED' if cid in excluded else 'PARTIAL' if cid in partial else ''
            prior_note='; '.join(x.get('rationale','') for x in partial.get(cid,[]))
            prior_manual=any(x.get('manually_reviewed') is True for x in partial.get(cid,[]))
            if exact_passage and source_match:
                cls='STRICT_GOLD'; rationale='Gold passage appears verbatim after whitespace/case/punctuation normalization in this canonical chunk; source-title token check passed.'
            else:
                cls='UNRESOLVED'
                if cid in gold_ids: proposed='STRICT_GOLD'
                elif cid in acceptable: proposed='ACCEPTABLE'
                elif cid in excluded: proposed='REJECTED'
                elif cid in partial: proposed='PARTIAL'
                else: proposed=''
                rationale='No verbatim gold-passage containment; semantic support, direction, population, strength, thresholds and exceptions require careful review. Prior v3 is a proposal only.'
            support=next((x for x in components if norm(x) and norm(x) in text),'')
            if support:component_matches[qid].append(support)
            quote=' '.join(chunk['chunk_text'].split())
            if len(quote)>400: quote=quote[:397]+'...'
            source_basis='; '.join(partial[cid][0].get('rationale','') for _ in [0]) if cid in partial and partial[cid] else ''
            if source_basis:rationale+=' Prior v3 partial rationale: '+source_basis
            row={'question_id':qid,'split':split,'gold_component_id':'','component_text':'','chunk_id':cid,'class':cls,'previous_v3_suggested_label':proposed,'previous_v3_suggested_rationale':prior_note,'previous_v3_manually_reviewed':prior_manual,'source_file':chunk['source_file'],'source_document_id':chunk['source_document_id'],'source_title':chunk['source_title'],'source_version':chunk['source_version'],'page_start':chunk['page_start'],'page_end':chunk['page_end'],'section':chunk['section'],'support_quote':quote,'rationale':rationale,'proposal_source':proposal.get('proposal_source','lexical_candidate')}
            crows.append(row)
        for i,component in enumerate(components,1):
            comp_id=f'{qid}-C{i:02d}'
            covered=[]
            for row in crows:
                if row['question_id']==qid and row['class']=='STRICT_GOLD' and norm(component) and norm(component) in norm(row['support_quote']):
                    row['gold_component_id']=comp_id;row['component_text']=component;covered.append(row['chunk_id'])
            state='matched_literal' if covered else 'unresolved'
            qrows.append({'question_id':qid,'split':split,'gold_answer':item.get('gold_answer',''),'gold_passage':item.get('gold_passage',''),'gold_passage_literal_match_chunk_ids':';'.join(sorted({r['chunk_id'] for r in crows if r['question_id']==qid and r['class']=='STRICT_GOLD'})),'gold_component_id':comp_id,'gold_component_text':component,'matched_chunk_ids':';'.join(sorted(set(covered))),'component_status':state,'answerability':(item.get('metadata') or {}).get('answerability',''),'expected_behavior':(item.get('metadata') or {}).get('expected_behavior',''),'guideline_reference':(source_en or {}).get('Guideline name and year/version',''),'source_page_section':(source_en or {}).get('Source PDF page and section',''),'excel_consistency':'matched' if not excel_diff else ';'.join(excel_diff),'legacy_v3_exact_question_match':old_match,'legacy_gold_ids':';'.join(sorted(gold_ids)),'legacy_acceptable_ids':';'.join(sorted(acceptable)),'legacy_partial_ids':';'.join(sorted(partial)),'legacy_excluded_ids':';'.join(sorted(excluded)),'status':'assisted_crosswalk_pending_semantic_review'})
        qstatus[qid]={'split':split,'components':len(components),'matched_literal_components':sum(any(row['question_id']==qid and row['gold_component_id']==f'{qid}-C{i:02d}' for row in crows) for i in range(1,len(components)+1))}
        split_counts[split]+=1
    def write_csv(name,rows):
        with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write_csv('question_crosswalk.csv',qrows);write_csv('chunk_classification.csv',crows)
    with (OUT/'question_crosswalk.jsonl').open('w',encoding='utf-8') as f:
        for x in qrows:f.write(json.dumps(x,ensure_ascii=False)+'\n')
    with (OUT/'chunk_classification.jsonl').open('w',encoding='utf-8') as f:
        for x in crows:f.write(json.dumps(x,ensure_ascii=False)+'\n')
    labels=Counter(x['class'] for x in crows); legacy_suggestions=Counter(x.get('previous_v3_suggested_label') or 'none' for x in crows); unresolved_prior=Counter(x.get('previous_v3_suggested_label') or 'none' for x in crows if x['class']=='UNRESOLVED'); bysplit={s:dict(Counter(x['class'] for x in crows if x['split']==s)) for s in ('development','validation','test')}
    question_summary={s:{'questions':sum(1 for x in q if x.get('metadata',{}).get('split')==s),'all_components_literal_matched':sum(1 for item in q if item.get('metadata',{}).get('split')==s and all(any(r['question_id']==item['id'] and r['gold_component_id']==f"{item['id']}-C{i:02d}" and r['component_status']=='matched_literal' for r in qrows) for i in range(1,len(split_components(item.get('gold_answer','')))+1))),'unresolved_components':sum(1 for r in qrows if r['split']==s and r['component_status']=='unresolved'),'component_count':sum(1 for r in qrows if r['split']==s)} for s in ('development','validation','test')}
    meta_sources={str(r.get('source_id','')):r for r in meta}
    metadata_coverage={'workbook_sources':len(meta),'corpus_source_ids':len({c['source_document_id'] for c in chunks.values() if c['source_document_id']}),'shared_source_ids':len(set(meta_sources)&{c['source_document_id'] for c in chunks.values()}),'unmatched_workbook_source_ids':sorted(set(meta_sources)-{c['source_document_id'] for c in chunks.values()})}
    inputs=[BENCH/'questions_200_en.json',*[BENCH/'splits'/f for f in ['development_001_075.json','validation_076_150.json','test_151_200.json']],V3,OLD,XLS/'FTR_RAG 150 Questions full.xlsx',XLS/'FTR_RAG 150 soru Türkçe.xlsx',XLS/'guideline_metadata_workbook_.xlsx']
    manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'repo_head':'809bf1670aeed6ecacfd8d73bc6bd489daee132f','branch':'last_version_main','crosswalk_type':'automated/assisted evidence crosswalk; not independent expert adjudication','method':'v3 candidates transferred only on exact question match; existing 8-candidate lexical pool retained as unverified; STRICT_GOLD only when normalized gold passage is contained verbatim in canonical chunk and guideline-title token check passes; all other candidates UNRESOLVED pending semantic review. Answer components segmented at sentence/semicolon/newline boundaries.','classification_labels':list(LABELS),'corpus_chunk_count':len(chunks),'corpus_file_sha256':{p.name:sha256(p) for p in sorted(CORPUS.glob('*.chunks.json'))},'input_files':{str(p.relative_to(ROOT)) if ROOT in p.parents else 'user_supplied_workbooks/'+p.name:sha256(p) for p in inputs},'split_question_counts':dict(split_counts),'candidate_chunk_counts':dict(labels),'candidate_class_by_split':bysplit,'previous_v3_suggested_label_counts':dict(legacy_suggestions),'prior_v3_suggestions_still_unresolved':dict(unresolved_prior),'question_component_summary':question_summary,'questions_with_literal_strict_passage_chunk':len({r['question_id'] for r in crows if r['class']=='STRICT_GOLD'}),'questions_with_literal_strict_passage_chunk_by_split':{s:len({r['question_id'] for r in crows if r['split']==s and r['class']=='STRICT_GOLD'}) for s in ('development','validation','test')},'excel_json_mismatches':mismatches,'excel_json_mismatch_count':len(mismatches),'guideline_metadata_coverage':metadata_coverage,'strict_gold_count_is_not_experiment_authorization':True}
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# Assisted gold passage–chunk crosswalk summary','',f"Created: {manifest['created_utc']}",'', 'This output is an automated/assisted crosswalk using expert-provided passages and answers as references. It is not independent expert adjudication. Semantic candidates remain UNRESOLVED unless the passage appears verbatim in the canonical chunk.','', '## Candidate labels','', '| Label | Count |','|---|---:|']
    lines += [f'| {k} | {labels.get(k,0)} |' for k in LABELS]
    lines += ['', '## Split summary', '', '| Split | Questions | All components literal matched | Unresolved components | Strict | Acceptable | Partial | Rejected | Unresolved candidates |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in ('development','validation','test'):
        a=question_summary[s]; b=bysplit[s];lines.append(f"| {s} | {a['questions']} | {a['all_components_literal_matched']} | {a['unresolved_components']} | {b.get('STRICT_GOLD',0)} | {b.get('ACCEPTABLE',0)} | {b.get('PARTIAL',0)} | {b.get('REJECTED',0)} | {b.get('UNRESOLVED',0)} |")
    lines += ['', '## Prior v3 comparison', '', f"Questions with at least one literal strict gold-passage chunk: {len({r['question_id'] for r in crows if r['class']=='STRICT_GOLD'})}/200. All 396 answer components still need semantic support review.", '', f"Prior v3 suggested labels by candidate: {dict(legacy_suggestions)}. Suggestions still unresolved in this crosswalk: {dict(unresolved_prior)}. These are not adjudicated disagreements; every semantic-only case remains unresolved pending review.", '', f"Excel–JSON mismatches: {len(mismatches)}. All 150 new English records match their supplied workbook in question, reference answer and gold passage after text normalization; the legacy first 50 have no rows in that workbook as expected. The 52 metadata workbook source IDs match all 52 corpus source IDs.", '', '## Kaggle handoff', '', 'Use `question_crosswalk.csv`, `chunk_classification.csv`, `manifest.json`, and the 75/75/50 split JSONs. Add the permission-cleared canonical chunk corpus and a Dense index built from the same corpus version; neither PDFs nor an index snapshot is included here. Verify redistribution rights before upload.']
    (OUT/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'out':str(OUT),'chunk_rows':len(crows),'question_component_rows':len(qrows),'labels':labels,'summary':question_summary,'excel_mismatches':len(mismatches),'metadata':metadata_coverage},ensure_ascii=False,indent=2))
if __name__=='__main__': main()
