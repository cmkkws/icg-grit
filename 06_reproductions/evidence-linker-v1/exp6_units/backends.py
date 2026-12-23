"""Load offline weights only for explicit CPU execution."""
import math
from time import perf_counter

NLI = "cross-encoder/nli-deberta-v3-small"
REVISION = "fa2804872c3b4bd748f38c0185cc85775361e735"
FILES = ("config.json","tokenizer.json","tokenizer_config.json","special_tokens_map.json",
         "added_tokens.json","spm.model","model.safetensors")

def nli_path(download=False):
    from huggingface_hub import snapshot_download
    from pathlib import Path
    path=Path(snapshot_download(NLI,revision=REVISION,allow_patterns=list(FILES),local_files_only=not download))
    if not all((path/name).is_file() for name in FILES):
        raise ValueError("Incomplete offline NLI snapshot")
    return path

def infer(texts, rules, family, mock):
    if mock:
        return {t:[(0.,0.,0.,0.) for _ in rules] for t in texts}, {}
    import gc
    import torch
    import numpy as np
    import eval_dense_rerank as dense
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.set_num_threads(2)
    if not texts:
        return {}, {}
    clock = perf_counter()
    model = (dense.MedCPTBiEncoder if family=="medcpt" else dense.Qwen3BiEncoder)("cpu")
    def norm(x):
        return x / np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    hypotheses = [r.hypothesis for r in rules]
    sim = norm(model.encode_docs(texts)) @ norm(model.encode_queries(hypotheses)).T
    del model
    gc.collect()
    t1 = perf_counter()
    model = (dense.MedCPTReranker if family=="medcpt" else dense.Qwen3Reranker)("cpu")
    rank = np.array([model.score_pairs(h,texts) for h in hypotheses]).T
    if family=="medcpt":
        rank = 1/(1+np.exp(-np.clip(rank,-60,60)))
    if not (np.isfinite(rank).all() and (rank>=0).all() and (rank<=1).all() and
            np.isfinite(sim).all() and (np.abs(sim)<=1.00001).all()):
        raise ValueError("Out-of-range model scores")
    sim=np.clip(sim,-1,1)
    del model
    gc.collect()
    t2 = perf_counter()
    tok = AutoTokenizer.from_pretrained(nli_path(),local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(nli_path(),local_files_only=True,use_safetensors=True).eval()
    idx = {v.lower():int(k) for k,v in model.config.id2label.items()}
    if set(idx)!={"entailment","contradiction","neutral"}:
        raise ValueError("Unexpected NLI label map")
    matrix={}
    with torch.inference_mode():
        for i,text in enumerate(texts):
            batch=tok([text]*len(rules),hypotheses,padding=True,return_tensors="pt")
            if batch.input_ids.shape[1]>512:
                raise ValueError("NLI input exceeds limit")
            p=model(**batch).logits.softmax(-1)
            matrix[text]=[(float(sim[i,j]),float(rank[i,j]),float(p[j,idx["entailment"]]),
                           float(p[j,idx["contradiction"]])) for j in range(len(rules))]
            if not all(math.isfinite(v) for row in matrix[text] for v in row):
                raise ValueError("Non-finite evidence score")
    return matrix,dict(E1=t1-clock,E2=t2-t1,E3=perf_counter()-t2)
