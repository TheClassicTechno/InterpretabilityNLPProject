"""Local diagnostic for bidirectional last-token head patching. No head selection."""
import json
import sys
import torch

def swap(x, heads, count):
    if x.ndim!=3 or x.size(0)!=2 or count<=0 or x.size(-1)%count:
        raise ValueError('Expected two aligned prompts and equal-width query heads')
    if len(set(heads))!=len(heads) or any(h<0 or h>=count for h in heads):
        raise ValueError('Invalid head list')
    y = x.clone()
    width = x.size(-1)//count
    for h in heads:
        block = slice(h*width,(h+1)*width)
        y[:,-1,block] = x.flip(0)[:,-1,block]
    return y

@torch.inference_mode()
def smoke(name):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name,local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(name,local_files_only=True,
                                                attn_implementation='eager').eval()
    count = model.config.num_attention_heads
    if model.config.model_type=='gpt2':
        proj = model.transformer.h[-1].attn.c_proj
    elif model.config.model_type=='qwen2':
        proj = model.model.layers[-1].self_attn.o_proj
    else:
        raise ValueError('Unsupported architecture')
    inputs = ['When John and Mary went to the store, '+n+' gave a book to' for n in ('John','Mary')]
    ids = tok(inputs,return_tensors='pt',add_special_tokens=False).input_ids
    if (ids[0]!=ids[1]).sum().item()!=1:
        raise ValueError('Expected a single token substitution')
    a,b = [tok.encode(' '+n,add_special_tokens=False) for n in ('Mary','John')]
    if len(a)!=1 or len(b)!=1:
        raise ValueError('Expected one token per answer')
    def forward(heads=None):
        calls = []
        def hook(module,args):
            calls.append(1)
            return (swap(args[0],heads,count),)+args[1:]
        handle = None if heads is None else proj.register_forward_pre_hook(hook)
        try:
            logits = model(ids,use_cache=False).logits[:,-1].float()
        finally:
            if handle is not None:
                handle.remove()
        if heads is not None and len(calls)!=1:
            raise RuntimeError('Projection did not run exactly once')
        return logits
    base = forward()
    torch.testing.assert_close(base,forward([]),rtol=0,atol=0)
    one = forward([0])
    all_heads = forward(list(range(count)))
    torch.testing.assert_close(base,forward(),rtol=0,atol=0)
    def contrast(x):
        return (x[:,a[0]]-x[:,b[0]]).tolist()
    if not torch.isfinite(all_heads).all() or not torch.isfinite(one).all() or torch.equal(one,base):
        raise RuntimeError('Invalid patch output')
    return dict(model=name,revision=model.config._commit_hash,heads=count,
                baseline=contrast(base),head_zero_swapped=contrast(one),
                all_last_layer_heads_swapped=contrast(all_heads))

if __name__=='__main__':
    torch.set_num_threads(3)
    print(json.dumps(smoke(sys.argv[1]),indent=2))
