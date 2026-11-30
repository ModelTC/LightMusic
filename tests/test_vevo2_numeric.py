"""Verify Vevo2 attention against independent legacy Transformers mathematics.

Runs in a fresh process to keep Amphion's generic `models` imports isolated from
other backend tests. No model weights or GPU are needed.
"""
from pathlib import Path
import subprocess
import sys
import unittest


class Vevo2Numerics(unittest.TestCase):
    def test_legacy_attention_and_complete_diffusion_forward(self):
        root=Path(__file__).resolve().parents[1]
        if not (root/'third_party/vevo2_runtime/runtime_manifest.json').exists():
            self.skipTest('Prepare scoped Vevo2 dependencies')
        program=r'''
import importlib.util
import torch
from transformers import LlamaConfig
from transformers.models.llama import modeling_llama
from music_cover.backends.vevo2_compat import load_modules
original=modeling_llama.LlamaAttention.forward
_,module=load_modules()
assert modeling_llama.LlamaAttention.forward is original
torch.set_num_threads(4)
spec=importlib.util.spec_from_file_location('legacy','tests/fixtures/soulx_legacy_attention.py')
legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
for hidden,heads,length in ((64,4,1),(64,4,37),(1024,16,9)):
    torch.manual_seed(731)
    config=LlamaConfig(hidden_size=hidden,intermediate_size=4*hidden,num_attention_heads=heads,num_key_value_heads=heads,attention_dropout=0.,use_cache=False)
    config.pretraining_tp=1
    oracle=legacy.LlamaAttention(config,layer_idx=0).eval()
    current=module.OldLlamaAttention(config,layer_idx=0).eval()
    current.load_state_dict(oracle.state_dict(),strict=True)
    x=torch.randn(2,length,hidden);pos=torch.arange(length)[None,:]+117
    mask=torch.zeros(2,1,length,length)
    if length>5:mask[0,:,:,-3:]=torch.finfo(torch.float32).min
    with torch.no_grad():
        expected=oracle(x,attention_mask=mask,position_ids=pos)[0]
        actual=current(x,attention_mask=mask,position_ids=pos)[0]
    torch.testing.assert_close(actual,expected,atol=1e-5,rtol=1e-4)
    print('Vevo2 legacy parity',hidden,length,float((actual-expected).abs().max()))
model=module.DiffLlama(mel_dim=8,hidden_size=64,num_heads=4,num_layers=2).eval()
model.config.use_cache=False
x=torch.randn(1,8,8);cond=torch.randn(1,8,64);step=torch.tensor([.5]);mask=torch.ones(1,8)
other=x.clone();other[:,-1]+=torch.randn(8)*10
with torch.no_grad():
    a=model(x,step,cond,mask);b=model(other,step,cond,mask)
assert a.shape==x.shape and torch.isfinite(a).all()
layer=module.LlamaNARDecoderLayer(LlamaConfig(hidden_size=64,intermediate_size=256,num_attention_heads=4,num_key_value_heads=4,use_cache=False),layer_idx=0).eval()
x=torch.randn(1,8,64);other=x.clone();other[:,-1]+=torch.randn(64)*10
condition=torch.randn(1,64)
with torch.no_grad():
    a=layer(x,condition,attention_mask=torch.zeros(1,1,8,8),position_ids=torch.arange(8)[None,:])[0]
    b=layer(other,condition,attention_mask=torch.zeros(1,1,8,8),position_ids=torch.arange(8)[None,:])[0]
assert float((a[:,0]-b[:,0]).abs().max())>1e-4, 'Noncausal attention lost future context'
print('Vevo2 complete diffusion forward and future context OK')
'''
        result=subprocess.run([sys.executable,'-c',program],cwd=root,text=True,capture_output=True,timeout=180)
        print(result.stdout)
        self.assertEqual(result.returncode,0,result.stderr)


if __name__=='__main__':unittest.main()
