"""Compare adapted NAR layers against unmodified Transformers 4.41 attention.

The independent fixture is extracted from the Apache-2.0 upstream source:
https://github.com/huggingface/transformers/blob/v4.41.2/src/transformers/models/llama/modeling_llama.py
Source SHA256: 095c4b0f14b4532f5b9651597a93a864b2b5709543cb8bc09d758ac466b7b606
No second Python environment or Transformers installation is used.
"""
import copy
import importlib.util
from pathlib import Path
import sys
import unittest


class SoulXNumericalCompatibility(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
            from transformers import LlamaConfig
        except ImportError:
            raise unittest.SkipTest('Torch/Transformers required for numerical validation')
        root=Path(__file__).resolve().parents[1]
        source=root/'third_party/SoulX-Singer'
        if not source.is_dir(): raise unittest.SkipTest('Initialize SoulX submodule')
        sys.path.insert(0,str(source))
        from soulxsinger.models.modules.llama import LlamaNARDecoderLayer
        from music_cover.backends.soulx_compat import adapt_layer
        spec=importlib.util.spec_from_file_location('soulx_legacy_oracle',root/'tests/fixtures/soulx_legacy_attention.py')
        oracle=importlib.util.module_from_spec(spec);spec.loader.exec_module(oracle)
        cls.torch=torch;cls.Config=LlamaConfig;cls.Layer=LlamaNARDecoderLayer
        cls.adapt=staticmethod(adapt_layer);cls.Attention=oracle.LlamaAttention
        torch.set_num_threads(4)

    def layers(self, hidden=64, heads=4):
        torch=self.torch;torch.manual_seed(731)
        cfg=self.Config(hidden_size=hidden,intermediate_size=hidden*4,num_attention_heads=heads,
            num_key_value_heads=heads,max_position_embeddings=4096,attention_dropout=0.,use_cache=False)
        cfg._attn_implementation='eager'
        ref=self.Layer(cfg,layer_idx=0).eval()
        with torch.no_grad():
            ref.input_layernorm.to_weight.weight.normal_(0,.01)
            ref.post_attention_layernorm.to_weight.weight.normal_(0,.01)
        current=self.adapt(copy.deepcopy(ref))
        legacy=self.Attention(cfg,layer_idx=0)
        legacy.load_state_dict(ref.self_attn.state_dict(),strict=True)
        ref.self_attn=legacy.eval()
        self.assertEqual(set(ref.state_dict()),set(current.state_dict()))
        return ref,current

    def test_fp32_legacy_equivalence_including_real_head_dimension(self):
        t=self.torch
        for hidden,heads,length in ((64,4,1),(64,4,33),(1024,16,9)):
            ref,current=self.layers(hidden,heads)
            x=t.randn(2,length,hidden);cond=t.randn(2,hidden)
            mask=t.zeros(2,1,length,length)
            if length>5:mask[0,:,:,-3:]=t.finfo(t.float32).min
            positions=t.arange(length).unsqueeze(0)+127
            with t.no_grad():
                a=ref(x,cond,attention_mask=mask,position_ids=positions)[0]
                b=current(x,cond,attention_mask=mask,position_ids=positions)[0]
            print('SoulX legacy parity',hidden,heads,length,'max_abs',float((a-b).abs().max()))
            t.testing.assert_close(a,b,atol=1e-5,rtol=1e-4)

    def test_future_visibility_and_padding_mask(self):
        t=self.torch;_,model=self.layers()
        x=t.randn(1,8,64);cond=t.randn(1,64);pos=t.arange(8).unsqueeze(0)
        other=x.clone();other[:,-1]+=t.randn(64)*10
        mask=t.zeros(1,1,8,8)
        with t.no_grad():
            a=model(x,cond,attention_mask=mask,position_ids=pos)[0]
            b=model(other,cond,attention_mask=mask,position_ids=pos)[0]
            self.assertGreater(float((a[:,0]-b[:,0]).abs().max()),1e-4)
            mask[:,:,:,-1]=t.finfo(t.float32).min
            a=model(x,cond,attention_mask=mask,position_ids=pos)[0]
            b=model(other,cond,attention_mask=mask,position_ids=pos)[0]
            t.testing.assert_close(a[:,:-1],b[:,:-1],atol=1e-6,rtol=1e-6)

    def test_cache_is_explicitly_rejected(self):
        t=self.torch;_,model=self.layers()
        with self.assertRaises(ValueError):model(t.zeros(1,2,64),t.zeros(1,64),use_cache=True)


if __name__ == '__main__':unittest.main()
