"""SoulX-only adaptation to Transformers 4.57; never mutate Transformers classes.

The upstream NAR layer uses the 4.41 attention calling convention. Keep its
parameters and bidirectional mask, supply per-layer RoPE to the new API, and
disable caching. The original CFM algorithm and all checkpoint tensors stay
unchanged. See tests/test_soulx_numeric.py for the independent legacy oracle.
"""
import importlib
import types
from pathlib import Path


def adapt_layer(layer):
    import torch
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
    config = layer.self_attn.config
    config._attn_implementation = 'eager'
    config.use_cache = False
    layer.self_attn.is_causal = False
    # DiffLlama's parent has a placeholder config; use the actual layer config.
    layer.soulx_rope = LlamaRotaryEmbedding(config=config)

    def forward(self, hidden_states, cond_embedding, attention_mask=None,
                position_ids=None, past_key_value=None, output_attentions=False,
                use_cache=False):
        if past_key_value is not None or use_cache:
            raise ValueError('SoulX non-autoregressive inference does not use KV caching')
        residual = hidden_states
        normalized = self.input_layernorm(hidden_states, cond_embedding=cond_embedding)
        positions = self.soulx_rope(normalized, position_ids)
        attended, weights = self.self_attn(hidden_states=normalized,
            position_embeddings=positions, attention_mask=attention_mask)
        hidden_states = residual + attended
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states, cond_embedding=cond_embedding)
        hidden_states = residual + self.mlp(hidden_states)
        return (hidden_states, weights) if output_attentions else (hidden_states,)

    layer.forward = types.MethodType(forward, layer)
    return layer


def configure_local_whisper(path, device):
    """Replace only SoulX's encoder binding before its SVC module is imported."""
    import torch
    from transformers import WhisperFeatureExtractor, WhisperModel
    module = importlib.import_module('soulxsinger.models.modules.whisper_encoder')

    class LocalWhisperEncoder(module.WhisperEncoder):
        def __init__(self):
            self.fe = WhisperFeatureExtractor.from_pretrained(str(path), local_files_only=True)
            self.model = WhisperModel.from_pretrained(str(path), local_files_only=True,
                                                       attn_implementation='eager')
            self.model.eval().requires_grad_(False).to(device)

    module.WhisperEncoder = LocalWhisperEncoder


def adapt_model(model):
    decoder = model.cfm_decoder.model.diff_estimator
    decoder.config.use_cache = False
    for layer in decoder.layers:
        adapt_layer(layer)
    return {'implementation': 'soulx_transformers_457_eager_v1',
            'attention': 'eager', 'causal': False, 'kv_cache': False,
            'layers': len(decoder.layers),
            'rope_head_dim': decoder.layers[0].self_attn.head_dim,
            'parameter_names_and_shapes_preserved': True}


def load_f0_module(source):
    # Avoid preprocess.tools.__init__, which imports optional ASR/UI pipelines.
    import importlib.util
    spec = importlib.util.spec_from_file_location('lightmusic_soulx_f0',
        Path(source) / 'preprocess/tools/f0_extraction.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
