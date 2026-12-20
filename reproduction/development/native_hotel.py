"""Raw CPU inference using the llama.cpp b11669 Windows C ABI."""
import ctypes as C
import os

import numpy as np


ptr, i32, u32, boolean = C.c_void_p, C.c_int32, C.c_uint32, C.c_bool
token_ptr = C.POINTER(i32)


def fields(ctype, names):
    return [(name, ctype) for name in names.split()]


# Value-returned C structs in b11669/include/llama.h retain their native alignment.
class ModelParams(C.Structure):
    _fields_ = (fields(ptr, "devices tensor_buft_overrides") +
                fields(i32, "n_gpu_layers split_mode load_mode lazy_mode main_gpu") +
                fields(ptr, "tensor_split progress_callback progress_callback_user_data kv_overrides") +
                fields(boolean, "vocab_only check_tensors use_extra_bufts no_host no_alloc load_mtp"))


class ContextParams(C.Structure):
    _fields_ = (fields(u32, "n_ctx n_batch n_ubatch n_seq_max n_rs_seq n_outputs_max n_outputs_max_per_seq") +
                fields(i32, "n_threads n_threads_batch ctx_type rope_scaling_type pooling_type attention_type flash_attn_type") +
                fields(C.c_float, "rope_freq_base rope_freq_scale yarn_ext_factor yarn_attn_factor yarn_beta_fast yarn_beta_slow") +
                fields(u32, "yarn_orig_ctx") + fields(C.c_float, "defrag_thold") +
                fields(ptr, "cb_eval cb_eval_user_data") + fields(i32, "type_k type_v") +
                fields(C.c_size_t, "moe_cache_size") + fields(ptr, "abort_callback abort_callback_data") +
                fields(boolean, "embeddings offload_kqv no_perf op_offload swa_full kv_unified") +
                fields(ptr, "samplers") + fields(C.c_size_t, "n_samplers") + fields(ptr, "ctx_other"))


class Batch(C.Structure):
    _fields_ = [("n_tokens", i32), ("token", token_ptr), ("embd", ptr), ("pos", token_ptr),
                ("n_seq_id", token_ptr), ("seq_id", C.POINTER(token_ptr)),
                ("logits", C.POINTER(C.c_int8))]


def api(lib, name, restype, *argtypes):
    func = getattr(lib, name)
    func.argtypes, func.restype = argtypes, restype
    return func


class Llama:
    def __init__(self, binary_dir, model_path):
        directory = binary_dir.resolve()
        self.dll_search = os.add_dll_directory(str(directory))
        self.ggml = C.CDLL(str(directory / "ggml.dll"))
        api(self.ggml, "ggml_backend_load_all_from_path", None, C.c_char_p)(os.fsencode(directory))
        self.lib = C.CDLL(str(directory / "llama.dll"))
        def bind(name, restype, *argtypes):
            return api(self.lib, "llama_" + name, restype, *argtypes)
        bind("backend_init", None)()
        params = bind("model_default_params", ModelParams)()
        params.n_gpu_layers = 0
        self.model = bind("model_load_from_file", ptr, C.c_char_p, ModelParams)(os.fsencode(model_path), params)
        if not self.model:
            raise RuntimeError("Model failed to load")
        context = bind("context_default_params", ContextParams)()
        context.n_ctx = context.n_batch = context.n_ubatch = 2048
        context.n_seq_max = 64
        context.kv_unified = True
        context.n_threads = context.n_threads_batch = 3
        self.ctx = bind("init_from_model", ptr, ptr, ContextParams)(self.model, context)
        if not self.ctx:
            raise RuntimeError("Context failed to initialize")
        self.vocab = bind("model_get_vocab", ptr, ptr)(self.model)
        self.size = bind("vocab_n_tokens", i32, ptr)(self.vocab)
        self.to_piece = bind("token_to_piece", i32, ptr, i32, ptr, i32, i32, boolean)
        self.tokenize = bind("tokenize", i32, ptr, C.c_char_p, i32, token_ptr, i32, boolean, boolean)
        self.memory = bind("get_memory", ptr, ptr)(self.ctx)
        self.clear = bind("memory_clear", None, ptr, boolean)
        self.alloc = bind("batch_init", Batch, i32, i32, i32)
        self.release = bind("batch_free", None, Batch)
        self.batch = bind("batch_get_one", Batch, token_ptr, i32)
        self.decode = bind("decode", i32, ptr, Batch)
        self.logits = bind("get_logits_ith", C.POINTER(C.c_float), ptr, i32)
        self.free_ctx = bind("free", None, ptr)
        self.free_model = bind("model_free", None, ptr)
        self.free_backend = bind("backend_free", None)

    def close(self):
        self.free_ctx(self.ctx)
        self.free_model(self.model)
        self.free_backend()
        self.dll_search.close()

    def encode(self, s):
        data = s.encode("utf-8")
        buf = (i32 * (len(data) + 8))()
        size = self.tokenize(self.vocab, data, len(data), buf, len(buf), False, False)
        if size < 1:
            raise ValueError((s, size))
        return tuple(buf[:size])

    def evaluate(self, prompt, prefixes, paths, legal):
        # Allocate one sequence id per candidate. Each KV state belongs to
        # exactly the subset of paths sharing that prefix.
        self.clear(self.memory, True)
        n = len(prompt) + len(prefixes) - 1
        assert n <= 2048 and len(paths) <= 64 and prefixes[0] == ()
        batch = self.alloc(n, 0, len(paths))
        batch.n_tokens = n
        try:
            for j in range(n):
                ids = range(len(paths))
                if j < len(prompt):
                    token, pos = prompt[j], j
                else:
                    prefix = prefixes[j - len(prompt) + 1]
                    token, pos = prefix[-1], len(prompt) + len(prefix) - 1
                    ids = [i for i,t in enumerate(paths) if t[:len(prefix)] == prefix]
                batch.token[j], batch.pos[j] = token, pos
                batch.n_seq_id[j] = len(ids)
                for s, sid in enumerate(ids):
                    batch.seq_id[j][s] = sid
                batch.logits[j] = j >= len(prompt) - 1 and prefixes[j-len(prompt)+1] in legal
            if self.decode(self.ctx, batch) != 0:
                raise RuntimeError("llama_decode failed")
            return [self.read_logp(len(prompt) - 1 + j, legal[prefix])
                    for j,prefix in enumerate(prefixes) if prefix in legal]
        finally:
            self.release(batch)

    def read_logp(self, idx, allowed):
        logits = self.logits(self.ctx, idx)
        assert logits
        x = np.ctypeslib.as_array(logits, (self.size,)).astype(np.float64)
        x -= x.max()
        # Retain log-probabilities only for legal outgoing edges. Off-menu
        # probabilities are needed only for global conditioning.
        y = x[list(allowed)] - np.log(np.exp(x).sum())
        assert np.isfinite(y).all()
        return y.tolist()

    def direct(self, prompt, path):
        self.clear(self.memory, True)
        ids = prompt + path[:-1]
        buf = (i32 * len(ids))(*ids)
        batch = self.batch(buf, len(ids))
        want = (C.c_int8 * len(ids))(*([0]*(len(prompt)-1) + [1]*len(path)))
        batch.logits = want
        if self.decode(self.ctx, batch) != 0:
            raise RuntimeError("llama_decode failed")
        return [self.read_logp(len(prompt)-1+j, [n])[0] for j,n in enumerate(path)]
