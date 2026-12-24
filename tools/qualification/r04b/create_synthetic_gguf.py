#!/usr/bin/env python3
"""
Generate synthetic split GGUF checkpoints for testing smol-metal split-GGUF support.
Uses gguf-py from llama.cpp checkout.
"""

import sys
import os
import struct
import numpy as np

# Add gguf-py to path
gguf_py_path = "/Users/osaid/Projects/local-inference/llama.cpp/gguf-py"
sys.path.insert(0, gguf_py_path)

import gguf

def create_base_metadata():
    """Create base metadata for a test model."""
    arch = "qwen4exp"
    k = lambda s: f"{arch}.{s}"
    return {
        "general.architecture": "qwen4exp",
        "general.name": "Test Split Model",
        "general.quantization_version": 2,
        k("embedding_length"): 512,
        k("block_count"): 4,
        k("attention.head_count"): 8,
        k("attention.head_count_kv"): 2,
        k("attention.layer_norm_rms_epsilon"): 1e-6,
        k("rope.dimension_count"): 64,
        k("rope.freq_base"): 10000.0,
        k("expert_count"): 4,
        k("expert_used_count"): 2,
        k("expert_feed_forward_length"): 1024,
        k("expert_shared_feed_forward_length"): 1024,
        k("hyper_connection.count"): 4,
        k("hyper_connection.low_rank"): 64,
        k("ssm.conv_kernel"): 4,
        k("ssm.inner_size"): 2048,
        k("ssm.state_size"): 128,
        k("ssm.time_step_rank"): 32,
        k("ssm.group_count"): 8,
        k("full_attention_interval"): 2,
    }

def create_test_tensors():
    """Create test tensor data for qwen4exp."""
    np.random.seed(42)
    tensors = {}
    
    n_embd = 512
    n_head = 8
    n_head_kv = 2
    head_dim = 64
    kvw = n_head_kv * head_dim  # 128
    hc = 4
    hc_low_rank = 64
    hc_dim = hc * n_embd  # 2048
    n_expert = 4
    n_ff_exp = 1024
    n_ff_shexp = 1024
    ssm_d_conv = 4
    ssm_d_inner = 2048
    ssm_d_state = 128
    ssm_dt_rank = 32
    ssm_n_group = 8
    conv_ch = 2 * ssm_n_group * ssm_d_state + ssm_dt_rank * ssm_d_state  # 2*8*128 + 32*128 = 2048 + 4096 = 6144
    
    # Global resident tensors (shard 0)
    tensors["token_embd.weight"] = np.random.randn(n_embd, 1024).astype(np.float32).T  # [1024, 512]
    tensors["output.weight"] = np.random.randn(n_embd, 1024).astype(np.float32).T  # [1024, 512]
    tensors["output_hc_norm.weight"] = np.random.randn(n_embd).astype(np.float32)
    tensors["output_hc_down.weight"] = np.random.randn(hc_low_rank, hc_dim).astype(np.float32)
    tensors["output_hc_up.weight"] = np.random.randn(hc_dim, hc_low_rank).astype(np.float32)
    
    # Layer 0 (recurrent) - shard 0
    tensors["blk.0.hc_attn_norm.weight"] = np.random.randn(n_embd).astype(np.float32)
    tensors["blk.0.hc_attn_up.weight"] = np.random.randn(hc_dim, hc_low_rank).astype(np.float32)
    tensors["blk.0.hc_attn_down.weight"] = np.random.randn(hc_low_rank, hc_dim).astype(np.float32)
    tensors["blk.0.hc_attn_inject.weight"] = np.random.randn(hc, hc_dim).astype(np.float32)
    tensors["blk.0.hc_attn_down_inject.weight"] = np.random.randn(hc, hc_dim).astype(np.float32)
    tensors["blk.0.hc_ffn_norm.weight"] = np.random.randn(n_embd).astype(np.float32)
    tensors["blk.0.hc_ffn_up.weight"] = np.random.randn(hc_dim, hc_low_rank).astype(np.float32)
    tensors["blk.0.hc_ffn_down.weight"] = np.random.randn(hc_low_rank, hc_dim).astype(np.float32)
    tensors["blk.0.hc_ffn_inject.weight"] = np.random.randn(hc, hc_dim).astype(np.float32)
    tensors["blk.0.hc_ffn_down_inject.weight"] = np.random.randn(hc, hc_dim).astype(np.float32)
    tensors["blk.0.attn_qkv.weight"] = np.random.randn(3 * n_head * head_dim, n_embd).astype(np.float32)  # [1536, 512]
    tensors["blk.0.attn_gate.weight"] = np.random.randn(n_head * head_dim, n_embd).astype(np.float32)  # [512, 512]
    tensors["blk.0.ssm_conv1d.weight"] = np.random.randn(conv_ch, ssm_d_conv).astype(np.float32)
    tensors["blk.0.ssm_dt.bias"] = np.random.randn(ssm_dt_rank).astype(np.float32)
    tensors["blk.0.ssm_a"] = np.random.randn(ssm_dt_rank, ssm_d_state).astype(np.float32)
    tensors["blk.0.ssm_beta.weight"] = np.random.randn(ssm_dt_rank, ssm_d_state).astype(np.float32)
    tensors["blk.0.ssm_alpha.weight"] = np.random.randn(ssm_dt_rank, ssm_d_state).astype(np.float32)
    tensors["blk.0.ssm_norm.weight"] = np.random.randn(ssm_d_inner).astype(np.float32)
    tensors["blk.0.ssm_out.weight"] = np.random.randn(n_embd, ssm_d_inner).astype(np.float32)
    tensors["blk.0.ffn_norm.weight"] = np.random.randn(n_embd).astype(np.float32)
    tensors["blk.0.ffn_gate_inp.weight"] = np.random.randn(n_expert, n_embd).astype(np.float32)
    tensors["blk.0.ffn_gate_inp_shexp.weight"] = np.random.randn(1, n_embd).astype(np.float32)
    tensors["blk.0.ffn_gate_shexp.weight"] = np.random.randn(n_ff_shexp, n_embd).astype(np.float32)
    tensors["blk.0.ffn_up_shexp.weight"] = np.random.randn(n_ff_shexp, n_embd).astype(np.float32)
    tensors["blk.0.ffn_down_shexp.weight"] = np.random.randn(n_embd, n_ff_shexp).astype(np.float32)
    # SSD-streamed expert tensors (shard 1)
    tensors["blk.0.ffn_gate_exps.weight"] = np.random.randn(n_expert, n_ff_exp, n_embd).astype(np.float32)
    tensors["blk.0.ffn_up_exps.weight"] = np.random.randn(n_expert, n_ff_exp, n_embd).astype(np.float32)
    tensors["blk.0.ffn_down_exps.weight"] = np.random.randn(n_expert, n_embd, n_ff_exp).astype(np.float32)
    
    # Layer 1 (recurrent) - shard 0 resident, shard 1 experts
    tensors["blk.1.hc_attn_norm.weight"] = np.random.randn(n_embd).astype(np.float32)
    tensors["blk.1.hc_attn_up.weight"] = np.random.randn(hc_dim, hc_low_rank).astype(np.float32)
    tensors["blk.1.hc_attn_down.weight"] = np.random.randn(hc_low_rank, hc_dim).astype(np.float32)
    tensors["blk.1.hc_attn_inject.weight"] = np.random.randn(hc, hc_dim).astype(np.float32)
    tensors["blk.1.hc_attn_down_inject.weight"] = np.random.randn(hc, hc_dim).astype(np.float32)
    tensors["blk.1.hc_ffn_norm.weight"] = np.random.randn(n_embd).astype(np.float32)
    tensors["blk.1.hc_ffn_up.weight"] = np.random.randn(hc_dim, hc_low_rank).astype(np.float32)
    tensors["blk.1.hc_ffn_down.weight"] = np.random.randn(hc_low_rank, hc_dim).astype(np.float32)
    tensors["blk.1.hc_ffn_inject.weight"] = np.random.randn(hc, hc_dim).astype(np.float32)
    tensors["blk.1.hc_ffn_down_inject.weight"] = np.random.randn(hc, hc_dim).astype(np.float32)
    tensors["blk.1.attn_qkv.weight"] = np.random.randn(3 * n_head * head_dim, n_embd).astype(np.float32)
    tensors["blk.1.attn_gate.weight"] = np.random.randn(n_head * head_dim, n_embd).astype(np.float32)
    tensors["blk.1.ssm_conv1d.weight"] = np.random.randn(conv_ch, ssm_d_conv).astype(np.float32)
    tensors["blk.1.ssm_dt.bias"] = np.random.randn(ssm_dt_rank).astype(np.float32)
    tensors["blk.1.ssm_a"] = np.random.randn(ssm_dt_rank, ssm_d_state).astype(np.float32)
    tensors["blk.1.ssm_beta.weight"] = np.random.randn(ssm_dt_rank, ssm_d_state).astype(np.float32)
    tensors["blk.1.ssm_alpha.weight"] = np.random.randn(ssm_dt_rank, ssm_d_state).astype(np.float32)
    tensors["blk.1.ssm_norm.weight"] = np.random.randn(ssm_d_inner).astype(np.float32)
    tensors["blk.1.ssm_out.weight"] = np.random.randn(n_embd, ssm_d_inner).astype(np.float32)
    tensors["blk.1.ffn_norm.weight"] = np.random.randn(n_embd).astype(np.float32)
    tensors["blk.1.ffn_gate_inp.weight"] = np.random.randn(n_expert, n_embd).astype(np.float32)
    tensors["blk.1.ffn_gate_inp_shexp.weight"] = np.random.randn(1, n_embd).astype(np.float32)
    tensors["blk.1.ffn_gate_shexp.weight"] = np.random.randn(n_ff_shexp, n_embd).astype(np.float32)
    tensors["blk.1.ffn_up_shexp.weight"] = np.random.randn(n_ff_shexp, n_embd).astype(np.float32)
    tensors["blk.1.ffn_down_shexp.weight"] = np.random.randn(n_embd, n_ff_shexp).astype(np.float32)
    # SSD-streamed expert tensors (shard 1)
    tensors["blk.1.ffn_gate_exps.weight"] = np.random.randn(n_expert, n_ff_exp, n_embd).astype(np.float32)
    tensors["blk.1.ffn_up_exps.weight"] = np.random.randn(n_expert, n_ff_exp, n_embd).astype(np.float32)
    tensors["blk.1.ffn_down_exps.weight"] = np.random.randn(n_expert, n_embd, n_ff_exp).astype(np.float32)
    
    # Layer 2 (QSA) - shard 0 resident, shard 1 experts
    tensors["blk.2.hc_attn_norm.weight"] = np.random.randn(n_embd).astype(np.float32)
    tensors["blk.2.hc_attn_up.weight"] = np.random.randn(hc_dim, hc_low_rank).astype(np.float32)
    tensors["blk.2.hc_attn_down.weight"] = np.random.randn(hc_low_rank, hc_dim).astype(np.float32)
    tensors["blk.2.hc_attn_inject.weight"] = np.random.randn(hc, hc_dim).astype(np.float32)
    tensors["blk.2.hc_attn_down_inject.weight"] = np.random.randn(hc, hc_dim).astype(np.float32)
    tensors["blk.2.hc_ffn_norm.weight"] = np.random.randn(n_embd).astype(np.float32)
    tensors["blk.2.hc_ffn_up.weight"] = np.random.randn(hc_dim, hc_low_rank).astype(np.float32)
    tensors["blk.2.hc_ffn_down.weight"] = np.random.randn(hc_low_rank, hc_dim).astype(np.float32)
    tensors["blk.2.hc_ffn_inject.weight"] = np.random.randn(hc, hc_dim).astype(np.float32)
    tensors["blk.2.hc_ffn_down_inject.weight"] = np.random.randn(hc, hc_dim).astype(np.float32)
    tensors["blk.2.attn_q.weight"] = np.random.randn(n_head * head_dim, n_embd).astype(np.float32)
    tensors["blk.2.attn_k.weight"] = np.random.randn(n_head_kv * head_dim, n_embd).astype(np.float32)
    tensors["blk.2.attn_v.weight"] = np.random.randn(n_head_kv * head_dim, n_embd).astype(np.float32)
    tensors["blk.2.attn_output.weight"] = np.random.randn(n_embd, n_head * head_dim).astype(np.float32)
    tensors["blk.2.attn_q_norm.weight"] = np.random.randn(n_head * head_dim).astype(np.float32)
    tensors["blk.2.attn_k_norm.weight"] = np.random.randn(n_head_kv * head_dim).astype(np.float32)
    tensors["blk.2.ffn_norm.weight"] = np.random.randn(n_embd).astype(np.float32)
    tensors["blk.2.ffn_gate_inp.weight"] = np.random.randn(n_expert, n_embd).astype(np.float32)
    tensors["blk.2.ffn_gate_inp_shexp.weight"] = np.random.randn(1, n_embd).astype(np.float32)
    tensors["blk.2.ffn_gate_shexp.weight"] = np.random.randn(n_ff_shexp, n_embd).astype(np.float32)
    tensors["blk.2.ffn_up_shexp.weight"] = np.random.randn(n_ff_shexp, n_embd).astype(np.float32)
    tensors["blk.2.ffn_down_shexp.weight"] = np.random.randn(n_embd, n_ff_shexp).astype(np.float32)
    # SSD-streamed expert tensors (shard 1)
    tensors["blk.2.ffn_gate_exps.weight"] = np.random.randn(n_expert, n_ff_exp, n_embd).astype(np.float32)
    tensors["blk.2.ffn_up_exps.weight"] = np.random.randn(n_expert, n_ff_exp, n_embd).astype(np.float32)
    tensors["blk.2.ffn_down_exps.weight"] = np.random.randn(n_expert, n_embd, n_ff_exp).astype(np.float32)
    
    # Layer 3 (recurrent) - shard 0
    tensors["blk.3.hc_attn_norm.weight"] = np.random.randn(n_embd).astype(np.float32)
    tensors["blk.3.hc_attn_up.weight"] = np.random.randn(hc_dim, hc_low_rank).astype(np.float32)
    tensors["blk.3.hc_attn_down.weight"] = np.random.randn(hc_low_rank, hc_dim).astype(np.float32)
    tensors["blk.3.hc_attn_inject.weight"] = np.random.randn(hc, hc_dim).astype(np.float32)
    tensors["blk.3.hc_attn_down_inject.weight"] = np.random.randn(hc, hc_dim).astype(np.float32)
    tensors["blk.3.hc_ffn_norm.weight"] = np.random.randn(n_embd).astype(np.float32)
    tensors["blk.3.hc_ffn_up.weight"] = np.random.randn(hc_dim, hc_low_rank).astype(np.float32)
    tensors["blk.3.hc_ffn_down.weight"] = np.random.randn(hc_low_rank, hc_dim).astype(np.float32)
    tensors["blk.3.hc_ffn_inject.weight"] = np.random.randn(hc, hc_dim).astype(np.float32)
    tensors["blk.3.hc_ffn_down_inject.weight"] = np.random.randn(hc, hc_dim).astype(np.float32)
    tensors["blk.3.attn_qkv.weight"] = np.random.randn(3 * n_head * head_dim, n_embd).astype(np.float32)
    tensors["blk.3.attn_gate.weight"] = np.random.randn(n_head * head_dim, n_embd).astype(np.float32)
    tensors["blk.3.ssm_conv1d.weight"] = np.random.randn(conv_ch, ssm_d_conv).astype(np.float32)
    tensors["blk.3.ssm_dt.bias"] = np.random.randn(ssm_dt_rank).astype(np.float32)
    tensors["blk.3.ssm_a"] = np.random.randn(ssm_dt_rank, ssm_d_state).astype(np.float32)
    tensors["blk.3.ssm_beta.weight"] = np.random.randn(ssm_dt_rank, ssm_d_state).astype(np.float32)
    tensors["blk.3.ssm_alpha.weight"] = np.random.randn(ssm_dt_rank, ssm_d_state).astype(np.float32)
    tensors["blk.3.ssm_norm.weight"] = np.random.randn(ssm_d_inner).astype(np.float32)
    tensors["blk.3.ssm_out.weight"] = np.random.randn(n_embd, ssm_d_inner).astype(np.float32)
    tensors["blk.3.ffn_norm.weight"] = np.random.randn(n_embd).astype(np.float32)
    tensors["blk.3.ffn_gate_inp.weight"] = np.random.randn(n_expert, n_embd).astype(np.float32)
    tensors["blk.3.ffn_gate_inp_shexp.weight"] = np.random.randn(1, n_embd).astype(np.float32)
    tensors["blk.3.ffn_gate_shexp.weight"] = np.random.randn(n_ff_shexp, n_embd).astype(np.float32)
    tensors["blk.3.ffn_up_shexp.weight"] = np.random.randn(n_ff_shexp, n_embd).astype(np.float32)
    tensors["blk.3.ffn_down_shexp.weight"] = np.random.randn(n_embd, n_ff_shexp).astype(np.float32)
    # SSD-streamed expert tensors (shard 1)
    tensors["blk.3.ffn_gate_exps.weight"] = np.random.randn(n_expert, n_ff_exp, n_embd).astype(np.float32)
    tensors["blk.3.ffn_up_exps.weight"] = np.random.randn(n_expert, n_ff_exp, n_embd).astype(np.float32)
    tensors["blk.3.ffn_down_exps.weight"] = np.random.randn(n_expert, n_embd, n_ff_exp).astype(np.float32)
    
    return tensors

def write_gguf_file(path, tensors, metadata, shard_idx, total_shards):
    """Write a GGUF file with the given tensors and metadata."""
    writer = gguf.GGUFWriter(path, "test")
    
    # Add metadata
    for key, value in metadata.items():
        if isinstance(value, str):
            writer.add_string(key, value)
        elif isinstance(value, int):
            writer.add_uint32(key, value)
        elif isinstance(value, float):
            writer.add_float32(key, value)
    
    # Add shard info
    writer.add_uint32("split.shard_index", shard_idx)
    writer.add_uint32("split.shard_count", total_shards)
    
    # Add tensors
    for name, data in tensors.items():
        writer.add_tensor(name, data)
    
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

def create_split_gguf(output_dir):
    """Create a 2-shard split GGUF checkpoint."""
    os.makedirs(output_dir, exist_ok=True)
    
    metadata = create_base_metadata()
    all_tensors = create_test_tensors()
    
    # Shard 0: metadata + non-expert tensors
    shard0_tensors = {
        name: data for name, data in all_tensors.items() 
        if not ("exps" in name or "expert" in name)
    }
    
    # Shard 1: expert tensors
    shard1_tensors = {
        name: data for name, data in all_tensors.items() 
        if "exps" in name or "expert" in name
    }
    
    print(f"Shard 0 tensors: {len(shard0_tensors)}")
    print(f"Shard 1 tensors: {len(shard1_tensors)}")
    
    # Write shard 0
    shard0_path = os.path.join(output_dir, "test-model-00001-of-00002.gguf")
    write_gguf_file(shard0_path, shard0_tensors, metadata, 0, 2)
    print(f"Created: {shard0_path}")
    
    # Write shard 1 (minimal metadata, mostly tensors)
    shard1_metadata = {k: v for k, v in metadata.items() if k in ["general.architecture", "general.name"]}
    shard1_path = os.path.join(output_dir, "test-model-00002-of-00002.gguf")
    write_gguf_file(shard1_path, shard1_tensors, shard1_metadata, 1, 2)
    print(f"Created: {shard1_path}")
    
    return shard0_path, shard1_path

def create_single_gguf(output_path):
    """Create a single-file GGUF for regression testing."""
    metadata = create_base_metadata()
    all_tensors = create_test_tensors()
    write_gguf_file(output_path, all_tensors, metadata, 0, 1)
    print(f"Created single-file: {output_path}")
    return output_path

def create_malformed_duplicate_tensor(output_dir):
    """Create split GGUF with duplicate tensor across shards (should fail)."""
    os.makedirs(output_dir, exist_ok=True)
    metadata = create_base_metadata()
    all_tensors = create_test_tensors()
    
    # Put token_embd in both shards
    shard0_tensors = dict(all_tensors)
    shard1_tensors = {"token_embd.weight": all_tensors["token_embd.weight"]}
    
    shard0_path = os.path.join(output_dir, "duplicate-00001-of-00002.gguf")
    write_gguf_file(shard0_path, shard0_tensors, metadata, 0, 2)
    
    shard1_path = os.path.join(output_dir, "duplicate-00002-of-00002.gguf")
    write_gguf_file(shard1_path, shard1_tensors, metadata, 1, 2)
    
    return shard0_path, shard1_path

def create_missing_shard(output_dir):
    """Create split GGUF with missing shard 1."""
    os.makedirs(output_dir, exist_ok=True)
    metadata = create_base_metadata()
    all_tensors = create_test_tensors()
    
    shard0_tensors = {
        name: data for name, data in all_tensors.items() 
        if not ("exps" in name or "expert" in name)
    }
    
    shard0_path = os.path.join(output_dir, "missing-shard-00001-of-00002.gguf")
    write_gguf_file(shard0_path, shard0_tensors, metadata, 0, 2)
    # shard 1 not created
    
    return shard0_path

def create_invalid_metadata(output_dir):
    """Create split GGUF with mismatched architecture."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Shard 0 with architecture "test"
    metadata0 = create_base_metadata()
    shard0_tensors = {
        name: data for name, data in create_test_tensors().items() 
        if not ("exps" in name or "expert" in name)
    }
    shard0_path = os.path.join(output_dir, "invalid-meta-00001-of-00002.gguf")
    write_gguf_file(shard0_path, shard0_tensors, metadata0, 0, 2)
    
    # Shard 1 with different architecture
    metadata1 = dict(create_base_metadata())
    metadata1["general.architecture"] = "different_arch"
    shard1_tensors = {
        name: data for name, data in create_test_tensors().items() 
        if "exps" in name or "expert" in name
    }
    shard1_path = os.path.join(output_dir, "invalid-meta-00002-of-00002.gguf")
    write_gguf_file(shard1_path, shard1_tensors, metadata1, 1, 2)
    
    return shard0_path, shard1_path

if __name__ == "__main__":
    import tempfile
    
    test_dir = "/tmp/smol-metal-split-gguf-tests"
    os.makedirs(test_dir, exist_ok=True)
    
    print("=== Creating synthetic split GGUF test fixtures ===")
    
    # Test 1: Valid 2-shard split
    print("\n1. Valid 2-shard split:")
    shard0, shard1 = create_split_gguf(os.path.join(test_dir, "valid-split"))
    
    # Test 2: Single-file (regression)
    print("\n2. Single-file (regression):")
    create_single_gguf(os.path.join(test_dir, "single-file.gguf"))
    
    # Test 3: Duplicate tensor
    print("\n3. Duplicate tensor across shards:")
    create_malformed_duplicate_tensor(os.path.join(test_dir, "duplicate-tensor"))
    
    # Test 4: Missing shard
    print("\n4. Missing shard:")
    create_missing_shard(os.path.join(test_dir, "missing-shard"))
    
    # Test 5: Invalid metadata
    print("\n5. Invalid metadata (mismatched arch):")
    create_invalid_metadata(os.path.join(test_dir, "invalid-metadata"))
    
    print(f"\n=== All test fixtures created in {test_dir} ===")
    
    # Print paths for test runner
    print("\nTest paths:")
    print(f"  Valid split: {os.path.join(test_dir, 'valid-split', 'test-model-00001-of-00002.gguf')}")
    print(f"  Single file: {os.path.join(test_dir, 'single-file.gguf')}")
    print(f"  Duplicate: {os.path.join(test_dir, 'duplicate-tensor', 'duplicate-00001-of-00002.gguf')}")
    print(f"  Missing shard: {os.path.join(test_dir, 'missing-shard', 'missing-shard-00001-of-00002.gguf')}")
    print(f"  Invalid meta: {os.path.join(test_dir, 'invalid-metadata', 'invalid-meta-00001-of-00002.gguf')}")
