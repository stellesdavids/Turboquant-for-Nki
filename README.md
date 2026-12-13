# TurboQuant for NKI

**Highly optimized KV-cache compression and decompression built with the AWS Neuron Kernel Interface (NKI).**

TurboQuant compresses keys and values after projection and reconstructs them before attention. It integrates with existing attention pipelines through a NumPy API.

## Interface

The [`TurboQuantNKI`](./turboquant.py) class provides two operations.

| Method | Returns |
| --- | --- |
| `compress(K, V)` | A `KVCache` containing quantized keys and values, scales, and codec metadata |
| `decompress(cache)` | Reconstructed keys and values as FP32 arrays with the original input shapes |

## Requirements

- NumPy and an AWS Neuron environment with the NKI compiler and runtime
- Matching FP32 key and value arrays of shape `[tokens, heads, 128]`, with a positive multiple of 128 tokens and at least one head
- An orthogonal rotation matrix, quantization thresholds, and centroids shared by the encoder and decoder
