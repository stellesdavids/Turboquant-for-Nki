"""GpSimdE + DMA bit packing and unpacking for TurboQuant for NKI.

Place this file next to turboquant.py, native_kernels.py and kernels.py.
Choose one mode and supply the original codebooks for its bit widths:

    from packed_turboquant import TurboQuantNKI

    codec = TurboQuantNKI(R, T4, C4, packing="K4V2", v_thresholds=T2, v_centroids=C2)
    codec = TurboQuantNKI(R, T3, C3, packing="K3V3")
    codec = TurboQuantNKI(R, T4, C4, packing="K4V3", v_thresholds=T3, v_centroids=C3)
    codec = TurboQuantNKI(R, T4, C4, packing="K4V4")
    cache = codec.compress(K, V)
    K_hat, V_hat = codec.decompress(cache)

Omit packing to use the original byte-per-index path. Packed modes retain
the original LSB-first layout. GpSimdE performs integer field arithmetic
and generates DMA descriptors (SWDGE) for byte transfers in both directions.
The surrounding quantizer, rotation and reconstruction use their usual engines.

Run python packed_turboquant.py in a Neuron environment to check all four
modes against the original codec. Add --trace to save packed kernel traces.
"""
import hashlib
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

# Import the original module first so it initializes its Neuron environment.
import turboquant as _original

import kernels
import native_kernels
import nki
import nki.isa as ni
import nki.language as nl
import numpy as np
from nki.framework.compiled import CompileKernel
from nki.runtime import SpikeModel


_MODES = {"K4V2": (4, 2), "K3V3": (3, 3), "K4V3": (4, 3), "K4V4": (4, 4)}
_normalize = kernels.normalize.func
_rotate = kernels.rotate.func
_restore = kernels.restore_scale.func
_search = native_kernels.search


@dataclass
class PackedKVCache:
    """K and V are independent LSB-first byte arrays [heads, tokens, 16*bits]."""

    k_codes: np.ndarray
    v_codes: np.ndarray
    scales: np.ndarray
    packing: str
    codec_id: str

    @property
    def bits(self):
        return _MODES[self.packing]

    @property
    def codes(self):
        return self.k_codes, self.v_codes

    @property
    def nbytes(self):
        return self.k_codes.nbytes + self.v_codes.nbytes + self.scales.nbytes


def _times_pow2(data, exponent):
    """Use matching INT32 SBUF tiles for native GpSimdE arithmetic."""
    factor = nl.ndarray(data.shape, dtype=nl.int32, buffer=nl.sbuf)
    result = nl.ndarray(data.shape, dtype=nl.int32, buffer=nl.sbuf)
    ni.memset(dst=factor, value=2**exponent, engine=ni.engine.gpsimd)
    ni.tensor_tensor(dst=result, data1=data, data2=factor, op=nl.multiply,
                     engine=ni.engine.gpsimd)
    return result


def _pack_pairs(fields, field_bits):
    """Join adjacent bounded fields as low + high * 2**field_bits."""
    width = fields.shape[1]
    groups = width // 2
    low = fields.ap(pattern=[[width, 128], [2, groups]], offset=0)
    high = fields.ap(pattern=[[width, 128], [2, groups]], offset=1)
    upper = _times_pow2(high, field_bits)
    joined = nl.ndarray((128, groups), dtype=nl.int32, buffer=nl.sbuf)
    ni.tensor_tensor(dst=joined, data1=low, data2=upper, op=nl.add,
                     engine=ni.engine.gpsimd)
    return joined


def _payload_views(words, codes):
    """Map byte 4*g+j in SBUF to byte kept*g+j in HBM, or vice versa."""
    groups = words.shape[1]
    row_bytes = codes.shape[1]
    kept = row_bytes // groups  # One byte for 2/4 bits, three for 3 bits.
    sbuf = words.ap(pattern=[[4 * groups, 128], [4, groups], [1, kept]], dtype=nl.uint8)
    hbm = codes.ap(pattern=[[row_bytes, 128], [kept, groups], [1, kept]])
    return sbuf, hbm


def pack_codes(indices, bits):
    """Pack the 128 bounded INT32 indices per row returned by search()."""
    codes = nl.ndarray((128, 16 * bits), dtype=nl.uint8, buffer=nl.shared_hbm)
    pairs = _pack_pairs(indices, bits)
    if bits == 4:
        words = pairs
    elif bits == 2:
        words = _pack_pairs(pairs, 4)
    else:
        # Eight 3-bit fields form one 24-bit word.
        quads = _pack_pairs(pairs, 6)
        words = _pack_pairs(quads, 12)
    src, dst = _payload_views(words, codes)
    ni.dma_copy(dst=dst, src=src, dge_mode=ni.dge_mode.swdge)
    return codes


def _unpack_pairs(words, field_bits):
    """Invert _pack_pairs using byte-addressed DMA and INT32 arithmetic."""
    groups = words.shape[1]
    n = (field_bits + 7) // 8
    # Align the boundary between the fields at byte n. For 12-bit fields
    # the largest aligned word is (2**24 - 1) * 16, safely below 2**31.
    aligned = _times_pow2(words, 8 * n - field_bits)
    fields = nl.ndarray((128, 2 * groups), dtype=nl.int32, buffer=nl.sbuf)
    ni.memset(dst=fields, value=0, engine=ni.engine.gpsimd)
    # SWDGE generates byte addresses 4*g+n+j -> 8*g+4+j for 0 <= j < n.
    # The odd lanes receive the high fields, zero-extended by the memset.
    src = aligned.ap(pattern=[[4 * groups, 128], [4, groups], [1, n]],
                     offset=n, dtype=nl.uint8)
    dst = fields.ap(pattern=[[8 * groups, 128], [8, groups], [1, n]],
                    offset=4, dtype=nl.uint8)
    ni.dma_copy(dst=dst, src=src, dge_mode=ni.dge_mode.swdge)
    high = fields.ap(pattern=[[2 * groups, 128], [2, groups]], offset=1)
    low = fields.ap(pattern=[[2 * groups, 128], [2, groups]], offset=0)
    upper = _times_pow2(high, field_bits)
    ni.tensor_tensor(dst=low, data1=words, data2=upper, op=nl.subtract,
                     engine=ni.engine.gpsimd)
    return fields


def unpack_codes(codes, bits):
    """Restore uint32 lookup indices in SBUF from a packed HBM tile."""
    groups = 16 if bits == 3 else 16 * bits
    words = nl.ndarray((128, groups), dtype=nl.int32, buffer=nl.sbuf)
    ni.memset(dst=words, value=0, engine=ni.engine.gpsimd)
    dst, src = _payload_views(words, codes)
    ni.dma_copy(dst=dst, src=src, dge_mode=ni.dge_mode.swdge)
    if bits == 3:
        quads = _unpack_pairs(words, 12)
        pairs = _unpack_pairs(quads, 6)
        indices = _unpack_pairs(pairs, 3)
    elif bits == 2:
        pairs = _unpack_pairs(words, 4)
        indices = _unpack_pairs(pairs, 2)
    else:
        indices = _unpack_pairs(words, 4)
    return indices.ap(pattern=[[128, 128], [1, 128]], dtype=nl.uint32)


@nki.jit
def encode_packed_tile(x, rotation, threshold_keys, bits: int):
    unit, scales = _normalize(x)
    rotated = _rotate(unit, rotation)
    values = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.sbuf)
    ni.dma_copy(dst=values, src=rotated)
    indices = _search(values, threshold_keys, bits)
    return pack_codes(indices, bits), scales


@nki.jit
def decode_packed_tile(codes, scales, table, inverse_rotation, bits: int):
    indices = unpack_codes(codes, bits)
    # Gather directly from the unpacked SBUF indices to avoid a UINT32 HBM copy.
    lut = nl.ndarray(table.shape, dtype=nl.float32, buffer=nl.sbuf)
    values = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.sbuf)
    rotated = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.shared_hbm)
    ni.dma_copy(dst=lut, src=table)
    ni.nc_n_gather(dst=values, data=lut, indices=indices)
    ni.dma_copy(dst=rotated, src=values)
    unit = _rotate(rotated, inverse_rotation)
    return _restore(unit, scales)


class TurboQuantNKI(_original.TurboQuantNKI):
    """Compress with separate K/V widths or use the original codec by default."""

    def __init__(self, rotation, thresholds, centroids, *, packing=None,
                 v_thresholds=None, v_centroids=None, artifact_dir=None, trace=False):
        self.packing = packing
        if packing is None:
            if v_thresholds is not None or v_centroids is not None:
                raise ValueError("a separate V codebook requires a packing mode")
            super().__init__(rotation, thresholds, centroids, artifact_dir=artifact_dir, trace=trace)
            return

        if packing not in _MODES:
            raise ValueError(f"packing must be one of {', '.join(_MODES)} or None")
        k_bits, v_bits = _MODES[packing]
        if np.shape(centroids) != (2**k_bits,):
            raise ValueError(f"{packing} requires {2**k_bits} K centroids")

        share_book = v_thresholds is None and v_centroids is None
        if share_book and k_bits == v_bits:
            v_thresholds, v_centroids = thresholds, centroids
        if v_thresholds is None or v_centroids is None:
            raise ValueError(f"{packing} requires both v_thresholds and v_centroids")
        self.v_thresholds = np.asarray(v_thresholds, dtype=np.float32)
        self.v_centroids = np.asarray(v_centroids, dtype=np.float32)
        if (self.v_thresholds.shape != (2**v_bits - 1,) or self.v_centroids.shape != (2**v_bits,)
                or not np.isfinite(self.v_thresholds).all() or not np.isfinite(self.v_centroids).all()
                or not np.all(np.diff(self.v_thresholds) > 0)):
            raise ValueError(f"{packing} requires {2**v_bits - 1} strictly increasing finite "
                             f"V thresholds and {2**v_bits} finite V centroids")

        # The base constructor validates K and R, calls our _compile(), and
        # uploads the rotations and K tables once.
        super().__init__(rotation, thresholds, centroids, artifact_dir=artifact_dir, trace=trace)
        self.bits = (k_bits, v_bits)
        if share_book:
            self.v_keys, self.v_gamma = self.threshold_keys, self.gamma
        else:
            padded = np.r_[_original.ordered_thresholds(self.v_thresholds), np.int32(0)]
            self.v_keys = self.upload(np.tile(padded, (128, 1)), "threshold_keys")
            self.v_gamma = self.upload(np.tile(self.v_centroids, (128, 1)), "table")

        # The base ID already covers R and the entire K codebook.
        identity = hashlib.sha256(f"lsb-v1:{packing}:{self.codec_id}".encode())
        identity.update(self.v_thresholds.tobytes())
        identity.update(self.v_centroids.tobytes())
        self.codec_id = identity.hexdigest()

    def _compile(self):
        if self.packing is None:
            return super()._compile()

        digest = hashlib.sha256()
        for source in (__file__, kernels.__file__, native_kernels.__file__, _original.__file__):
            digest.update(Path(source).read_bytes())
        root = self.artifact_root / "packed-v1" / digest.hexdigest()[:16]
        self.artifacts = root / self.packing
        self.artifacts.mkdir(parents=True, exist_ok=True)
        # Each width compiles once. Tables and rotations are runtime inputs.
        for bits in sorted(set(_MODES[self.packing])):
            levels = 2**bits
            variants = {
                "encode_tile": (encode_packed_tile.func, dict(
                    x=np.zeros((128, 128), np.float32), rotation=self.rotation,
                    threshold_keys=np.zeros((128, levels), np.int32))),
                "decode_tile": (decode_packed_tile.func, dict(
                    codes=np.zeros((128, 16 * bits), np.uint8),
                    scales=np.ones((128, 1), np.float32),
                    table=np.zeros((128, levels), np.float32),
                    inverse_rotation=self.rotation.T.copy())),
            }
            for name, (kernel, inputs) in variants.items():
                directory = root / f"b{bits}" / name
                directory.mkdir(parents=True, exist_ok=True)
                neff = directory / "kernel.neff"
                if not neff.exists():
                    # Publish only complete kernels, even with concurrent constructors.
                    with TemporaryDirectory(dir=directory) as staging:
                        compile_kernel = CompileKernel(kernel, target="trn1", lnc=1, artifacts_dir=staging)
                        compile_kernel(**inputs, bits=bits)
                        (Path(staging) / "kernel.neff").replace(neff)
                self.models[f"{name}_b{bits}"] = SpikeModel.load_from_neff(str(neff), core_id=0)

    def encode_tile(self, tile, *, kind=0):
        if self.packing is None:
            return super().encode_tile(tile)
        tile = np.asarray(tile, dtype=np.float32)
        if tile.shape != (128, 128) or not np.isfinite(tile).all():
            raise ValueError("tile must be finite FP32 [128,128]")
        if np.any(np.sum(tile.astype(np.float64)**2, axis=1) > np.finfo(np.float32).max / 2):
            raise ValueError("tile L2 reduction would overflow FP32")
        bits = self.bits[kind]
        keys = (self.threshold_keys, self.v_keys)[kind]
        outputs = self.call(f"encode_tile_b{bits}", x=self.upload(tile, "x"),
                            rotation=self.r, threshold_keys=keys)
        codes = next(t for t in outputs if t.shape == (128, 16 * bits))
        scales = next(t for t in outputs if t.shape == (128, 1))
        return codes, scales

    def decode_tile(self, codes, scales, *, kind=0):
        if self.packing is None:
            return super().decode_tile(codes, scales)
        bits = self.bits[kind]
        if codes.shape != (128, 16 * bits) or scales.shape != (128, 1):
            raise ValueError("tile shape does not match the packed code width or scale layout")
        table = (self.gamma, self.v_gamma)[kind]
        return self.call(f"decode_tile_b{bits}", codes=codes, scales=scales,
                         table=table, inverse_rotation=self.rt)[0]

    def compress(self, k, v):
        if self.packing is None:
            return super().compress(k, v)
        k, v = np.asarray(k, dtype=np.float32), np.asarray(v, dtype=np.float32)
        if k.shape != v.shape or k.ndim != 3 or k.shape[2] != 128:
            raise ValueError("K and V must share shape [tokens,heads,128]")
        tokens, heads, _ = k.shape
        if not tokens or tokens % 128 or not heads:
            raise ValueError("use a positive multiple of 128 tokens and at least one head")

        codes = tuple(np.empty((heads, tokens, 16 * b), np.uint8) for b in self.bits)
        scales = np.empty((2, heads, tokens, 1), np.float32)
        for start in range(0, tokens, 128):
            rows = slice(start, start + 128)
            for head in range(heads):
                for kind, source in enumerate((k, v)):
                    packed, scale = self.encode_tile(source[rows, head], kind=kind)
                    codes[kind][head, rows] = self.download(packed, np.uint8)
                    scales[kind, head, rows] = self.download(scale, np.float32)
        return PackedKVCache(*codes, scales, self.packing, self.codec_id)

    def decompress(self, cache):
        if self.packing is None:
            return super().decompress(cache)
        if (not isinstance(cache, PackedKVCache) or cache.packing != self.packing
                or cache.codec_id != self.codec_id):
            raise ValueError("packed cache belongs to a different codec or format")
        scales = cache.scales
        if (scales.ndim != 4 or scales.shape[0] != 2 or scales.shape[3] != 1
                or scales.dtype != np.float32 or not np.isfinite(scales).all() or np.any(scales <= 0)):
            raise ValueError("invalid packed cache scales")
        _, heads, tokens, _ = scales.shape
        if not tokens or tokens % 128 or not heads:
            raise ValueError("invalid packed cache shape")
        for payload, bits in zip(cache.codes, self.bits):
            if payload.dtype != np.uint8 or payload.shape != (heads, tokens, 16 * bits):
                raise ValueError(f"expected {16 * bits} bytes per packed row")

        restored = np.empty((2, tokens, heads, 128), np.float32)
        for start in range(0, tokens, 128):
            rows = slice(start, start + 128)
            for head in range(heads):
                for kind, payload in enumerate(cache.codes):
                    codes = self.upload(payload[head, rows], "codes")
                    scale = self.upload(scales[kind, head, rows], "scales")
                    values = self.decode_tile(codes, scale, kind=kind)
                    restored[kind, rows, head] = self.download(values, np.float32)
        return restored[0], restored[1]


def _self_test(trace=False):
    """Exercise the actual NKI kernels and use NumPy only as the test oracle."""
    rng = np.random.default_rng(804)
    k, v = rng.standard_normal((2, 128, 1, 128)).astype(np.float32)
    k[0], v[1] = 0, 0
    rotation = np.eye(128, dtype=np.float32)
    books = {}
    references = {}
    for bits in (2, 3, 4):
        levels = np.linspace(-0.2, 0.2, 2**bits, dtype=np.float32)
        books[bits] = ((levels[:-1] + levels[1:]) / 2, levels)
        baseline = _original.TurboQuantNKI(rotation, *books[bits])
        raw = baseline.compress(k, v)
        references[bits] = raw, baseline.decompress(raw)
        del baseline

    for mode, (kb, vb) in _MODES.items():
        options = {}
        if kb != vb:
            options = dict(v_thresholds=books[vb][0], v_centroids=books[vb][1])
        codec = TurboQuantNKI(rotation, *books[kb], packing=mode, trace=trace, **options)
        cache = codec.compress(k, v)
        reconstructed = codec.decompress(cache)
        for kind, bits in enumerate((kb, vb)):
            raw, expected = references[bits]
            fields = (raw.codes[kind, ..., None] >> np.arange(bits)) & 1
            packed = np.packbits(fields.reshape(1, 128, 128 * bits), axis=-1, bitorder="little")
            np.testing.assert_array_equal(cache.codes[kind], packed)
            np.testing.assert_array_equal(cache.scales[kind], raw.scales[kind])
            np.testing.assert_array_equal(reconstructed[kind], expected[kind])
        print(f"{mode} passed ({cache.nbytes // 128} bytes per token per KV head)")
        if trace:
            print(f"  Kernel trace directory: {codec.artifacts}")
        del codec


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compare packed NKI modes against the original codec.")
    parser.add_argument("--trace", action="store_true", help="Save Neuron traces for packed kernels")
    _self_test(trace=parser.parse_args().trace)
