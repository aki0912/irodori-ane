import argparse
import gc
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
import gguf
import numpy as np


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def weight(tensors, name, shape):
    tensor = tensors[name]
    if tuple(reversed(tensor.shape.tolist())) != shape:
        raise ValueError(f"{name} has unexpected shape {tensor.shape}")
    values = gguf.quants.dequantize(tensor.data, tensor.tensor_type)
    return values.reshape(shape).astype(np.float16).reshape(*shape, 1, 1)


def vector_fp16(tensors, name, size):
    tensor = tensors[name]
    values = gguf.quants.dequantize(tensor.data, tensor.tensor_type).reshape(-1)
    if values.size != size:
        raise ValueError(f"{name} has unexpected size {values.size}, expected {size}")
    return values.astype(np.float16)


def quantize_conv_weight(w):
    # Per-channel symmetric INT8 weight with FP16 activations (W8A16) for ANE.
    w_f32 = w.astype(np.float32)
    scale = np.maximum(np.max(np.abs(w_f32), axis=(1, 2, 3), keepdims=True) / 127.0, 1e-7).astype(np.float16)
    quantized = np.clip(np.rint(w_f32 / scale), -127, 127).astype(np.int8)
    return mb.constexpr_blockwise_shift_scale(data=quantized, scale=scale)


def rms_norm_mil(x, eps, axis=1, dynamic=True):
    if dynamic:
        # Dynamic max-abs scaling keeps xs in [-1, 1] so xs^2 never overflows or underflows FP16
        # even when residual activations reach |x| > 1000. Compute 1/mx once per token and multiply.
        mx = mb.add(x=mb.reduce_max(x=mb.abs(x=x), axes=[axis], keep_dims=True), y=np.float16(1e-4))
        inv_mx = mb.real_div(x=np.float16(1.0), y=mx)
        xs = mb.mul(x=x, y=inv_mx)
        mean_sq = mb.reduce_mean(x=mb.mul(x=xs, y=xs), axes=[axis], keep_dims=True)
        se = mb.mul(x=np.float16(np.sqrt(eps)), y=inv_mx)
        inv = mb.rsqrt(x=mb.add(x=mean_sq, y=mb.mul(x=se, y=se)))
        return mb.mul(x=xs, y=inv)
    # Fixed 0.25 scaling for bounded Q/K head norms (avoids 24 reduce_max ops per step).
    xs = mb.mul(x=x, y=np.float16(0.25))
    mean_sq = mb.reduce_mean(x=mb.mul(x=xs, y=xs), axes=[axis], keep_dims=True)
    inv = mb.rsqrt(x=mb.add(x=mean_sq, y=np.float16(eps * 0.0625)))
    return mb.mul(x=xs, y=inv)


def fused_program(tensors, block, dim, tile, eps, num_layers, latent_dim):
    prefix = f"dit.blk.{block}."
    attn_o = weight(tensors, prefix + "attn_o", (dim, dim))
    hidden = int(tensors[prefix + "ffn_gate"].shape[1])
    ffn_gate = weight(tensors, prefix + "ffn_gate", (hidden, dim))
    ffn_up = weight(tensors, prefix + "ffn_up", (hidden, dim))
    ffn_down = weight(tensors, prefix + "ffn_down", (dim, hidden))

    if block + 1 < num_layers:
        next_prefix = f"dit.blk.{block + 1}."
        next_qkvg = np.concatenate(
            [weight(tensors, next_prefix + name, (dim, dim))
             for name in ("attn_q", "attn_k", "attn_v", "attn_gate")], axis=0)

        @mb.program(input_specs=[
            mb.TensorSpec(shape=(1, dim, 1, tile), dtype=types.fp16),
            mb.TensorSpec(shape=(1, dim, 1, tile), dtype=types.fp16),
            mb.TensorSpec(shape=(1, dim * 6, 1, 1), dtype=types.fp16),
        ], opset_version=ct.target.iOS18)
        def bridge(x, y, mod):
            attn_gate = mb.slice_by_size(x=mod, begin=[0, 0 * dim, 0, 0], size=[1, dim, 1, 1])
            ffn_scale = mb.slice_by_size(x=mod, begin=[0, 1 * dim, 0, 0], size=[1, dim, 1, 1])
            ffn_shift = mb.slice_by_size(x=mod, begin=[0, 2 * dim, 0, 0], size=[1, dim, 1, 1])
            ffn_g = mb.slice_by_size(x=mod, begin=[0, 3 * dim, 0, 0], size=[1, dim, 1, 1])
            next_scale = mb.slice_by_size(x=mod, begin=[0, 4 * dim, 0, 0], size=[1, dim, 1, 1])
            next_shift = mb.slice_by_size(x=mod, begin=[0, 5 * dim, 0, 0], size=[1, dim, 1, 1])

            ao = mb.conv(x=y, weight=attn_o)
            x1 = mb.add(x=x, y=mb.mul(x=ao, y=attn_gate))
            h_ffn = mb.add(x=mb.mul(x=rms_norm_mil(x1, eps), y=ffn_scale), y=ffn_shift)
            g = mb.conv(x=h_ffn, weight=ffn_gate)
            u = mb.conv(x=h_ffn, weight=ffn_up)
            act = mb.mul(x=mb.mul(x=g, y=mb.sigmoid(x=g)), y=u)
            ffn_out = mb.conv(x=act, weight=ffn_down)
            x_out = mb.add(x=x1, y=mb.mul(x=ffn_out, y=ffn_g), name="x_out")
            h_next = mb.add(x=mb.mul(x=rms_norm_mil(x_out, eps), y=next_scale), y=next_shift)
            qkvg_out = mb.conv(x=h_next, weight=next_qkvg, name="qkvg")
            return x_out, qkvg_out

        return bridge
    else:
        out_norm = vector_fp16(tensors, "dit.out_norm", dim).reshape(1, dim, 1, 1)
        out_proj_w = weight(tensors, "dit.out_proj.weight", (latent_dim, dim))
        out_proj_b = vector_fp16(tensors, "dit.out_proj.bias", latent_dim)

        @mb.program(input_specs=[
            mb.TensorSpec(shape=(1, dim, 1, tile), dtype=types.fp16),
            mb.TensorSpec(shape=(1, dim, 1, tile), dtype=types.fp16),
            mb.TensorSpec(shape=(1, dim * 4, 1, 1), dtype=types.fp16),
        ], opset_version=ct.target.iOS18)
        def tail(x, y, mod):
            attn_gate = mb.slice_by_size(x=mod, begin=[0, 0 * dim, 0, 0], size=[1, dim, 1, 1])
            ffn_scale = mb.slice_by_size(x=mod, begin=[0, 1 * dim, 0, 0], size=[1, dim, 1, 1])
            ffn_shift = mb.slice_by_size(x=mod, begin=[0, 2 * dim, 0, 0], size=[1, dim, 1, 1])
            ffn_g = mb.slice_by_size(x=mod, begin=[0, 3 * dim, 0, 0], size=[1, dim, 1, 1])

            ao = mb.conv(x=y, weight=attn_o)
            x1 = mb.add(x=x, y=mb.mul(x=ao, y=attn_gate))
            h_ffn = mb.add(x=mb.mul(x=rms_norm_mil(x1, eps), y=ffn_scale), y=ffn_shift)
            g = mb.conv(x=h_ffn, weight=ffn_gate)
            u = mb.conv(x=h_ffn, weight=ffn_up)
            act = mb.mul(x=mb.mul(x=g, y=mb.sigmoid(x=g)), y=u)
            ffn_out = mb.conv(x=act, weight=ffn_down)
            x_out = mb.add(x=x1, y=mb.mul(x=ffn_out, y=ffn_g))
            h_out = mb.mul(x=rms_norm_mil(x_out, eps), y=out_norm)
            v_out = mb.conv(x=h_out, weight=out_proj_w, bias=out_proj_b, name="v")
            return v_out

        return tail


def full_dit_program(tensors, layers, dim, heads, latent_dim, eps, B, S, C, quantize_weights=True):
    head_dim = dim // heads
    half_heads = heads // 2
    in_w = weight(tensors, "dit.in_proj.weight", (dim, latent_dim))
    in_b = vector_fp16(tensors, "dit.in_proj.bias", dim)
    out_n = vector_fp16(tensors, "dit.out_norm", dim).reshape(1, dim, 1, 1)
    out_w = weight(tensors, "dit.out_proj.weight", (latent_dim, dim))
    out_b = vector_fp16(tensors, "dit.out_proj.bias", latent_dim)
    ws = []
    for bi in range(layers):
        p = f"dit.blk.{bi}."
        qkvg = np.concatenate(
            [weight(tensors, p + n, (dim, dim)) for n in ("attn_q", "attn_k", "attn_v", "attn_gate")], axis=0)
        ao = weight(tensors, p + "attn_o", (dim, dim))
        hid = int(tensors[p + "ffn_gate"].shape[1])
        fg = weight(tensors, p + "ffn_gate", (hid, dim))
        fu = weight(tensors, p + "ffn_up", (hid, dim))
        fd = weight(tensors, p + "ffn_down", (dim, hid))
        qn = vector_fp16(tensors, p + "q_norm", dim).reshape(1, heads, head_dim, 1)
        kn = vector_fp16(tensors, p + "k_norm", dim).reshape(1, heads, head_dim, 1)
        ws.append((qkvg, ao, fg, fu, fd, qn, kn))

    def conv_w(w):
        return quantize_conv_weight(w) if quantize_weights else w

    def rms_c(x, axis):
        return rms_norm_mil(x, eps, axis=axis, dynamic=(axis != 2))

    def qk_rope(t, norm_w, cos_t, sin_t):
        h = mb.transpose(x=mb.reshape(x=t, shape=[heads, head_dim, B, S]), perm=[2, 0, 1, 3])
        h = mb.mul(x=rms_c(h, axis=2), y=norm_w)
        h_rot = mb.slice_by_size(x=h, begin=[0, 0, 0, 0], size=[B, half_heads, head_dim, S])
        h_pass = mb.slice_by_size(x=h, begin=[0, half_heads, 0, 0], size=[B, half_heads, head_dim, S])
        pairs = mb.reshape(x=h_rot, shape=[B, half_heads, head_dim // 2, 2, S])
        x0 = mb.slice_by_size(x=pairs, begin=[0, 0, 0, 0, 0], size=[B, half_heads, head_dim // 2, 1, S])
        x1 = mb.slice_by_size(x=pairs, begin=[0, 0, 0, 1, 0], size=[B, half_heads, head_dim // 2, 1, S])
        y0 = mb.sub(x=mb.mul(x=x0, y=cos_t), y=mb.mul(x=x1, y=sin_t))
        y1 = mb.add(x=mb.mul(x=x0, y=sin_t), y=mb.mul(x=x1, y=cos_t))
        rot = mb.reshape(x=mb.concat(values=[y0, y1], axis=3), shape=[B, half_heads, head_dim, S])
        full = mb.concat(values=[rot, h_pass], axis=1)
        return mb.transpose(x=full, perm=[0, 1, 3, 2])

    inv_sq = np.float16(1.0 / np.sqrt(float(head_dim)))

    @mb.program(input_specs=[
        mb.TensorSpec(shape=(1, latent_dim, 1, B * S), dtype=types.fp16),
        mb.TensorSpec(shape=(layers * B, heads, C, head_dim), dtype=types.fp16),
        mb.TensorSpec(shape=(layers * B, heads, C, head_dim), dtype=types.fp16),
        mb.TensorSpec(shape=(B, 1, S, S + C), dtype=types.fp16),
        mb.TensorSpec(shape=(1, 1, head_dim // 2, 1, S), dtype=types.fp16),
        mb.TensorSpec(shape=(1, 1, head_dim // 2, 1, S), dtype=types.fp16),
        mb.TensorSpec(shape=(1, layers * 6 * dim, 1, 1), dtype=types.fp16),
    ], opset_version=ct.target.iOS18)
    def prog(x, kc, vc, mask, cos_t, sin_t, mods):
        cur = mb.conv(x=x, weight=in_w, bias=in_b)
        for bi in range(layers):
            qkvg_w, ao_w, fg_w, fu_w, fd_w, qn, kn = ws[bi]

            def gm(k):
                return mb.slice_by_size(x=mods, begin=[0, (bi * 6 + k) * dim, 0, 0], size=[1, dim, 1, 1])

            a_scl, a_shf, a_gt, f_scl, f_shf, f_gt = gm(0), gm(1), gm(2), gm(3), gm(4), gm(5)
            h = mb.add(x=mb.mul(x=rms_c(cur, axis=1), y=a_scl), y=a_shf)
            qkvg = mb.conv(x=h, weight=conv_w(qkvg_w))
            q = mb.slice_by_size(x=qkvg, begin=[0, 0, 0, 0], size=[1, dim, 1, B * S])
            k = mb.slice_by_size(x=qkvg, begin=[0, dim, 0, 0], size=[1, dim, 1, B * S])
            v = mb.slice_by_size(x=qkvg, begin=[0, 2 * dim, 0, 0], size=[1, dim, 1, B * S])
            g = mb.slice_by_size(x=qkvg, begin=[0, 3 * dim, 0, 0], size=[1, dim, 1, B * S])
            qh = mb.mul(x=qk_rope(q, qn, cos_t, sin_t), y=inv_sq)
            kh = qk_rope(k, kn, cos_t, sin_t)
            vh = mb.transpose(x=mb.reshape(x=v, shape=[heads, head_dim, B, S]), perm=[2, 0, 3, 1])
            kcb = mb.slice_by_size(x=kc, begin=[bi * B, 0, 0, 0], size=[B, heads, C, head_dim])
            vcb = mb.slice_by_size(x=vc, begin=[bi * B, 0, 0, 0], size=[B, heads, C, head_dim])
            scores = mb.add(x=mb.matmul(x=qh, y=mb.concat(values=[kh, kcb], axis=2), transpose_y=True), y=mask)
            probs = mb.softmax(x=scores, axis=-1)
            attn = mb.matmul(x=probs, y=mb.concat(values=[vh, vcb], axis=2))
            attn = mb.reshape(x=mb.transpose(x=attn, perm=[1, 3, 0, 2]), shape=[1, dim, 1, B * S])
            ao = mb.conv(x=mb.mul(x=attn, y=mb.sigmoid(x=g)), weight=conv_w(ao_w))
            x1 = mb.add(x=cur, y=mb.mul(x=ao, y=a_gt))
            hf = mb.add(x=mb.mul(x=rms_c(x1, axis=1), y=f_scl), y=f_shf)
            fg_o = mb.conv(x=hf, weight=conv_w(fg_w))
            fu_o = mb.conv(x=hf, weight=conv_w(fu_w))
            ffn_o = mb.conv(x=mb.mul(x=mb.mul(x=fg_o, y=mb.sigmoid(x=fg_o)), y=fu_o), weight=conv_w(fd_w))
            cur = mb.add(x=x1, y=mb.mul(x=ffn_o, y=f_gt))
        return mb.conv(x=mb.mul(x=rms_c(cur, axis=1), y=out_n), weight=out_w, bias=out_b, name="v")

    return prog


def full_dit_specs(flow, quantize_weights):
    # W8A16 adds intermediate widths for short conditions. Keep the FP16 layout
    # and the larger condition capacities compatible with existing exports.
    if not quantize_weights:
        widths = (64, 128, 256)
    elif flow == "meanflow":
        widths = (64, 128, 160, 192, 256, 320)
    else:
        widths = (64, 96, 128, 160, 192, 256, 320)
    batches = (1,) if flow == "meanflow" else (1, 2)
    specs = []
    for width in widths:
        specs.extend((batch, width, 64) for batch in batches)
        if width == 64 and flow == "rf_velocity":
            specs.extend([(3, 64, 64), (4, 64, 64)])
    specs.extend((batch, 256, 256) for batch in batches)
    specs.append((1, 512, 256))
    # Preload the bucket used by the standard 91-frame utterance.
    return specs, (batches[-1], 96 if 96 in widths else 128, 64)


def export_full(source, destination, weights="int8"):
    quantize_weights = weights == "int8"
    if weights not in ("int8", "fp16"):
        raise ValueError(f"unsupported weight precision: {weights}")
    reader = gguf.GGUFReader(str(source))
    flow = reader.fields["irodori-tts.flow"].contents()
    if flow not in ("meanflow", "rf_velocity"):
        raise ValueError("only MeanFlow and rectified flow models are supported")
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    layers = int(reader.fields["irodori-tts.dit.num_layers"].contents())
    dim = int(reader.fields["irodori-tts.dit.dim"].contents())
    heads = int(reader.fields["irodori-tts.dit.num_heads"].contents())
    eps = float(reader.fields["irodori-tts.norm_eps"].contents())
    latent_dim = int(reader.fields["irodori-tts.latent_dim"].contents())
    specs, default_spec = full_dit_specs(flow, quantize_weights)
    manifest = {
        "version": 4,
        "sha256": file_hash(source),
        "flow": flow,
        "layers": layers,
        "dim": dim,
        "heads": heads,
        "tile": default_spec[1],
        "default_function": f"b{default_spec[0]}_s{default_spec[1]}_c{default_spec[2]}",
        "buckets": [{"b": b, "s": s, "c": c, "name": f"b{b}_s{s}_c{c}"} for b, s, c in specs],
    }
    if quantize_weights:
        manifest["weight_precision"] = "int8"
    if destination.exists():
        existing = json.loads((destination / "manifest.json").read_text())
        if existing == manifest and (destination / "dit.mlmodelc").is_dir():
            print(f"already exported {destination}", flush=True)
            return
        raise ValueError(f"{destination} exists with different or incomplete contents")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temporary:
        output = Path(temporary) / "bundle"
        output.mkdir()
        desc = ct.utils.MultiFunctionDescriptor()
        sub_pkgs = []
        for b, s, c in specs:
            fname = f"b{b}_s{s}_c{c}"
            prog = full_dit_program(tensors, layers, dim, heads, latent_dim, eps, b, s, c,
                                    quantize_weights=quantize_weights)
            m = ct.convert(
                prog, source="milinternal", convert_to="mlprogram",
                minimum_deployment_target=ct.target.iOS18,
                compute_precision=ct.precision.FLOAT16, skip_model_load=True)
            sp = Path(temporary) / f"dit_{fname}.mlpackage"
            m.save(str(sp))
            sub_pkgs.append(sp)
            desc.add_function(str(sp), src_function_name="main", target_function_name=fname)
            del m
            gc.collect()
            print(f"converted {source.stem} {fname}", flush=True)
        desc.default_function_name = manifest["default_function"]
        package = Path(temporary) / "dit.mlpackage"
        ct.utils.save_multifunction(desc, str(package))
        for sp in sub_pkgs:
            shutil.rmtree(sp)
        subprocess.run(["xcrun", "coremlcompiler", "compile", str(package), str(output)], check=True)
        if not (output / "dit.mlmodelc").is_dir():
            raise RuntimeError("compiler did not produce dit.mlmodelc")
        shutil.rmtree(package)
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        output.rename(destination)
    print(f"exported {destination}", flush=True)


def program(tensors, block, dim, tile, kind):
    prefix = f"dit.blk.{block}."
    if kind == "qkvg":
        weights = np.concatenate(
            [weight(tensors, prefix + name, (dim, dim))
             for name in ("attn_q", "attn_k", "attn_v", "attn_gate")], axis=0)

        @mb.program(input_specs=[mb.TensorSpec(shape=(1, dim, 1, tile), dtype=types.fp16)],
                    opset_version=ct.target.iOS18)
        def result(x):
            return mb.conv(x=x, weight=weights, name="y")
    else:
        hidden = int(tensors[prefix + "ffn_gate"].shape[1])
        gate_weight = weight(tensors, prefix + "ffn_gate", (hidden, dim))
        up_weight = weight(tensors, prefix + "ffn_up", (hidden, dim))
        down_weight = weight(tensors, prefix + "ffn_down", (dim, hidden))

        @mb.program(input_specs=[mb.TensorSpec(shape=(1, dim, 1, tile), dtype=types.fp16)],
                    opset_version=ct.target.iOS18)
        def result(x):
            gate = mb.conv(x=x, weight=gate_weight)
            up = mb.conv(x=x, weight=up_weight)
            activated = mb.mul(x=mb.mul(x=gate, y=mb.sigmoid(x=gate)), y=up)
            return mb.conv(x=activated, weight=down_weight, name="y")
    return result


def export(source, destination, tile, fused=False, tiles=None):
    reader = gguf.GGUFReader(str(source))
    flow = reader.fields["irodori-tts.flow"].contents()
    if tiles is not None:
        tile_list = sorted(set(tiles))
        if not tile_list or any(not (4 <= t <= 2048) for t in tile_list):
            raise ValueError("each tile must be between 4 and 2048")
        default_tile = tile if tile in tile_list else (128 if 128 in tile_list else tile_list[len(tile_list) // 2])
    else:
        if tile is None:
            tile = 128 if flow == "meanflow" else 192
        if not 4 <= tile <= 2048:
            raise ValueError("tile must be between 4 and 2048")
        tile_list = [tile]
        default_tile = tile
    multi = len(tile_list) > 1
    if multi:
        fused = True
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    layers = int(reader.fields["irodori-tts.dit.num_layers"].contents())
    dim = int(reader.fields["irodori-tts.dit.dim"].contents())
    eps = float(reader.fields["irodori-tts.norm_eps"].contents())
    latent_dim = int(reader.fields["irodori-tts.latent_dim"].contents())
    manifest = {
        "version": 3 if multi else (2 if fused else 1),
        "sha256": file_hash(source),
        "flow": flow,
        "layers": layers,
        "dim": dim,
        "tile": default_tile,
    }
    if multi:
        manifest["tiles"] = tile_list
    if manifest["flow"] not in ("meanflow", "rf_velocity"):
        raise ValueError("only MeanFlow and rectified flow models are supported")
    if fused:
        names = ["qkvg_0"] + [f"bridge_{b}" for b in range(layers - 1)] + [f"tail_{layers - 1}"]
    else:
        names = [f"{kind}_{block}" for block in range(layers) for kind in ("qkvg", "ffn")]
    if destination.exists():
        existing = json.loads((destination / "manifest.json").read_text())
        if existing == manifest and all((destination / f"{name}.mlmodelc").is_dir() for name in names):
            print(f"already exported {destination}", flush=True)
            return
        raise ValueError(f"{destination} exists with different or incomplete contents")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temporary:
        output = Path(temporary) / "bundle"
        output.mkdir()

        def compile_one(name, make_prog):
            if not multi:
                model = ct.convert(
                    make_prog(default_tile),
                    source="milinternal", convert_to="mlprogram",
                    minimum_deployment_target=ct.target.iOS18,
                    compute_precision=ct.precision.FLOAT16, skip_model_load=True)
                package = Path(temporary) / f"{name}.mlpackage"
                model.save(str(package))
                del model
            else:
                desc = ct.utils.MultiFunctionDescriptor()
                sub_pkgs = []
                for t in tile_list:
                    m = ct.convert(
                        make_prog(t),
                        source="milinternal", convert_to="mlprogram",
                        minimum_deployment_target=ct.target.iOS18,
                        compute_precision=ct.precision.FLOAT16, skip_model_load=True)
                    sp = Path(temporary) / f"{name}_t{t}.mlpackage"
                    m.save(str(sp))
                    sub_pkgs.append(sp)
                    desc.add_function(str(sp), src_function_name="main", target_function_name=f"t{t}")
                    del m
                desc.default_function_name = f"t{default_tile}"
                package = Path(temporary) / f"{name}.mlpackage"
                ct.utils.save_multifunction(desc, str(package))
                for sp in sub_pkgs:
                    shutil.rmtree(sp)
            subprocess.run(["xcrun", "coremlcompiler", "compile", str(package), str(output)], check=True)
            if not (output / f"{name}.mlmodelc").is_dir():
                raise RuntimeError(f"compiler did not produce {name}.mlmodelc")
            print(f"compiled {source.stem} {name}", flush=True)
            shutil.rmtree(package)
            gc.collect()

        if fused:
            compile_one("qkvg_0", lambda t: program(tensors, 0, dim, t, "qkvg"))
            for block in range(layers):
                name = f"bridge_{block}" if block + 1 < layers else f"tail_{block}"
                compile_one(name, lambda t, b=block: fused_program(tensors, b, dim, t, eps, layers, latent_dim))
        else:
            for block in range(layers):
                for kind in ("qkvg", "ffn"):
                    compile_one(f"{kind}_{block}", lambda t, b=block, k=kind: program(tensors, b, dim, t, k))
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        output.rename(destination)
    print(f"exported {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Export Irodori DiT for Core ML (12-layer Multifunction ANE by default).")
    parser.add_argument("model", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--weights", choices=("int8", "fp16"), default="int8",
                        help="weight precision for 12-layer Full-DiT export (default: int8 per-channel W8A16)")
    parser.add_argument("--tile", type=int, help="legacy fixed tile width (exports v1 per-layer projections)")
    parser.add_argument("--fused", action="store_true", help="export fused bridge graphs (v2)")
    parser.add_argument("--tiles", type=str, help="comma-separated tile widths for bridge Multifunction bundle (v3)")
    arguments = parser.parse_args()
    out = arguments.output or arguments.model.with_suffix(".ane")
    if arguments.tile is None and not arguments.fused and not arguments.tiles:
        export_full(arguments.model, out, weights=arguments.weights)
        return
    tiles = [int(x) for x in arguments.tiles.split(",")] if arguments.tiles else None
    export(arguments.model, out, arguments.tile, fused=arguments.fused, tiles=tiles)


if __name__ == "__main__":
    main()
