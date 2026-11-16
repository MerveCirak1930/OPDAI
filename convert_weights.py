"""Convert the MindSpore SwinV2 checkpoint to a PyTorch state_dict.

The source file is a protobuf checkpoint (not a zip). Parameter layouts already
match PyTorch (conv ``[out, in, k, k]``, linear ``[out, in]``). Names differ:

* ``gamma`` / ``beta`` are LayerNorm ``weight`` / ``bias``
* stage 0 is stored as ``0.blocks.{i}`` and ``0.downsample``
* later stages are stored as ``0.blocks.{stage}.blocks.{i}`` and
  ``0.blocks.{stage}.downsample`` (MindSpore CellList prefix)

Those names are rewritten onto ``layers.{stage}.*``.
"""

import argparse
import os
import re

import numpy as np
import torch

import swintransformerv2 as sv2


def _read_varint(buf, index):
    shift = 0
    value = 0
    while True:
        byte = buf[index]
        index += 1
        value |= (byte & 0x7F) << shift
        if byte < 128:
            return value, index
        shift += 7


def load_mindspore_ckpt(path):
    data = open(path, "rb").read()
    index = 0
    tensors = []
    while index < len(data):
        key, index = _read_varint(data, index)
        wire = key & 7
        if wire != 2:
            raise RuntimeError(f"unexpected protobuf wire type {wire} at offset {index}")
        length, index = _read_varint(data, index)
        message = data[index : index + length]
        index += length
        name, dims, dtype, raw = _parse_parameter(message)
        tensors.append((name, dims, dtype, raw))
    return tensors


def _parse_parameter(message):
    index = 0
    name = None
    dims, dtype, raw = None, None, None
    while index < len(message):
        key, index = _read_varint(message, index)
        field, wire = key >> 3, key & 7
        if wire == 0:
            _, index = _read_varint(message, index)
            continue
        if wire != 2:
            raise RuntimeError(f"unexpected parameter wire type {wire}")
        length, index = _read_varint(message, index)
        chunk = message[index : index + length]
        index += length
        if field == 1 and name is None:
            name = chunk.decode()
        elif field == 2:
            dims, dtype, raw = _parse_tensor(chunk)
    if name is None or raw is None:
        raise RuntimeError("checkpoint parameter is missing a name or tensor")
    return name, dims, dtype, raw


def _parse_tensor(chunk):
    index = 0
    dims = []
    dtype = None
    raw = None
    while index < len(chunk):
        key, index = _read_varint(chunk, index)
        field, wire = key >> 3, key & 7
        if wire == 0:
            value, index = _read_varint(chunk, index)
            if field == 1:
                dims.append(int(value))
        elif wire == 2:
            length, index = _read_varint(chunk, index)
            blob = chunk[index : index + length]
            index += length
            if field == 2:
                dtype = blob.decode()
            elif field == 3:
                raw = blob
        else:
            raise RuntimeError(f"unexpected tensor wire type {wire}")
    return tuple(dims), dtype, raw


def _to_torch(dims, dtype, raw):
    if dtype == "Float32":
        np_dtype = np.float32
    elif dtype == "Int32":
        np_dtype = np.int32
    elif dtype == "Float16":
        np_dtype = np.float16
    else:
        raise RuntimeError(f"unsupported checkpoint dtype {dtype}")
    array = np.frombuffer(raw, dtype=np_dtype)
    expect = int(np.prod(dims)) if dims else 1
    if array.size != expect:
        raise RuntimeError(f"tensor size {array.size} does not match shape {dims}")
    array = array.reshape(dims).copy()
    return torch.from_numpy(array)


def mindspore_name_to_torch(name):
    name = name.replace(".gamma", ".weight").replace(".beta", ".bias")
    if name.startswith(("patch_embed.", "head.", "norm.")):
        return name
    matched = re.match(r"^0\.downsample\.(.+)$", name)
    if matched:
        return f"layers.0.downsample.{matched.group(1)}"
    matched = re.match(r"^0\.blocks\.(\d+)\.downsample\.(.+)$", name)
    if matched:
        return f"layers.{matched.group(1)}.downsample.{matched.group(2)}"
    matched = re.match(r"^0\.blocks\.(\d+)\.blocks\.(.+)$", name)
    if matched:
        return f"layers.{matched.group(1)}.blocks.{matched.group(2)}"
    matched = re.match(r"^0\.blocks\.(\d+)\.(.+)$", name)
    if matched:
        return f"layers.0.blocks.{matched.group(1)}.{matched.group(2)}"
    raise KeyError(f"unmapped checkpoint parameter: {name}")


def convert(src, dst, image_size=256):
    records = load_mindspore_ckpt(src)
    mapped = {}
    for name, dims, dtype, raw in records:
        torch_name = mindspore_name_to_torch(name)
        if torch_name in mapped:
            raise RuntimeError(f"duplicate target name {torch_name} from {name}")
        mapped[torch_name] = _to_torch(dims, dtype, raw)

    model = sv2.SwinTransformerV2(
        image_size=image_size,
        in_channels=3,
        num_classes=1,
        window_size=16,
        embed_dim=192,
        depths=[2, 2, 18, 2],
        num_heads=[6, 12, 24, 48],
    )
    model_state = model.state_dict()
    missing = [key for key in model_state if key not in mapped]
    unexpected = [key for key in mapped if key not in model_state]
    mismatched = []
    for key, value in mapped.items():
        if key not in model_state:
            continue
        if tuple(value.shape) != tuple(model_state[key].shape):
            mismatched.append((key, tuple(value.shape), tuple(model_state[key].shape)))
    if missing or unexpected or mismatched:
        preview = {
            "missing": missing[:20],
            "unexpected": unexpected[:20],
            "mismatched": mismatched[:20],
        }
        raise RuntimeError(f"state_dict does not match the checkpoint: {preview}")

    loadable = {}
    for key, value in mapped.items():
        target = model_state[key]
        if value.dtype != target.dtype:
            value = value.to(dtype=target.dtype)
        loadable[key] = value
    incompatible = model.load_state_dict(loadable, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(str(incompatible))

    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    torch.save(model.state_dict(), dst)
    return model, len(loadable)


def verify(model):
    model.eval()
    dummy = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        output = model(dummy)
    if output.shape != (1, 1):
        raise RuntimeError(f"unexpected forward shape {tuple(output.shape)}")
    if not torch.isfinite(output).all():
        raise RuntimeError(f"non-finite forward output: {output}")
    reloaded = sv2.SwinTransformerV2(
        image_size=256,
        in_channels=3,
        num_classes=1,
        window_size=16,
        embed_dim=192,
        depths=[2, 2, 18, 2],
        num_heads=[6, 12, 24, 48],
    )
    reloaded.load_state_dict(model.state_dict(), strict=True)
    reloaded.eval()
    with torch.no_grad():
        again = reloaded(dummy)
    if not torch.allclose(output, again):
        raise RuntimeError("reloaded weights do not reproduce the forward output")
    return output


def main():
    parser = argparse.ArgumentParser(description="Convert MindSpore SwinV2 ckpt to PyTorch")
    parser.add_argument(
        "--src",
        default="./weights/[1st] swinv2_pretrained_from_torch.ckpt",
    )
    parser.add_argument("--dst", default="./weights/swinv2_pytorch.pth")
    parser.add_argument("--image-size", type=int, default=256)
    args = parser.parse_args()
    model, count = convert(args.src, args.dst, image_size=args.image_size)
    output = verify(model)
    print(f"saved {count} tensors to {args.dst}")
    print(f"forward ok, output shape {tuple(output.shape)}, value {float(output):.6f}")


if __name__ == "__main__":
    main()
