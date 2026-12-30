#!/usr/bin/env python3
"""Apply mrfakename abliteration-edit.npz in-place to a .basalt pack.

Uses the standalone compiled `abliterate` C binary (vm/abliterate.c -DABLITERATE_STANDALONE,
zero llama.cpp / libggml-base dependency) to edit target residual-write tensors inside the
pack's `gguf` section (supports BASALTMF v2, single-file v3, and split vfile head/tail caches):
  - DeepSeek-V4.1-Flash (rank-2 Q + per-layer scales):
    `blk.<L>.(attn_output_b|ffn_down_shexp).weight` (Q8_0 / Q5_K / Q6_K; 80/80 on 1214 or 62/62 on 1017)
  - Mistral 5 Flash (rank-1 Q + blocks/kinds/scales mapped via `mistral5.layer_pattern`):
    `blk.<L>.(gdp_out|attn_out|ffn_down|shexp_down|moe_lat_up)` (MXFP8 / BF16; 64/64 on Flash 422B)

Usage:
  python3 abliterate_basalt.py MODEL.basalt EDIT.npz ABLITERATE_BIN [--scale 1.0] [--dry-run] [--update-sha]
  python3 abliterate_basalt.py VIRTUAL.basalt EDIT.npz ABLITERATE_BIN \\
      --header-file head.bin --data-file tail.bin --data-base-offset EXP_END [--scale 1.0]
"""
import argparse, ast, hashlib, json, os, re, struct, subprocess, sys, tempfile, zipfile

DS41_TARGET_RE = re.compile(r'^blk\.(\d+)\.(attn_output_b|ffn_down_shexp)\.weight$')
TARGET_RE = DS41_TARGET_RE  # backward-compatible alias
HEADER_BYTES = 65536


def load_npy(raw):
    assert raw[:6] == b'\x93NUMPY', 'not a .npy stream'
    major = raw[6]
    hlen = struct.unpack('<H' if major == 1 else '<I', raw[8:10 if major == 1 else 12])[0]
    off = (10 if major == 1 else 12) + hlen
    hdr = ast.literal_eval(raw[10 if major == 1 else 12:off].decode('latin1').strip())
    descr, fortran, shape = hdr['descr'], bool(hdr['fortran_order']), tuple(hdr['shape'])
    n = 1
    for d in shape:
        n *= d
    payload = raw[off:]
    num_map = {
        '<f4': ('<', 'f', 4), '<f8': ('<', 'd', 8),
        '>f4': ('>', 'f', 4), '>f8': ('>', 'd', 8),
        '<i4': ('<', 'i', 4), '<i8': ('<', 'q', 8),
        '>i4': ('>', 'i', 4), '>i8': ('>', 'q', 8),
    }
    if descr in num_map:
        endian, code, esz = num_map[descr]
        chunk = payload[:n * esz]
        assert len(chunk) == n * esz, 'truncated npy payload'
        return shape, fortran, struct.unpack(f'{endian}{n}{code}', chunk)
    if descr.startswith('<U') or descr.startswith('>U'):
        chars = int(descr[2:])
        esz = chars * 4
        assert len(payload) >= n * esz, 'truncated unicode npy payload'
        enc = 'utf-32-le' if descr.startswith('<') else 'utf-32-be'
        vals = tuple(payload[i * esz:(i + 1) * esz].decode(enc).rstrip('\x00') for i in range(n))
        return shape, fortran, vals
    if descr.startswith('|S'):
        esz = int(descr[2:])
        assert len(payload) >= n * esz, 'truncated bytes npy payload'
        vals = tuple(payload[i * esz:(i + 1) * esz].decode('latin1').rstrip('\x00') for i in range(n))
        return shape, fortran, vals
    raise AssertionError(f'unsupported npy dtype: {descr!r}')


def _extract_q(q_shape, q_f, q_vals):
    if len(q_shape) == 1:
        dim = q_shape[0]
        q0 = [float(x) for x in q_vals[:dim]]
        n0 = sum(x * x for x in q0)
        assert abs(n0 - 1.0) < 1e-4, f'Q vector not unit norm: {n0}'
        return dim, q0, [0.0] * dim
    assert len(q_shape) == 2 and q_shape[1] in (1, 2), f'unexpected Q shape: {q_shape!r}'
    dim, rank = q_shape
    if rank == 1:
        q0 = [float(x) for x in q_vals[:dim]]
        n0 = sum(x * x for x in q0)
        assert abs(n0 - 1.0) < 1e-4, f'Q vector not unit norm: {n0}'
        return dim, q0, [0.0] * dim
    if q_f:
        q0, q1 = [float(x) for x in q_vals[:dim]], [float(x) for x in q_vals[dim:2 * dim]]
    else:
        q0 = [float(q_vals[2 * i]) for i in range(dim)]
        q1 = [float(q_vals[2 * i + 1]) for i in range(dim)]
    n0 = sum(x * x for x in q0)
    n1 = sum(x * x for x in q1)
    dot = sum(a * b for a, b in zip(q0, q1, strict=True))
    assert abs(n0 - 1.0) < 1e-4 and abs(n1 - 1.0) < 1e-4 and abs(dot) < 1e-4, (n0, n1, dot)
    return dim, q0, q1


def load_edit_npz(path):
    """Loads a DeepSeek-V4.1 rank-2 edit npz -> (dim, q0, q1, scales)."""
    with zipfile.ZipFile(path, 'r') as zf:
        q_shape, q_f, q_vals = load_npy(zf.read('Q.npy'))
        s_shape, s_f, s_vals = load_npy(zf.read('scales.npy'))
    dim, q0, q1 = _extract_q(q_shape, q_f, q_vals)
    assert len(s_shape) == 2 and s_shape[1] == 2, f'unexpected scales shape: {s_shape!r}'
    nlayers = s_shape[0]
    if s_f:
        scales = [(float(s_vals[i]), float(s_vals[nlayers + i])) for i in range(nlayers)]
    else:
        scales = [(float(s_vals[2 * i]), float(s_vals[2 * i + 1])) for i in range(nlayers)]
    return dim, q0, q1, scales


def load_mistral5_edit_npz(path):
    """Loads a Mistral 5 Flash rank-1 edit npz -> (dim, q0, q1, entries[(block, kind, scale)])."""
    with zipfile.ZipFile(path, 'r') as zf:
        q_shape, q_f, q_vals = load_npy(zf.read('Q.npy'))
        b_shape, _, b_vals = load_npy(zf.read('blocks.npy'))
        k_shape, _, k_vals = load_npy(zf.read('kinds.npy'))
        s_shape, _, s_vals = load_npy(zf.read('scales.npy'))
    dim, q0, q1 = _extract_q(q_shape, q_f, q_vals)
    assert len(b_shape) == 1 and b_shape == k_shape == s_shape, (b_shape, k_shape, s_shape)
    entries = []
    for b, k, s in zip(b_vals, k_vals, s_vals, strict=True):
        kind = str(k).strip().lower()
        assert kind in ('mix', 'mixer', 'ffn'), f'unexpected mistral5 edit kind: {k!r}'
        entries.append((int(b), 'mix' if kind in ('mix', 'mixer') else 'ffn', float(s)))
    return dim, q0, q1, entries


def parse_mistral5_blocks(pattern):
    """Groups Mistral 5 `hybrid_layer_pattern` (e.g. 92 sublayers) into decoder blocks (e.g. 52).

    Each mixer sublayer ('M' = GDP, '*' = SDSA) opens a decoder block and consumes an optional
    immediately following FFN sublayer ('-' = dense MLP at sublayer i+1, 'E' = MoE folded into blk.i).
    """
    blocks = []
    i = 0
    n = len(pattern)
    while i < n:
        c = pattern[i]
        assert c in ('M', '*'), f'mistral5.layer_pattern: expected mixer M/* at {i}, got {c!r}'
        entry = {'mix_sub': i, 'mix_ch': c, 'ffn_sub': None, 'ffn_ch': None}
        if i + 1 < n and pattern[i + 1] in ('-', 'E'):
            entry['ffn_ch'] = pattern[i + 1]
            entry['ffn_sub'] = (i + 1) if pattern[i + 1] == '-' else i
            i += 2
        else:
            i += 1
        blocks.append(entry)
    return blocks


def parse_basalt_header(hdr_bytes):
    assert len(hdr_bytes) == HEADER_BYTES
    magic, ver, nsec, file_bytes, part, extra_parts = struct.unpack('<8sIIQBB', hdr_bytes[:26])
    assert magic == b'BASALTMF' and ver in (2, 3), f'not a BASALTMF v2/v3 file: magic={magic!r} ver={ver}'
    if ver == 3:
        assert part == 0 and extra_parts == 0, (
            f'multi-part BASALTMF v3 pack (part={part}, extra_parts={extra_parts}) is not supported for in-place abliteration'
        )
    secs = {}
    for i in range(nsec):
        entry_off = 64 + i * 128
        name_b, soff, sbytes = struct.unpack('<64sQQ', hdr_bytes[entry_off:entry_off + 80])
        name = name_b.split(b'\x00', 1)[0].decode('utf-8')
        secs[name] = (soff, sbytes, entry_off)
    return file_bytes, secs


def _tensor_plan_entry(real_data_path, secs, name, info, dim, scale, data_base_offset=0):
    sec_name = info.get('section') or 'gguf'
    assert sec_name in secs, f'tensor {name} references missing section {sec_name}'
    sec_off, sec_bytes, _ = secs[sec_name]
    rel_off = int(info['offset'])
    nb = int(info['bytes'])
    assert rel_off + nb <= sec_bytes, f'tensor {name} exceeds section {sec_name}'
    abs_off = sec_off + rel_off
    assert abs_off >= data_base_offset, (
        f'tensor {name} at {abs_off} precedes data_base_offset {data_base_offset}'
    )
    phys_off = abs_off - data_base_offset
    dims = [int(d) for d in info['shape']]
    assert len(dims) == 2 and dims[1] == dim, f'unexpected shape for {name}: {dims} vs dim={dim}'
    return (real_data_path, name, int(info['type_id']), dims[0], dims[1], phys_off, nb, scale)


def build_plan_from_meta(pack_path, secs, meta, npz_path, scale_mult=1.0, *, data_file=None, data_base_offset=0):
    mult = float(scale_mult)
    assert 0.0 <= mult <= 2.0, f'abliteration scale multiplier out of range [0.0, 2.0]: {mult}'
    real = os.path.realpath(data_file or pack_path)
    base_off = int(data_base_offset)

    with zipfile.ZipFile(npz_path, 'r') as zf:
        names = set(zf.namelist())

    if 'blocks.npy' in names and 'kinds.npy' in names:
        dim, q0, q1, entries = load_mistral5_edit_npz(npz_path)
        pattern = (
            (meta.get('gguf_kv') or {}).get('mistral5.layer_pattern')
            or (meta.get('params') or {}).get('hybrid_layer_pattern')
            or ''
        )
        assert pattern, 'Mistral 5 abliteration requires mistral5.layer_pattern in pack meta'
        dec_blocks = parse_mistral5_blocks(pattern)
        tensors = meta.get('tensors') or {}
        plan = []
        expected = 0
        for blk_idx, kind, raw_scale in entries:
            scale = raw_scale * mult
            if abs(scale) == 0.0:
                continue
            assert 0 <= blk_idx < len(dec_blocks), f'block index {blk_idx} out of range (0..{len(dec_blocks) - 1})'
            b = dec_blocks[blk_idx]
            if kind == 'mix':
                target_names = [f"blk.{b['mix_sub']}.{'gdp_out' if b['mix_ch'] == 'M' else 'attn_out'}"]
            else:
                assert b['ffn_ch'] is not None, f'decoder block {blk_idx} has no FFN/MoE sublayer'
                if b['ffn_ch'] == '-':
                    target_names = [f"blk.{b['ffn_sub']}.ffn_down"]
                else:
                    target_names = [f"blk.{b['ffn_sub']}.shexp_down", f"blk.{b['ffn_sub']}.moe_lat_up"]
            for tname in target_names:
                expected += 1
                assert tname in tensors, f'expected Mistral 5 abliteration tensor missing in pack meta: {tname}'
                plan.append(_tensor_plan_entry(real, secs, tname, tensors[tname], dim, scale, base_off))
        assert len(plan) == expected, f'expected {expected} Mistral 5 abliteration targets, found {len(plan)}'
        return dim, q0, q1, plan

    dim, q0, q1, scales = load_edit_npz(npz_path)
    scaled = [(a * mult, b * mult) for a, b in scales]
    expected = sum(1 for a, b in scaled for x in (a, b) if abs(x) > 0.0)
    plan = []
    for name, info in sorted(meta['tensors'].items()):
        m = DS41_TARGET_RE.match(name)
        if not m:
            continue
        layer, kind = int(m.group(1)), m.group(2)
        if layer >= len(scaled):
            continue
        scale = scaled[layer][0 if kind == 'attn_output_b' else 1]
        if scale == 0.0:
            continue
        plan.append(_tensor_plan_entry(real, secs, name, info, dim, scale, base_off))
    assert len(plan) == expected, f'expected {expected} non-zero abliteration targets, found {len(plan)}'
    return dim, q0, q1, plan


def refresh_section_sha256(pack_path, secs, sec_name='gguf'):
    sec_off, sec_bytes, entry_off = secs[sec_name]
    h = hashlib.sha256()
    with open(pack_path, 'r+b') as f:
        f.seek(sec_off)
        rem = sec_bytes
        while rem > 0:
            buf = f.read(min(rem, 16 << 20))
            assert buf, 'unexpected EOF while hashing section'
            h.update(buf)
            rem -= len(buf)
        digest = h.digest()
        f.seek(entry_off + 80)
        f.write(digest)
    print(f'updated {sec_name} section sha256 -> {digest.hex()[:16]}...')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pack')
    ap.add_argument('npz')
    ap.add_argument('abliterate_bin', nargs='?', default=None)
    ap.add_argument('--scale', type=float, default=1.0, help='Multiplier on per-layer refusal removal strength (default 1.0)')
    ap.add_argument('--header-file', default=None, help='Override file containing the 64 KiB BASALTMF header (vfile head.bin)')
    ap.add_argument('--data-file', default=None, help='Override writable file containing gguf+meta sections (vfile tail.bin)')
    ap.add_argument('--data-base-offset', type=int, default=0, help='Logical pack byte offset where --data-file starts')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--update-sha', action='store_true')
    args = ap.parse_args()

    if args.scale == 0.0:
        print('abliteration skipped (--scale 0.0)')
        return

    header_path = args.header_file or args.pack
    data_path = args.data_file or args.pack
    base_off = int(args.data_base_offset)

    with open(header_path, 'rb') as f:
        hdr = f.read(HEADER_BYTES)
    _, secs = parse_basalt_header(hdr)
    moff, mbytes, _ = secs['meta']
    assert moff >= base_off, f'meta section offset {moff} precedes --data-base-offset {base_off}'
    with open(data_path, 'rb') as f:
        f.seek(moff - base_off)
        meta = json.loads(f.read(mbytes))

    dim, q0, q1, plan = build_plan_from_meta(
        args.pack, secs, meta, args.npz, scale_mult=args.scale, data_file=data_path, data_base_offset=base_off
    )
    if args.dry_run:
        total_mb = sum(x[6] for x in plan) / (1024 * 1024)
        print(f'DRY-RUN OK: dim={dim} targets={len(plan)} scale={args.scale:g} total={total_mb:.1f} MiB')
        return

    assert args.abliterate_bin and os.path.exists(args.abliterate_bin), f'missing abliterate binary: {args.abliterate_bin}'
    with tempfile.TemporaryDirectory(prefix='abliterate-basalt-') as td:
        q_bin = os.path.join(td, 'Q.bin')
        plan_txt = os.path.join(td, 'plan.txt')
        with open(q_bin, 'wb') as f:
            f.write(struct.pack('<q', dim))
            f.write(struct.pack(f'<{dim}d', *q0))
            f.write(struct.pack(f'<{dim}d', *q1))
        with open(plan_txt, 'w') as f:
            for real, name, gt, ne0, ne1, off, nb, scale in plan:
                f.write(f'{real}\t{name}\t{gt}\t{ne0}\t{ne1}\t{off}\t{nb}\t{scale:.12g}\n')
        r = subprocess.run([args.abliterate_bin, q_bin, plan_txt])
        if r.returncode != 0:
            sys.exit(r.returncode)

    if args.update_sha:
        assert not args.header_file and not args.data_file and base_off == 0, '--update-sha requires a single pack file'
        refresh_section_sha256(args.pack, secs, 'gguf')
    print(f'abliteration applied to {data_path} ({len(plan)} tensors, scale={args.scale:g})')


if __name__ == '__main__':
    main()
