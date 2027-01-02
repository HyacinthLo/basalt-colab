#!/usr/bin/env python3
"""Generate pfetch.py HTTP Range job JSONs and storage plans for Basalt DeepSeek V4.1 Flash packs.

Reads the 64 KiB BASALTMF v2/v3 header (and `meta` JSON when Q6_K streaming transcode applies)
via HTTP Range and enforces strict 100% VRAM + RAM full residency (`ram+ram` only):
  - ram+ram (e.g. STQ-1.75 with streaming Q4_K/Q5_K Engram, or UD-IQ1_M 139.1 + 103.0 GiB):
      Backbone -> /mnt/ram/model.basalt (punch-on-read) + 100% Engram -> /mnt/ram/engram.bin (mmap)
  - Fail-fast guard rejects any pack whose backbone + (transcoded) Engram exceed VRAM + RAM
    capacity — hybrid/SSD spillover onto Colab's slow virtual disk is disabled.
"""
import argparse
import ctypes
import hashlib
import json
import os
import shlex
import sys

_VM_DIR = os.path.dirname(os.path.abspath(__file__))
if _VM_DIR not in sys.path:
    sys.path.insert(0, _VM_DIR)

from _basalt_pack import (  # noqa: E402
    GIB,
    HEADER_BYTES,
    fetch_range_bytes,
    load_auth_headers,
    parse_basalt_header,
)

TRANSCODE_SPECS = {
    'q6k_to_q5k': {
        'mode': 'q6k_to_q5k',
        'src_type_id': 14,
        'src_row_bytes': 210,
        'dst_type': 'Q5_K',
        'dst_type_id': 13,
        'dst_row_bytes': 176,
    },
    'q6k_to_q4k': {
        'mode': 'q6k_to_q4k',
        'src_type_id': 14,
        'src_row_bytes': 210,
        'dst_type': 'Q4_K',
        'dst_type_id': 12,
        'dst_row_bytes': 144,
    },
}

parse_header = parse_basalt_header


def _range_get(url, start, end, hdr_file=None, timeout=60, retries=5):
    return fetch_range_bytes(
        url,
        int(start),
        int(end) - int(start) + 1,
        auth_headers=load_auth_headers(hdr_file),
        timeout=timeout,
        retries=retries,
        user_agent='basalt-jobs/1.0',
    )


def read_header(url, hdr_file=None, cache_file=None):
    if cache_file and os.path.isfile(cache_file):
        with open(cache_file, 'rb') as f:
            raw = f.read()
        if len(raw) == HEADER_BYTES:
            return parse_header(raw)
    raw = _range_get(url, 0, HEADER_BYTES - 1, hdr_file=hdr_file)
    parsed = parse_header(raw)
    if cache_file:
        parent = os.path.dirname(os.path.abspath(cache_file))
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp = f'{cache_file}.tmp.{os.getpid()}'
        with open(tmp, 'wb') as f:
            f.write(raw)
        os.replace(tmp, cache_file)
    return parsed


def read_meta(url, sections, hdr_file=None, cache_file=None):
    """Fetches and parses the small BASALTMF v2/v3 `meta` JSON section via HTTP Range (fail-fast on error)."""
    meta_sec = next((s for s in sections if s['name'] == 'meta' and s['bytes'] > 0), None)
    if meta_sec is None:
        return {}
    if cache_file and os.path.isfile(cache_file):
        with open(cache_file, 'rb') as f:
            raw = f.read()
        if len(raw) == meta_sec['bytes']:
            return json.loads(raw.decode('utf-8'))
    raw = _range_get(url, meta_sec['offset'], meta_sec['offset'] + meta_sec['bytes'] - 1, hdr_file=hdr_file)
    try:
        parsed = json.loads(raw.decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise RuntimeError(f'corrupt BASALTMF meta section JSON: {e}') from e
    if cache_file:
        parent = os.path.dirname(os.path.abspath(cache_file))
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp = f'{cache_file}.tmp.{os.getpid()}'
        with open(tmp, 'wb') as f:
            f.write(raw)
        os.replace(tmp, cache_file)
    return parsed


def summarize_sections(sections):
    bb_bytes = HEADER_BYTES
    eng_bytes = 0
    for s in sections:
        if s['bytes'] == 0:
            continue
        if s['name'] == 'engram':
            eng_bytes += s['bytes']
        else:
            bb_bytes += s['bytes']
    return bb_bytes, eng_bytes


def choose_engram_transcode(
    backbone_bytes,
    engram_bytes,
    ram_total_gib,
    vram_gib,
    meta,
    *,
    mode='auto',
    ctx=1048576,
    max_running=4,
):
    """Selects streaming Q6_K -> Q5_K / Q4_K Engram transcode to guarantee 100% RAM residency.

    On Colab G4 (96 GiB VRAM + 176.9 GiB RAM), STQ-1.75 (129.26 GiB backbone, 150.21 GiB Q6_K Engram)
    places 252/384 experts on GPU (84.4 GiB) and 132/384 in RAM (37.5 GiB + 2.2 GiB model.basalt),
    leaving ~130.1 GiB RAM free after /load with ENGRAM_CACHE_MIB=0. Transcoding Q6_K -> Q5_K
    (125.89 GiB, cos=0.9993 / 28.4 dB) fits 100% in RAM with ~4.25 GiB free post-boot at 262K x 1
    (cutting 13.2K cold prefill from 12.40s to 2.74s). DeepSeek V4.1 FP8 KV lives in VRAM
    (0.97 GiB @ 1M), so Host RAM growth scales modestly with ctx/slot checkpoint & staging buffers;
    Q4_K (103.00 GiB, ~27 GiB free RAM) serves as the automatic 100%-RAM choice at >=512K / 1M or
    multi-slot concurrency (including 1M x 4).
    """
    m = (mode or 'auto').strip().lower()
    if m in ('off', '0', 'none', 'false') or int(engram_bytes) <= 0:
        return None
    eng = (meta or {}).get('engram')
    if not isinstance(eng, dict):
        return None
    src_tid = int(eng.get('type_id') or 0)
    src_rb = int(eng.get('row_bytes') or 0)
    row_vals = int(eng.get('row_values') or 0)
    rows = int(eng.get('rows') or 0)
    if src_tid != 14 or src_rb != 210 or row_vals != 256 or rows <= 0 or rows * src_rb != int(engram_bytes):
        return None

    bb_gib = float(backbone_bytes) / GIB
    eng_gib = float(engram_bytes) / GIB
    vram_weights_gib = max(0.0, float(vram_gib) - 10.0)
    ram_needed_gib = max(0.0, bb_gib - vram_weights_gib)
    bb_fits_tmpfs = bb_gib <= (float(ram_total_gib) - 12.0)
    if not bb_fits_tmpfs:
        return None
    if m == 'auto' and (ram_needed_gib + eng_gib) <= (float(ram_total_gib) - 8.0):
        return None  # raw Q6_K already fits 100% in RAM

    extra_gib = max(0.0, (int(ctx) - 262144) / 262144.0 * 1.5) + max(0, int(max_running) - 1) * 2.0

    def _pack_choice(key):
        spec = dict(TRANSCODE_SPECS[key])
        spec['rows'] = rows
        spec['dst_bytes'] = rows * spec['dst_row_bytes']
        spec['dst_gib'] = round(spec['dst_bytes'] / GIB, 2)
        return spec

    q5 = _pack_choice('q6k_to_q5k')
    q4 = _pack_choice('q6k_to_q4k')
    if m in ('q5k', 'q6k_to_q5k'):
        if (ram_needed_gib + q5['dst_bytes'] / GIB) <= (float(ram_total_gib) - 4.0):
            return q5
        raise RuntimeError(f"forced Q5_K Engram ({q5['dst_gib']} GiB) exceeds VM RAM ({ram_total_gib:.1f} GiB)")
    if m in ('q4k', 'q6k_to_q4k'):
        if (ram_needed_gib + q4['dst_bytes'] / GIB) <= (float(ram_total_gib) - 4.0):
            return q4
        raise RuntimeError(f"forced Q4_K Engram ({q4['dst_gib']} GiB) exceeds VM RAM ({ram_total_gib:.1f} GiB)")
    if m == 'auto':
        if (ram_needed_gib + q5['dst_bytes'] / GIB + extra_gib) <= (float(ram_total_gib) - 6.5):
            return q5
        if (ram_needed_gib + q4['dst_bytes'] / GIB) <= (float(ram_total_gib) - 8.0):
            return q4
        return None
    raise RuntimeError(f'unsupported BASALT_ENGRAM_TRANSCODE mode: {mode!r} (expected auto|q5k|q4k|off)')


def plan_storage(
    backbone_bytes,
    engram_bytes,
    ram_total_gib,
    disk_free_gib=0.0,
    vram_gib=96.0,
    explicit_budget_gib=0,
    ssd_dir='/content',
    ram_engram_reserve_gib=8.0,
):
    """Computes strict 100% VRAM+RAM full-residency plan (`ram+ram` only; fails fast if pack spills to disk)."""
    del disk_free_gib, ssd_dir  # Weights & Engram never spill to Colab's slow virtual disk
    bb_gib = backbone_bytes / GIB
    eng_gib = engram_bytes / GIB
    # Conservative usable VRAM for weights after drafter (2.4 GiB), KV, workspace, and reserve.
    vram_weights_gib = max(0.0, float(vram_gib) - 10.0)
    ram_needed_gib = max(0.0, bb_gib - vram_weights_gib)
    max_ram_experts_gib = max(0.0, float(ram_total_gib) - 22.0)

    if ram_needed_gib > max_ram_experts_gib:
        max_bb = vram_weights_gib + max_ram_experts_gib
        raise RuntimeError(
            f'pack backbone ({bb_gib:.1f} GiB) exceeds VRAM+RAM full-residency capacity on this VM '
            f'(VRAM {vram_gib:.0f} GiB + RAM {ram_total_gib:.0f} GiB -> max ~{max_bb:.0f} GiB backbone; '
            f'disk spillover is disabled)'
        )

    max_tmpfs_bb_gib = float(ram_total_gib) - 12.0
    if bb_gib > max_tmpfs_bb_gib:
        raise RuntimeError(
            f'pack backbone ({bb_gib:.1f} GiB) exceeds /mnt/ram tmpfs staging limit '
            f'({max_tmpfs_bb_gib:.1f} GiB usable of {ram_total_gib:.1f} GiB RAM); '
            f'only 100% VRAM+RAM full residency (ram+ram) is supported (disk spillover is disabled)'
        )

    usable_ram_gib = float(ram_total_gib) - float(ram_engram_reserve_gib)
    if (ram_needed_gib + eng_gib) > usable_ram_gib:
        raise RuntimeError(
            f'pack RAM footprint ({ram_needed_gib:.1f} GiB RAM experts + {eng_gib:.1f} GiB Engram = '
            f'{ram_needed_gib + eng_gib:.1f} GiB) exceeds VM RAM capacity ({usable_ram_gib:.1f} GiB usable of '
            f'{ram_total_gib:.1f} GiB RAM); hybrid/SSD spillover is disabled (only 100% VRAM+RAM full residency '
            f'is supported — use stq-1.75 with streaming Q4_K/Q5_K Engram or ud-iq1_m)'
        )

    auto_budget = max(55, min(160, int(ram_needed_gib + 4)))
    ram_budget = int(explicit_budget_gib) if int(explicit_budget_gib) > 0 else int(auto_budget)

    return {
        'stage_mode': 'ram+ram',
        'model_path': '/mnt/ram/model.basalt',
        'engram_path': '/mnt/ram/engram.bin' if engram_bytes > 0 else '',
        'punch_file': '/mnt/ram/model.basalt',
        'ram_budget': ram_budget,
        'backbone_gib': round(bb_gib, 2),
        'engram_gib': round(eng_gib, 2),
        'ram_needed_gib': round(ram_needed_gib, 2),
    }


def build_jobs(
    url,
    file_bytes,
    sections,
    backbone_dest,
    engram_dest,
    engram_transcode=None,
):
    backbone_jobs = [{
        'url': url,
        'dest': backbone_dest,
        'dest_size': file_bytes,
        'src_off': 0,
        'dest_off': 0,
        'size': HEADER_BYTES,
    }]
    eng_sec = None
    for s in sections:
        if s['bytes'] == 0:
            continue
        if s['name'] == 'engram':
            if eng_sec is not None:
                raise ValueError('multiple engram sections found')
            eng_sec = s
        else:
            backbone_jobs.append({
                'url': url,
                'dest': backbone_dest,
                'dest_size': file_bytes,
                'src_off': s['offset'],
                'dest_off': s['offset'],
                'size': s['bytes'],
            })
    if eng_sec is None:
        return backbone_jobs, []

    eng_total = eng_sec['bytes']
    if engram_transcode:
        srb = int(engram_transcode['src_row_bytes'])
        drb = int(engram_transcode['dst_row_bytes'])
        if eng_total % srb != 0:
            raise ValueError(f'engram size {eng_total} not divisible by src_row_bytes {srb}')
        dst_total = (eng_total // srb) * drb
        engram_jobs = [{
            'url': url,
            'dest': engram_dest,
            'dest_size': dst_total,
            'src_off': eng_sec['offset'],
            'dest_off': 0,
            'size': eng_total,
            'transcode': {
                'bin': str(engram_transcode['bin']),
                'mode': str(engram_transcode['mode']),
                'src_row_bytes': srb,
                'dst_row_bytes': drb,
            },
        }]
        return backbone_jobs, engram_jobs

    engram_jobs = [{
        'url': url,
        'dest': engram_dest,
        'dest_size': eng_total,
        'src_off': eng_sec['offset'],
        'dest_off': 0,
        'size': eng_total,
    }]
    return backbone_jobs, engram_jobs


def patch_meta_engram(pack_path, target_type, target_type_id, target_row_bytes):
    """Updates meta.engram format fields in-place (space-padded to exact section length + header SHA-256 refresh)."""
    with open(pack_path, 'r+b') as f:
        hdr = f.read(HEADER_BYTES)
        _, sections = parse_header(hdr)
        meta_idx = next((i for i, s in enumerate(sections) if s['name'] == 'meta' and s['bytes'] > 0), None)
        eng_sec = next((s for s in sections if s['name'] == 'engram' and s['bytes'] > 0), None)
        if meta_idx is None or eng_sec is None:
            raise ValueError('pack is missing meta or engram section')
        meta_sec = sections[meta_idx]
        f.seek(meta_sec['offset'])
        raw_meta = f.read(meta_sec['bytes'])
        meta = json.loads(raw_meta.decode('utf-8'))
        eng = meta.get('engram')
        if not isinstance(eng, dict):
            raise ValueError('meta has no engram object')
        rows = int(eng.get('rows') or 0)
        row_values = int(eng.get('row_values') or 0)
        if rows <= 0 or row_values != 256:
            raise ValueError(f'unexpected engram geometry: rows={rows} row_values={row_values}')
        rb = int(target_row_bytes)
        new_bytes = rows * rb
        if new_bytes > eng_sec['bytes']:
            raise ValueError(
                f'transcoded engram bytes ({new_bytes}) exceed pack engram section ({eng_sec["bytes"]})'
            )
        eng['type'] = str(target_type)
        eng['type_id'] = int(target_type_id)
        eng['row_bytes'] = rb
        if 'bytes' in eng:
            eng['bytes'] = new_bytes
        encoded = json.dumps(meta, separators=(',', ':')).encode('utf-8')
        if len(encoded) > meta_sec['bytes']:
            raise ValueError(
                f'patched meta JSON ({len(encoded)} B) exceeds meta section ({meta_sec["bytes"]} B)'
            )
        padded = encoded + b' ' * (meta_sec['bytes'] - len(encoded))
        digest = hashlib.sha256(padded).digest()
        f.seek(meta_sec['offset'])
        f.write(padded)
        entry_off = 64 + meta_idx * 128
        f.seek(entry_off + 80)
        f.write(digest)
        f.flush()
    return rows, new_bytes


def _fallocate_punch(fd, offset, length):
    libc = ctypes.CDLL('libc.so.6', use_errno=True)
    libc.fallocate.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64]
    libc.fallocate.restype = ctypes.c_int
    FALLOC_FL_KEEP_SIZE = 0x01
    FALLOC_FL_PUNCH_HOLE = 0x02
    rc = libc.fallocate(fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, offset, length)
    return rc, ctypes.get_errno()


def punch_sections(pack_path, names):
    """Inward-4K-aligned FALLOC_FL_PUNCH_HOLE on named BASALTMF sections (e.g. dspark/gguf, dense)."""
    with open(pack_path, 'r+b') as f:
        _, sections = parse_header(f.read(HEADER_BYTES))
        fd = f.fileno()
        punched = 0
        for s in sections:
            if s['name'] not in names or s['bytes'] == 0:
                continue
            pa = (s['offset'] + 4095) & ~4095
            pb = (s['offset'] + s['bytes']) & ~4095
            if pb > pa:
                rc, _ = _fallocate_punch(fd, pa, pb - pa)
                if rc == 0:
                    punched += pb - pa
    return punched


def _write_json(path, data):
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quant', default='stq-1.75')
    ap.add_argument('--url', default=None)
    ap.add_argument('--backbone-dest', default='/mnt/ram/model.basalt')
    ap.add_argument('--engram-dest', default='/mnt/ram/engram.bin')
    ap.add_argument('--backbone-jobs', default=None)
    ap.add_argument('--engram-jobs', default=None)
    ap.add_argument('--engram-size-out', default=None, help='Optional path to write exact Engram byte size')
    ap.add_argument('--punch-sections', nargs='+', default=None,
                    help='Punch named sections (e.g. dspark/gguf dense) in --backbone-dest after /load')
    ap.add_argument('--plan', action='store_true',
                    help='Read remote 64 KiB header and emit shell exports for strict VRAM+RAM full residency')
    ap.add_argument('--ram-total-gib', type=float, default=176.0)
    ap.add_argument('--vram-gib', type=float, default=96.0)
    ap.add_argument('--ram-budget', type=int, default=0)
    ap.add_argument('--ctx', type=int, default=1048576)
    ap.add_argument('--max-running', type=int, default=4)
    ap.add_argument('--engram-transcode', default='auto',
                    help='Streaming Q6_K -> Q5_K/Q4_K full-RAM Engram transcode policy (auto|q5k|q4k|off)')
    ap.add_argument('--engram-transcode-mode', default='',
                    help='Explicit transcode mode (q6k_to_q5k|q6k_to_q4k) when generating job JSONs')
    ap.add_argument('--engram-transcode-bin', default='/content/basalt/engram_transcode',
                    help='Path to compiled engram_transcode binary on the VM')
    ap.add_argument('--patch-engram-meta', default=None,
                    help='In-place update meta.engram format fields + header SHA-256 on the given .basalt path')
    ap.add_argument('--engram-dst-type', default='')
    ap.add_argument('--engram-dst-type-id', type=int, default=0)
    ap.add_argument('--engram-dst-row-bytes', type=int, default=0)
    ap.add_argument('--header-cache', default=None, help='Optional local path to cache the 64 KiB BASALTMF header')
    ap.add_argument('--meta-cache', default=None, help='Optional local path to cache the BASALTMF meta JSON section')
    args = ap.parse_args()

    if args.punch_sections:
        freed = punch_sections(args.backbone_dest, set(args.punch_sections))
        print(f'punched {args.punch_sections} in {args.backbone_dest}: freed {freed / GIB:.2f} GiB')
        return

    if args.patch_engram_meta:
        if not (args.engram_dst_type and args.engram_dst_type_id > 0 and args.engram_dst_row_bytes > 0):
            sys.exit('--engram-dst-type, --engram-dst-type-id, and --engram-dst-row-bytes are required with --patch-engram-meta')
        rows, new_bytes = patch_meta_engram(
            args.patch_engram_meta,
            args.engram_dst_type,
            args.engram_dst_type_id,
            args.engram_dst_row_bytes,
        )
        print(
            f'patched meta.engram in {args.patch_engram_meta}: '
            f'type={args.engram_dst_type} (id={args.engram_dst_type_id}, row_bytes={args.engram_dst_row_bytes}, '
            f'rows={rows}, bytes={new_bytes / GIB:.2f} GiB)'
        )
        return

    url = args.url
    if not url:
        sys.exit(f'--url is required (got quant={args.quant!r})')

    hf_hdr = os.environ.get('HF_HDR')
    file_bytes, sections = read_header(url, hf_hdr, cache_file=args.header_cache)

    if args.plan:
        bb_bytes, eng_bytes = summarize_sections(sections)
        tc = None
        try:
            tc_pol = (args.engram_transcode or 'auto').strip().lower()
            bb_gib = bb_bytes / GIB
            eng_gib = eng_bytes / GIB
            ram_need = max(0.0, bb_gib - max(0.0, float(args.vram_gib) - 10.0))
            need_meta = (
                eng_bytes > 0
                and tc_pol not in ('off', '0', 'none', 'false')
                and (tc_pol != 'auto' or (ram_need + eng_gib) > (float(args.ram_total_gib) - 8.0))
            )
            if need_meta:
                meta = read_meta(url, sections, hf_hdr, cache_file=args.meta_cache)
                tc = choose_engram_transcode(
                    bb_bytes,
                    eng_bytes,
                    ram_total_gib=args.ram_total_gib,
                    vram_gib=args.vram_gib,
                    meta=meta,
                    mode=tc_pol,
                    ctx=args.ctx,
                    max_running=args.max_running,
                )
            eff_eng_bytes = tc['dst_bytes'] if tc else eng_bytes
            ram_res = 4.0 if tc else 8.0
            plan = plan_storage(
                bb_bytes,
                eff_eng_bytes,
                ram_total_gib=args.ram_total_gib,
                vram_gib=args.vram_gib,
                explicit_budget_gib=args.ram_budget,
                ram_engram_reserve_gib=ram_res,
            )
        except RuntimeError as e:
            sys.stderr.write(f'PLAN ERROR: {e}\n')
            sys.exit(2)
        for k, v in (
            ('STAGE_MODE', plan['stage_mode']),
            ('MODEL_PATH', plan['model_path']),
            ('ENGRAM_PATH', plan['engram_path']),
            ('BASALT_PUNCH_FILE', plan['punch_file']),
            ('RAM_BUDGET', str(plan['ram_budget'])),
            ('BACKBONE_GIB', str(plan['backbone_gib'])),
            ('ENGRAM_GIB', str(round(eng_bytes / GIB, 2))),
            ('RAM_NEEDED_GIB', str(plan['ram_needed_gib'])),
            ('MODEL_FILE_BYTES', str(file_bytes)),
            ('MODEL_URL', url),
            ('ENGRAM_TRANSCODE_MODE', tc['mode'] if tc else ''),
            ('ENGRAM_DST_TYPE', tc['dst_type'] if tc else ''),
            ('ENGRAM_DST_TYPE_ID', str(tc['dst_type_id']) if tc else ''),
            ('ENGRAM_DST_ROW_BYTES', str(tc['dst_row_bytes']) if tc else ''),
            ('ENGRAM_DST_GIB', str(tc['dst_gib']) if tc else ''),
        ):
            print(f'export {k}={shlex.quote(v)}')
        return

    if not (args.backbone_jobs and args.engram_jobs):
        sys.exit('--backbone-jobs and --engram-jobs are required')
    tc_cfg = None
    if args.engram_transcode_mode:
        spec = TRANSCODE_SPECS.get(args.engram_transcode_mode.strip().lower())
        if not spec:
            sys.exit(f'unknown --engram-transcode-mode {args.engram_transcode_mode!r}')
        tc_cfg = dict(spec, bin=args.engram_transcode_bin)

    bb_jobs, eng_jobs = build_jobs(
        url,
        file_bytes,
        sections,
        args.backbone_dest,
        args.engram_dest,
        engram_transcode=tc_cfg,
    )

    eng_sec = next((s for s in sections if s['name'] == 'engram' and s['bytes'] > 0), None)
    eng_total = eng_sec['bytes'] if eng_sec is not None else 0

    _write_json(args.backbone_jobs, bb_jobs)
    _write_json(args.engram_jobs, eng_jobs)
    if args.engram_size_out:
        eng_out = eng_total if not eng_jobs else eng_jobs[0].get('dest_size', eng_jobs[0]['size'])
        with open(args.engram_size_out, 'w', encoding='utf-8') as f:
            f.write(str(eng_out) + '\n')

    bb_gb = sum(j['size'] for j in bb_jobs) / 1e9
    eng_gb = sum(j['size'] for j in eng_jobs) / 1e9
    tc_desc = f" [{tc_cfg['mode']} -> {eng_jobs[0]['dest_size'] / 1e9:.2f} GB]" if (tc_cfg and eng_jobs) else ''
    print(f'basalt_jobs ({args.quant}): logical={file_bytes/1e9:.2f} GB | '
          f'backbone={bb_gb:.2f} GB ({len(bb_jobs)} ranges -> {args.backbone_dest}) | '
          f'engram={eng_gb:.2f} GB{tc_desc} (-> {args.engram_dest})')


if __name__ == '__main__':
    main()
