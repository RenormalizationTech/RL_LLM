"""SOURCE ONLY pending frozen-new3/fresh-core58 approval. Stdlib metadata binder.

Never imports resolver/core/dependencies, invokes a subprocess, opens SQL or mints
runtime/proof authority. A future external approval must pin this source and exact
request. No execution is authorized merely by the presence of this file.
"""
from __future__ import annotations

import argparse
import email.parser
import hashlib
import json
import os
import re
import stat
import sys
import time
from pathlib import Path

ROOT = Path('/home/angkunwu/Documents/RL_LLM')
PROPOSAL = 'results/reviews/t9_cpu_t1b_exact_packet_proposal_v1.json'
PROPOSAL_SHA = '396484ac42482dbd576df934e741604d75f5afa3ca1b4611bcbc1906df5c0aaf'
CORRECTION = 'results/reviews/t9_cpu_t1b_exact_packet_correction_v2.json'
CORRECTION_SHA = 'cdaa3f0c09e6c7cf7a43199a0ff29189a691378c5b6ed5c379512f65fba9f575'
DEPENDENCIES = {
    'annotated-types': '0.8.0', 'mpmath': '1.3.0', 'numpy': '2.5.5',
    'pydantic': '2.14.3', 'pydantic-core': '2.50.4', 'sympy': '1.14.0',
    'typing-extensions': '4.16.0', 'typing-inspection': '0.4.5',
}
NEW3 = (
    'tools/t9_cpu_recovery/controller_contracts_2048.py',
    'tools/t9_cpu_recovery/g4_readonly_proof_2048.py',
    'tools/t9_cpu_recovery/transaction_resolver_2048.py',
)
LIMITS = {
    'wall_ns': 60_000_000_000, 'named_raw_bytes': 67_108_864,
    'one_raw_bytes': 67_108_864, 'input_json_bytes': 1_048_576,
    'auxiliary_metadata_bytes_each': 1_048_576, 'output_bytes': 83_886_080,
    'output_entries': 128, 'output_depth': 2, 'named_artifacts': 87,
}
HASH = re.compile(r'[0-9a-f]{64}\Z')


class BindingError(ValueError):
    """Fixed bounded diagnostic codes, no imported product exception objects."""


def need(ok, code):
    if not ok:
        raise BindingError(code)


def sha(raw):
    need(type(raw) is bytes, 'immutable_raw')
    return hashlib.sha256(raw).hexdigest()


def ref(raw):
    return {'bytes': len(raw), 'sha256': sha(raw)}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False).encode('utf-8')


def exact_keys(value, names):
    need(type(value) is dict and all(type(k) is str for k in value), 'record_type')
    need(set(value) == set(names), 'record_fields')


def check_ref(value):
    exact_keys(value, ('bytes', 'sha256'))
    need(type(value['bytes']) is int and 0 < value['bytes'] <= LIMITS['one_raw_bytes'],
         'ref_bytes')
    need(type(value['sha256']) is str and HASH.fullmatch(value['sha256']) is not None,
         'ref_hash')


def decode(raw, *, require_canonical=True):
    need(type(raw) is bytes and 0 < len(raw) <= LIMITS['input_json_bytes'], 'json_bytes')
    text = raw.decode('utf-8', 'strict')
    depth = containers = 0
    quoted = escaped = False
    for char in text:
        if quoted:
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char in '[{':
            depth += 1
            containers += 1
            need(depth <= 16 and containers <= 100000, 'json_structure_limit')
        elif char in ']}':
            depth -= 1
            need(depth >= 0, 'json_structure')

    def pairs(items):
        obj = {}
        for key, value in items:
            need(key not in obj, 'duplicate_key')
            obj[key] = value
        return obj

    def integer(token):
        need(len(token.lstrip('-')) <= 78, 'json_integer_limit')
        return int(token)

    def no_number(_):
        raise BindingError('json_noninteger_number')

    value = json.loads(text, object_pairs_hook=pairs, parse_int=integer,
                       parse_float=no_number, parse_constant=no_number)
    if require_canonical:
        need(canonical(value) == raw, 'canonical_json_required')
    return value


def relative(name):
    need(type(name) is str and name and '\0' not in name and '\\' not in name,
         'relative_path_type')
    p = Path(name)
    need(not p.is_absolute() and p.as_posix() == name
         and all(x not in ('', '.', '..') for x in name.split('/')), 'relative_path')
    return p


def physical_file(path, maximum, deadline):
    """Read a real regular endpoint via nofollow directory walk; never execute it."""
    need(time.monotonic_ns() < deadline, 'capture_deadline')
    need(type(path) is type(ROOT) and path.is_absolute(), 'absolute_path')
    parts = path.parts
    need(all(x not in ('', '.', '..') for x in parts[1:]), 'absolute_components')
    parent = os.open('/', os.O_RDONLY | os.O_DIRECTORY)
    fd = None
    try:
        for part in parts[1:-1]:
            nxt = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            os.close(parent)
            parent = nxt
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        before = os.fstat(fd)
        need(stat.S_ISREG(before.st_mode) and before.st_nlink == 1, 'regular_single_link')
        need(0 < before.st_size <= maximum, 'raw_byte_bound')
        pieces = []
        count = 0
        while True:
            need(time.monotonic_ns() < deadline, 'capture_deadline')
            piece = os.read(fd, min(65536, maximum + 1 - count))
            if not piece:
                break
            count += len(piece)
            need(count <= maximum, 'raw_byte_bound')
            pieces.append(piece)
        after = os.fstat(fd)
        fields = ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns', 'st_nlink')
        need(tuple(getattr(before, k) for k in fields) ==
             tuple(getattr(after, k) for k in fields), 'raw_identity_changed')
        need(count == after.st_size, 'raw_size_changed')
        return b''.join(pieces), {
            'device': after.st_dev, 'inode': after.st_ino, 'bytes': count,
            'mtime_ns': after.st_mtime_ns, 'ctime_ns': after.st_ctime_ns,
            'nlink': after.st_nlink,
        }
    finally:
        if fd is not None:
            os.close(fd)
        os.close(parent)


def project_file(spec, deadline, maximum=1_048_576):
    exact_keys(spec, ('path', 'raw_ref'))
    check_ref(spec['raw_ref'])
    raw, identity = physical_file(ROOT / relative(spec['path']), maximum, deadline)
    need(ref(raw) == spec['raw_ref'], 'external_input_identity')
    return raw, identity


def normal_name(name):
    return re.sub(r'[-_.]+', '-', name).lower()


def bind(request_raw, approval_raw, deadline):
    """Invoked only by the future approved main path; no resolver imports."""
    request = decode(request_raw)
    approval = decode(approval_raw)
    exact_keys(request, ('schema_version', 'protocol', 'environment_project_path',
                         'python_executable_path', 'python_executable_ref',
                         'tool_source_sha256', 'dependency_locations', 'output_project_path'))
    exact_keys(approval, ('schema_version', 'status', 'binder_source_ref', 'request_ref',
                          'frozen_source_ref', 'fresh_environment_preparation_ref',
                          'new3_frozen', 'fresh_core58_environment_approved', 'limits'))
    need(type(request['schema_version']) is int and request['schema_version'] == 1,
         'request_version')
    need(request['protocol'] == 't9cpu-t1b-stageb-runtime-request-v1', 'request_protocol')
    need(type(approval['schema_version']) is int and approval['schema_version'] == 1,
         'approval_version')
    need(approval['status'] == 'authorized_T1b_StageB_runtime_metadata_capture_v1'
         and approval['new3_frozen'] is True
         and approval['fresh_core58_environment_approved'] is True, 'external_approval_required')
    need(canonical(approval['limits']) == canonical(LIMITS), 'fixed_capture_limits')
    check_ref(approval['request_ref'])
    need(ref(request_raw) == approval['request_ref'], 'approved_request_identity')
    # This observed own-source digest must match EXTERNALLY supplied reviewed pin.
    # It is never an authority selected by the binder itself or included as a tool pin.
    own_raw, _ = physical_file(Path(__file__).absolute(), 1_048_576, deadline)
    check_ref(approval['binder_source_ref'])
    need(ref(own_raw) == approval['binder_source_ref'], 'external_binder_source_pin')
    source_evidence, _ = project_file(approval['frozen_source_ref'], deadline)
    env_evidence, _ = project_file(approval['fresh_environment_preparation_ref'], deadline)
    # Evidence schemas are owned by PM; these are pinned opaque approval claims,
    # not guessed formats and not self-issued statements of qualification.
    need(source_evidence and env_evidence, 'external_evidence_required')
    need(sys.flags.isolated == 1 and sys.dont_write_bytecode and sys.flags.optimize == 0,
         'isolated_no_bytecode_nonoptimized_required')
    need(sys.implementation.name == 'cpython' and sys.version_info[:3] == (3, 13, 3),
         'fixed_python_implementation')
    env_rel = relative(request['environment_project_path'])
    need(len(env_rel.parts) == 1 and re.fullmatch(r'\.venv-t9-t1b-core(?:-v[1-9][0-9]*)?',
                                               env_rel.name), 'approved_fresh_env_namespace')
    env_root = ROOT / env_rel
    need(Path(sys.prefix).absolute() == env_root, 'selected_fresh_environment')
    need(not any(k.split('.')[0] in ('cmt_rl', 'cmt_verifier', 'torch', 'numpy',
                                     'transformers', 'trl', 'peft', 'datasets')
                 for k in sys.modules), 'no_product_native_imports')
    output_rel = relative(request['output_project_path'])
    need(output_rel.parent == Path('artifacts/t9-cpu-recovery')
         and re.fullmatch(r't1b-stage-b-runtime-v[1-9][0-9]*', output_rel.name),
         'fresh_output_namespace')
    proposal_raw, _ = physical_file(ROOT / PROPOSAL, 1_048_576, deadline)
    correction_raw, _ = physical_file(ROOT / CORRECTION, 1_048_576, deadline)
    need(sha(proposal_raw) == PROPOSAL_SHA and sha(correction_raw) == CORRECTION_SHA,
         'normative_source_pin')
    # Already identity-pinned historical documents are not canonical wire packets.
    proposal = decode(proposal_raw, require_canonical=False)
    correction = decode(correction_raw, require_canonical=False)
    policy = proposal['runtime_binding']
    pins = request['tool_source_sha256']
    need(type(pins) is dict and list(pins) == sorted(policy['tool_pin_keyset'])
         and len(pins) == 17, 'external_exact17_source_pins')
    need(all(type(v) is str and HASH.fullmatch(v) is not None for v in pins.values()),
         'source_hash_type')
    need(set(NEW3) <= set(pins), 'new3_frozen_pins_required')
    need(all(pins[k] == v for k, v in policy['old_tool_pins'].items()), 'old14_preserved')
    named = {}
    locations = {}
    observations = {}
    auxiliary = {}
    named_total = 0

    def add(name, path, expected=None):
        nonlocal named_total
        need(name not in named and len(named) < 87, 'exact_named_inventory')
        raw, identity = physical_file(path, LIMITS['one_raw_bytes'], deadline)
        named_total += len(raw)
        need(named_total <= LIMITS['named_raw_bytes'], 'named_aggregate_limit')
        if expected is not None:
            need(ref(raw) == expected, 'expected_artifact_identity')
        named[name] = raw
        locations[name] = path
        observations[name] = dict(absolute_path=str(path), raw_ref=ref(raw), identity=identity)
        return raw

    # Resolving a conventional venv executable symlink is explicit runtime enrollment;
    # artifact/store paths elsewhere never gain permission to follow symlinks.
    executable = Path(request['python_executable_path'])
    need(executable.is_absolute() and executable == executable.resolve(strict=True)
         and executable == Path(sys.executable).resolve(strict=True), 'actual_interpreter_target')
    check_ref(request['python_executable_ref'])
    add('python.executable', executable, request['python_executable_ref'])
    for role, key in (('core.distribution', 'core_distribution'),
                      ('core.handoff', 'core_handoff'), ('core.lock', 'core_lock')):
        expected = policy[key]
        raw = add(role, ROOT / relative(expected['path']))
        need(sha(raw) == expected['sha256'], 'core_fixed_artifact_pin')
    # Handoff raw identity checked before decoding; exact accepted58 core, not68.
    handoff = decode(named['core.handoff'], require_canonical=False)
    core_pins = handoff['all_packaged_source_sha256']
    need(type(core_pins) is dict and len(core_pins) == 58
         and all(type(k) is str and type(v) is str and HASH.fullmatch(v)
                 for k, v in core_pins.items()), 'accepted_exact58_core')
    site = env_root / 'lib/python3.13/site-packages'
    for name, expected in sorted(core_pins.items()):
        rel = relative(name)
        need(rel.parts[0] == 'src', 'core_source_path')
        raw = add('core.source/' + name, site / Path(*rel.parts[1:]))
        need(sha(raw) == expected, 'installed_core58_pin')
        workspace, _ = physical_file(ROOT / rel, LIMITS['one_raw_bytes'], deadline)
        need(sha(workspace) == expected, 'workspace_core58_pin')
    for name, expected in sorted(pins.items()):
        raw = add('tool.source/' + name, ROOT / relative(name))
        need(sha(raw) == expected, 'actual_external17_source_pin')
    dep_locations = request['dependency_locations']
    need(type(dep_locations) is list and len(dep_locations) == 8, 'dependency_locations')
    need([d.get('distribution') for d in dep_locations if type(d) is dict]
         == sorted(DEPENDENCIES), 'dependency_order_names')
    deps = []
    for entry in dep_locations:
        exact_keys(entry, ('distribution', 'version', 'dist_info_basename'))
        name, version, basename = (entry[k] for k in
                                   ('distribution', 'version', 'dist_info_basename'))
        need(version == DEPENDENCIES[name], 'core_lock_dependency_version')
        need(type(basename) is str
             and re.fullmatch(r'[A-Za-z0-9_.-]+\.dist-info', basename), 'flat_dist_info')
        directory = site / basename
        metadata_raw, metadata_identity = physical_file(
            directory / 'METADATA', LIMITS['auxiliary_metadata_bytes_each'], deadline)
        # Own and hash metadata BEFORE parsing its headers. Auxiliary provenance is
        # reported separately; it is not a 88th runtime carrier role.
        auxiliary[name] = dict(raw=metadata_raw, raw_ref=ref(metadata_raw),
                               identity=metadata_identity, path=str(directory / 'METADATA'))
        metadata = email.parser.BytesParser().parsebytes(metadata_raw, headersonly=True)
        need(len(metadata.get_all('Name', [])) == 1
             and len(metadata.get_all('Version', [])) == 1, 'single_dependency_metadata_headers')
        need(normal_name(metadata['Name']) == name and metadata['Version'] == version,
             'observed_dependency_identity')
        record_raw = add('dependency.record/' + name, directory / 'RECORD')
        deps.append(dict(distribution=name, version=version, record_ref=ref(record_raw)))
    expected_names = set(correction['PM3_carriers']['RuntimeInputCarrier']
                         ['required_name_set']['fixed'])
    expected_names |= {'core.source/' + k for k in core_pins}
    expected_names |= {'tool.source/' + k for k in pins}
    expected_names |= {'dependency.record/' + k for k in DEPENDENCIES}
    need(len(named) == len(expected_names) == 87 and set(named) == expected_names,
         'exact87_artifacts')
    # Re-read exact physical sources before producing metadata; no import/resolve
    # invocation is used to decide expected output or to attest executed code.
    for name, path in locations.items():
        again, identity = physical_file(path, LIMITS['one_raw_bytes'], deadline)
        need(again == named[name] and identity == observations[name]['identity'],
             'artifact_changed_during_capture')
    for name, item in auxiliary.items():
        again, identity = physical_file(Path(item['path']), 1_048_576, deadline)
        need(again == item['raw'] and identity == item['identity'], 'metadata_changed')
    runtime = dict(
        schema_version=1, protocol='t9cpu-t1b-runtime-context2048-v1',
        python_claim=dict(implementation='cpython', version='3.13.3',
                          executable_ref=ref(named['python.executable'])),
        core_distribution_ref=ref(named['core.distribution']),
        core_handoff_ref=ref(named['core.handoff']), core_lock_ref=ref(named['core.lock']),
        core_source_pins=[[k, v] for k, v in sorted(core_pins.items())],
        tool_source_pins=[[k, v] for k, v in sorted(pins.items())], dependency_pins=deps,
    )
    runtime_raw = canonical(runtime)
    need(len(runtime_raw) <= 1_048_576, 'runtime_wire_limit')
    domain = correction['PM2_domains']['runtime']
    need(bytes.fromhex(domain['prefix_plus_separator_hex']) ==
         domain['ascii_prefix'].encode('ascii') + b'\0', 'exact_runtime_domain')
    runtime_sha = sha(bytes.fromhex(domain['prefix_plus_separator_hex']) + runtime_raw)
    payloads = {}
    for raw in list(named.values()) + [a['raw'] for a in auxiliary.values()]:
        digest = sha(raw)
        need(digest not in payloads or payloads[digest] == raw, 'raw_collision')
        payloads[digest] = raw
    descriptor = dict(
        schema_version=1, protocol='t9cpu-t1b-stageb-owned-runtime-carrier-refs-v1',
        classification='byte_carrier_recipe_NOT_live_runtime_or_proof_authority',
        runtime_wire_ref=ref(runtime_raw),
        artifacts=[dict(name=name, raw_ref=ref(raw), raw_path='raw/' + sha(raw) + '.bin')
                   for name, raw in sorted(named.items())],
    )
    observations_record = dict(
        schema_version=1, protocol='t9cpu-t1b-stageb-metadata-observations-v1',
        request_ref=ref(request_raw), approval_ref=ref(approval_raw),
        source_freeze_ref=approval['frozen_source_ref'],
        environment_preparation_ref=approval['fresh_environment_preparation_ref'],
        named_artifacts=observations,
        auxiliary_metadata={k: {a: v for a, v in d.items() if a != 'raw'}
                            for k, d in sorted(auxiliary.items())},
        claims={
            'actual_observed_metadata_capture': True, 'product_modules_imported': False,
            'loaded_runtime_code_attested': False, 'dependency_payloads_verified_by_RECORD': False,
            'custody_enrolled': False, 'G4_ready': False, 'restore_authorized': False,
            'training_authorized': False,
        },
    )
    result_files = {'raw/' + h + '.bin': raw for h, raw in sorted(payloads.items())}
    result_files.update({'runtime-wire.json': runtime_raw,
                         'runtime-carrier-refs.json': canonical(descriptor),
                         'metadata-observations.json': canonical(observations_record)})
    manifest = dict(
        schema_version=1, protocol='t9cpu-t1b-stageb-runtime-metadata-manifest-v1',
        status='metadata_bound_NOT_runtime_proof_custody_or_training_authority',
        artifact_count=87, runtime_context_sha256=runtime_sha,
        file_refs={k: ref(v) for k, v in sorted(result_files.items())},
        external_request_ref=ref(request_raw), external_approval_ref=ref(approval_raw),
        named_aggregate_bytes=named_total,
        semantic_limits='RECORD is metadata, not execution/payload attestation; source bytes '
                        'and sys.prefix do not defend against hostile same-account mutation.',
    )
    manifest_raw = canonical(manifest)
    result_files['manifest.json'] = manifest_raw
    result_files['COMPLETE'] = canonical(dict(
        protocol='t9cpu-t1b-stageb-runtime-metadata-complete-v1', manifest_ref=ref(manifest_raw)))
    need(len(result_files) + 1 <= LIMITS['output_entries'], 'output_entry_limit')
    need(sum(map(len, result_files.values())) <= LIMITS['output_bytes'], 'output_total_limit')
    return output_rel, result_files, runtime_sha


def publish(output_rel, files, deadline):
    """Fresh exclusive local metadata output only; failure prefix retained."""
    # Walk existing parents without following symlinks before exclusive mkdir.
    parent = os.open('/', os.O_RDONLY | os.O_DIRECTORY)
    target = ROOT / output_rel
    try:
        for part in target.parts[1:-1]:
            nxt = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            os.close(parent)
            parent = nxt
        need(time.monotonic_ns() < deadline, 'capture_deadline')
        os.mkdir(target.name, 0o700, dir_fd=parent)
        owned = os.open(target.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
        original = os.fstat(owned)
        raw_fd = None
        try:
            os.mkdir('raw', 0o700, dir_fd=owned)
            raw_fd = os.open('raw', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=owned)
            order = [name for name in sorted(files) if name not in ('manifest.json', 'COMPLETE')]
            order += ['manifest.json', 'COMPLETE']
            for name in order:
                need(time.monotonic_ns() < deadline, 'capture_deadline')
                destination, leaf = (raw_fd, name[4:]) if name.startswith('raw/') else (owned, name)
                need('/' not in leaf and leaf not in ('', '.', '..'), 'flat_output_name')
                fd = os.open(leaf, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                             0o600, dir_fd=destination)
                with os.fdopen(fd, 'wb') as stream:
                    stream.write(files[name])
                    stream.flush()
                    os.fsync(stream.fileno())
                os.fsync(destination)
            os.fsync(owned)
            os.fsync(parent)
            now = os.stat(target.name, dir_fd=parent, follow_symlinks=False)
            need((now.st_dev, now.st_ino) == (original.st_dev, original.st_ino),
                 'output_root_identity_changed')
            need(time.monotonic_ns() < deadline, 'capture_deadline_after_publication')
        finally:
            if raw_fd is not None:
                os.close(raw_fd)
            os.close(owned)
    finally:
        os.close(parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True)
    parser.add_argument('--approval', required=True)
    args = parser.parse_args()
    started = time.monotonic_ns()
    deadline = started + LIMITS['wall_ns']
    # Explicit two-stage external approval is mandatory before any metadata binding.
    request_raw, _ = physical_file(Path(args.request).absolute(), 1_048_576, deadline)
    approval_raw, _ = physical_file(Path(args.approval).absolute(), 1_048_576, deadline)
    output_rel, files, runtime_sha = bind(request_raw, approval_raw, deadline)
    publish(output_rel, files, deadline)
    print(canonical(dict(status='metadata_publication_pending_actual_outer_exit0',
                         runtime_context_sha256=runtime_sha,
                         manifest_ref=ref(files['manifest.json']),
                         original_elapsed_ns=time.monotonic_ns() - started)).decode())
    need(time.monotonic_ns() < deadline, 'capture_deadline_before_exit')


if __name__ == '__main__':
    main()
