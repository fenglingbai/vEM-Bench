"""Access attestation is not trusted telemetry; never authorize by basename/suffix."""
from pathlib import Path

def normalize(value, package_root=None, mappings=None):
    p = Path(value)
    if not p.is_absolute():
        if '..' in p.parts:
            return None
        logical = p.as_posix()
        if package_root:
            root = Path(package_root).resolve()
            candidate = root / p
            resolved = candidate.resolve()
            if not resolved.is_relative_to(root):
                valid = False
                for (base, source) in (mappings or {}).items():
                    if logical == base or logical.startswith(base + '/'):
                        suffix = logical[len(base):].lstrip('/')
                        if resolved == (Path(source) / suffix).resolve():
                            valid = True
                            break
                if not valid:
                    return None
        return logical
    if package_root:
        root = Path(package_root).resolve()
        try:
            logical = p.relative_to(root).as_posix()
        except ValueError:
            logical = None
        if logical is not None:
            return normalize(logical, root, mappings)
        for (logical, source) in (mappings or {}).items():
            try:
                suffix = p.resolve().relative_to(Path(source).resolve())
            except ValueError:
                continue
            return logical if str(suffix) == '.' else logical + '/' + suffix.as_posix()
    return None

def verify(reported, allowed, runtime=None):
    root = runtime.get('package_root') if runtime else None
    mappings = runtime.get('logical_to_resolved_source', {}) if runtime else None
    allow = set(allowed) | {'task.yaml', 'package_manifest.json'}

    def violations(paths):
        bad = []
        for p in paths:
            logical = normalize(p, root, mappings)
            if logical is None or not any((logical == a or (a.startswith('data/') and logical.startswith(a + '/')) for a in allow)):
                bad.append(p)
        return bad
    declared_invalid = violations(reported)
    if runtime is None:
        return {'status': 'unverified', 'self_report_allowlist_consistent': not declared_invalid, 'self_report_unauthorized_count': len(declared_invalid)}
    observed = runtime.get('accessed_paths')
    if not isinstance(observed, list) or any((not isinstance(p, str) for p in observed)):
        raise ValueError('trusted runtime accessed_paths must be a string list')
    observed_invalid = violations(observed)
    reported_set = {normalize(p, root, mappings) for p in reported}
    observed_set = {normalize(p, root, mappings) for p in observed}
    return {'status': 'verified', 'unauthorized_access_detected': bool(observed_invalid), 'unauthorized_access_count': len(observed_invalid), 'self_report_matches_runtime': reported_set == observed_set, 'self_report_allowlist_consistent': not declared_invalid}
