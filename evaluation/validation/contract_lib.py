"""Public-only TaskCard and submission contract helpers."""
from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable
import numpy as np
import yaml
import zarr
PUBLIC_ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = PUBLIC_ROOT / 'schema/submission_formats_v0_2.yaml'

@dataclass(frozen=True)
class Finding:
    severity: str
    code: str
    message: str
    field: str | None = None

    def as_dict(self) -> dict[str, Any]:
        value: dict[str, Any] = {'severity': self.severity, 'code': self.code, 'message': self.message}
        if self.field is not None:
            value['field'] = self.field
        return value

def load_yaml_object(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f'YAML document must be an object: {path}')
    return value

def load_json_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f'JSON document must be an object: {path}')
    return value

def load_registry(path: Path=REGISTRY_PATH) -> dict[str, Any]:
    registry = load_yaml_object(path)
    if registry.get('schema_version') != '0.2' or not isinstance(registry.get('formats'), dict):
        raise ValueError(f'invalid submission format registry: {path}')
    return registry

def iter_task_documents(manifest_path: Path) -> list[tuple[Path, dict[str, Any]]]:
    manifest = load_yaml_object(manifest_path)
    relative_paths = manifest.get('public_task_manifests')
    if not isinstance(relative_paths, list):
        raise ValueError('manifest must contain public_task_manifests')
    documents = []
    for relative in relative_paths:
        if not isinstance(relative, str):
            raise ValueError('public_task_manifests entries must be strings')
        path = (manifest_path.parent / relative).resolve()
        documents.append((path, load_yaml_object(path)))
    return documents

def tasks_from_document(document: dict[str, Any]) -> list[dict[str, Any]]:
    tasks = document.get('tasks')
    if not isinstance(tasks, list) or not all((isinstance(task, dict) for task in tasks)):
        raise ValueError('TaskCard document must contain a tasks object list')
    return tasks

def select_task(document: dict[str, Any], task_id: str | None=None) -> dict[str, Any]:
    tasks = tasks_from_document(document)
    if task_id is None:
        if len(tasks) != 1:
            raise ValueError('task card contains multiple tasks; --task-id is required')
        return tasks[0]
    matches = [task for task in tasks if task.get('task_id') == task_id]
    if len(matches) != 1:
        raise ValueError(f'task_id is not uniquely present in task card: {task_id}')
    return matches[0]

def iter_strings(value: Any, field: str='') -> Iterable[tuple[str, str]]:
    if isinstance(value, dict):
        for (key, nested) in value.items():
            child = f'{field}.{key}' if field else str(key)
            yield from iter_strings(nested, child)
    elif isinstance(value, list):
        for (index, nested) in enumerate(value):
            yield from iter_strings(nested, f'{field}[{index}]')
    elif isinstance(value, str):
        yield (field, value)

def valid_shape(value: Any) -> bool:
    return isinstance(value, list) and len(value) == 3 and all((isinstance(item, int) and (not isinstance(item, bool)) and (item > 0) for item in value))

def valid_axes(value: Any) -> bool:
    return isinstance(value, list) and value == ['z', 'y', 'x']

def safe_relative_path(value: Any) -> bool:
    if not isinstance(value, str) or not value:
        return False
    path = PurePosixPath(value)
    return not path.is_absolute() and '..' not in path.parts

def resolve_submission_path(value: Any, submission_root: Path) -> tuple[Path | None, Finding | None]:
    if not safe_relative_path(value):
        return (None, Finding('error', 'SUBMISSION_UNSAFE_PATH', 'prediction path must be a non-empty safe relative path'))
    resolved = (submission_root / Path(*PurePosixPath(value).parts)).resolve()
    try:
        resolved.relative_to(submission_root.resolve())
    except ValueError:
        return (None, Finding('error', 'SUBMISSION_PATH_ESCAPE', 'prediction path resolves outside submission root'))
    return (resolved, None)

def target_volume_ids(task_input: dict[str, Any]) -> set[str]:
    output: set[str] = set()
    for role in ('query_volumes', 'test_volumes', 'target_test_volumes'):
        for item in task_input.get(role, []):
            if isinstance(item, dict) and isinstance(item.get('volume'), str):
                output.add(item['volume'])
    for route in task_input.get('transfer_routes', []):
        if isinstance(route, dict) and isinstance(route.get('target_volume'), str):
            output.add(route['target_volume'])
    return output

def role_volume_sets(task_input: dict[str, Any]) -> dict[str, set[str]]:
    groups = {'labelled': set(), 'unlabelled': set(), 'target': set()}
    for role in ('labeled_training_volumes', 'support_volumes', 'validation_volumes', 'source_training_volumes', 'source_validation_volumes'):
        for item in task_input.get(role, []):
            if isinstance(item, dict) and isinstance(item.get('volume'), str):
                groups['labelled'].add(item['volume'])
    for role in ('unlabeled_training_volumes', 'unlabeled_target_adaptation_volumes'):
        for item in task_input.get(role, []):
            if isinstance(item, dict) and isinstance(item.get('volume'), str):
                groups['unlabelled'].add(item['volume'])
    groups['target'] = target_volume_ids(task_input)
    return groups

def voxel_size_declarations(document: dict[str, Any], task: dict[str, Any]) -> list[tuple[str, str | None, Any]]:
    """Return (field, volume, value) without conflating cross-domain volumes.

    Different source/target volumes may legitimately have different sampling.
    Declarations for the same volume, or repeated global/task declarations, must
    still agree.
    """
    values: list[tuple[str, str | None, Any]] = []

    def collect(value: Any, field: str, inherited_volume: str | None=None) -> None:
        if isinstance(value, dict):
            volume = value.get('volume') if isinstance(value.get('volume'), str) else inherited_volume
            for (key, nested) in value.items():
                child = f'{field}.{key}' if field else str(key)
                if key == 'voxel_size_nm_zyx':
                    values.append((child, volume, nested))
                elif key == 'per_prediction_voxel_size_nm_zyx' and isinstance(nested, dict):
                    for (prediction_key, prediction_value) in nested.items():
                        values.append((f'{child}.{prediction_key}', str(prediction_key), prediction_value))
                else:
                    collect(nested, child, volume)
        elif isinstance(value, list):
            for (index, nested) in enumerate(value):
                collect(nested, f'{field}[{index}]', inherited_volume)
    collect(document.get('dataset_metadata', {}), 'dataset_metadata')
    collect(task.get('metadata', {}), 'metadata')
    collect(task.get('input', {}), 'input')
    return values

def valid_voxel_size(value: Any) -> bool:
    return isinstance(value, list) and len(value) == 3 and all((isinstance(item, (int, float)) and (not isinstance(item, bool)) and (item > 0) for item in value))

def lint_task(document: dict[str, Any], task: dict[str, Any], registry: dict[str, Any], data_root: Path | None=None) -> list[Finding]:
    findings: list[Finding] = []
    task_id = task.get('task_id')
    if not isinstance(task_id, str) or not task_id:
        findings.append(Finding('error', 'TASK_ID_MISSING', 'task_id must be a non-empty string', 'task_id'))
    query = task.get('input', {}).get('query') if isinstance(task.get('input'), dict) else None
    if not isinstance(query, str) or not query.strip():
        findings.append(Finding('error', 'QUERY_MISSING', 'input.query must be a non-empty string', 'input.query'))
    submission = task.get('submission')
    if not isinstance(submission, dict):
        return findings + [Finding('error', 'SUBMISSION_CONTRACT_MISSING', 'submission must be an object', 'submission')]
    fmt = submission.get('format')
    spec = registry['formats'].get(fmt)
    if spec is None:
        return findings + [Finding('error', 'UNKNOWN_SUBMISSION_FORMAT', f'unknown submission format: {fmt}', 'submission.format')]
    for field in spec.get('taskcard_required_fields', []):
        if field not in submission:
            findings.append(Finding('error', 'TASKCARD_REQUIRED_FIELD_MISSING', f'submission contract requires {field}', f'submission.{field}'))
    for alternatives in spec.get('taskcard_required_one_of', []):
        if not any((field in submission for field in alternatives)):
            findings.append(Finding('error', 'TASKCARD_REQUIRED_FIELD_MISSING', f'submission contract requires one of {alternatives}', 'submission'))
    shape_options = spec.get('taskcard_shape_one_of')
    if shape_options and (not any((field in submission for field in shape_options))):
        findings.append(Finding('error', 'TASKCARD_SHAPE_MISSING', f'one of {shape_options} is required', 'submission'))
    if 'required_shape' in submission and (not valid_shape(submission['required_shape'])):
        findings.append(Finding('error', 'TASKCARD_INVALID_SHAPE', 'required_shape must contain three positive integers', 'submission.required_shape'))
    if 'required_shapes' in submission:
        shapes = submission['required_shapes']
        if not isinstance(shapes, dict) or not shapes or (not all((isinstance(key, str) and valid_shape(value) for (key, value) in shapes.items()))):
            findings.append(Finding('error', 'TASKCARD_INVALID_SHAPES', 'required_shapes must map keys to three positive integers', 'submission.required_shapes'))
    if 'array_axes' in submission and (not valid_axes(submission['array_axes'])):
        findings.append(Finding('error', 'TASKCARD_INVALID_AXES', 'array_axes must be [z, y, x]', 'submission.array_axes'))
    prediction_keys = submission.get('required_prediction_keys')
    if prediction_keys is not None:
        if not isinstance(prediction_keys, list) or not prediction_keys or len(prediction_keys) != len(set(prediction_keys)) or (not all((isinstance(key, str) and key for key in prediction_keys))):
            findings.append(Finding('error', 'TASKCARD_INVALID_PREDICTION_KEYS', 'required_prediction_keys must be unique non-empty strings', 'submission.required_prediction_keys'))
        if isinstance(submission.get('required_shapes'), dict) and set(prediction_keys) != set(submission['required_shapes']):
            findings.append(Finding('error', 'TASKCARD_SHAPE_KEYS_MISMATCH', 'required_shapes keys must match required_prediction_keys', 'submission.required_shapes'))
        targets = target_volume_ids(task.get('input', {}))
        if len(targets) > 1 and set(prediction_keys) != targets:
            findings.append(Finding('error', 'TASKCARD_TARGET_KEYS_MISMATCH', f'prediction keys {sorted(prediction_keys)} do not match target volumes {sorted(targets)}', 'submission.required_prediction_keys'))
    for (required_key, schema_key) in (('required_fields', 'field_schema'), ('required_answer_fields', 'answer_field_schema')):
        required = submission.get(required_key)
        if required is not None:
            if not isinstance(required, list) or not required or len(required) != len(set(required)) or (not all((isinstance(key, str) and key for key in required))):
                findings.append(Finding('error', 'TASKCARD_INVALID_REQUIRED_FIELDS', f'{required_key} must be unique non-empty strings', f'submission.{required_key}'))
            schema = submission.get(schema_key)
            if schema is None:
                findings.append(Finding('warning', 'TASKCARD_FIELD_SCHEMA_MISSING', f'task card has no {schema_key}', f'submission.{schema_key}'))
            elif not isinstance(schema, dict) or set(required) != set(schema):
                findings.append(Finding('error', 'TASKCARD_FIELD_SCHEMA_MISMATCH', f'{schema_key} keys must exactly match {required_key}', f'submission.{schema_key}'))
    prediction_payload = spec.get('payload', '')
    if 'prediction' in prediction_payload and (not any((key in submission for key in ('value_schema', 'prediction_value_schema')))):
        findings.append(Finding('warning', 'TASKCARD_VALUE_SCHEMA_MISSING', 'task card has no machine-readable prediction value schema', 'submission'))
    task_input = task.get('input', {}) if isinstance(task.get('input'), dict) else {}
    for role in ('query_volumes', 'test_volumes', 'target_test_volumes', 'unlabeled_training_volumes', 'unlabeled_target_adaptation_volumes'):
        for (index, item) in enumerate(task_input.get(role, [])):
            if isinstance(item, dict) and item.get('label_access') != 'forbidden':
                findings.append(Finding('error', 'TASKCARD_LABEL_ACCESS_MISSING', f'{role} must declare label_access: forbidden', f'input.{role}[{index}].label_access'))
    for (index, route) in enumerate(task_input.get('transfer_routes', [])):
        if isinstance(route, dict) and route.get('target_label_access') != 'forbidden':
            findings.append(Finding('error', 'TASKCARD_LABEL_ACCESS_MISSING', 'transfer target must declare target_label_access: forbidden', f'input.transfer_routes[{index}].target_label_access'))
    groups = role_volume_sets(task_input)
    for (left, right, code) in (('labelled', 'target', 'TASKCARD_LABELLED_TARGET_OVERLAP'), ('labelled', 'unlabelled', 'TASKCARD_LABELLED_UNLABELLED_OVERLAP')):
        overlap = groups[left] & groups[right]
        if overlap:
            findings.append(Finding('error', code, f'volume roles overlap: {sorted(overlap)}', 'input'))
    voxel_declarations = voxel_size_declarations(document, task)
    if not voxel_declarations:
        findings.append(Finding('error', 'TASKCARD_VOXEL_SIZE_MISSING', 'voxel_size_nm_zyx is required', 'input.metadata'))
    elif any((not valid_voxel_size(value) for (_, _, value) in voxel_declarations)):
        findings.append(Finding('error', 'TASKCARD_INVALID_VOXEL_SIZE', 'voxel_size_nm_zyx must contain three positive numbers', 'metadata'))
    else:
        scoped: dict[str, list[tuple[str, Any]]] = {}
        for (field, volume, value) in voxel_declarations:
            scope = f'volume:{volume}' if volume is not None else 'global'
            scoped.setdefault(scope, []).append((field, value))
        for (scope, declarations) in scoped.items():
            first = declarations[0][1]
            if any((value != first for (_, value) in declarations[1:])):
                findings.append(Finding('error', 'TASKCARD_VOXEL_SIZE_CONFLICT', f'conflicting voxel sizes in {scope}: {declarations}', 'metadata'))
        per_prediction = task_input.get('metadata', {}).get('per_prediction_voxel_size_nm_zyx') if isinstance(task_input.get('metadata'), dict) else None
        if isinstance(per_prediction, dict) and isinstance(prediction_keys, list) and (set(per_prediction) != set(prediction_keys)):
            findings.append(Finding('error', 'TASKCARD_PER_PREDICTION_VOXEL_KEYS_MISMATCH', 'per_prediction_voxel_size_nm_zyx keys must match required_prediction_keys', 'input.metadata.per_prediction_voxel_size_nm_zyx'))
    for (field, value) in iter_strings(task, 'task'):
        lower = value.lower()
        if 'processed/benchmark/private' in lower or value.startswith('private/'):
            findings.append(Finding('error', 'TASKCARD_PRIVATE_REFERENCE', 'public task contains a private reference', field))
        if value.startswith('data/'):
            if not safe_relative_path(value):
                findings.append(Finding('error', 'TASKCARD_UNSAFE_DATA_PATH', 'data path is unsafe', field))
            elif data_root is not None and '{' not in value and (not (data_root / Path(*PurePosixPath(value).parts)).exists()):
                findings.append(Finding('error', 'TASKCARD_DATA_PATH_MISSING', f'materialized data path does not exist: {value}', field))
    return findings

def type_matches(value: Any, schema: dict[str, Any]) -> bool:
    declared = schema.get('type')
    if declared == 'string':
        ok = isinstance(value, str)
    elif declared == 'nullable_string':
        ok = value is None or isinstance(value, str)
    elif declared == 'nullable_number':
        ok = value is None or (isinstance(value, (int, float)) and (not isinstance(value, bool)))
    elif declared == 'nullable_boolean':
        ok = value is None or isinstance(value, bool)
    elif declared == 'boolean':
        ok = isinstance(value, bool)
    elif declared == 'integer':
        ok = isinstance(value, int) and (not isinstance(value, bool))
    elif declared == 'number':
        ok = isinstance(value, (int, float)) and (not isinstance(value, bool))
    elif declared == 'object':
        ok = isinstance(value, dict)
    elif declared == 'string_list':
        ok = isinstance(value, list) and all((isinstance(item, str) for item in value))
    elif declared == 'boolean_list':
        ok = isinstance(value, list) and all((isinstance(item, bool) for item in value))
    elif declared == 'integer_list':
        ok = isinstance(value, list) and all((isinstance(item, int) and (not isinstance(item, bool)) for item in value))
    elif declared == 'number_pair':
        ok = isinstance(value, list) and len(value) == 2 and all((isinstance(item, (int, float)) and (not isinstance(item, bool)) for item in value))
    elif declared == 'number_list':
        ok = isinstance(value, list) and all((isinstance(item, (int, float)) and (not isinstance(item, bool)) for item in value))
    elif declared == 'relative_path':
        ok = safe_relative_path(value)
    elif declared == 'nullable_relative_path':
        ok = value is None or safe_relative_path(value)
    elif declared == 'string_or_string_list':
        ok = isinstance(value, str) or (isinstance(value, list) and all((isinstance(item, str) for item in value)))
    else:
        return True
    if not ok:
        return False
    if declared == 'object':
        properties = schema.get('properties', {})
        if any((key not in value for key in schema.get('required', []))):
            return False
        if schema.get('additionalProperties') is False and any((key not in properties for key in value)):
            return False
        if any((key in properties and (not type_matches(item, properties[key])) for (key, item) in value.items())):
            return False
    if 'enum' in schema:
        selected = value if declared in {'string_or_string_list', 'string_list'} and isinstance(value, list) else [value]
        if not selected or any((item not in schema['enum'] for item in selected)):
            return False
        if len(set(selected)) != len(selected):
            return False
    if isinstance(value, (int, float)) and (not isinstance(value, bool)):
        if not __import__('math').isfinite(value):
            return False
        if 'minimum' in schema and value < schema['minimum']:
            return False
        if 'maximum' in schema and value > schema['maximum']:
            return False
    if isinstance(value, list) and value and all((isinstance(item, (int, float)) and (not isinstance(item, bool)) for item in value)):
        if not all((__import__('math').isfinite(item) for item in value)):
            return False
        if 'minimum' in schema and any((item < schema['minimum'] for item in value)):
            return False
        if 'maximum' in schema and any((item > schema['maximum'] for item in value)):
            return False
    return True

def expected_shape(submission_contract: dict[str, Any], key: str | None=None) -> tuple[int, ...] | None:
    if key is not None and isinstance(submission_contract.get('required_shapes'), dict):
        value = submission_contract['required_shapes'].get(key)
        return tuple(value) if valid_shape(value) else None
    value = submission_contract.get('required_shape')
    return tuple(value) if valid_shape(value) else None

def required_prediction_keys(submission_contract: dict[str, Any]) -> list[str]:
    """Return explicit bundle keys or the keys of the per-prediction shapes."""
    keys = submission_contract.get('required_prediction_keys')
    if isinstance(keys, list):
        return keys
    shapes = submission_contract.get('required_shapes')
    return list(shapes) if isinstance(shapes, dict) else []

def value_schema_for(submission_contract: dict[str, Any], key: str | None=None) -> dict[str, Any] | None:
    schema = submission_contract.get('value_schema') or submission_contract.get('prediction_value_schema')
    if not isinstance(schema, dict):
        return None
    if key is not None and key in schema and isinstance(schema[key], dict):
        return schema[key]
    if 'dtype_family' in schema or 'allowed_values' in schema:
        return schema
    return None

def sample_slices(shape: tuple[int, ...]) -> list[tuple[slice, ...]]:
    choices = []
    for position in (0, 1, 2):
        slices = []
        for size in shape:
            width = min(size, 16)
            start = 0 if position == 0 else max(0, (size - width) // 2) if position == 1 else max(0, size - width)
            slices.append(slice(start, start + width))
        choices.append(tuple(slices))
    return choices

def validate_array(path_value: Any, root: Path, shape: tuple[int, ...] | None, schema: dict[str, Any] | None, check_values: str, field: str) -> list[Finding]:
    (resolved, error) = resolve_submission_path(path_value, root)
    if error:
        return [Finding(error.severity, error.code, error.message, field)]
    assert resolved is not None
    if not resolved.exists():
        return [Finding('error', 'SUBMISSION_ARTIFACT_MISSING', f'prediction artifact does not exist: {path_value}', field)]
    try:
        array = zarr.open(str(resolved), mode='r')
        if not hasattr(array, 'shape'):
            raise TypeError
    except Exception:
        return [Finding('error', 'SUBMISSION_ARTIFACT_NOT_ZARR_ARRAY', 'prediction path is not a readable Zarr array', field)]
    findings = []
    if shape is not None and tuple(array.shape) != shape:
        findings.append(Finding('error', 'SUBMISSION_SHAPE_MISMATCH', f'expected shape {list(shape)}, observed {list(array.shape)}', field))
    if schema:
        family = schema.get('dtype_family')
        if family == 'integer' and (not np.issubdtype(array.dtype, np.integer)):
            findings.append(Finding('error', 'SUBMISSION_DTYPE_MISMATCH', f'expected integer dtype, observed {array.dtype}', field))
        if check_values != 'none' and np.prod(array.shape, dtype=np.int64) > 0:
            if check_values == 'full':
                plane_bytes = max(1, int(np.prod(array.shape[1:])) * array.dtype.itemsize)
                step = max(1, 16 * 1024 * 1024 // plane_bytes)
                blocks = (np.asarray(array[z:z + step]) for z in range(0, array.shape[0], step))
            else:
                blocks = (np.asarray(array[slices]) for slices in sample_slices(tuple(array.shape)))
            allowed = schema.get('allowed_values')
            invalid_domain = nonfinite = False
            for block in blocks:
                if not np.isfinite(block).all():
                    nonfinite = True
                if allowed is not None and (not np.isin(block, allowed).all()):
                    invalid_domain = True
                if schema.get('foreground_rule') == 'positive_integer_instance_ids' and np.any(block < 0):
                    invalid_domain = True
                if 'minimum' in schema and np.any(block < schema['minimum']):
                    invalid_domain = True
                if 'maximum' in schema and np.any(block > schema['maximum']):
                    invalid_domain = True
            if invalid_domain:
                findings.append(Finding('error', 'SUBMISSION_VALUE_DOMAIN_MISMATCH', 'prediction contains values outside its declared domain', field))
            if nonfinite:
                findings.append(Finding('error', 'SUBMISSION_NONFINITE_VALUE', 'prediction contains non-finite values', field))
    return findings

def validate_submission_contract(task: dict[str, Any], submission: dict[str, Any], registry: dict[str, Any], submission_root: Path, check_artifacts: bool=True, check_values: str='sample') -> list[Finding]:
    findings: list[Finding] = []
    task_id = task.get('task_id')
    if submission.get('task_id') != task_id:
        findings.append(Finding('error', 'SUBMISSION_TASK_ID_MISMATCH', f'submission task_id must equal {task_id}', 'task_id'))
    contract = task.get('submission', {})
    fmt = contract.get('format')
    spec = registry['formats'].get(fmt)
    if spec is None:
        return findings + [Finding('error', 'UNKNOWN_SUBMISSION_FORMAT', f'unknown submission format: {fmt}')]
    for field in spec.get('required_submission_fields', []):
        if field not in submission:
            findings.append(Finding('error', 'SUBMISSION_REQUIRED_FIELD_MISSING', f'missing submission field: {field}', field))
    payload = spec.get('payload')
    if payload == 'top_level_fields':
        required = contract.get('required_fields', [])
        for field in required:
            if field not in submission:
                findings.append(Finding('error', 'SUBMISSION_REQUIRED_FIELD_MISSING', f'missing submission field: {field}', field))
        schema = contract.get('field_schema', {})
        for field in required:
            if field in submission and isinstance(schema, dict) and isinstance(schema.get(field), dict) and (not type_matches(submission[field], schema[field])):
                findings.append(Finding('error', 'SUBMISSION_FIELD_TYPE_MISMATCH', f'field does not match declared schema: {field}', field))
        if check_artifacts and isinstance(submission.get('prediction_path'), str):
            findings.extend(validate_array(submission['prediction_path'], submission_root, tuple(task.get('input', {}).get('required_shape', [])) or None, None, check_values, 'prediction_path'))
        return findings
    answer_required = 'answer' in spec.get('required_submission_fields', []) or bool(contract.get('required_answer_fields'))
    answer = submission.get('answer')
    if answer_required and (not isinstance(answer, dict)):
        findings.append(Finding('error', 'SUBMISSION_ANSWER_NOT_OBJECT', 'answer must be an object', 'answer'))
    if isinstance(answer, dict):
        required = contract.get('required_answer_fields') or contract.get('required_fields') or []
        for field in required:
            if field not in answer:
                findings.append(Finding('error', 'SUBMISSION_ANSWER_FIELD_MISSING', f'missing answer field: {field}', f'answer.{field}'))
        schema = contract.get('answer_field_schema') or contract.get('field_schema') or {}
        for field in required:
            if field in answer and isinstance(schema, dict) and isinstance(schema.get(field), dict) and (not type_matches(answer[field], schema[field])):
                findings.append(Finding('error', 'SUBMISSION_FIELD_TYPE_MISMATCH', f'answer field does not match declared schema: {field}', f'answer.{field}'))
    if payload in {'single_prediction', 'single_prediction_with_answer'}:
        value = submission.get('prediction_path')
        if 'prediction_path' in submission and (not safe_relative_path(value)):
            findings.append(Finding('error', 'SUBMISSION_UNSAFE_PATH', 'prediction_path must be a safe relative path', 'prediction_path'))
        elif check_artifacts and 'prediction_path' in submission:
            findings.extend(validate_array(value, submission_root, expected_shape(contract), value_schema_for(contract), check_values, 'prediction_path'))
    if payload == 'paired_instance_and_probability_predictions':
        for (field, schema) in (('prediction_path', value_schema_for(contract)), ('probability_path', contract.get('probability_value_schema'))):
            value = submission.get(field)
            if field in submission and (not safe_relative_path(value)):
                findings.append(Finding('error', 'SUBMISSION_UNSAFE_PATH', f'{field} must be a safe relative path', field))
            elif check_artifacts and field in submission:
                findings.extend(validate_array(value, submission_root, expected_shape(contract), schema, check_values, field))
    if payload in {'prediction_bundle', 'prediction_bundle_with_answer'}:
        predictions = submission.get('predictions')
        if not isinstance(predictions, dict):
            findings.append(Finding('error', 'SUBMISSION_PREDICTIONS_NOT_OBJECT', 'predictions must be an object', 'predictions'))
        else:
            required_keys = set(required_prediction_keys(contract))
            actual_keys = set(predictions)
            if actual_keys != required_keys:
                findings.append(Finding('error', 'SUBMISSION_PREDICTION_KEYS_MISMATCH', f'expected keys {sorted(required_keys)}, observed {sorted(actual_keys)}', 'predictions'))
            for (key, value) in predictions.items():
                field = f'predictions.{key}'
                if not safe_relative_path(value):
                    findings.append(Finding('error', 'SUBMISSION_UNSAFE_PATH', 'prediction path must be a safe relative path', field))
                elif check_artifacts and key in required_keys:
                    findings.extend(validate_array(value, submission_root, expected_shape(contract, key), value_schema_for(contract, key), check_values, field))
    return findings

def report(task_id: str | None, findings: list[Finding], **extra: Any) -> dict[str, Any]:
    errors = [item.as_dict() for item in findings if item.severity == 'error']
    warnings = [item.as_dict() for item in findings if item.severity == 'warning']
    return {'schema_version': '0.2', 'task_id': task_id, 'passed': not errors, 'error_count': len(errors), 'warning_count': len(warnings), 'errors': errors, 'warnings': warnings, **extra}
