"""Stream reviewed schema examples and grounded pairs into E15 family packs."""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from xml.etree import ElementTree

if __package__:
    from .corpus_pack_common import PackError, parse_json_strict, require, run_packer
else:
    _HERE = str(Path(__file__).resolve().parent)
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    from corpus_pack_common import PackError, parse_json_strict, require, run_packer


FAMILIES = (
    "e15_json_schema",
    "e15_xml_schema",
    "e15_yaml_schema",
    "e15_long_context",
    "e15_citation_faithfulness",
)
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_CITATION = re.compile(r"\[([1-9][0-9]*)\]")
_UNSAFE_SCHEMA_KEYS = frozenset({"pattern", "patternProperties", "contentSchema", "contentMediaType"})
_VALID_JSON_TYPES = frozenset({"null", "boolean", "object", "array", "number", "string", "integer"})
_STDLIB_SCHEMA_KEYS = frozenset({
    "$schema", "$id", "title", "description", "$comment", "default", "examples",
    "readOnly", "writeOnly", "deprecated", "$defs", "definitions", "$ref",
    "type", "const", "enum", "allOf", "anyOf", "oneOf", "not", "if", "then", "else",
    "properties", "required", "additionalProperties", "minProperties", "maxProperties",
    "propertyNames", "dependentRequired", "dependentSchemas",
    "items", "prefixItems", "contains", "minContains", "maxContains",
    "minItems", "maxItems", "uniqueItems",
    "minLength", "maxLength",
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
})


def _is_nonneg_int(value: object) -> bool:
    return type(value) is int and value >= 0


def _is_json_num(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _json_equal(left: object, right: object) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if _is_json_num(left) and _is_json_num(right):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    return left == right


def _check_subschema_stdlib(
    node: object,
    depth: int = 0,
    *,
    root_schema: dict | None = None,
    seen_refs: frozenset[str] = frozenset(),
) -> None:
    """Fail-closed Draft 2020-12 safe-profile meta-validator when optional jsonschema is absent."""
    if depth > 64:
        raise PackError("schema_too_complex")
    if isinstance(node, bool):
        return
    if not isinstance(node, dict):
        raise PackError("invalid_schema")
    if root_schema is None:
        root_schema = node
    unknown = set(node.keys()) - _STDLIB_SCHEMA_KEYS
    if unknown:
        raise PackError("jsonschema_dependency_required")
    if "$id" in node:
        if not isinstance(node["$id"], str):
            raise PackError("invalid_schema")
        if depth > 0:
            raise PackError("jsonschema_dependency_required")
    for key in ("$schema", "title", "description", "$comment"):
        if key in node and not isinstance(node[key], str):
            raise PackError("invalid_schema")
    for key in ("readOnly", "writeOnly", "deprecated", "uniqueItems"):
        if key in node and not isinstance(node[key], bool):
            raise PackError("invalid_schema")
    if "examples" in node and not isinstance(node["examples"], list):
        raise PackError("invalid_schema")
    for key in ("$defs", "definitions", "properties", "dependentSchemas"):
        if key in node:
            mapping = node[key]
            if not isinstance(mapping, dict) or not all(isinstance(k, str) for k in mapping):
                raise PackError("invalid_schema")
            for sub in mapping.values():
                _check_subschema_stdlib(
                    sub, depth + 1, root_schema=root_schema, seen_refs=seen_refs
                )
    if "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise PackError("remote_or_recursive_schema_ref")
        if ref not in seen_refs:
            try:
                target = _resolve_local_pointer(root_schema, ref)
            except PackError:
                # Defer unresolvable pointer failure to instance validation so the
                # rejection code ("schema_validation_failed") matches jsonschema.
                target = None
            if target is not None:
                _check_subschema_stdlib(
                    target,
                    depth + 1,
                    root_schema=root_schema,
                    seen_refs=seen_refs | {ref},
                )
    if "type" in node:
        t = node["type"]
        if isinstance(t, str):
            if t not in _VALID_JSON_TYPES:
                raise PackError("invalid_schema")
        elif isinstance(t, list) and t and all(isinstance(x, str) and x in _VALID_JSON_TYPES for x in t) and len(set(t)) == len(t):
            pass
        else:
            raise PackError("invalid_schema")
    if "enum" in node and not isinstance(node["enum"], list):
        raise PackError("invalid_schema")
    for key in ("allOf", "anyOf", "oneOf", "prefixItems"):
        if key in node:
            seq = node[key]
            if not isinstance(seq, list) or not seq:
                raise PackError("invalid_schema")
            for sub in seq:
                _check_subschema_stdlib(
                    sub, depth + 1, root_schema=root_schema, seen_refs=seen_refs
                )
    for key in ("not", "if", "then", "else", "additionalProperties", "propertyNames", "items", "contains"):
        if key in node:
            _check_subschema_stdlib(
                node[key], depth + 1, root_schema=root_schema, seen_refs=seen_refs
            )
    if "required" in node:
        req = node["required"]
        if not isinstance(req, list) or not all(isinstance(x, str) for x in req) or len(set(req)) != len(req):
            raise PackError("invalid_schema")
    if "dependentRequired" in node:
        dep = node["dependentRequired"]
        if not isinstance(dep, dict):
            raise PackError("invalid_schema")
        for k, req in dep.items():
            if not isinstance(k, str) or not isinstance(req, list) or not all(isinstance(x, str) for x in req) or len(set(req)) != len(req):
                raise PackError("invalid_schema")
    for key in ("minProperties", "maxProperties", "minItems", "maxItems", "minContains", "maxContains", "minLength", "maxLength"):
        if key in node and not _is_nonneg_int(node[key]):
            raise PackError("invalid_schema")
    for key in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
        if key in node and not _is_json_num(node[key]):
            raise PackError("invalid_schema")
    if "multipleOf" in node and (not _is_json_num(node["multipleOf"]) or node["multipleOf"] <= 0):
        raise PackError("invalid_schema")


def _resolve_local_pointer(root_schema: dict, ref: str) -> object:
    if not ref.startswith("#/"):
        raise PackError("schema_validation_failed")
    current: object = root_schema
    for raw_token in ref[2:].split("/"):
        token = raw_token.replace("~1", "/").replace("~0", "~")
        if isinstance(current, dict) and token in current:
            current = current[token]
        elif isinstance(current, list):
            if not token.isdigit():
                raise PackError("schema_validation_failed")
            idx = int(token)
            if idx >= len(current):
                raise PackError("schema_validation_failed")
            current = current[idx]
        else:
            raise PackError("schema_validation_failed")
    if not isinstance(current, (dict, bool)):
        raise PackError("schema_validation_failed")
    return current


def _matches_type(instance: object, expected: str) -> bool:
    if expected == "null":
        return instance is None
    if expected == "boolean":
        return isinstance(instance, bool)
    if expected == "integer":
        return type(instance) is int or (type(instance) is float and instance.is_integer())
    if expected == "number":
        return _is_json_num(instance)
    if expected == "string":
        return isinstance(instance, str)
    if expected == "array":
        return isinstance(instance, list)
    if expected == "object":
        return isinstance(instance, dict)
    return False


def _eval_subschema_stdlib(
    root_schema: dict,
    node: object,
    instance: object,
    depth: int = 0,
    active_refs: frozenset[tuple[str, int]] = frozenset(),
) -> bool:
    if depth > 64:
        raise PackError("schema_validation_failed")
    if isinstance(node, bool):
        return node
    if not isinstance(node, dict):
        raise PackError("schema_validation_failed")
    if "$ref" in node:
        ref = node["$ref"]
        ref_key = (ref, id(instance))
        if ref_key in active_refs:
            raise PackError("schema_validation_failed")
        target = _resolve_local_pointer(root_schema, ref)
        _check_subschema_stdlib(
            target, depth + 1, root_schema=root_schema, seen_refs=frozenset({ref})
        )
        if not _eval_subschema_stdlib(
            root_schema, target, instance, depth + 1, active_refs | {ref_key}
        ):
            return False
    if "type" in node:
        t = node["type"]
        types = [t] if isinstance(t, str) else t
        if not any(_matches_type(instance, item) for item in types):
            return False
    if "const" in node and not _json_equal(instance, node["const"]):
        return False
    if "enum" in node and not any(_json_equal(instance, candidate) for candidate in node["enum"]):
        return False
    if "allOf" in node and not all(_eval_subschema_stdlib(root_schema, sub, instance, depth + 1, active_refs) for sub in node["allOf"]):
        return False
    if "anyOf" in node and not any(_eval_subschema_stdlib(root_schema, sub, instance, depth + 1, active_refs) for sub in node["anyOf"]):
        return False
    if "oneOf" in node and sum(1 for sub in node["oneOf"] if _eval_subschema_stdlib(root_schema, sub, instance, depth + 1, active_refs)) != 1:
        return False
    if "not" in node and _eval_subschema_stdlib(root_schema, node["not"], instance, depth + 1, active_refs):
        return False
    if "if" in node:
        cond = _eval_subschema_stdlib(root_schema, node["if"], instance, depth + 1, active_refs)
        if cond and "then" in node and not _eval_subschema_stdlib(root_schema, node["then"], instance, depth + 1, active_refs):
            return False
        if not cond and "else" in node and not _eval_subschema_stdlib(root_schema, node["else"], instance, depth + 1, active_refs):
            return False
    if isinstance(instance, dict):
        if "minProperties" in node and len(instance) < node["minProperties"]:
            return False
        if "maxProperties" in node and len(instance) > node["maxProperties"]:
            return False
        if "required" in node and any(req not in instance for req in node["required"]):
            return False
        if "propertyNames" in node and any(not _eval_subschema_stdlib(root_schema, node["propertyNames"], k, depth + 1) for k in instance):
            return False
        if "dependentRequired" in node:
            for trigger, reqs in node["dependentRequired"].items():
                if trigger in instance and any(r not in instance for r in reqs):
                    return False
        if "dependentSchemas" in node:
            for trigger, sub in node["dependentSchemas"].items():
                if trigger in instance and not _eval_subschema_stdlib(root_schema, sub, instance, depth + 1):
                    return False
        props = node.get("properties", {})
        for k, sub in props.items():
            if k in instance and not _eval_subschema_stdlib(root_schema, sub, instance[k], depth + 1):
                return False
        if "additionalProperties" in node:
            addl = node["additionalProperties"]
            for k, val in instance.items():
                if k not in props and not _eval_subschema_stdlib(root_schema, addl, val, depth + 1):
                    return False
    elif isinstance(instance, list):
        if "minItems" in node and len(instance) < node["minItems"]:
            return False
        if "maxItems" in node and len(instance) > node["maxItems"]:
            return False
        if node.get("uniqueItems") is True:
            for idx, item in enumerate(instance):
                if any(_json_equal(item, prev) for prev in instance[:idx]):
                    return False
        prefix = node.get("prefixItems", [])
        for item, sub in zip(instance, prefix):
            if not _eval_subschema_stdlib(root_schema, sub, item, depth + 1):
                return False
        if "items" in node:
            for item in instance[len(prefix):]:
                if not _eval_subschema_stdlib(root_schema, node["items"], item, depth + 1):
                    return False
        if "contains" in node:
            matches = sum(1 for item in instance if _eval_subschema_stdlib(root_schema, node["contains"], item, depth + 1))
            min_c = node.get("minContains", 1)
            if matches < min_c:
                return False
            if "maxContains" in node and matches > node["maxContains"]:
                return False
    elif isinstance(instance, str):
        if "minLength" in node and len(instance) < node["minLength"]:
            return False
        if "maxLength" in node and len(instance) > node["maxLength"]:
            return False
    elif _is_json_num(instance):
        if "minimum" in node and instance < node["minimum"]:
            return False
        if "maximum" in node and instance > node["maximum"]:
            return False
        if "exclusiveMinimum" in node and instance <= node["exclusiveMinimum"]:
            return False
        if "exclusiveMaximum" in node and instance >= node["exclusiveMaximum"]:
            return False
        if "multipleOf" in node:
            try:
                denom = Fraction(str(node["multipleOf"]))
                numer = Fraction(str(instance))
                if denom <= 0 or numer % denom != 0:
                    return False
            except (ValueError, ZeroDivisionError, OverflowError):
                raise PackError("schema_validation_failed") from None
    return True


def _check_schema(schema: object) -> None:
    require(isinstance(schema, dict), "schema_not_object")
    stack = [schema]
    nodes = 0
    while stack:
        item = stack.pop()
        nodes += 1
        require(nodes <= 100_000, "schema_too_complex")
        if isinstance(item, dict):
            require(not (_UNSAFE_SCHEMA_KEYS & item.keys()), "unsafe_schema_keyword")
            for key in ("$ref", "$dynamicRef"):
                if key in item:
                    require(isinstance(item[key], str) and item[key].startswith("#/"), "remote_or_recursive_schema_ref")
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    try:
        from jsonschema import Draft202012Validator
    except ImportError:
        _check_subschema_stdlib(schema)
        return
    try:
        Draft202012Validator.check_schema(schema)
    except Exception:
        raise PackError("invalid_schema") from None


def _validate_instance(schema: dict, instance: object) -> None:
    try:
        from jsonschema import Draft202012Validator, FormatChecker
    except ImportError:
        if not _eval_subschema_stdlib(schema, schema, instance):
            raise PackError("schema_validation_failed")
        return
    try:
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(instance)
    except Exception:
        # A malformed local reference or validator error must fail closed.
        raise PackError("schema_validation_failed") from None


def _parse_yaml_strict(text: str) -> object:
    try:
        import yaml
    except ImportError:
        raise PackError("pyyaml_dependency_required") from None

    class UniqueSafeLoader(yaml.SafeLoader):
        def construct_mapping(self, node, deep=False):
            mapping = {}
            for key_node, value_node in node.value:
                key = self.construct_object(key_node, deep=deep)
                require(isinstance(key, str) and key not in mapping, "duplicate_or_nonstring_yaml_key")
                mapping[key] = self.construct_object(value_node, deep=deep)
            return mapping

    try:
        depth = 0
        document_count = 0
        for event in yaml.parse(text, Loader=yaml.SafeLoader):
            require(not getattr(event, "anchor", None) and not getattr(event, "tag", None),
                    "yaml_anchor_or_tag")
            require(not isinstance(event, yaml.events.AliasEvent), "yaml_alias")
            if isinstance(event, yaml.events.DocumentStartEvent):
                document_count += 1
                require(document_count == 1, "multiple_yaml_documents")
            if isinstance(event, yaml.events.CollectionStartEvent):
                depth += 1
                require(depth <= 64, "yaml_depth_limit")
            elif isinstance(event, yaml.events.CollectionEndEvent):
                depth -= 1
        require(document_count == 1, "empty_yaml")
        result = yaml.load(text, Loader=UniqueSafeLoader)
        require(result is not None, "empty_yaml")
        return result
    except yaml.YAMLError:
        raise PackError("invalid_yaml") from None


def _validate_schema_pair(row: dict, kind: str) -> None:
    schema = row.get("schema")
    digest = row.get("schema_sha256")
    require(isinstance(digest, str) and bool(_SHA256.fullmatch(digest)), "missing_schema_digest")
    _check_schema(schema)
    canonical = json.dumps(schema, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False, allow_nan=False).encode("utf-8")
    require(hashlib.sha256(canonical).hexdigest() == digest, "schema_digest_mismatch")
    require(row["checks"].get(f"offline_{kind}_schema_exact") is True,
            "schema_review_required")
    instance = parse_json_strict(row["text"]) if kind == "json" else _parse_yaml_strict(row["text"])
    _validate_instance(schema, instance)


def _validate_xml(row: dict) -> None:
    require(row["checks"].get("offline_xml_schema_exact") is True, "xml_schema_review_required")
    require("<!DOCTYPE" not in row["text"].upper() and "<!ENTITY" not in row["text"].upper(),
            "unsafe_xml_declaration")
    try:
        ElementTree.fromstring(row["text"])
    except ElementTree.ParseError:
        raise PackError("invalid_xml") from None


def _validate_citations(row: dict) -> None:
    evidence = row.get("evidence")
    require(isinstance(evidence, dict) and bool(evidence), "citation_evidence_required")
    citations = set(_CITATION.findall(row["text"]))
    require(bool(citations) and citations == set(evidence), "citation_labels_mismatch")
    sections = _CITATION.split(row["context"])
    labels = sections[1::2]
    require(len(labels) == len(set(labels)), "duplicate_context_citation")
    passages = dict(zip(labels, sections[2::2]))
    for label, quote in evidence.items():
        require(isinstance(quote, str) and bool(quote.strip()) and quote in passages.get(label, ""),
                "citation_quote_mismatch")
    require(row["checks"].get("claim_entailment") is True, "claim_entailment_review_required")


def validate_record(row: dict) -> None:
    context = row.get("context")
    require(isinstance(context, str) and bool(context.strip()), "context_required")
    require(row["checks"].get("authored_pair_same_rights") is True, "pair_rights_review_required")
    require(row["text"].strip() not in context, "target_copied_in_context")
    family = row["family"]
    if family in {"e15_long_context", "e15_citation_faithfulness"}:
        require(row["license"] in {"CC-BY-4.0", "CC0-1.0"}, "grounding_text_license_not_permitted")
    if family == "e15_json_schema":
        require("evidence" not in row, "unexpected_evidence")
        _validate_schema_pair(row, "json")
    elif family == "e15_yaml_schema":
        require("evidence" not in row, "unexpected_evidence")
        _validate_schema_pair(row, "yaml")
    elif family == "e15_xml_schema":
        require("schema" not in row and "evidence" not in row, "unexpected_xml_field")
        _validate_xml(row)
    elif family == "e15_citation_faithfulness":
        require("schema" not in row and "schema_sha256" not in row, "unexpected_citation_schema")
        _validate_citations(row)
    else:
        require("schema" not in row and "schema_sha256" not in row and "evidence" not in row,
                "unexpected_synthesis_field")
        require(row["checks"].get("multi_section_grounding") is True,
                "synthesis_review_required")


def main(argv: list[str] | None = None) -> int:
    return run_packer(expert="E15", families=FAMILIES, validator=validate_record, argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
