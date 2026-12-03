"""Short unique contiguous literal corrections with exact source reconstruction."""


def minimal_edit(source, target):
    if not source or source == target:
        raise ValueError("A nonempty changed source is required")
    old_lines, new_lines = source.splitlines(keepends=True), target.splitlines(keepends=True)
    left = 0
    while left < min(len(old_lines), len(new_lines)) and old_lines[left] == new_lines[left]:
        left += 1
    suffix = 0
    while suffix < min(len(old_lines), len(new_lines)) - left and old_lines[-suffix-1] == new_lines[-suffix-1]:
        suffix += 1
    old_right, new_right = len(old_lines)-suffix, len(new_lines)-suffix
    while True:
        old, new = "".join(old_lines[left:old_right]), "".join(new_lines[left:new_right])
        if old and source.find(old) == source.rfind(old):
            if source.replace(old, new, 1) != target:
                raise AssertionError("Correction reconstruction failed")
            return old, new
        if left:
            left -= 1
        elif old_right < len(old_lines):
            old_right += 1
            new_right += 1
        else:
            raise AssertionError("Unique whole-source fallback unavailable")


def minimal_edit_chars(source, target):
    """Trim shared text, extending context until the literal match is unique."""
    if not source or source == target:
        raise ValueError("A nonempty changed source is required")
    left = 0
    while left < min(len(source), len(target)) and source[left] == target[left]:
        left += 1
    suffix = 0
    while suffix < min(len(source), len(target))-left and source[-suffix-1] == target[-suffix-1]:
        suffix += 1
    old_right, new_right = len(source)-suffix, len(target)-suffix
    while True:
        old, new = source[left:old_right], target[left:new_right]
        if old and source.find(old) == source.rfind(old):
            if source.replace(old, new, 1) != target:
                raise AssertionError("Correction reconstruction failed")
            return old, new
        if left:
            left -= 1
        elif old_right < len(source):
            old_right += 1
            new_right += 1
        else:
            raise AssertionError("Unique whole-source fallback unavailable")
