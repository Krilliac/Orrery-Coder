"""A hand-written, structurally valid training-data NOTICE for release-gate tests.

One family, one public-domain source, no attribution block: the smallest text ``orrery.release_notice.
check_notice_structure`` accepts. ``test_release_notice_gate`` binds it to the checker and to a real compiled notice,
so a fixture that drifts from the compiler's format fails there.
"""
from __future__ import annotations

MINIMAL_NOTICE = """# NOTICE: training-data attribution

Schema: orrery-v5-notice-v1
Families: 1; sources: 1; documents: 2; tokens: 40 (token bytes: 80)

The model was trained on the data below.

## Family: books_pd

Documents: 2
Generation: gen-0001 (manifest sha256 0000000000000000000000000000000000000000000000000000000000000000)

### pd_src

- Dataset: org/pd
- Revision: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
- Documents: 2
- Tokens: 40 (token bytes: 80)
- Licences:
  - public domain (public domain): 2 documents, 40 tokens
"""
