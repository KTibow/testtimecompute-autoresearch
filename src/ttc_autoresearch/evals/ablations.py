"""Attribution ablations: how much of a task's difficulty is the prompt/hints vs the verification/format knowledge?

storage_recovery saturated (100% in ~21 min). Same images, same hidden answer key, same grader; only what the agent is
told changes:
  * nohint : README keeps the facts needed to define the deliverable but drops method hints (md-style RAID-5 with the
             four classic layouts, the list of damage types, "use known_good to validate").
  * nodocs : the VaultFS and ledger format specifications (incl. which CRC covers what) are withheld, so the
             filesystem/database layout and their integrity checks must be reverse-engineered from the images.
  * bare   : both.
"""

from __future__ import annotations

import re

from ttc_autoresearch.evals.storage_recovery import StorageRecoveryTask

NOHINT_KNOW = """## What we know about the array and the incident
- The four disks were members of one RAID array. The controller died during a rebuild. We have no record of how the
  array was configured.
"""


def _sub_section(readme: str, heading: str, new: str) -> str:
    m = re.search(rf"^## {re.escape(heading)}\n.*?(?=^## |\Z)", readme, flags=re.S | re.M)
    assert m, heading
    return readme[: m.start()] + new + "\n" + readme[m.end():]


class _StorageAblation(StorageRecoveryTask):
    drop_hints = False
    drop_docs = False

    def starter_files(self) -> dict[str, str | bytes]:
        files = super().starter_files()
        readme = files["README.md"]
        readme = readme.decode() if isinstance(readme, bytes) else readme
        if self.drop_hints:
            readme = _sub_section(readme, "What we know about the array and the incident", NOHINT_KNOW)
            readme = readme.replace(" Use them to validate your pipeline.", "")
            readme = readme.replace("(4-disk RAID-5)", "(4 disks)")
            assert "RAID-5" not in readme and "md style" not in readme, "hint left in README"
        if self.drop_docs:
            for k in [k for k in files if k.startswith("docs/")]:
                del files[k]
            readme = re.sub(
                r"- `docs/VAULTFS\.md`:.*?\(Markdown, CSV, JSON, gzip'ed\n  logs, PNG, ZIP\)\.\n",
                "- The NAS used the vendor's own filesystem (VaultFS) and our accounting app stores ledgers in its own\n"
                "  `.ldb` database format. We have no documentation for either. Everything else is ordinary formats\n"
                "  (Markdown, CSV, JSON, gzip'ed logs, PNG, ZIP).\n",
                readme, flags=re.S)
            assert "docs/VAULTFS.md" not in readme, "docs reference left in README"
        files["README.md"] = readme
        return files

    def prompt(self) -> str:
        p = super().prompt()
        if self.drop_docs:
            p = p.replace("Read `README.md` and `docs/`.", "Read `README.md`.")
        if self.drop_hints:
            p = p.replace("of the damaged RAID-5 NAS", "of the damaged NAS")
        return p


class StorageRecoveryNoHintTask(_StorageAblation):
    name = "storage_recovery_nohint"
    drop_hints = True


class StorageRecoveryNoDocsTask(_StorageAblation):
    name = "storage_recovery_nodocs"
    drop_docs = True


class StorageRecoveryBareTask(_StorageAblation):
    name = "storage_recovery_bare"
    drop_hints = True
    drop_docs = True
