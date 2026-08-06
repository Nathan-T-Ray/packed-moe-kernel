# Copyright 2026 Nathan Ray
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pinned third-party provenance for publication comparisons."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class CompetitorProvenance:
    """Immutable provenance for an isolated competitor implementation.

    Args:
        identifier: Stable short identifier used by the CLI.
        project: Upstream project name.
        source_url: Canonical upstream repository.
        source_revision: Exact Git revision represented by the benchmark.
        release: Released package version, or ``None`` for source-only projects.
        artifact_url: Exact released artifact URL, if one exists.
        artifact_sha256: SHA-256 of the released artifact, if one exists.
        license_expression: Upstream license expression at the pinned revision.
        import_name: Python import used only inside the isolated worker.
        compatibility_requirements: Exact dependency constraints added without
            changing upstream source.
        execution_note: Important scope or installation qualification.
    """

    identifier: str
    project: str
    source_url: str
    source_revision: str
    release: str | None
    artifact_url: str | None
    artifact_sha256: str | None
    license_expression: str
    import_name: str
    compatibility_requirements: tuple[str, ...]
    execution_note: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""

        value = asdict(self)
        value["compatibility_requirements"] = list(self.compatibility_requirements)
        return value


E4B = CompetitorProvenance(
    identifier="e4b",
    project="pjordanandrsn/experts4bit-qlora",
    source_url="https://github.com/pjordanandrsn/experts4bit-qlora",
    source_revision="4d0b0dbb8a8296f8d51e7f9bc3fe52514fab22da",
    release="0.6.3",
    artifact_url=(
        "https://files.pythonhosted.org/packages/15/a7/"
        "12a483c76426a6652e7ea0a9f7df1ec61848d95b96b0549208cb40d2f7b3/"
        "experts4bit_qlora-0.6.3-py3-none-any.whl"
    ),
    artifact_sha256="b35b492676692e863453cfc6bc3ac539600f6af287e76995b3a6adaccffc7720",
    license_expression="MIT",
    import_name="experts4bit_qlora",
    compatibility_requirements=(),
    execution_note=(
        "Training uses per-expert NF4 dequantize-then-linear with re-dequantization in backward. "
        "The optional grouped-nf4-gemm fast path is inference-only."
    ),
)

WOCT = CompetitorProvenance(
    identifier="woct",
    project="woct0rdho/transformers-qwen3-moe-fused",
    source_url="https://github.com/woct0rdho/transformers-qwen3-moe-fused",
    source_revision="a087104e2f8912b7e5f4821fbe81495a3ef6c266",
    release=None,
    artifact_url=None,
    artifact_sha256=None,
    license_expression="Apache-2.0",
    import_name="qwen3_moe_fused",
    compatibility_requirements=(
        "transformers==4.54.1",
        "tokenizers==0.21.4",
        "huggingface-hub==0.34.4",
    ),
    execution_note=(
        "Source-only project: no PyPI release, Git tag, or installable project metadata. "
        "Run from an exact detached checkout; its requirements file is unpinned, so freeze the resolved environment. "
        "The isolated Transformers/tokenizers/hub constraints are the smallest tested set that imports this source; "
        "Transformers 5.x removed OutputRecorder, while 4.53.0 predates it."
    ),
)

COMPETITORS: dict[str, CompetitorProvenance] = {
    E4B.identifier: E4B,
    WOCT.identifier: WOCT,
}


def get_competitor(identifier: str) -> CompetitorProvenance:
    """Return pinned provenance for ``identifier``.

    Raises:
        ValueError: If the identifier is unknown.
    """

    try:
        return COMPETITORS[identifier]
    except KeyError as error:
        choices = ", ".join(sorted(COMPETITORS))
        raise ValueError(f"unknown competitor {identifier!r}; expected one of: {choices}") from error
