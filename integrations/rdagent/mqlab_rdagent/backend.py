"""RD-Agent LLM backend for NVIDIA's hosted API (build.nvidia.com), selected with
`BACKEND=mqlab_rdagent.backend.NvidiaNimBackend`.

It is RD-Agent's own LiteLLM backend with one change. NVIDIA's retrieval embedding models are asymmetric and reject
a request that does not say whether the text is a `query` or a `passage`; RD-Agent's backend has no setting for extra
embedding parameters, so the stock backend fails every embedding call with HTTP 400. RD-Agent embeds both sides of
its knowledge-base lookups through this one function, so everything is embedded as a `passage`: both sides then live
in the same space and cosine similarity between them stays meaningful.
"""
from __future__ import annotations

from litellm import embedding
from rdagent.oai.backend.litellm import LITELLM_SETTINGS, LiteLLMAPIBackend


class NvidiaNimBackend(LiteLLMAPIBackend):
    # RD-Agent 1.0.0 logs the unredacted settings repr and pickles model_dump() on first use.
    _has_logged_settings = True

    def _create_embedding_inner_function(self, input_content_list: list[str]) -> list[list[float]]:
        response = embedding(model=LITELLM_SETTINGS.embedding_model, input=input_content_list,
                             extra_body={"input_type": "passage", "truncate": "END"})
        return [item["embedding"] for item in response.data]
