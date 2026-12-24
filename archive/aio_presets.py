"""Presets by purpose. Data only: name -> setting values, purpose and suggested window.

archive/vb3_aio.py adds these to PRESETS; `python -m archive.vb7 presets` lists them.
Some names give the same settings on purpose
(max_recall = group_chat = multi_evidence = inference = gemma); each name says what the job
is for. All of them use the same index (EmbeddingGemma).
"""

GEMMA = {"embedder": "gemma", "context_index": "off"}  # = preset "gemma"

PRESET_SETTINGS = {
    "max_recall": dict(GEMMA),
    "max_recall_16k": {**GEMMA, "speaker_prior": False},
    "group_chat": dict(GEMMA),
    "temporal": {**GEMMA, "speaker_prior": False, "resolve_dates": True, "time_order": True},
    "multi_evidence": dict(GEMMA),
    "inference": dict(GEMMA),
}

PRESET_INFO = {
    "max_recall": dict(purpose='Retrieve as much evidence as possible in a 4k/8k window (= gemma).', window='4096 / 8192'),
    "max_recall_16k": dict(purpose="16k and larger window: gemma, speaker priority off.", window='16384'),
    "group_chat": dict(purpose='Named speakers and short messages (group chat): gemma.', window='4096 / 8192'),
    "temporal": dict(purpose='Time questions: gemma, speaker priority off, resolve_dates and time_order on.', window='16384'),
    "multi_evidence": dict(purpose='Questions that need several pieces of evidence: gemma.', window='4096'),
    "inference": dict(purpose='Inference questions: gemma.', window='4096'),
}
assert PRESET_SETTINGS.keys() == PRESET_INFO.keys()
