"""the DRAM geometry, model key 'goss'."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import size_defaults  # noqa: E402

LAYERS, KV_HEADS_PER_GPU, HEAD_DIM, ELEM_BYTES = 36, 2, 64, 2
KV_TOKEN_BYTES = LAYERS * 2 * KV_HEADS_PER_GPU * HEAD_DIM * ELEM_BYTES  # 18432
RECORDS = 2 * LAYERS  # 72
BASE_TOKENS = 1048576
IMAGE = KV_TOKEN_BYTES * (BASE_TOKENS + 1)  # 19327371264
RAW = KV_TOKEN_BYTES + 8 * RECORDS + 32  # 19040
GOSS = dict(image=IMAGE, raw=RAW, base_tokens=BASE_TOKENS, batch=64, prefill=8192)
GOSS_DENSE = dict(image=IMAGE, raw=RAW, base_tokens=BASE_TOKENS, family='Qwen')


def register():
    for table, value in ((size_defaults.GEOMETRY, GOSS), (size_defaults.DENSE_GEOMETRY, GOSS_DENSE)):
        if table.setdefault('goss', dict(value)) != value:
            raise ValueError('size_defaults already holds a different goss geometry')


register()
