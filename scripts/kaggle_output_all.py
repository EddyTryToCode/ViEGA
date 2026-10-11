"""Download ALL output files of a Kaggle kernel (kaggle CLI 1.7.4.5 only fetches the first page, ~500 files).
Usage: python scripts/kaggle_output_all.py <owner/slug> <dir>"""
import os
import sys

import requests
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

owner, slug = sys.argv[1].split("/")
out = sys.argv[2]
api = KaggleApi(); api.authenticate()
token, n = None, 0
with api.build_kaggle_client() as kaggle:
    while True:
        req = ApiListKernelSessionOutputRequest(); req.user_name = owner; req.kernel_slug = slug
        if token:
            req.page_token = token
        resp = kaggle.kernels.kernels_api_client.list_kernel_session_output(req)
        for item in resp.files:
            dst = os.path.join(out, item.file_name)
            if os.path.exists(dst):
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            r = requests.get(item.url, timeout=120); r.raise_for_status()
            open(dst, "wb").write(r.content); n += 1
        token = resp.next_page_token
        if not token:
            break
print("downloaded", n, "new files")
