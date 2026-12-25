"""下载 DataDragon 官方素材：英雄头像、召唤师峡谷小地图底图，并写入版本记录。

用法: python src/download_assets.py --out data/raw
"""
import argparse
import json
import os
import time
import urllib.request

BASE = "https://ddragon.leagueoflegends.com"
TRANSFORMERS = ["Elise", "Jayce", "Nidalee", "Shyvana", "Gnar", "Kled", "Neeko", "Viego"]


def fetch(url, retries=3):
    for i in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            if i == retries - 1:
                raise
            print(f"retry {url}: {e}")
            time.sleep(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--version", default=None, help="不指定则使用最新版本")
    args = ap.parse_args()

    out = args.out
    os.makedirs(os.path.join(out, "champion"), exist_ok=True)
    os.makedirs(os.path.join(out, "map"), exist_ok=True)

    if args.version:
        version = args.version
    else:
        versions = json.loads(fetch(f"{BASE}/api/versions.json"))
        version = versions[0]
    print("DataDragon version:", version)

    champs = json.loads(fetch(f"{BASE}/cdn/{version}/data/en_US/champion.json"))
    data = champs["data"]
    names = sorted(data.keys())
    ok, failed = [], []
    for name in names:
        cid = data[name]["id"]
        dst = os.path.join(out, "champion", f"{cid}.png")
        if not os.path.exists(dst):
            try:
                with open(dst, "wb") as f:
                    f.write(fetch(f"{BASE}/cdn/{version}/img/champion/{cid}.png"))
            except Exception as e:  # noqa: BLE001
                failed.append((cid, str(e)))
                continue
        ok.append(cid)
    with open(os.path.join(out, "map", "map11.png"), "wb") as f:
        f.write(fetch(f"{BASE}/cdn/{version}/img/map/map11.png"))

    meta = {
        "version": version,
        "champions": ok,
        "n_champions": len(ok),
        "failed": failed,
        "transformers": [c for c in TRANSFORMERS if c in ok],
        "downloaded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(out, "assets_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"champions ok={len(ok)} failed={len(failed)}; map11 saved; meta written")


if __name__ == "__main__":
    main()
