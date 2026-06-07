import os
import json
import numpy as np
import pandas as pd

ROOT_DIR = "/root/20260115对接绘图素材/Add_Docking_53/AF_models_53"
OUT_DIR = "/root/20260115对接绘图素材/Add_Docking_53/AF_models_53_extracted_AHL"
os.makedirs(OUT_DIR, exist_ok=True)

OUT_CSV = os.path.join(OUT_DIR, "AF3_confidences_AHL_extracted.csv")

# 这里假设 JSON 链顺序是 A,H,L -> 索引 0,1,2
CHAIN_ORDER = ["A", "H", "L"]
IDX = {c: i for i, c in enumerate(CHAIN_ORDER)}  # {"A":0,"H":1,"L":2}


def safe_float(x):
    try:
        if x is None:
            return np.nan
        return float(x)
    except Exception:
        return np.nan


def get_list_val(lst, idx):
    if not isinstance(lst, list):
        return np.nan
    if idx < 0 or idx >= len(lst):
        return np.nan
    return safe_float(lst[idx])


def get_mat_val(mat, i, j):
    if not isinstance(mat, list):
        return np.nan
    try:
        a = np.array(mat, dtype=float)
    except Exception:
        return np.nan
    if a.ndim != 2:
        return np.nan
    if i < 0 or j < 0 or i >= a.shape[0] or j >= a.shape[1]:
        return np.nan
    v = a[i, j]
    return float(v) if np.isfinite(v) else np.nan


def mean_ignore_nan(vals):
    vals = [v for v in vals if v is not None and not np.isnan(v)]
    if len(vals) == 0:
        return np.nan
    return float(np.mean(vals))


def find_conf_jsons(root_dir):
    hits = []
    for dirpath, _, filenames in os.walk(root_dir):
        for fn in filenames:
            if fn.endswith("_summary_confidences.json"):
                hits.append(os.path.join(dirpath, fn))
    return sorted(hits)


def infer_pdbid_from_path(path):
    # ROOT_DIR/pdbid/xxx_summary_confidences.json -> pdbid 用父目录名
    parent = os.path.basename(os.path.dirname(path))
    if parent and len(parent) == 4:
        return parent.lower()
    # 兜底：文件名前4位
    base = os.path.basename(path)
    return base[:4].lower()


def main():
    json_paths = find_conf_jsons(ROOT_DIR)
    if not json_paths:
        raise RuntimeError(f"在 {ROOT_DIR} 下没有找到 *_summary_confidences.json")

    rows = []
    for jp in json_paths:
        pdbid = infer_pdbid_from_path(jp)

        try:
            with open(jp, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            rows.append({
                "pdbid": pdbid,
                #"source_json": jp,
                "status": "read_error",
                "error": str(e),
            })
            continue

        # 标量
        iptm = safe_float(data.get("iptm"))
        ptm = safe_float(data.get("ptm"))
        ranking_score = safe_float(data.get("ranking_score"))
        fraction_disordered = safe_float(data.get("fraction_disordered"))
        has_clash = safe_float(data.get("has_clash"))

        # 数组/矩阵
        chain_iptm = data.get("chain_iptm")
        chain_ptm = data.get("chain_ptm")
        chain_pair_iptm = data.get("chain_pair_iptm")
        chain_pair_pae_min = data.get("chain_pair_pae_min")

        # 链数（尽量推断）
        n_chains = np.nan
        if isinstance(chain_iptm, list):
            n_chains = len(chain_iptm)
        else:
            try:
                a = np.array(chain_pair_iptm, dtype=float)
                if a.ndim == 2:
                    n_chains = a.shape[0]
            except Exception:
                pass

        # === A/H/L 单链值 ===
        A, H, L = IDX["A"], IDX["H"], IDX["L"]

        ciptm_A = get_list_val(chain_iptm, A)
        ciptm_H = get_list_val(chain_iptm, H)
        ciptm_L = get_list_val(chain_iptm, L)

        cptm_A = get_list_val(chain_ptm, A)
        cptm_H = get_list_val(chain_ptm, H)
        cptm_L = get_list_val(chain_ptm, L)

        # === 链对 iptm：方向性都保留 ===
        iptm_AH = get_mat_val(chain_pair_iptm, A, H)
        iptm_HA = get_mat_val(chain_pair_iptm, H, A)
        iptm_AL = get_mat_val(chain_pair_iptm, A, L)
        iptm_LA = get_mat_val(chain_pair_iptm, L, A)
        iptm_HL = get_mat_val(chain_pair_iptm, H, L)
        iptm_LH = get_mat_val(chain_pair_iptm, L, H)

        iptm_AG_mean = mean_ignore_nan([iptm_AH, iptm_HA, iptm_AL, iptm_LA])
        iptm_HL_mean = mean_ignore_nan([iptm_HL, iptm_LH])

        # === 链对 pae_min：方向性都保留（数值越小通常越“稳”） ===
        pae_AH = get_mat_val(chain_pair_pae_min, A, H)
        pae_HA = get_mat_val(chain_pair_pae_min, H, A)
        pae_AL = get_mat_val(chain_pair_pae_min, A, L)
        pae_LA = get_mat_val(chain_pair_pae_min, L, A)
        pae_HL = get_mat_val(chain_pair_pae_min, H, L)
        pae_LH = get_mat_val(chain_pair_pae_min, L, H)

        pae_AG_mean = mean_ignore_nan([pae_AH, pae_HA, pae_AL, pae_LA])
        pae_HL_mean = mean_ignore_nan([pae_HL, pae_LH])

        # 输出一行
        rows.append({
            "pdbid": pdbid,
            #"source_json": jp,
            #"status": "ok",
            "n_chains": n_chains,

            "iptm": iptm,
            "ptm": ptm,
            "ranking_score": ranking_score,
            "fraction_disordered": fraction_disordered,
            "has_clash": has_clash,

            "chain_iptm_A": ciptm_A,
            "chain_iptm_H": ciptm_H,
            "chain_iptm_L": ciptm_L,

            "chain_ptm_A": cptm_A,
            "chain_ptm_H": cptm_H,
            "chain_ptm_L": cptm_L,

            # chain_pair_iptm
            "pair_iptm_AH": iptm_AH,
            "pair_iptm_HA": iptm_HA,
            "pair_iptm_AL": iptm_AL,
            "pair_iptm_LA": iptm_LA,
            "pair_iptm_HL": iptm_HL,
            "pair_iptm_LH": iptm_LH,
            "pair_iptm_AG_mean": iptm_AG_mean,
            "pair_iptm_HL_mean": iptm_HL_mean,

            # chain_pair_pae_min
            "pair_pae_min_AH": pae_AH,
            "pair_pae_min_HA": pae_HA,
            "pair_pae_min_AL": pae_AL,
            "pair_pae_min_LA": pae_LA,
            "pair_pae_min_HL": pae_HL,
            "pair_pae_min_LH": pae_LH,
            "pair_pae_min_AG_mean": pae_AG_mean,
            "pair_pae_min_HL_mean": pae_HL_mean,
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)

    print("Done.")
    print("JSON files:", len(json_paths))
    print("Saved:", OUT_CSV)
    print("OUT_DIR:", OUT_DIR)


if __name__ == "__main__":
    main()
