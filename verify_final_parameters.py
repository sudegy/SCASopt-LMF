from pathlib import Path
import csv
import hashlib
import json
import numpy as np

HERE = Path(__file__).resolve().parent
CONFIG = HERE / 'configs' / 'final_parameters.json'
TABLE = HERE / 'configs' / 'final_parameters.csv'


def main():
    meta = json.loads(CONFIG.read_text(encoding='utf-8'))
    keys = meta['component_order']
    info = meta['candidate_weight_bank']
    count, seed = info['count'], info['random_seed']
    bank = np.empty((count, len(keys)), dtype=np.float64)
    bank[0] = 1.0 / len(keys)
    bank[1:] = np.random.default_rng(seed).dirichlet(
        np.ones(len(keys), dtype=np.float64), size=count - 1
    )
    digest = hashlib.sha256(bank.tobytes()).hexdigest()
    assert digest == info['sha256_float64_bytes'], 'Weight-bank hash mismatch'
    with TABLE.open(newline='', encoding='utf-8') as handle:
        rows = {row['site']: row for row in csv.DictReader(handle)}
    assert set(rows) == set(meta['sites']), 'JSON/CSV site mismatch'
    for name, site in meta['sites'].items():
        index = site['component_weight_bank_index_zero_based']
        values = np.array([site['scas_component_weights'][k] for k in keys])
        assert np.allclose(values, bank[index], atol=1e-15, rtol=0), f'{name}: bank mismatch'
        assert np.isclose(values.sum(), 1.0, atol=1e-14), f'{name}: weights do not sum to 1'
        row = rows[name]
        assert int(row['weight_index_zero_based']) == index
        for key in keys:
            assert abs(float(row['w_' + key])-site['scas_component_weights'][key]) < 1e-15
        assert int(row['requested_n_segments']) == site['slic']['requested_n_segments']
        assert abs(float(row['lmf_radius_m'])-site['lmf']['radius_m']) < 1e-12
        print(f"{name}: verified SLIC={site['slic']['config_id']}, "
              f"LMF={site['lmf']['radius_m']:.2f} m, weight index={index}")
    print('PASS: Parameter JSON, CSV, deterministic weight bank and selected vectors are consistent.')

if __name__ == '__main__':
    main()
