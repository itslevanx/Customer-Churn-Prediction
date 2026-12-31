"""Regenera datos y métricas de evaluación de forma reproducible."""
import argparse
import json
from pathlib import Path
from .model import fit


def main():
    p = argparse.ArgumentParser(description='Entrenamiento local y exportación de métricas.')
    p.add_argument('--output', default='.', help='Carpeta de salida')
    args = p.parse_args()
    _, _, _, report, data = fit()
    root = Path(args.output)
    (root/'data').mkdir(parents=True, exist_ok=True)
    (root/'reports').mkdir(parents=True, exist_ok=True)
    data.to_csv(root/'data'/'synthetic_customers.csv', index=False)
    (root/'reports'/'evaluation.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps(report['dataset'] | report['model'], indent=2))

if __name__ == '__main__':
    main()
